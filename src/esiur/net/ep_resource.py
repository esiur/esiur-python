"""A resource that lives on the other side of a connection (port of esiur-ts ``EpResource``).

The proxy keeps the last value of every property (refreshed by the peer's notifications), turns
calls to exported functions into requests, and delivers the peer's events to listeners::

    greeter = await connection.get("sys/greeter")
    print(greeter.visits)                 # a cached property value
    print(await greeter.greet("Ahmed"))   # a remote call
    await greeter.set("visits", 0)        # a remote write
    await greeter.on_event("ping", print) # subscribes on first listener

Members are found by name, ignoring case and underscores, so ``greeter.say_hi`` reaches a
member the peer calls ``sayHi``. Attributes of the proxy itself (``connection``, ``link`` ...)
come first; reach a member they shadow with :meth:`get`, :meth:`call` or :meth:`set`.

A tensor property the node sent without its elements (a *head*: the tensor did not fit this
side's limits) reads as ``None`` and is *unloaded*::

    layer.get_tensor_head("weights")                              # element type and shape
    rows = await layer.get_region("weights", (0, 0), (16, 768))   # a part, in every state
    weights = await layer.load_tensor("weights")                  # the whole; stays loaded
    layer.unload_tensor("weights")
    revision = await layer.set_region("weights", (3, 0), row)     # write a part

A ragged property (docs/tensor-ragged.md) is the same with its values tensor in place of the
tensor: regions are of the values tensor, a head carries the offsets, and a load gives the
:class:`~esiur.data.RaggedTensor`. Rows are read and written by number::

    batch = await model.get_rows("tokens", 1, 2)        # rows 1 and 2, offsets rebased
    revision = await model.set_rows("tokens", 1, rows)  # the same row lengths, new elements
"""

from __future__ import annotations

import asyncio
import datetime as dt
import enum
import logging
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    PropertyDefInfo,
    StreamMode,
    Tensor,
    TensorDeclarationError,
    TensorHead,
    TensorRegion,
    TruTensor,
    UInt16,
    UInt32,
    UInt64,
    UndecodableValue,
    as_tensor,
    is_tensor,
    plan_box_chunks,
    plan_chunks,
)
from esiur.data.quantized import validate_quantized_arguments, validate_quantized_value
from esiur.data.ragged import (
    RaggedHead,
    RaggedListError,
    RaggedTensor,
    describe_held,
    over_values,
    ragged_from_list,
    ragged_length_mismatch,
    ragged_of_head,
    ragged_rows_region,
    region_target,
)
from esiur.data.tensor import (
    describe_missing_region,
    describe_tensor_mismatch,
    region_fits,
    tensor_value,
)
from esiur.data.tensor_chunks import Chunk
from esiur.data.tensor_head import describe_head_mismatch
from esiur.data.tru import TruRagged, tensor_element_name
from esiur.resource import ResourceCursor, TypeDef

from .leases import TensorLease
from .packets import EpPacketRequest

if TYPE_CHECKING:
    from .connection import EpConnection

logger = logging.getLogger("esiur.net")

Listener = Callable[[Any], Any]
#: Called while a tensor loads, with the bytes received and the bytes in total.
ProgressListener = Callable[[int, int], Any]
#: Reads :meth:`EpResource.get_rows` makes at most (docs/tensor-ragged.md, "Region updates and
#: region writes").
_ROWS_READS = 3


class TensorState(enum.Enum):
    """What a proxy holds of a tensor property."""

    #: The head and the age: the property reads as ``None``.
    UNLOADED = "unloaded"
    #: A buffer of the full shape that is being filled, or a loaded tensor a part of which is
    #: being fetched again.
    LOADING = "loading"
    #: The tensor.
    LOADED = "loaded"


@dataclass(frozen=True, slots=True)
class PropertyModification:
    """A change of a property as the listeners of :meth:`EpResource.on_modification` see it."""

    name: str
    index: int
    #: What the property reads as after the change; ``None`` for an unloaded tensor.
    value: Any
    #: The revision of the property after the change.
    age: int
    #: The part that changed, when the node sent its elements.
    region: TensorRegion | None = None
    #: Where a region update starts, also when its elements were not sent.
    region_offset: tuple[int, ...] | None = None
    #: A tensor that came without its elements: the new tensor of the property, or with
    #: ``region_offset`` the size of the region that changed.
    head: TensorHead | None = None


class _TensorLoad:
    """A tensor that is being filled, or a box of a loaded tensor that is being fetched again.
    A load that was ended is told apart by identity."""

    __slots__ = (
        "buffer",
        "done_bytes",
        "index",
        "outstanding",
        "pending",
        "ragged",
        "total_bytes",
        "whole",
    )

    def __init__(
        self,
        index: int,
        buffer: Tensor,
        whole: bool,
        total_bytes: int = 0,
        ragged: RaggedHead | None = None,
    ) -> None:
        self.index = index
        #: The values tensor of a ragged value is filled the same way.
        self.buffer = buffer
        #: The ragged descriptor and offsets of the head a whole load of a ragged property
        #: started from; the load gives the ragged value.
        self.ragged = ragged
        #: False when the buffer is the tensor the property already holds and only boxes of it
        #: are fetched, after a region that was too large to send.
        self.whole = whole
        self.pending: deque[Chunk] = deque()
        self.outstanding = 0
        self.total_bytes = total_bytes
        self.done_bytes = 0


@dataclass(slots=True, eq=False)
class _LoadWaiter:
    future: asyncio.Future[Any]
    progress: ProgressListener | None = None


class EpResource:
    """The local stand-in for a resource hosted by a peer."""

    def __init__(
        self,
        connection: EpConnection,
        instance_id: int,
        typedef: TypeDef,
        *,
        type_id: int = 0,
        cursor: ResourceCursor | None = None,
        link: str = "",
        hops: int = 0,
    ) -> None:
        self.connection = connection
        self.instance_id = instance_id
        self.typedef = typedef
        #: The id the peer reported for the resource's type (0 when it relays the resource).
        self.type_id = type_id
        self.cursor = cursor or ResourceCursor.empty()
        self.link = link
        self.hops = hops
        #: False once the node no longer holds this proxy's attachment (:meth:`detach`, or
        #: :attr:`EpConnection.on_resource_lost`): it receives no notification any more.
        self.attached = True

        self._values: dict[int, Any] = {}
        self._ages: dict[int, int] = {}
        self._dates: dict[int, dt.datetime | None] = {}
        self._property_cursors: dict[int, ResourceCursor] = {}
        self._event_cursors: dict[int, ResourceCursor] = {}
        self._property_listeners: dict[int, list[Listener]] = {}
        self._modification_listeners: dict[int, list[Listener]] = {}
        self._event_listeners: dict[int, list[Listener]] = {}
        self._subscribed: set[int] = set()
        self._subscription_locks: dict[int, asyncio.Lock] = {}
        #: Properties whose copy cannot be trusted until a whole value arrives, each with the
        #: newest revision that was discarded for it.
        self._unsynchronized: dict[int, int] = {}
        self._resynchronizing = False
        # Tensors beyond one packet. ``_heads`` holds the properties whose tensor the node
        # holds and this proxy does not, or not yet; ``_keep_loaded`` the ones load_tensor was
        # called for, whose later heads load too.
        self._heads: dict[int, TensorHead] = {}
        self._loads: dict[int, _TensorLoad] = {}
        self._load_waiters: dict[int, list[_LoadWaiter]] = {}
        self._keep_loaded: set[int] = set()
        #: For each property, how many whole values and heads it has received: the offsets of
        #: a ragged property change only with one (docs/tensor-ragged.md, "Properties, heads
        #: and loading"). Local, never sent; get_rows keys on it.
        self._offsets_counters: dict[int, int] = {}
        #: Who waits for the resynchronization in flight: true once merged, false when it
        #: failed.
        self._resynchronization_waiters: list[asyncio.Future[bool]] = []

    def __repr__(self) -> str:
        return f"<EpResource {self.typedef.name} #{self.instance_id} {self.link!r}>"

    # ---- members by name ------------------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        property_ = self.typedef.find_property(name)
        if property_ is not None:
            return self._values.get(property_.index)
        function = self.typedef.find_function(name)
        if function is not None:
            return lambda *args: self._invoke(function.index, args)
        raise AttributeError(f"{self.typedef.name} has no member '{name}'.")

    def get(self, name: str) -> Any:
        """The last known value of a property."""
        return self._values.get(self._property(name).index)

    def age(self, name: str) -> int:
        """The revision at which a property last changed."""
        return self._ages.get(self._property(name).index, 0)

    def modified_at(self, name: str) -> dt.datetime | None:
        """When a property last changed, as the peer reported it."""
        return self._dates.get(self._property(name).index)

    def call(self, name: str, *args: Any) -> asyncio.Future[Any]:
        """Call an exported function; the same as ``resource.<name>(*args)``. A tensor argument
        above the node's limits is leased, and a leased result is loaded
        (docs/tensor-arguments.md)."""
        function = self.typedef.find_function(name)
        if function is None:
            raise AttributeError(f"{self.typedef.name} has no function '{name}'.")
        return self._invoke(function.index, args)

    def call_leased(self, name: str, *args: Any) -> asyncio.Future[Any]:
        """Call an exported function with the handle API (docs/tensor-arguments.md, "Caller",
        step 5): a leased result gives a :class:`~esiur.net.TensorLease` in place of each leased
        tensor, read in parts or loaded with it, and released by the caller."""
        function = self.typedef.find_function(name)
        if function is None:
            raise AttributeError(f"{self.typedef.name} has no function '{name}'.")
        return self._invoke(function.index, args, leased=True)

    def call_with(
        self,
        name: str,
        arguments: Mapping[int, Any] | Sequence[Any],
        *,
        leased: bool = False,
        deadline: float | None = None,
    ) -> asyncio.Future[Any]:
        """Call an exported function with its arguments as a sequence or as a mapping of
        argument index to value (the indexed form: optional arguments left out), and with the
        options of :meth:`EpConnection.send_call`: ``leased`` for the handle API, and
        ``deadline`` in seconds."""
        function = self.typedef.find_function(name)
        if function is None:
            raise AttributeError(f"{self.typedef.name} has no function '{name}'.")
        if isinstance(arguments, Mapping):
            return self._invoke(
                function.index, (), leased=leased, indexed=arguments, deadline=deadline
            )
        return self._invoke(function.index, tuple(arguments), leased=leased, deadline=deadline)

    async def set(self, name: str, value: Any) -> None:
        """Write a property on the peer; the cached value follows once it accepts."""
        property_ = self._property(name)
        if self.typedef.is_read_only(property_):
            raise AsyncException(
                ErrorType.MANAGEMENT,
                ExceptionCode.READ_ONLY_PROPERTY,
                f"'{property_.name}' is read-only.",
            )
        mismatch = describe_tensor_mismatch(property_.value_type, value)
        if mismatch is not None:
            raise TensorDeclarationError(f"Property `{property_.name}` {mismatch}")
        # A proxy checks a QuantizedTensor it writes before it sends SetProperty
        # (docs/tensor-quantized.md, "Validation").
        validate_quantized_value(value)
        await self.connection.set_property(self.instance_id, property_.index, value)
        # The node sends the modification. A tensor that is unloaded or loading is left to it.
        if property_.index not in self._heads and property_.index not in self._loads:
            self._values[property_.index] = value

    async def detach(self) -> None:
        """Stop receiving this resource's notifications."""
        await self.connection.detach(self.instance_id)
        self.attached = False

    def _property(self, name: str) -> PropertyDefInfo:
        property_ = self.typedef.find_property(name)
        if property_ is None:
            raise AttributeError(f"{self.typedef.name} has no property '{name}'.")
        return property_

    def _invoke(
        self,
        index: int,
        args: tuple[Any, ...],
        *,
        leased: bool = False,
        indexed: Mapping[int, Any] | None = None,
        deadline: float | None = None,
    ) -> asyncio.Future[Any]:
        function = self.typedef.function_by_index(index)
        assert function is not None
        if function.stream_mode != StreamMode.NONE:
            raise NotImplementedError("Streaming functions are not supported yet.")
        # A tensor the declaration does not accept is refused before anything is sent; a
        # handle by its head.
        declared = list(function.arguments or ())
        given = list(indexed.items()) if indexed is not None else list(enumerate(args))
        for position, value in given:
            if not 0 <= position < len(declared):
                continue
            argument = declared[position]
            if isinstance(value, TensorLease):
                head_mismatch = describe_head_mismatch(argument.value_type, value.head)
                mismatch = None if head_mismatch is None else f"{head_mismatch}."
            else:
                mismatch = describe_tensor_mismatch(argument.value_type, value)
            if mismatch is not None:
                raise TensorDeclarationError(
                    f"Argument `{argument.name}` of `{function.name}` {mismatch}"
                )
        # So is a QuantizedTensor argument that breaks a rule of its own
        # (docs/tensor-quantized.md, "Validation").
        validate_quantized_arguments([value for _, value in given])
        arguments: Sequence[Any] | Mapping[int, Any] = indexed if indexed is not None else args
        if self.typedef.is_static(function):
            target: tuple[Any, ...] = (UInt64(self.type_id or self.typedef.id), UInt16(index))
            action = EpPacketRequest.STATIC_CALL
        else:
            target = (UInt32(self.instance_id), UInt16(index))
            action = EpPacketRequest.INVOKE_FUNCTION
        return self.connection.send_call(
            action,
            target,
            arguments,
            leased=leased,
            return_type=function.return_type,
            function_name=function.name,
            deadline=deadline,
        )

    # ---- listeners ------------------------------------------------------------------------

    def on_property(self, name: str, callback: Listener) -> None:
        """Call ``callback(value)`` whenever the peer changes a property."""
        self._property_listeners.setdefault(self._property(name).index, []).append(callback)

    def off_property(self, name: str, callback: Listener) -> None:
        listeners = self._property_listeners.get(self._property(name).index, [])
        if callback in listeners:
            listeners.remove(callback)

    def on_modification(self, name: str, callback: Listener) -> None:
        """Call ``callback(modification)`` with a :class:`PropertyModification` whenever a
        property changes. Besides the value it names the region that changed and, for a tensor
        whose elements this proxy does not hold, the head: a consumer of an unloaded tensor
        reads what it shows with :meth:`get_region`."""
        self._modification_listeners.setdefault(self._property(name).index, []).append(callback)

    def off_modification(self, name: str, callback: Listener) -> None:
        listeners = self._modification_listeners.get(self._property(name).index, [])
        if callback in listeners:
            listeners.remove(callback)

    async def on_event(self, name: str, callback: Listener) -> None:
        """Call ``callback(value)`` whenever the peer raises an event. The first listener of an
        event that needs it subscribes on the peer; this returns once that has happened."""
        event = self.typedef.find_event(name)
        if event is None:
            raise AttributeError(f"{self.typedef.name} has no event '{name}'.")
        listeners = self._event_listeners.setdefault(event.index, [])
        listeners.append(callback)
        try:
            await self.connection._complete(self._reconcile(event.index))
        except BaseException as error:
            if callback in listeners:
                listeners.remove(callback)
            if isinstance(error, asyncio.CancelledError) and self.connection.is_connected:
                # The subscription goes on without its caller, and nobody may listen any more.
                self.connection._spawn(self._reconcile(event.index))
            raise

    async def off_event(self, name: str, callback: Listener) -> None:
        """Remove a listener; the last one unsubscribes on the peer."""
        event = self.typedef.find_event(name)
        if event is None:
            return
        listeners = self._event_listeners.get(event.index, [])
        if callback in listeners:
            listeners.remove(callback)
        await self.connection._complete(self._reconcile(event.index))

    async def _reconcile(self, index: int) -> None:
        """Bring the peer's subscription for event ``index`` in line with the listeners. The
        peer rejects a redundant subscribe or unsubscribe, so the state is tracked here, and
        this runs in a task of the connection: a caller that is cancelled must not leave the
        peer's subscription and what is known of it here apart."""
        event = self.typedef.event_by_index(index)
        if event is None or not (
            self.typedef.is_subscribable(event) or self.typedef.is_historical(event)
        ):
            return
        async with self._subscription_locks.setdefault(index, asyncio.Lock()):
            wanted = bool(self._event_listeners.get(index))
            if wanted and index not in self._subscribed:
                after = self._event_cursors.get(index, self.cursor)
                await self.connection.subscribe(self.instance_id, index, after)
                self._subscribed.add(index)
            elif not wanted and index in self._subscribed:
                await self.connection.unsubscribe(self.instance_id, index)
                self._subscribed.discard(index)

    # ---- tensors beyond one packet --------------------------------------------------------

    def get_tensor_head(self, name: str) -> TensorHead | None:
        """The element type and shape of a tensor property whose elements this proxy does not
        hold; ``None`` when the property is loaded or holds no tensor."""
        return self._heads.get(self._property(name).index)

    def tensor_state(self, name: str) -> TensorState | None:
        """Whether a tensor property is unloaded, loading or loaded; ``None`` when it holds no
        tensor."""
        index = self._property(name).index
        if index in self._loads:
            return TensorState.LOADING
        if index in self._heads:
            return TensorState.UNLOADED
        value = self._values.get(index)
        return TensorState.LOADED if is_tensor(value) or isinstance(value, RaggedTensor) else None

    async def load_tensor(self, name: str, on_progress: ProgressListener | None = None) -> Any:
        """Load a tensor property the node sent without its elements, in chunks, and keep it
        loaded: a later head for it loads too. The copy equals the node's tensor at the revision
        this proxy holds, also while the node keeps changing it. ``on_progress`` is called with
        the bytes received and the bytes in total. Returns the tensor, which is then also the
        value of the property."""
        property_ = self._property(name)
        index = property_.index
        self._keep_loaded.add(index)
        head = self._heads.get(index)
        if head is None:
            value = self._values.get(index)
            if is_tensor(value) or isinstance(value, RaggedTensor):
                return value
            raise RuntimeError(f"Property `{property_.name}` holds no tensor to load.")

        waiter = _LoadWaiter(_new_future(), on_progress)
        self._load_waiters.setdefault(index, []).append(waiter)
        load = self._loads.get(index)
        if load is None or not load.whole:
            try:
                started = self._begin_load(index, head)
            except RuntimeError:
                self._keep_loaded.discard(index)
                self._forget_waiter(index, waiter)
                raise
            self._pump(started)
        return await waiter.future

    def unload_tensor(self, name: str) -> None:
        """Drop the elements of a tensor property and stop keeping it loaded. The property
        reads as ``None`` and :meth:`get_tensor_head` gives its shape. A load in flight ends,
        and its callers get an error."""
        property_ = self._property(name)
        index = property_.index
        self._keep_loaded.discard(index)
        self._loads.pop(index, None)
        if index not in self._heads:
            held = self._values.get(index)
            tensor = region_target(held)
            if tensor is not None and len(tensor.data) > 0:
                self._heads[index] = TensorHead.of(
                    held if isinstance(held, RaggedTensor) else tensor
                )
        changed = index in self._heads and self._values.get(index) is not None
        if changed:
            self._values[index] = None
        self._fail_waiters(index, RuntimeError(f"Property `{property_.name}` was unloaded."))
        if changed:
            self._dispatch(index)

    async def get_region(self, name: str, offset: Sequence[int], size: Sequence[int]) -> Any:
        """Read a part of a tensor property without holding the rest: ``size`` elements per
        dimension starting at ``offset``. A loaded property is answered from the copy, with no
        request; otherwise the node is asked. The result is the caller's own tensor."""
        property_ = self._property(name)
        index = property_.index
        offset, size = tuple(offset), tuple(size)
        head = self._heads.get(index)
        load = self._loads.get(index)
        value = self._values.get(index)
        held = region_target(value) if head is None and load is None else None
        known: Tensor | TensorHead | None = held or head or (load.buffer if load else None)
        if known is None:
            raise ValueError(f"Property `{property_.name}` holds no tensor to take a region of.")
        if not region_fits(known.shape, offset, size):
            # A ragged property is named with its values tensor, whose regions are read.
            described = (
                head.describe_with_values()
                if head is not None
                else describe_held(value)
                if held is not None
                else str(known)
            )
            raise ValueError(
                f"Property `{property_.name}` is {described} and "
                f"{describe_missing_region(offset, size)}."
            )
        if held is not None:
            return tensor_value(held.copy_region(offset, size))

        future = _new_future()

        def completed(age: int, region: Tensor) -> None:
            if not future.done():
                future.set_result(tensor_value(region))

        def failed(error: Exception) -> None:
            if not future.done():
                future.set_exception(error)

        self.connection.get_property_region(
            self.instance_id, index, offset, size, completed, failed
        )
        return await future

    async def set_region(
        self,
        name: str,
        offset: Sequence[int],
        value: Any,
        *,
        base_age: int | None = None,
    ) -> int:
        """Change a part of a tensor property by sending that part: ``value`` is a tensor
        whose shape is the size of the region at ``offset``. With ``base_age`` (see :meth:`age`)
        the write is applied only if the property is still at that revision, and refused with
        ``REVISION_CONFLICT`` otherwise. Returns the revision the write was given.

        The copy of this proxy is not written here: it changes when the notification of the
        write arrives, as it does for every other subscriber."""
        property_ = self._property(name)
        index = property_.index
        offset = tuple(offset)
        elements = as_tensor(value)
        if elements is None:
            raise TypeError("A region write takes a tensor; nothing is converted.")

        # What can be checked here is checked before anything is sent, with the node's messages.
        head = self._heads.get(index)
        current = self._values.get(index)
        held = region_target(current) if head is None else None
        declared = (
            property_.value_type
            if isinstance(property_.value_type, TruTensor | TruRagged)
            else None
        )
        known: Tensor | TensorHead | None = held or head
        element = known.element if known is not None else (declared.element if declared else None)
        description = (
            head.describe_with_values()
            if head is not None
            else describe_held(current)
            if held is not None
            else _declared_text(declared)
        )
        if element is not None and element != elements.element:
            raise ValueError(
                f"Property `{property_.name}` is {description} and cannot take a region of "
                f"Tensor<{tensor_element_name(elements.element)}>."
            )
        if known is not None and not region_fits(known.shape, offset, elements.shape):
            raise ValueError(
                f"Property `{property_.name}` is {description} and "
                f"{describe_missing_region(offset, elements.shape)}."
            )
        return await self.connection.set_property_region(
            self.instance_id, index, base_age, offset, elements
        )

    # ---- rows of a ragged property ---------------------------------------------------------

    async def get_rows(self, name: str, first: int, count: int) -> RaggedTensor:
        """Rows ``first`` to ``first + count`` of a ragged property as a ragged value of their
        own, with the offsets rebased to 0 (docs/tensor-ragged.md, "Region updates and region
        writes"): the run of the values tensor they take, computed from the offsets this proxy
        holds and read with one region read. A loaded property is answered from the copy.

        A region carries no offsets, so the run is tied to the offsets it came from: when a
        whole value or a head of the property arrives while the read is in flight, the run is
        computed again and read again, and when the reply is at another revision than the
        proxy holds, the whole state is fetched first. At most three reads are made.

        Raises ``ValueError`` for rows that do not exist, ``TypeError`` for a property that is
        not ragged, and ``RuntimeError`` when the rows changed under every read or the proxy
        cannot hold the revision the node read."""
        for changes in range(_ROWS_READS):
            property_ = self._property(name)
            index = property_.index
            shape, offsets, element, loaded = self._rows_of(property_)
            _check_rows(property_.name, int(shape[0]), first, count, "GetRows cannot read")
            if loaded is not None:
                return loaded.slice_rows(first, count)
            offset, size, rebased = ragged_rows_region(shape, offsets, first, count)
            rows_shape = (count, *shape[1:])
            if count == 0 or size[0] == 0:
                return RaggedTensor(element, rows_shape, rebased, Tensor(element, size, b""))

            counter = self._offsets_counters.get(index, 0)
            try:
                age, region = await self._read_region(index, offset, size)
            except Exception:
                # A run of old offsets may lie outside the values tensor the node now has.
                if self._offsets_counters.get(index, 0) == counter:
                    raise
                continue
            if self._offsets_counters.get(index, 0) != counter:
                continue
            if index in self._unsynchronized or age != self._ages.get(index, 0):
                # A whole value or a head this proxy missed: the offsets may have changed
                # without the counter.
                if changes + 1 < _ROWS_READS and await self._resynchronize_property(index, age):
                    continue
                raise RuntimeError(
                    f"The rows of `{property_.name}` cannot be read: the node has revision "
                    f"{age} of the property and this proxy holds revision "
                    f"{self._ages.get(index, 0)}."
                )
            return RaggedTensor(element, rows_shape, rebased, region)
        raise RuntimeError(
            f"The rows of `{self._property(name).name}` changed {_ROWS_READS} times while they "
            "were read."
        )

    async def set_rows(self, name: str, first: int, rows: Any) -> int:
        """Write rows ``first`` onwards of a ragged property, keeping their lengths: ``rows``
        is a :class:`~esiur.data.RaggedTensor` or nested lists, converted by rule 2r of
        docs/tensor-ragged.md ("Casting") against the property with its first size the number of
        rows given. Their elements are written as a region of the values tensor, with
        ``base_age`` the revision this proxy holds, so a change it has not seen yet makes the
        write fail with ``REVISION_CONFLICT`` instead of landing in other rows. Returns the
        revision the write was given.

        Raises ``ValueError`` for rows that do not exist and for rows whose lengths differ from
        the held ones, and ``TypeError`` for a property that is not ragged and for rows that do
        not convert."""
        property_ = self._property(name)
        index = property_.index
        shape, offsets, element, _ = self._rows_of(property_)
        if isinstance(rows, RaggedTensor):
            count = rows.row_count
        elif isinstance(rows, list | tuple):
            count = len(rows)
        else:
            raise TypeError(
                "SetRows writes a list of rows or a ragged value; it was given "
                f"{type(rows).__name__}."
            )
        _check_rows(property_.name, int(shape[0]), first, count, "SetRows cannot write")

        sizes = (count, *shape[1:])
        expected = TruRagged(element, sizes)
        if isinstance(rows, RaggedTensor):
            given = rows
        else:
            try:
                given = ragged_from_list(expected, list(rows))
            except RaggedListError as error:
                raise TypeError(
                    f"The rows of `{property_.name}` cannot be written: {error}."
                ) from None
        if given.element != element or given.shape != sizes:
            raise TypeError(
                f"The rows of `{property_.name}` from row {first} are {expected}; SetRows was "
                f"given {given}."
            )

        offset, _, rebased = ragged_rows_region(shape, offsets, first, count)
        mismatch = ragged_length_mismatch(
            sizes,
            rebased,
            [list(given.offset_values(i)) for i in range(len(given.offset_lists))],
        )
        if mismatch is not None:
            path, have, want = mismatch
            raise ValueError(
                f"Item [{','.join(str(i) for i in path)}] has {have} entries where the offsets "
                f"of `{property_.name}` give {want}; SetRows keeps the row lengths."
            )
        return await self.set_region(
            name, offset, given.values_tensor, base_age=self._ages.get(index, 0)
        )

    def _rows_of(
        self, property_: PropertyDefInfo
    ) -> tuple[tuple[int | str, ...], tuple[Tensor, ...], int, RaggedTensor | None]:
        """The shape, the offsets and the element of a ragged property, from the head, the
        loading head or the loaded copy, and the copy when it is loaded."""
        index = property_.index
        head = self._heads.get(index)
        value = self._values.get(index)
        if head is not None and head.ragged is not None:
            descriptor = head.ragged.descriptor
            return (
                tuple(descriptor.sizes or ()),  # type: ignore[arg-type]
                head.ragged._lists,
                head.element,
                None,
            )
        if head is None and isinstance(value, RaggedTensor):
            loaded = None if index in self._loads else value
            return value.shape, value.offset_lists, value.element, loaded
        declared = property_.value_type
        tensor = as_tensor(value) if head is None else None
        description = (
            str(head)
            if head is not None
            else str(tensor)
            if tensor is not None
            else str(declared)
            if declared is not None
            else None
        )
        if description is None or (
            head is None and tensor is None and isinstance(declared, TruRagged)
        ):
            raise TypeError(f"Property `{property_.name}` holds no ragged value to take rows of.")
        raise TypeError(f"Property `{property_.name}` is {description} and has no rows.")

    def _read_region(
        self, index: int, offset: Sequence[int], size: Sequence[int]
    ) -> asyncio.Future[tuple[int, Tensor]]:
        """One region read of a property: its age and its elements."""
        future: asyncio.Future[tuple[int, Tensor]] = _new_future()

        def completed(age: int, region: Tensor) -> None:
            if not future.done():
                future.set_result((age, region))

        def failed(error: Exception) -> None:
            if not future.done():
                future.set_exception(error)

        self.connection.get_property_region(
            self.instance_id, index, offset, size, completed, failed
        )
        return future

    def _offsets_changed(self, index: int) -> None:
        """One more whole value or head of the property: its offsets may have changed."""
        self._offsets_counters[index] = self._offsets_counters.get(index, 0) + 1

    def _wanted(self, index: int, head: TensorHead) -> bool:
        if index in self._keep_loaded or index in self._load_waiters:
            return True
        bound = self.connection.maximum_tensor_size
        return bound > 0 and head.byte_length <= bound

    def _begin_load(self, index: int, head: TensorHead) -> _TensorLoad:
        """Start filling a buffer of the shape of ``head``; replaces whatever load the property
        had. The caller pumps it."""
        try:
            buffer = Tensor(head.element, head.shape, bytearray(head.byte_length))
        except (MemoryError, OverflowError) as error:
            raise RuntimeError(
                f"{head} needs {head.byte_length} bytes, which could not be allocated; "
                "read it with get_region."
            ) from error
        load = _TensorLoad(
            index, buffer, whole=True, total_bytes=head.byte_length, ragged=head.ragged
        )
        load.pending.extend(
            plan_chunks(head.shape, buffer.element_size, self.connection.chunk_bytes)
        )
        self._loads[index] = load
        return load

    def _pump(self, load: _TensorLoad) -> None:
        """Ask for the next chunks of a load, up to the window of the connection."""
        window = max(self.connection.tensor_fetch_window, 1)
        index = load.index
        while (
            self._loads.get(index) is load
            and load.pending
            and load.outstanding < window
            # A resynchronization detaches and attaches again, and the node answers no region
            # read in between.
            and not self._resynchronizing
        ):
            offset, size = load.pending.popleft()
            load.outstanding += 1
            self._request_chunk(load, offset, size)

    def _request_chunk(
        self, load: _TensorLoad, offset: tuple[int, ...], size: tuple[int, ...]
    ) -> None:
        self.connection.get_property_region(
            self.instance_id,
            load.index,
            offset,
            size,
            lambda age, region: self._on_chunk(load, offset, age, region),
            lambda error: self._on_chunk_failed(load, offset, size, error),
        )

    def _resume_loads(self) -> None:
        for load in list(self._loads.values()):
            self._pump(load)

    def _on_chunk(
        self, load: _TensorLoad, offset: tuple[int, ...], age: int, region: Tensor
    ) -> None:
        """A chunk arrived. This runs in the order of the notifications of the connection: by
        that order the chunk holds every modification up to its age, and every later one
        arrives after it and is written over it, so the proxy only writes what arrives."""
        index = load.index
        if self._loads.get(index) is not load:
            return
        held = self._ages.get(index, 0)
        reason: str | None = None
        if age != held:
            reason = f"is at revision {held} and a chunk of it was read at revision {age}"
        elif region.element != load.buffer.element:
            reason = (
                f"is {load.buffer} and cannot take a chunk of "
                f"{tensor_element_name(region.element)}"
            )
        elif not region_fits(load.buffer.shape, offset, region.shape):
            reason = f"is {load.buffer} and {describe_missing_region(offset, region.shape)}"
        if reason is not None:
            # A notification was lost, or the node answered something else. The load is
            # abandoned; the whole state brings a head, which starts it again if it is wanted.
            del self._loads[index]
            declared = self.typedef.property_by_index(index)
            logger.warning(
                "EP abandoned a load of `%s`: property `%s` %s.",
                self.typedef.name,
                declared.name if declared is not None else index,
                reason,
            )
            self._request_resynchronization(index, max(age, held))
            return

        load.buffer.assign_region(TensorRegion(offset, region))
        load.outstanding -= 1
        load.done_bytes += len(region.data)
        done = not load.pending and load.outstanding == 0
        for waiter in list(self._load_waiters.get(index, ())):
            if waiter.progress is not None:
                _call(waiter.progress, load.done_bytes, load.total_bytes)
        if done:
            self._complete_load(load)
        else:
            self._pump(load)

    def _on_chunk_failed(
        self, load: _TensorLoad, offset: tuple[int, ...], size: tuple[int, ...], error: Exception
    ) -> None:
        index = load.index
        if self._loads.get(index) is not load:
            return
        if (
            self._resynchronizing
            and isinstance(error, AsyncException)
            and error.code == ExceptionCode.NOT_ATTACHED
        ):
            # Asked between the detach and the attach of a resynchronization: asked again
            # when that has merged.
            load.outstanding -= 1
            load.pending.appendleft((offset, size))
            return
        del self._loads[index]
        # The tensor of an earlier revision must not read as the current one.
        if load.whole and index in self._heads:
            self._values[index] = None
        self._fail_waiters(index, error)
        # A box that could not be fetched leaves the copy behind in that box.
        if not load.whole and self.connection.is_connected:
            self._request_resynchronization(index, self._ages.get(index, 0))

    def _complete_load(self, load: _TensorLoad) -> None:
        index = load.index
        if self._loads.get(index) is not load:
            return
        del self._loads[index]
        if load.whole:
            self._heads.pop(index, None)
        # A new object over the same elements, so code that compares references sees a change.
        value: Any
        if not load.whole:
            value = over_values(self._values.get(index), load.buffer.with_same_buffer())
        elif load.ragged is not None:
            value = ragged_of_head(load.ragged, load.buffer)
        else:
            value = tensor_value(load.buffer)
        self._values[index] = value
        waiters = self._load_waiters.pop(index, [])
        self._dispatch(index)
        for waiter in waiters:
            if not waiter.future.done():
                waiter.future.set_result(value)

    def _take_state(self, index: int, value: Any) -> tuple[TensorHead | None, _TensorLoad | None]:
        """Take a whole value, or a head, as the state of a property. It ends a load that is
        in flight: an inline value makes the property loaded, a head makes it unloaded and
        starts a new load when the tensor is wanted. Returns the head, if the value is one, and
        the load that was started, which the caller pumps."""
        self._loads.pop(index, None)
        # A whole value or a head: the only way the offsets of a ragged property change.
        self._offsets_changed(index)
        if not isinstance(value, TensorHead):
            self._heads.pop(index, None)
            self._values[index] = value
            for waiter in self._load_waiters.pop(index, []):
                if waiter.future.done():
                    continue
                if is_tensor(value) or isinstance(value, RaggedTensor):
                    waiter.future.set_result(value)
                else:
                    waiter.future.set_exception(
                        RuntimeError("The property no longer holds a tensor.")
                    )
            return None, None

        started: _TensorLoad | None = None
        self._heads[index] = value
        if self._wanted(index, value):
            try:
                # The previous tensor stays readable until the new one is complete.
                started = self._begin_load(index, value)
            except RuntimeError as error:
                self._keep_loaded.discard(index)
                self._values[index] = None
                self._fail_waiters(index, error)
        else:
            self._values[index] = None
        return value, started

    async def _load_wanted(self) -> None:
        """Load the tensors the connection's ``maximum_tensor_size`` covers. An attach
        completes when they are loaded, so code that reads the property finds the tensor; a
        load that fails fails the attach."""
        waiting: list[asyncio.Future[Any]] = []
        started: list[_TensorLoad] = []
        for index, head in list(self._heads.items()):
            if index in self._loads or not self._wanted(index, head):
                continue
            started.append(self._begin_load(index, head))
            waiter = _LoadWaiter(_new_future())
            self._load_waiters.setdefault(index, []).append(waiter)
            waiting.append(waiter.future)
        for load in started:
            self._pump(load)
        if waiting:
            await asyncio.gather(*waiting)

    def _forget_waiter(self, index: int, waiter: _LoadWaiter) -> None:
        waiters = self._load_waiters.get(index, [])
        if waiter in waiters:
            waiters.remove(waiter)
        if not waiters:
            self._load_waiters.pop(index, None)

    def _fail_waiters(self, index: int, error: Exception) -> None:
        for waiter in self._load_waiters.pop(index, []):
            if not waiter.future.done():
                waiter.future.set_exception(error)

    def _connection_lost(self, error: Exception) -> None:
        """The connection is gone, and the requests of every load with it."""
        self._loads.clear()
        for index in list(self._load_waiters):
            self._fail_waiters(index, error)

    def _lost(self, error: Exception) -> None:
        """The node gave up this proxy's attachment and refused a new one."""
        self.attached = False
        self._connection_lost(error)

    # ---- fed by the connection ------------------------------------------------------------

    def _set_snapshot(
        self, index: int, age: int, date: dt.datetime | None, value: Any
    ) -> None:
        """Seed a value from an attach reply: it is state, not a change, so nothing is raised."""
        self._offsets_changed(index)
        if isinstance(value, TensorHead):
            # A tensor the node sent without its elements reads as None until it is loaded.
            self._heads[index] = value
            self._values[index] = None
        else:
            self._values[index] = value
        self._ages[index] = age
        self._dates[index] = date
        if not self.cursor.is_empty:
            self._property_cursors[index] = ResourceCursor(self.cursor.generation, age)
        if age > self.cursor.revision:
            self.cursor = ResourceCursor(self.cursor.generation, age)

    def _update_property(
        self, index: int, value: Any, cursor: ResourceCursor, date: dt.datetime | None
    ) -> None:
        declared = self.typedef.property_by_index(index)
        if declared is None or self._is_stale(self._property_cursors.get(index), cursor):
            return
        # The node validates before it sends, so this is a peer that broke its own declaration.
        # The update is dropped, the copy keeps its last valid value and age, and the node is
        # asked for the whole state.
        if _describe_mismatch(declared, value) is not None:
            self._request_resynchronization(index, cursor.revision)
            return
        # A whole value is something later regions can build on again.
        self._unsynchronized.pop(index, None)
        # A head ends a load in flight and starts a new one when the tensor is wanted.
        head, started = self._take_state(index, value)
        self._apply_property(index, cursor, date, head=head)
        if started is not None:
            self._pump(started)

    def _discard_undecodable(self, index: int, cursor: ResourceCursor, error: Exception) -> None:
        """A change of a property whose value this version cannot decode. The update is
        dropped, the copy keeps its last valid value and age, and since it is no longer the
        state of the node, the whole state is asked for."""
        declared = self.typedef.property_by_index(index)
        if declared is None or self._is_stale(self._property_cursors.get(index), cursor):
            return
        logger.warning(
            "EP discarded an update of `%s`: the value of property `%s` cannot be decoded (%s).",
            self.typedef.name,
            declared.name,
            error,
        )
        self._request_resynchronization(index, cursor.revision)

    def _update_property_region(
        self,
        index: int,
        base_age: Any,
        offset: Any,
        value: Any,
        cursor: ResourceCursor,
        date: dt.datetime | None,
    ) -> None:
        """A region update from the peer: the elements are copied into the tensor this proxy
        holds, which is then replaced by a new object over the same elements. An update that
        does not fit the copy is never guessed at: it is discarded and the whole state fetched.

        The property is in one of three states: loaded, where the tensor is its value; loading,
        where a buffer is being filled; and unloaded, where only the head is held and the
        elements are dropped. The age is checked the same way in all three."""
        declared = self.typedef.property_by_index(index)
        if declared is None or self._is_stale(self._property_cursors.get(index), cursor):
            return
        # The whole value is on its way; this region may or may not be in it.
        if index in self._unsynchronized:
            self._request_resynchronization(index, cursor.revision)
            return
        # A ragged value as the Value of a region is refused before the region is looked at,
        # and the copy, which has missed a revision, is taken whole (docs/tensor-ragged.md,
        # "Heads").
        if isinstance(value, RaggedTensor):
            logger.warning(
                "EP discarded a region update of `%s`: property `%s`: The value of a region is "
                "a tensor, not %s.",
                self.typedef.name,
                declared.name,
                value,
            )
            self._request_resynchronization(index, cursor.revision)
            return

        head = self._heads.get(index)
        load = self._loads.get(index)
        held = self._values.get(index)
        current: Tensor | None
        if load is not None:
            current = load.buffer
        else:
            # The values tensor of a ragged value takes the region.
            current = region_target(held) if head is None else None
        known: Tensor | TensorHead | None = current or head
        elements = as_tensor(value)
        # A region that was too large to send: its shape, and no elements.
        region_head = value if isinstance(value, TensorHead) else None
        incoming: Tensor | TensorHead | None = elements or region_head
        start = _region_offset(offset)
        held_age = self._ages.get(index, 0)

        # The region is a change to one revision of the tensor. A copy at another revision has
        # missed an update, whatever lost it, and the elements would land on old content.
        reason: str | None = None
        if self.cursor.generation != cursor.generation:
            reason = "belongs to another generation than the update"
        elif isinstance(base_age, bool) or not isinstance(base_age, int) or held_age != base_age:
            reason = f"is at revision {held_age} and the update builds on revision {base_age}"
        elif known is None:
            reason = "holds no tensor"
        elif incoming is None:
            reason = f"is {known} and the update carries no tensor"
        elif incoming.element != known.element:
            reason = (
                f"is {known} and cannot take a region of {tensor_element_name(incoming.element)}"
            )
        elif start is None or not region_fits(known.shape, start, incoming.shape):
            reason = f"is {known} and {describe_missing_region(offset, incoming.shape)}"
        if reason is not None:
            logger.warning(
                "EP discarded a region update of `%s`: property `%s` %s.",
                self.typedef.name,
                declared.name,
                reason,
            )
            self._request_resynchronization(index, cursor.revision)
            return
        assert start is not None

        region = TensorRegion(start, elements) if elements is not None else None
        fetch: _TensorLoad | None = None
        if current is not None and load is None and not current.writable:
            # A received tensor is a view over its packet: the first region gives the proxy
            # elements of its own.
            current = current.copy()
            held = over_values(held, current)
            self._values[index] = held

        if current is not None and region is not None:
            current.assign_region(region)
        elif current is not None and region_head is not None:
            # The elements are fetched in chunks into the tensor held. Until they arrive the
            # copy is behind in that box.
            if load is None:
                load = _TensorLoad(index, current, whole=False)
                self._loads[index] = load
            load.pending.extend(
                plan_box_chunks(
                    start, region_head.shape, current.element_size, self.connection.chunk_bytes
                )
            )
            load.total_bytes += region_head.byte_length
            fetch = load

        if current is not None and load is None:
            # A new object over the same elements, so code that compares references sees a change.
            self._values[index] = over_values(held, current.with_same_buffer())
        self._apply_property(
            index, cursor, date, region=region, region_offset=start, head=region_head
        )
        if fetch is not None:
            self._pump(fetch)

    def _apply_property(
        self,
        index: int,
        cursor: ResourceCursor,
        date: dt.datetime | None,
        *,
        region: TensorRegion | None = None,
        region_offset: tuple[int, ...] | None = None,
        head: TensorHead | None = None,
    ) -> None:
        """Record the revision of a change whose value is already in place, and tell the
        listeners."""
        self._property_cursors[index] = cursor
        self._observe(cursor)
        self._ages[index] = cursor.revision
        self._dates[index] = date or dt.datetime.now(dt.timezone.utc)
        self._dispatch(index, region=region, region_offset=region_offset, head=head)

    def _dispatch(
        self,
        index: int,
        *,
        region: TensorRegion | None = None,
        region_offset: tuple[int, ...] | None = None,
        head: TensorHead | None = None,
    ) -> None:
        value = self._values.get(index)
        for listener in list(self._property_listeners.get(index, ())):
            self.connection._notify_listener(listener, value)
        listeners = self._modification_listeners.get(index)
        if listeners:
            declared = self.typedef.property_by_index(index)
            modification = PropertyModification(
                declared.name if declared is not None else "",
                index,
                value,
                self._ages.get(index, 0),
                region,
                region_offset,
                head,
            )
            for listener in list(listeners):
                self.connection._notify_listener(listener, modification)

    def _request_resynchronization(self, index: int, discarded_revision: int) -> None:
        """Mark a property as not trustworthy and ask the node for the whole state, once for
        any number of properties that fail while the request is in flight."""
        newest = self._unsynchronized.get(index)
        if newest is None or discarded_revision > newest:
            self._unsynchronized[index] = discarded_revision
        # A proxy the node no longer holds has nothing to resynchronize with.
        if self._resynchronizing or not self.attached:
            return
        self._resynchronizing = True
        self.connection._start_resynchronization(self)

    def _resynchronization_ended(self, merged: bool) -> None:
        """Tell who waits for the resynchronization in flight whether it was merged."""
        waiters, self._resynchronization_waiters = self._resynchronization_waiters, []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(merged)

    async def _resynchronize_property(self, index: int, revision: int) -> bool:
        """Ask for the whole state of a property this proxy has missed a revision of, and wait
        for it: true once merged, false when it cannot be had."""
        self._request_resynchronization(index, revision)
        if not self._resynchronizing:
            return False
        waiter: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._resynchronization_waiters.append(waiter)
        return await waiter

    def _merge_resynchronization(
        self,
        state: list[tuple[int, int, dt.datetime | None, Any]],
        cursor: ResourceCursor,
    ) -> None:
        """Merge the whole state the node sent in answer to a resynchronization. A property
        this proxy already holds at a newer revision is kept, and so is the last valid value of
        a property whose new value breaks its declaration."""
        same_generation = not self.cursor.is_empty and self.cursor.generation == cursor.generation
        if same_generation:
            self._observe(cursor)
        else:
            # A new generation discards the cursors of the old one, so every property is taken.
            self.cursor = cursor
            self._property_cursors.clear()
            self._event_cursors.clear()

        again = False
        for index, age, date, value in state:
            declared = self.typedef.property_by_index(index)
            if declared is None:
                continue
            discarded = self._unsynchronized.get(index)
            marked = discarded is not None
            # An update newer than this snapshot was discarded while it was on its way.
            if discarded is not None and same_generation and discarded > age:
                again = True
                continue
            self._unsynchronized.pop(index, None)
            # Not applied, and not asked for again: the node would send the same value.
            if isinstance(value, UndecodableValue):
                continue
            if _describe_mismatch(declared, value) is not None:
                continue
            # A marked property takes the snapshot even at the revision already recorded: the
            # revision is right and the content is what could not be trusted.
            property_cursor = ResourceCursor(cursor.generation, age)
            if (
                not marked
                and same_generation
                and self._is_stale(self._property_cursors.get(index), property_cursor)
            ):
                continue
            # A head ends a load in flight and starts it again when the tensor is wanted.
            head, _ = self._take_state(index, value)
            self._apply_property(index, property_cursor, date, head=head)

        self._resynchronizing = False
        # Loads waited for the new attachment, the ones just started included.
        self._resume_loads()
        self._resynchronization_ended(True)

        # The node dropped the event subscriptions with the old attachment.
        subscribed, self._subscribed = self._subscribed, set()
        for index in subscribed:
            self.connection._spawn(self._reconcile(index))

        if again:
            for index, revision in self._unsynchronized.items():
                self._request_resynchronization(index, revision)
                break

    def _apply_event(self, index: int, value: Any, cursor: ResourceCursor) -> None:
        if self.typedef.event_by_index(index) is None or self._is_stale(
            self._event_cursors.get(index), cursor
        ):
            return
        self._event_cursors[index] = cursor
        self._observe(cursor)
        for listener in list(self._event_listeners.get(index, ())):
            self.connection._notify_listener(listener, value)

    @staticmethod
    def _is_stale(previous: ResourceCursor | None, cursor: ResourceCursor) -> bool:
        """A notification at or before one already applied (same generation) is a duplicate."""
        return (
            previous is not None
            and previous.generation == cursor.generation
            and previous.revision >= cursor.revision
        )

    def _observe(self, cursor: ResourceCursor) -> None:
        if (
            self.cursor.is_empty
            or self.cursor.generation != cursor.generation
            or cursor.revision > self.cursor.revision
        ):
            self.cursor = cursor


def _new_future() -> asyncio.Future[Any]:
    future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    # Whoever is waiting reports a failure; one nobody awaits must not warn.
    future.add_done_callback(lambda done: done.cancelled() or done.exception())
    return future


def _call(callback: Callable[..., Any], *args: Any) -> None:
    try:
        result = callback(*args)
        if asyncio.iscoroutine(result):
            asyncio.ensure_future(result)
    except Exception:
        logger.exception("EP tensor progress callback failed")


def _describe_mismatch(declared: PropertyDefInfo, value: Any) -> str | None:
    """Why the declaration of a property does not accept a state: a value, or a head."""
    if isinstance(value, TensorHead):
        return describe_head_mismatch(declared.value_type, value)
    return describe_tensor_mismatch(declared.value_type, value)


def _check_rows(name: str, row_count: int, first: Any, count: Any, doing: str) -> None:
    """Refuse rows that do not exist, before anything is sent."""
    if (
        isinstance(first, bool)
        or isinstance(count, bool)
        or not isinstance(first, int)
        or not isinstance(count, int)
        or first < 0
        or count < 0
        or first > row_count - count
    ):
        raise ValueError(
            f"Property `{name}` has {row_count} rows; {doing} {count} rows from row {first}."
        )


def _declared_text(declared: TruTensor | TruRagged | None) -> str | None:
    if declared is None:
        return None
    text = str(declared)
    return text[:-1] if declared.nullable else text


def _region_offset(value: Any) -> tuple[int, ...] | None:
    """The offset of a region as the receiver uses it, or ``None`` when it is not a list of
    numbers an index can hold."""
    if not isinstance(value, list | tuple):
        return None
    offset: list[int] = []
    for item in value:
        start = getattr(item, "value", item)
        if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start <= 0x7FFF_FFFF:
            return None
        offset.append(start)
    return tuple(offset)
