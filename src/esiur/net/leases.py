"""The lease tables of a connection (esiur-dotnet ``docs/tensor-arguments.md``, "Owner: serving a
lease", "Holder: loading a lease", "Implementation notes"; port of esiur-ts
``protocol/EpConnectionLeases.ts``).

A connection keeps two tables. The leases it **owns** are served with ``GetLeaseRegion`` behind
the sender guard and end with their call, at their idle deadline or with ``LeaseEnded``. The
leases it **holds** are read through :class:`TensorLease` handles, in chunks, within one read
window per connection. Both belong to a session, one connection from its opening to its close: a
close clears them, and every handle of the closed session is dead from then on, even if the same
connection object is given a new socket.

The call flow (which tensors are leased, loading arguments and results, return to owner) uses the
registration API of :class:`ConnectionLeases`.
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import functools
import logging
import sys
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data.guard import RemoteParserLimitError
from esiur.data.lease_ref import LeaseRef
from esiur.data.leases import (
    CallValueError,
    LeaseErrors,
    LeaseParity,
    LeaseRegionRequest,
    compose_lease_ended,
    compose_lease_region_request,
    parity_of,
    read_lease_ended,
    read_lease_region_request,
    read_region_reply,
)
from esiur.data.ragged import RaggedTensor, decoded_value, ragged_of_head, region_target
from esiur.data.tdu import ParsedTdu
from esiur.data.tensor import Tensor, TensorRegion, as_tensor, region_fits
from esiur.data.tensor_chunks import Chunk, count_box_chunks, iter_box_chunks
from esiur.data.tensor_head import TensorHead
from esiur.data.widths import UInt64

from .packets import EpPacket, EpPacketNotification, EpPacketReply, EpPacketRequest

if TYPE_CHECKING:
    from esiur.resource import Warehouse

    from .connection import EpConnection

logger = logging.getLogger("esiur.net")

#: Who a handle this side holds belongs to: ``"argument"``, a lease of a call this side runs,
#: which ends with the call and whose release sends nothing; ``"result"``, a lease the holder
#: must release.
HeldKind = Literal["argument", "result"]


class LeaseCopies(str, enum.Enum):
    """Which tensors an owner copies when it leases them (docs/tensor-arguments.md,
    "LeaseCopies"). A lease is a snapshot: every read of it gives the bytes the tensor had when
    it was registered.

    * ``NONE``: every lease serves the owner's tensor by reference. A statement by the operator
      that no function of this node returns a tensor that anything else can change.
    * ``RESULTS`` (the default): a result lease is copied when it is registered; an argument
      lease serves the caller's own tensor by reference, and ends with the call.
    * ``ALL``: argument leases are copied too.

    The members are the strings ``"none"``, ``"results"`` and ``"all"``, which the setting takes
    as well."""

    NONE = "none"
    RESULTS = "results"
    ALL = "all"

    def __str__(self) -> str:
        return self.value


def lease_copies_of(value: LeaseCopies | str | bool) -> LeaseCopies:
    """The setting from what an option gives: a :class:`LeaseCopies`, one of its three strings,
    or the boolean of the first previews, where ``True`` is ``ALL`` and ``False`` is ``NONE``.

    Raises ``ValueError`` ``lease_copies is "none", "results" or "all", not maybe.`` for any
    other value."""
    if value is True:
        return LeaseCopies.ALL
    if value is False:
        return LeaseCopies.NONE
    if isinstance(value, str):
        with contextlib.suppress(ValueError):
            return LeaseCopies(value)
    raise ValueError(f'lease_copies is "none", "results" or "all", not {value}.')


def _conversion_copied(original: Any, tensor: Tensor) -> bool:
    """Whether the tensor the library made from ``original`` to send it is already a copy: an
    ``ndarray`` that is not C-contiguous and little-endian is copied when it is converted, and
    that conversion is the copy of its lease."""
    numpy = sys.modules.get("numpy")
    if numpy is None or not isinstance(original, numpy.ndarray):
        return False
    return not numpy.may_share_memory(original, numpy.asarray(tensor.data))

#: Bytes a region reply carries besides the elements: the list, the age and the descriptor.
_REGION_REPLY_OVERHEAD = 64
#: A lease id is a ``UInt32``.
_MAXIMUM_LEASE_ID = 0xFFFF_FFFF
#: Bytes one loaded tensor of this library holds at most: what a ``bytearray`` can address.
_MAXIMUM_LOADED_BYTES = sys.maxsize


def _transfer_failed(message: str) -> AsyncException:
    return AsyncException(ErrorType.MANAGEMENT, ExceptionCode.TRANSFER_FAILED, message)


def _code_name(code: int | None) -> str:
    """The name of an exception code as every library writes it in a message: ``Timeout``,
    ``released`` for none, the number for a code this version does not know."""
    if code is None:
        return "released"
    try:
        name = ExceptionCode(code).name
    except ValueError:
        return str(code)
    return "".join(part.capitalize() for part in name.split("_"))


def _milliseconds(seconds: float) -> str:
    """A duration in the milliseconds the messages of every library state."""
    value = seconds * 1000
    return str(int(value)) if value == int(value) else f"{value:g}"


def _elements(size: Sequence[int]) -> int:
    count = 1
    for extent in size:
        count *= extent
    return count


def _message(error: BaseException) -> str:
    return error.message if isinstance(error, AsyncException) else str(error)


def _failed(error: BaseException) -> asyncio.Future[Any]:
    future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    future.set_exception(error)
    return future


def _resolved(value: Any) -> asyncio.Future[Any]:
    future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


def _read_stopped(record: _HeldRecord) -> AsyncException:
    return _transfer_failed(f"A read of lease {record.id} was stopped: the call has ended.")


def _handed(source: asyncio.Future[Any]) -> asyncio.Future[Any]:
    """What a load gives the application: the tensor as a decoded one is handed over (an
    ``ndarray`` under the NumPy mapping), a ragged value as it is. Cancelling it leaves the load
    it waits for running, since another reader may share that load."""
    out: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

    def done(finished: asyncio.Future[Any]) -> None:
        if finished.cancelled():
            if not out.done():
                out.cancel()
            return
        error = finished.exception()
        if out.done():
            return
        if error is not None:
            out.set_exception(error)
        else:
            out.set_result(decoded_value(finished.result()))

    if source.done():
        done(source)
    else:
        source.add_done_callback(done)
    return out


# ---- owner ---------------------------------------------------------------------------------------


class _LeaseSession:
    """A session: one connection from its opening to its close."""

    __slots__ = ("ended",)

    def __init__(self) -> None:
        self.ended = False


@dataclass(eq=False)
class _OwnedLease:
    id: int
    head: TensorHead
    #: The leased tensor, as it is served: the values tensor of a ragged value, whose regions
    #: are read (docs/tensor-ragged.md, "Leases").
    tensor: Tensor
    #: The call an argument lease belongs to; ``None`` for a result lease, which has an idle
    #: deadline.
    call: object | None
    #: Bytes counted against ``maximum_leased_bytes`` and the process bound.
    bytes: int
    #: Whether the lease counts against ``maximum_leases``.
    counted: bool
    #: Reads waiting or being answered.
    reads_in_flight: int = 0
    #: Calls in progress that name the lease as a return to owner.
    named_by: int = 0
    timer: asyncio.TimerHandle | None = None
    ended: bool = False
    #: What the code gave, which a return to owner gives back: the tensor or the ``ndarray``
    #: itself, or the copy where ``lease_copies`` copies.
    source: Any = None


@dataclass(eq=False)
class _WaitingRead:
    """A read waiting behind the sender guard. It holds no copy: the region is copied when the
    guard admits the reply."""

    callback_id: int
    lease: _OwnedLease
    offset: tuple[int, ...]
    size: tuple[int, ...]
    #: What the reply adds to the unsent bytes, about.
    reply_bytes: int


# ---- holder --------------------------------------------------------------------------------------


@dataclass(eq=False)
class _HeldRecord:
    id: int
    head: TensorHead
    kind: HeldKind
    session: _LeaseSession
    owner: ConnectionLeases
    state: Literal["live", "released", "ended"] = "live"
    end_code: int | None = None
    #: The whole value once loaded: a tensor, or a ragged value for a ragged head.
    loaded: Tensor | RaggedTensor | None = None
    loading: _Transfer | None = None
    pins: int = 0
    release_pending: bool = False
    #: Set at the deadline of the call the lease is an argument of: what is loaded stays
    #: readable, and nothing more is read.
    stopped: bool = False
    transfers: set[_Transfer] = field(default_factory=set)


@dataclass(eq=False)
class _Transfer:
    """Reading one box of a lease into one buffer, in chunks."""

    record: _HeldRecord
    offset: tuple[int, ...]
    size: tuple[int, ...]
    total_bytes: int
    future: asyncio.Future[Any]
    #: The read window of the session the transfer started in.
    window: asyncio.Semaphore
    finished: bool = False
    #: A load of the whole value: it resolves with the ragged value of a ragged head, and with
    #: the tensor otherwise; a region read resolves with the tensor of its box.
    whole: bool = False
    #: Reads sent and not answered, by callback id, with their stall timer.
    outstanding: dict[int, asyncio.TimerHandle | None] = field(default_factory=dict)
    #: Chunks not answered yet.
    remaining: int = 0
    done_bytes: int = 0
    progress: list[Callable[[int, int], Any]] = field(default_factory=list)
    #: The destination, allocated when the first read is sent, not when the transfer is asked
    #: for.
    buffer: Tensor | None = None
    #: The task that sends the reads as the window lets it.
    pump: asyncio.Task[None] | None = None


class TensorLease:
    """A tensor this side holds a lease on (docs/tensor-arguments.md, "Concepts", handle): the
    head, and the elements read from the owner on demand. A function that declares a
    ``TensorLease`` parameter, or a caller that asks for handles, gets one in place of a loaded
    tensor.

    A handle belongs to the session it was received on. Once that session has closed it is
    dead: reading it fails with ``TRANSFER_FAILED`` and releasing it sends nothing, even if the
    same connection object has a new session. A result handle should be released (``release``,
    or ``with``/``async with`` the handle); the owner's idle timeout ends one that is not."""

    __slots__ = ("_record",)

    def __init__(self, record: _HeldRecord) -> None:
        """Handles are made by their connection."""
        self._record = record

    @property
    def lease_id(self) -> int:
        """The lease id the owner gave the tensor on this connection."""
        return self._record.id

    @property
    def head(self) -> TensorHead:
        """The element type and the shape of the leased tensor. For a leased ragged value, the
        head of its values tensor, with its ragged descriptor and offsets in ``head.ragged``:
        regions are of the values tensor and :meth:`load` gives the ragged value."""
        return self._record.head

    @property
    def connection(self) -> EpConnection:
        """The connection the lease was received on."""
        return self._record.owner.connection

    @property
    def is_dead(self) -> bool:
        """Whether the session the lease was received on has closed."""
        return self._record.session.ended

    @property
    def is_released(self) -> bool:
        """Whether this side released the lease."""
        return self._record.state == "released"

    @property
    def is_ended(self) -> bool:
        """Whether the owner ended the lease, or the session closed."""
        return self._record.state == "ended" or self._record.session.ended

    @property
    def end_code(self) -> int | None:
        """The code the owner ended the lease with: ``None`` for none, or while it is live."""
        return self._record.end_code

    @property
    def is_loaded(self) -> bool:
        """Whether the whole tensor has been loaded; reads are then answered from the copy."""
        return self._record.loaded is not None

    def get_region(self, offset: Sequence[int], size: Sequence[int]) -> asyncio.Future[Any]:
        """Read a region of the tensor: one read, or the chunks of one box, within the
        connection's read window. Once the handle is loaded the region is copied from the
        loaded tensor. The result is the caller's own, handed over as a decoded tensor is (an
        ``ndarray`` under the NumPy mapping)."""
        return _handed(self._record.owner._read_region(self._record, offset, size))

    def load(self, *, on_progress: Callable[[int, int], Any] | None = None) -> asyncio.Future[Any]:
        """Load the whole tensor, in chunks of the connection's ``chunk_bytes``, in row-major
        order, within the connection's read window. A second call while loading shares the
        load; a call after it gives the loaded tensor. ``on_progress(done, total)`` is called
        with the bytes received and the bytes in total after every chunk."""
        return _handed(self._record.owner._load(self._record, on_progress))

    def release(self) -> None:
        """End the lease: the owner may free the tensor. Sends ``LeaseEnded`` for a result lease
        of a live session; an argument lease ends with its call and sends nothing. A loaded copy
        stays readable."""
        self._record.owner._release(self._record)

    def __enter__(self) -> TensorLease:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    async def __aenter__(self) -> TensorLease:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.release()

    def __str__(self) -> str:
        """``Lease 2: Tensor<Float32>[2048,1024]``."""
        return f"Lease {self._record.id}: {self._record.head}"

    def __repr__(self) -> str:
        return f"<TensorLease {self._record.id}: {self._record.head}>"


class LeaseAdmission:
    """Argument bytes admitted against ``maximum_argument_load`` of the connection and of the
    process (docs/tensor-arguments.md, "Node", step 4). They stay admitted until the call ends,
    when :meth:`release` is called."""

    __slots__ = ("_owner", "_process", "_released", "_session", "bytes")

    def __init__(
        self,
        owner: ConnectionLeases,
        session: _LeaseSession,
        size: int,
        process: Warehouse | None = None,
    ) -> None:
        self._owner = owner
        self._session = session
        self._process = process
        self._released = False
        #: The bytes admitted.
        self.bytes = size

    def release(self) -> None:
        """Give the bytes back, once; calls waiting for admission are admitted in order."""
        if self._released:
            return
        self._released = True
        self._owner._give_back(self._session, self.bytes, self._process)


@dataclass(eq=False)
class _WaitingAdmission:
    """A call waiting for its argument load to be admitted, by its connection and then by the
    process."""

    bytes: int
    future: asyncio.Future[LeaseAdmission]
    #: The tables of the connection the call arrived on, and its session then.
    owner: ConnectionLeases
    session: _LeaseSession
    timer: asyncio.TimerHandle | None = None
    #: Admitted by its connection, and counted there.
    counted: bool = False


class ConnectionLeases:
    """The two lease tables of one connection (docs/tensor-arguments.md, "Implementation
    notes"): the leases it owns, with the sender guard's queue of waiting reads, and the leases
    it holds, with the read window shared by every load and handle read of the connection. The
    connection owns one, as ``connection.leases``."""

    def __init__(self, connection: EpConnection) -> None:
        self.connection = connection
        self._session = _LeaseSession()

        # ---- owner state ----
        self._owned: dict[int, _OwnedLease] = {}
        #: The next id to try, 0 before the first of the session.
        self._next_id = 0
        #: Bytes of the result leases of this connection.
        self._leased_bytes = 0
        #: Leases counted against this connection's ``maximum_leases``.
        self._counted_leases = 0
        self._waiting: deque[_WaitingRead] = deque()
        #: Reads holding a place against ``maximum_pending_lease_reads``.
        self._pending_reads = 0
        #: The one task that waits for the socket to drain and sends the waiting replies.
        self._guard: asyncio.Task[None] | None = None

        # ---- holder state ----
        self._held: dict[int, _HeldRecord] = {}
        self._window: asyncio.Semaphore | None = None
        self._window_outstanding = 0
        self._admitted_argument_bytes = 0
        #: Calls waiting for this connection's bound, first come first served.
        self._admissions: deque[_WaitingAdmission] = deque()
        #: Argument bytes of this session that the process counts.
        self._process_argument_bytes = 0

    # ---- what tests and diagnostics read ----------------------------------------------------

    @property
    def owned_count(self) -> int:
        """Leases this side owns."""
        return len(self._owned)

    @property
    def held_count(self) -> int:
        """Leases this side holds and has neither released nor seen end."""
        return len(self._held)

    @property
    def owned_result_bytes(self) -> int:
        """Bytes of the result leases this side owns on the connection."""
        return self._leased_bytes

    @property
    def outstanding_reads(self) -> int:
        """Reads this side sent and has no reply to."""
        return self._window_outstanding

    @property
    def waiting_reads(self) -> int:
        """Reads waiting behind the sender guard."""
        return self._pending_reads

    @property
    def admitted_argument_load(self) -> int:
        """Argument bytes admitted for the calls in progress."""
        return self._admitted_argument_bytes

    @property
    def process_argument_load(self) -> int:
        """Argument bytes the process has admitted for the calls in progress, on every
        connection of the warehouse; 0 for a connection with no warehouse."""
        warehouse = self.connection.warehouse
        return warehouse.argument_load if warehouse is not None else 0

    def owns_lease(self, lease_id: int) -> bool:
        """Whether ``lease_id`` is a live lease this side owns."""
        return lease_id in self._owned

    @property
    def session_token(self) -> object:
        """The session in progress, as a token: a message is taken against the session it
        arrived on, and nothing of it reaches the next one (docs/tensor-arguments.md, "Failure,
        timeout and connection loss"). Compare it with :meth:`is_session`."""
        return self._session

    def is_session(self, token: object) -> bool:
        """Whether ``token`` is the session in progress, and the connection is still open."""
        return token is self._session and not self._session.ended and self.connection.is_connected

    @property
    def _parity(self) -> LeaseParity:
        return self.connection.lease_parity

    # ---- owner: registration ----------------------------------------------------------------

    def register_owned_leases(
        self,
        sources: Sequence[Any],
        *,
        call: object | None = None,
        tensors: Sequence[Tensor] | None = None,
    ) -> list[int]:
        """Register leases this side owns, before the message naming them is queued, since a
        read can arrive as soon as the head has (docs/tensor-arguments.md, "Sender: head or
        inline"). A source is a tensor (a :class:`~esiur.data.Tensor` or an ``ndarray``), copied
        or kept by reference as ``lease_copies`` says (:class:`LeaseCopies`: a result lease is
        copied by default, an argument lease is not); an array that is not contiguous is copied
        once, when it is converted, and never twice. With ``call`` the leases are argument leases
        of that call: they end with it and have no idle deadline. Without it they are result
        leases. Either all are registered or none.

        Returns the lease ids, in the order of ``sources``.

        Raises :class:`~esiur.data.RemoteParserLimitError` when result leases would pass
        ``maximum_leased_bytes``, ``maximum_leases`` or the warehouse's
        ``maximum_leased_bytes`` (a node answers that with the Execution error
        ``PARSER_LIMIT_EXCEEDED``, a caller fails with the Management one), and
        :class:`~esiur.core.AsyncException` ``TRANSFER_FAILED`` when the connection is not
        open: a lease registered then would outlive the session it was made for.

        ``tensors``, when given, are ``sources`` already as :class:`~esiur.data.Tensor` (one per
        source), so an array the caller converted is not converted, and copied, again."""
        connection = self.connection
        if self._session.ended or not connection.is_connected:
            raise _transfer_failed("The connection has closed.")
        idle = call is None

        if tensors is not None and len(tensors) != len(sources):
            raise ValueError("One tensor is given for each source.")
        served: list[Tensor] = []
        heads: list[TensorHead] = []
        originals: list[Any] = []
        lengths: list[int] = []
        size = 0
        for position, source in enumerate(sources):
            if isinstance(source, RaggedTensor):
                # Its values tensor is served; a result lease counts its content length, offsets
                # included (docs/tensor-ragged.md, "Leases").
                tensor = source.values_tensor
                head = TensorHead.of(source)
                length = source.content_length
            else:
                converted = tensors[position] if tensors is not None else as_tensor(source)
                if converted is None:
                    raise TypeError("A lease serves a tensor.")
                tensor = converted
                head = TensorHead.of(tensor)
                length = head.byte_length
            served.append(tensor)
            heads.append(head)
            originals.append(source)
            lengths.append(length)
            if idle:
                size += length
        counted = len(served) if idle else 0

        maximum_bytes = connection.maximum_leased_bytes
        if idle and maximum_bytes > 0 and self._leased_bytes + size > maximum_bytes:
            raise RemoteParserLimitError(
                f"Leasing {size} more bytes would take the result leases of this connection "
                f"past maximumLeasedBytes ({maximum_bytes})."
            )
        warehouse = connection.warehouse
        process_bound = warehouse.maximum_leased_bytes if warehouse is not None else 0
        if (
            idle
            and warehouse is not None
            and process_bound > 0
            and warehouse.leased_bytes + size > process_bound
        ):
            raise RemoteParserLimitError(
                f"Leasing {size} more bytes would take the result leases of this process past "
                f"maximumLeasedBytes ({process_bound})."
            )
        maximum_leases = connection.maximum_leases
        if counted > 0 and maximum_leases > 0 and self._counted_leases + counted > maximum_leases:
            raise RemoteParserLimitError(
                f"{counted} more {'lease' if counted == 1 else 'leases'} would take the "
                f"connection past maximumLeases ({maximum_leases})."
            )

        # A lease is a snapshot (docs/tensor-arguments.md, "LeaseCopies"): a result lease is
        # copied unless the setting is ``NONE``, an argument lease only when it is ``ALL``. A
        # copy is made once, when the lease is created, and every copy before any table
        # changes: one that fails leaves nothing registered. The copy keeps the type the code
        # gave, so a return to owner gives an ``ndarray`` for an ``ndarray`` with or without a
        # copy: one over the copy's elements.
        mode = lease_copies_of(connection.lease_copies)
        if mode is LeaseCopies.ALL or (mode is LeaseCopies.RESULTS and idle):
            # A ragged value is copied whole, offsets and elements, and serves the values of
            # its copy. A tensor the library made while it converted an array is already a
            # copy, and is not copied again.
            copies = [
                original.copy()
                if isinstance(original, RaggedTensor)
                else tensor
                if _conversion_copied(original, tensor)
                else tensor.copy()
                for tensor, original in zip(served, originals, strict=True)
            ]
            served = [
                copied.values_tensor if isinstance(copied, RaggedTensor) else copied
                for copied in copies
            ]
            originals = [
                copied
                if isinstance(copied, RaggedTensor) or isinstance(original, Tensor)
                else copied.to_numpy()
                for copied, original in zip(copies, originals, strict=True)
            ]

        registered: list[_OwnedLease] = []
        try:
            for tensor, head, original, length in zip(
                served, heads, originals, lengths, strict=True
            ):
                lease = _OwnedLease(
                    id=self._allocate_id(),
                    head=head,
                    tensor=tensor,
                    call=call,
                    bytes=length if idle else 0,
                    counted=idle,
                    source=original,
                )
                self._owned[lease.id] = lease
                registered.append(lease)
                self._account(lease, +1)
                self._touch(lease)
        except BaseException:
            for lease in registered:
                self._end_owned(lease)
            raise
        return [lease.id for lease in registered]

    def register_owned_lease(self, source: Any, *, call: object | None = None) -> int:
        """:meth:`register_owned_leases` for one source."""
        return self.register_owned_leases([source], call=call)[0]

    def owned_lease_ref(self, lease_id: int) -> LeaseRef:
        """What a composer writes for a lease this side owns: its id and head."""
        lease = self._owned.get(lease_id)
        if lease is None:
            raise LookupError(LeaseErrors.lease_not_found(lease_id))
        return LeaseRef(lease.id, lease.head)

    def resolve_returned(self, lease_id: int) -> Tensor | None:
        """The tensor of a live lease this side owns, named by a message as a return to owner.
        Its idle deadline starts again. ``None`` when the lease is not live, which fails the
        message with ``TRANSFER_FAILED``."""
        lease = self._owned.get(lease_id)
        if lease is None:
            return None
        self._touch(lease)
        return lease.tensor

    def returned_value(self, lease_id: int) -> Any | None:
        """What the code leased under ``lease_id``, named by a message as a return to owner: the
        tensor or ``ndarray`` it gave (the copy where ``lease_copies`` copies), so a caller whose argument
        comes back gets its own object. Its idle deadline starts again. ``None`` when the lease
        is not live, which fails the message with ``TRANSFER_FAILED``."""
        lease = self._owned.get(lease_id)
        if lease is None:
            return None
        self._touch(lease)
        return lease.source if lease.source is not None else lease.tensor

    def name_in_call(self, lease_ids: Sequence[int]) -> Callable[[], None]:
        """Mark leases this side owns as named by a call in progress: they are not idle until
        the returned function is called, at the call's ending reply, which starts their
        deadline again. Ids that are not live are skipped."""
        named: list[_OwnedLease] = []
        for lease_id in lease_ids:
            lease = self._owned.get(lease_id)
            if lease is None:
                continue
            lease.named_by += 1
            self._touch(lease)
            named.append(lease)
        done = False

        def finished() -> None:
            nonlocal done
            if done:
                return
            done = True
            for lease in named:
                lease.named_by -= 1
                if not lease.ended:
                    self._touch(lease)

        return finished

    def end_call_leases(self, call: object, *, give_up: bool = False) -> list[int]:
        """End the argument leases of a call, at its ending reply or the close, with no packet;
        when the caller gives up, ``LeaseEnded`` is sent for them so a node still loading
        stops. Returns the ids that ended."""
        ended: list[int] = []
        for lease in list(self._owned.values()):
            if lease.call is not call:
                continue
            self._end_owned(lease)
            ended.append(lease.id)
        if give_up and ended:
            self.send_lease_ended(ended, None)
        return ended

    def end_owned_leases(
        self, lease_ids: Sequence[int], *, notify: bool = False, code: int | None = None
    ) -> None:
        """End leases this side owns, as their owner. With ``code``, or ``notify``, the holder
        is told with ``LeaseEnded``."""
        ended: list[int] = []
        for lease_id in lease_ids:
            lease = self._owned.get(lease_id)
            if lease is None:
                continue
            self._end_owned(lease)
            ended.append(lease.id)
        if (notify or code is not None) and ended:
            self.send_lease_ended(ended, code)

    def send_lease_ended(self, lease_ids: Sequence[int], code: int | None) -> None:
        """Send ``LeaseEnded`` (docs/tensor-arguments.md, "Notification: LeaseEnded"). A
        connection that cannot send has ended its leases anyway, so a failure is not
        reported."""
        if not lease_ids or self._session.ended or not self.connection.is_connected:
            return
        try:
            self.connection.send(
                EpPacket.compose_notification(
                    EpPacketNotification.LEASE_ENDED, compose_lease_ended(lease_ids, code)
                )
            )
        except Exception:
            logger.debug("EP could not send LeaseEnded", exc_info=True)

    def _allocate_id(self) -> int:
        first = 2 if self._parity == 0 else 1
        lease_id = (
            first
            if self._next_id == 0 or parity_of(self._next_id) != parity_of(first)
            else self._next_id
        )
        # Counts up by 2, wraps within the parity, skips live ids and never gives 0.
        for _ in range(0x8000_0001):
            candidate = lease_id
            lease_id += 2
            if lease_id > _MAXIMUM_LEASE_ID:
                lease_id = first
            if candidate not in self._owned:
                self._next_id = lease_id
                return candidate
        raise OverflowError("Every lease id of this side is live.")

    def _account(self, lease: _OwnedLease, sign: int) -> None:
        self._leased_bytes += sign * lease.bytes
        warehouse = self.connection.warehouse
        if warehouse is not None:
            warehouse.leased_bytes = max(0, warehouse.leased_bytes + sign * lease.bytes)
        if lease.counted:
            self._counted_leases += sign

    def _touch(self, lease: _OwnedLease) -> None:
        """Start the idle deadline of a result lease again (docs/tensor-arguments.md, "Owner:
        serving a lease"). A lease with a read in flight, or named by a call in progress, is
        never idle; an argument lease has no deadline."""
        if lease.call is not None or lease.ended:
            return
        if lease.timer is not None:
            lease.timer.cancel()
            lease.timer = None
        timeout = self.connection.lease_idle_timeout
        if lease.reads_in_flight > 0 or lease.named_by > 0 or not timeout or timeout <= 0:
            return

        def expired() -> None:
            lease.timer = None
            if lease.ended or lease.reads_in_flight > 0 or lease.named_by > 0:
                return
            self._end_owned(lease)
            self.send_lease_ended([lease.id], ExceptionCode.TIMEOUT)

        lease.timer = asyncio.get_running_loop().call_later(timeout, expired)

    def _end_owned(self, lease: _OwnedLease) -> None:
        if lease.ended:
            return
        lease.ended = True
        if lease.timer is not None:
            lease.timer.cancel()
            lease.timer = None
        if self._owned.get(lease.id) is lease:
            del self._owned[lease.id]
        self._account(lease, -1)

    # ---- owner: serving reads ---------------------------------------------------------------

    def serve_read(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        """Answer ``GetLeaseRegion`` (docs/tensor-arguments.md, "Request: GetLeaseRegion"), at
        the connection level: no warehouse, no managers, no journal lock, no ordering against
        notifications. Nothing here waits on the packet reader."""
        try:
            if tdu is None:
                raise CallValueError("GetLeaseRegion has three items: LeaseId, Offset and Size.")
            request = read_lease_region_request(
                tdu.tdu_bytes, **self.connection.parser.parse_limits()
            )
        except Exception as error:
            self._answer_error(callback_id, ErrorType.MANAGEMENT, ExceptionCode.PARSE_ERROR, error)
            return
        self._admit_read(callback_id, request)

    def _admit_read(self, callback_id: int, request: LeaseRegionRequest) -> None:
        lease_id, offset, size = request
        lease = self._owned.get(lease_id)
        if lease is None:
            self._answer_error(
                callback_id,
                ErrorType.MANAGEMENT,
                ExceptionCode.LEASE_NOT_FOUND,
                LeaseErrors.lease_not_found(lease_id),
            )
            return
        if not region_fits(lease.head.shape, offset, size):
            self._answer_error(
                callback_id,
                ErrorType.EXCEPTION,
                ExceptionCode.RUNTIME_EXCEPTION,
                LeaseErrors.lease_region(lease_id, lease.head, offset, size),
            )
            return

        # Before any copy: the owner's own bound, then what the holder accepts in one value.
        size_bytes = _elements(size) * lease.head.element_size
        own = self.connection._own_read_bound()
        if own > 0 and size_bytes > own:
            self._answer_error(
                callback_id,
                ErrorType.EXCEPTION,
                ExceptionCode.PARSER_LIMIT_EXCEEDED,
                f"A region of {size_bytes} bytes is above the {own} bytes this side sends in "
                "one read.",
            )
            return
        remote = self.connection._remote_allocation()
        if remote > 0 and size_bytes > remote:
            self._answer_error(
                callback_id,
                ErrorType.EXCEPTION,
                ExceptionCode.PARSER_LIMIT_EXCEEDED,
                f"A region of {size_bytes} bytes is above the peer's allocation limit of "
                f"{remote} bytes.",
            )
            return

        read = _WaitingRead(
            callback_id, lease, offset, size, size_bytes + _REGION_REPLY_OVERHEAD
        )
        if not self._waiting and self._admits(read.reply_bytes):
            lease.reads_in_flight += 1
            self._answer_read(read, counted=False)
            return
        maximum = self.connection.maximum_pending_lease_reads
        if maximum > 0 and self._pending_reads >= maximum:
            self._answer_error(
                callback_id,
                ErrorType.MANAGEMENT,
                ExceptionCode.RATE_LIMIT_EXCEEDED,
                f"{maximum} lease reads of this connection are waiting already.",
            )
            return
        self._pending_reads += 1
        lease.reads_in_flight += 1
        self._touch(lease)
        self._waiting.append(read)
        self._start_guard()

    def _admits(self, reply_bytes: int) -> bool:
        """The sender guard (docs/tensor-arguments.md, "The sender guard"): a reply is queued
        while the unsent bytes and the reply stay within half of the socket's bound, or when
        nothing is unsent. A socket that reports no count is bounded by the holder's window
        alone."""
        unsent = self.connection._unsent_bytes()
        bound = self.connection.send_bound // 2
        return unsent == 0 or bound <= 0 or unsent + reply_bytes <= bound

    def _start_guard(self) -> None:
        if self._guard is None or self._guard.done():
            self._guard = asyncio.get_running_loop().create_task(self._drain_waiting())

    async def _drain_waiting(self) -> None:
        """The one task per connection that waits for the socket to drain and sends the
        waiting replies, in order. The packet reader never waits for it."""
        try:
            while self._waiting:
                while self._waiting and self._admits(self._waiting[0].reply_bytes):
                    self._answer_read(self._waiting.popleft(), counted=True)
                if self._waiting:
                    await self.connection._wait_for_drain()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("EP lease guard failed")
        finally:
            if self._guard is asyncio.current_task():
                self._guard = None

    def _answer_read(self, read: _WaitingRead, *, counted: bool) -> None:
        """Copy the region, now that the guard admits it, and send it."""
        lease = read.lease
        if counted:
            self._pending_reads -= 1
        lease.reads_in_flight -= 1
        if lease.ended:
            self._answer_error(
                read.callback_id,
                ErrorType.MANAGEMENT,
                ExceptionCode.LEASE_NOT_FOUND,
                LeaseErrors.lease_not_found(lease.id),
            )
            return
        try:
            region = lease.tensor.copy_region(read.offset, read.size)
        except Exception as error:
            self._answer_error(
                read.callback_id, ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION, error
            )
            self._touch(lease)
            return
        try:
            # The reply of GetPropertyRegion, [Age, Value], with the age of a lease: 0.
            self.connection.send_reply(EpPacketReply.COMPLETED, read.callback_id, UInt64(0), region)
        except AsyncException as error:
            # A value the holder's limits refuse, as a node answers a return value.
            code = (
                ExceptionCode.PARSER_LIMIT_EXCEEDED
                if error.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
                else ExceptionCode.GENERAL_FAILURE
            )
            self._answer_error(read.callback_id, ErrorType.EXCEPTION, code, error)
        except Exception as error:
            # The socket refused the reply: it is answered, never dropped.
            self._answer_error(
                read.callback_id, ErrorType.EXCEPTION, ExceptionCode.GENERAL_FAILURE, error
            )
        self._touch(lease)

    def _answer_error(
        self, callback_id: int, kind: ErrorType, code: int, error: BaseException | str
    ) -> None:
        message = error if isinstance(error, str) else _message(error)
        try:
            self.connection.send_error(kind, callback_id, code, message)
        except Exception:
            logger.debug("EP could not answer a lease read", exc_info=True)

    # ---- LeaseEnded -------------------------------------------------------------------------

    def receive_lease_ended(self, tdu: ParsedTdu | None) -> None:
        """Handle ``LeaseEnded`` at the connection level (docs/tensor-arguments.md,
        "Notification: LeaseEnded"): an id of the sender's parity is a lease this side held,
        which ended; an id of this side's parity is a lease the holder released. An id this side
        does not know is ignored, and so is a notification that cannot be read."""
        if tdu is None:
            return
        try:
            ended = read_lease_ended(tdu.tdu_bytes, **self.connection.parser.parse_limits())
        except Exception:
            logger.debug("EP ignored a LeaseEnded it cannot read", exc_info=True)
            return
        own = self._parity
        for lease_id in ended.leases:
            if parity_of(lease_id) == own:
                lease = self._owned.get(lease_id)
                if lease is not None:
                    self._end_owned(lease)
            else:
                record = self._held.get(lease_id)
                if record is not None:
                    self._end_held(
                        record, ended.code, f"Lease {lease_id} ended ({_code_name(ended.code)})."
                    )

    # ---- holder: handles --------------------------------------------------------------------

    def create_handle(self, ref: LeaseRef, kind: HeldKind) -> TensorLease:
        """The handle of a lease named by a message this side received. An id of this side's
        own parity (a return to owner) is not held: it is resolved with
        :meth:`resolve_returned`. ``kind`` is ``"argument"`` for a lease of a call this side
        runs, which ends with the call and whose release sends nothing, and ``"result"`` for a
        lease the holder must release."""
        if not isinstance(ref, LeaseRef):
            raise TypeError("A handle is made from the LeaseRef a reader gave.")
        if ref.returned or parity_of(ref.lease_id) == self._parity:
            raise ValueError(f"Lease {ref.lease_id} is this side's own; it is resolved, not held.")
        if self._session.ended:
            raise _transfer_failed("The connection has closed.")

        previous = self._held.get(ref.lease_id)
        if previous is not None:
            self._end_held(previous, None, f"Lease {ref.lease_id} was given again.")

        record = _HeldRecord(ref.lease_id, ref.head, kind, self._session, self)
        self._held[record.id] = record
        return TensorLease(record)

    def is_session_handle(self, handle: TensorLease) -> bool:
        """Whether ``handle`` was received on this connection in its current session: composed
        here, it is a return to owner (docs/tensor-arguments.md, "Sender: head or inline",
        rule 4)."""
        record = handle._record
        return record.owner is self and record.session is self._session and not record.session.ended

    def pin_handles(self, handles: Sequence[TensorLease]) -> None:
        """Keep handles from being released while a request that carries them is in flight
        (docs/tensor-arguments.md, "Caller", step 5); a release in the meantime happens at
        :meth:`unpin_handles`."""
        for handle in handles:
            handle._record.pins += 1

    def unpin_handles(self, handles: Sequence[TensorLease]) -> None:
        """End what :meth:`pin_handles` began, releasing what was released in the meantime."""
        due: list[_HeldRecord] = []
        for handle in handles:
            record = handle._record
            if record.pins > 0:
                record.pins -= 1
            if record.pins == 0 and record.release_pending:
                record.release_pending = False
                due.append(record)
        for record in due:
            record.owner._release_records([record])

    def release_handles(self, handles: Sequence[TensorLease]) -> None:
        """Release handles of this connection, with one ``LeaseEnded`` for the result leases
        among them."""
        due: list[_HeldRecord] = []
        for handle in handles:
            record = handle._record
            if record.owner is not self:
                record.owner._release(record)
                continue
            if record.session.ended or record.state != "live":
                continue
            if record.pins > 0:
                record.release_pending = True
            else:
                due.append(record)
        self._release_records(due)

    def end_handles(self, handles: Sequence[TensorLease]) -> None:
        """Forget argument handles at the end of their call, with no packet: the owner ends
        them with the call (docs/tensor-arguments.md, "Node"). A read of one fails from then
        on."""
        for handle in handles:
            record = handle._record
            if record.owner is not self:
                continue
            if record.state == "live" and not record.session.ended:
                self._end_held(record, None, f"Lease {record.id} ended with its call.", ended=False)

    def release_ids(self, lease_ids: Sequence[int]) -> None:
        """Release ids this side was given and holds no handle for: a ``Leased`` reply to a
        call it gave up."""
        peer = 1 if self._parity == 0 else 0
        ids = [lease_id for lease_id in lease_ids if parity_of(lease_id) == peer]
        for lease_id in ids:
            record = self._held.get(lease_id)
            if record is not None:
                self._end_held(record, None, f"Lease {lease_id} was released.", ended=False)
        self.send_lease_ended(ids, None)

    def _release(self, record: _HeldRecord) -> None:
        if record.owner is not self:
            record.owner._release(record)
            return
        if record.session.ended or record.state != "live":
            return
        if record.pins > 0:
            record.release_pending = True
            return
        self._release_records([record])

    def _release_records(self, due: Sequence[_HeldRecord]) -> None:
        notify: list[int] = []
        for record in due:
            if record.session.ended or record.state != "live":
                continue
            record.state = "released"
            if self._held.get(record.id) is record:
                del self._held[record.id]
            self._fail_transfers(record, _transfer_failed(f"Lease {record.id} was released."))
            if record.kind == "result":
                notify.append(record.id)
        self.send_lease_ended(notify, None)

    def _end_held(
        self, record: _HeldRecord, code: int | None, message: str, *, ended: bool = True
    ) -> None:
        """The lease ended at its owner, at the end of its call or at the close."""
        if record.state != "live":
            return
        record.state = "ended" if ended else "released"
        record.end_code = code
        if self._held.get(record.id) is record:
            del self._held[record.id]
        self._fail_transfers(record, _transfer_failed(message))

    def _fail_transfers(self, record: _HeldRecord, error: AsyncException) -> None:
        for transfer in list(record.transfers):
            self._fail(transfer, error)

    # ---- holder: reading --------------------------------------------------------------------

    def _load(
        self, record: _HeldRecord, on_progress: Callable[[int, int], Any] | None = None
    ) -> asyncio.Future[Any]:
        """:meth:`TensorLease.load`, giving the library's tensor, or the ragged value of a
        ragged head."""
        # A dead handle fails, loaded or not (docs/tensor-arguments.md, "Sender: head or
        # inline", rule 4).
        refused = self._refusal(record) if record.session.ended else None
        if refused is not None:
            return _failed(refused)
        if record.loaded is not None:
            return _resolved(record.loaded)
        refused = self._refusal(record)
        if refused is not None:
            return _failed(refused)

        transfer = record.loading
        if transfer is not None and not transfer.finished:
            if on_progress is not None:
                transfer.progress.append(on_progress)
            return transfer.future

        started = self._begin(record, (0,) * record.head.rank, record.head.shape)
        if isinstance(started, AsyncException):
            return _failed(started)
        started.whole = True
        record.loading = started

        def finished(future: asyncio.Future[Any]) -> None:
            if not future.cancelled() and future.exception() is None:
                record.loaded = future.result()
            if record.loading is started:
                record.loading = None

        started.future.add_done_callback(finished)
        if on_progress is not None:
            started.progress.append(on_progress)
        self._start(started)
        return started.future

    def _read_region(
        self, record: _HeldRecord, offset: Sequence[int], size: Sequence[int]
    ) -> asyncio.Future[Tensor]:
        """:meth:`TensorLease.get_region`, giving the library's tensor."""
        if record.session.ended:
            return _failed(self._refusal(record) or _transfer_failed("Connection closed."))
        if not region_fits(record.head.shape, offset, size):
            return _failed(
                AsyncException(
                    ErrorType.EXCEPTION,
                    ExceptionCode.RUNTIME_EXCEPTION,
                    LeaseErrors.lease_region(record.id, record.head, offset, size),
                )
            )
        if record.loaded is not None:
            loaded = region_target(record.loaded)
            assert loaded is not None
            return _resolved(loaded.copy_region(offset, size))
        refused = self._refusal(record)
        if refused is not None:
            return _failed(refused)
        if _elements(size) == 0:
            return _resolved(Tensor(record.head.element, size, bytearray()))

        started = self._begin(record, tuple(offset), tuple(size))
        if isinstance(started, AsyncException):
            return _failed(started)
        self._start(started)
        return started.future

    def _refusal(self, record: _HeldRecord) -> AsyncException | None:
        """Why a handle cannot be read: dead, released or ended; ``None`` when it can."""
        if record.session.ended:
            return _transfer_failed(f"Lease {record.id} belongs to a session that has closed.")
        if record.state == "released":
            return _transfer_failed(f"Lease {record.id} was released.")
        if record.state == "ended":
            return _transfer_failed(f"Lease {record.id} ended ({_code_name(record.end_code)}).")
        if record.stopped:
            return _read_stopped(record)
        return None

    def _begin(
        self, record: _HeldRecord, offset: tuple[int, ...], size: tuple[int, ...]
    ) -> _Transfer | AsyncException:
        """Check that a box can be held here; the destination is allocated by its first
        read."""
        elements = _elements(size)
        total = elements * record.head.element_size
        if total > _MAXIMUM_LOADED_BYTES:
            return AsyncException(
                ErrorType.EXCEPTION,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"Lease {record.id} is {record.head}; a box of {elements} elements is more than a "
                "tensor can hold here. Read it in parts with get_region.",
            )
        if self._window is None:
            self._window = asyncio.Semaphore(max(int(self.connection.lease_read_window or 1), 1))
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        # Whoever waits reports a failure; one nobody awaits must not warn.
        future.add_done_callback(lambda f: f.cancelled() or f.exception())
        return _Transfer(record, offset, size, total, future, self._window)

    def _allocate(self, transfer: _Transfer) -> AsyncException | None:
        """Allocate the destination of a transfer from the head; the error when it cannot be."""
        if transfer.buffer is not None:
            return None
        record = transfer.record
        try:
            transfer.buffer = Tensor(
                record.head.element, transfer.size, bytearray(transfer.total_bytes)
            )
        except (MemoryError, OverflowError, ValueError) as error:
            return AsyncException(
                ErrorType.EXCEPTION,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"Lease {record.id}: {transfer.total_bytes} bytes could not be allocated for "
                f"{record.head}: {error}",
            )
        return None

    def _start(self, transfer: _Transfer) -> None:
        """Send the chunks of a transfer, in row-major order, as the connection's window lets
        them go."""
        record = transfer.record
        record.transfers.add(transfer)
        element_size = record.head.element_size
        chunk_bytes = self.connection.chunk_bytes
        # The chunks are cut as they are sent: none is held before the window reaches it.
        transfer.remaining = count_box_chunks(transfer.size, element_size, chunk_bytes)
        chunks = iter_box_chunks(transfer.offset, transfer.size, element_size, chunk_bytes)
        transfer.pump = asyncio.get_running_loop().create_task(self._pump(transfer, chunks))

    async def _pump(self, transfer: _Transfer, chunks: Iterator[Chunk]) -> None:
        """Send reads while the connection's window has room, shared by every load and handle
        read of the connection."""
        window = transfer.window
        try:
            for chunk in chunks:
                await window.acquire()
                if transfer.finished:
                    window.release()
                    return
                if not self._issue(transfer, chunk):
                    return
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._fail(transfer, _transfer_failed(f"Lease {transfer.record.id} could not be read: {error}"))

    def _issue(self, transfer: _Transfer, chunk: Chunk) -> bool:
        """Send one read, in a slot of the window the caller holds."""
        record = transfer.record
        offset, size = chunk
        error = self._allocate(transfer)
        if error is None:
            try:
                value = compose_lease_region_request(record.id, offset, size)
                callback_id, reply = self.connection._send_composed_request(
                    EpPacketRequest.GET_LEASE_REGION, value
                )
            except Exception as failure:
                error = _transfer_failed(
                    f"Lease {record.id} could not be read: {_message(failure)}"
                )
        if error is not None:
            transfer.window.release()
            self._fail(transfer, error)
            return False

        self._window_outstanding += 1
        stall = self.connection.lease_stall_timeout
        timer = (
            asyncio.get_running_loop().call_later(
                stall,
                self._fail,
                transfer,
                AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.TIMEOUT,
                    f"A read of lease {record.id} had no reply for {_milliseconds(stall)} ms.",
                ),
            )
            if stall and stall > 0
            else None
        )
        transfer.outstanding[callback_id] = timer
        # Replies are delivered as they are parsed, not through the queue that orders
        # notifications: a lease has no ordering duty.
        reply.add_done_callback(
            lambda done: self._on_reply(transfer, callback_id, chunk, done)
        )
        return True

    def _settle(self, transfer: _Transfer, callback_id: int) -> bool:
        """Free the window slot of a read; false when the read was already given up."""
        if callback_id not in transfer.outstanding:
            return False
        timer = transfer.outstanding.pop(callback_id)
        if timer is not None:
            timer.cancel()
        self._window_outstanding = max(0, self._window_outstanding - 1)
        transfer.window.release()
        return True

    def _on_reply(
        self, transfer: _Transfer, callback_id: int, chunk: Chunk, done: asyncio.Future[Any]
    ) -> None:
        if done.cancelled():
            return  # forgotten: the transfer failed or the session closed
        failure = done.exception()
        if not self._settle(transfer, callback_id) or transfer.finished:
            return
        record = transfer.record
        if failure is not None:
            self._fail(
                transfer,
                _transfer_failed(f"Lease {record.id} could not be read: {_message(failure)}"),
            )
            return

        offset, size = chunk
        try:
            read = read_region_reply(done.result())
            # A lease has one revision.
            if read.age != 0:
                raise ValueError(
                    f"Lease {record.id} was answered with age {read.age}; a lease has one "
                    "revision, 0."
                )
            region = read.value
            if region.element != record.head.element or region.shape != tuple(size):
                raise ValueError(
                    f"Lease {record.id} was answered with {region} for a region of size "
                    f"[{','.join(str(extent) for extent in size)}]."
                )
            at = tuple(start - base for start, base in zip(offset, transfer.offset))
            assert transfer.buffer is not None
            transfer.buffer.assign_region(TensorRegion(at, region))
        except Exception as error:
            self._fail(transfer, _transfer_failed(_message(error)))
            return

        transfer.done_bytes += _elements(size) * record.head.element_size
        for progress in list(transfer.progress):
            try:
                progress(transfer.done_bytes, transfer.total_bytes)
            except Exception:
                logger.exception("EP lease progress listener failed")
        transfer.remaining -= 1
        if transfer.remaining == 0:
            transfer.finished = True
            record.transfers.discard(transfer)
            if not transfer.future.done():
                ragged = record.head.ragged
                transfer.future.set_result(
                    ragged_of_head(ragged, transfer.buffer)
                    if transfer.whole and ragged is not None and transfer.buffer is not None
                    else transfer.buffer
                )

    def _fail(self, transfer: _Transfer, error: AsyncException) -> None:
        """Fail a transfer: its outstanding reads leave the pending table and free their window
        slots, its reads not sent yet are never sent, and a late reply to one of them is
        ignored, as one to an unknown callback id is."""
        if transfer.finished:
            return
        transfer.finished = True
        for callback_id, timer in transfer.outstanding.items():
            if timer is not None:
                timer.cancel()
            self.connection._forget_request(callback_id)
            self._window_outstanding = max(0, self._window_outstanding - 1)
            transfer.window.release()
        transfer.outstanding.clear()
        pump = transfer.pump
        if pump is not None and not pump.done() and pump is not _current_task():
            pump.cancel()
        transfer.record.transfers.discard(transfer)
        if not transfer.future.done():
            transfer.future.set_exception(error)

    # ---- holder: loading the leased values of a call ----------------------------------------

    def admit_arguments(self, size: int) -> asyncio.Future[LeaseAdmission]:
        """Admit argument bytes against ``maximum_argument_load`` of the connection and of the
        process, the warehouse's (docs/tensor-arguments.md, "Node", step 4, and "Limits and
        memory bounds", "The process bounds"): more than either bound alone fails with the
        Management error ``PARSER_LIMIT_EXCEEDED`` at once; bytes that fit alone but not beside
        the calls in progress wait, first come first served, for the connection and then for
        the process, and a wait longer than ``lease_stall_timeout`` in all fails with the
        Management error ``TIMEOUT``. While a call waits for the process it counts against its
        connection. A connection with no warehouse has no process bound."""
        maximum = self.connection.maximum_argument_load
        if maximum > 0 and size > maximum:
            return _failed(
                AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.PARSER_LIMIT_EXCEEDED,
                    f"The leased arguments of the call are {size} bytes, above "
                    f"maximumArgumentLoad ({maximum}).",
                )
            )
        process_maximum = self._process_argument_bound()
        if process_maximum > 0 and size > process_maximum:
            return _failed(
                AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.PARSER_LIMIT_EXCEEDED,
                    f"The leased arguments of the call are {size} bytes, above "
                    f"maximumArgumentLoad of this process ({process_maximum}).",
                )
            )
        if self._session.ended:
            return _failed(_transfer_failed("The connection has closed."))

        loop = asyncio.get_running_loop()
        entry = _WaitingAdmission(size, loop.create_future(), self, self._session)
        self._admissions.append(entry)
        self._admit_waiting()
        if entry.future.done():
            return entry.future

        stall = self.connection.lease_stall_timeout
        if stall and stall > 0:

            def expired() -> None:
                entry.timer = None
                if self._stop_waiting(entry) and not entry.future.done():
                    entry.future.set_exception(
                        AsyncException(
                            ErrorType.MANAGEMENT,
                            ExceptionCode.TIMEOUT,
                            f"The call waited {_milliseconds(stall)} ms for {size} bytes of "
                            "argument load.",
                        )
                    )

            entry.timer = loop.call_later(stall, expired)
        return entry.future

    def _process_argument_bound(self) -> int:
        """The process bound on argument loads; 0 is none."""
        warehouse = self.connection.warehouse
        return warehouse.maximum_argument_load if warehouse is not None else 0

    def _stop_waiting(self, entry: _WaitingAdmission) -> bool:
        """Take a call out of the queue it waits in, and give back what its connection counted
        for it; ``False`` when it no longer waits."""
        warehouse = self.connection.warehouse
        if entry in self._admissions:
            self._admissions.remove(entry)
        elif warehouse is not None and entry in warehouse.argument_waiting:
            warehouse.argument_waiting.remove(entry)
        else:
            return False
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        self._uncount(entry)
        # Whoever waited behind it may fit now, here and in the process.
        self._admit_waiting()
        if warehouse is not None:
            _admit_process_waiting(warehouse)
        return True

    def _uncount(self, entry: _WaitingAdmission) -> None:
        """Give back what this connection counted for a call that leaves its wait."""
        if entry.counted and entry.session is self._session:
            self._admitted_argument_bytes = max(0, self._admitted_argument_bytes - entry.bytes)
        entry.counted = False

    def _admit_waiting(self) -> None:
        """Admit the calls at the head of this connection's queue, and pass them on to the
        process."""
        maximum = self.connection.maximum_argument_load
        warehouse = self.connection.warehouse
        passed = False
        while self._admissions:
            entry = self._admissions[0]
            if entry.future.done():  # given up while it waited
                self._admissions.popleft()
                if entry.timer is not None:
                    entry.timer.cancel()
                    entry.timer = None
                continue
            if maximum > 0 and self._admitted_argument_bytes + entry.bytes > maximum:
                break
            self._admissions.popleft()
            self._admitted_argument_bytes += entry.bytes
            entry.counted = True
            if warehouse is not None:
                warehouse.argument_waiting.append(entry)
                passed = True
            else:
                self._grant(entry, None)
        if passed and warehouse is not None:
            _admit_process_waiting(warehouse)

    def _grant(self, entry: _WaitingAdmission, warehouse: Warehouse | None) -> None:
        """The call is admitted by its connection, and by the process when there is one."""
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        if warehouse is not None:
            self._process_argument_bytes += entry.bytes
        entry.future.set_result(LeaseAdmission(self, entry.session, entry.bytes, warehouse))

    def _give_back(
        self, session: _LeaseSession, size: int, warehouse: Warehouse | None = None
    ) -> None:
        # A session that closed gave back all it counted, here and in the process.
        if session is not self._session:
            return
        self._admitted_argument_bytes = max(0, self._admitted_argument_bytes - size)
        if warehouse is not None:
            self._process_argument_bytes = max(0, self._process_argument_bytes - size)
            warehouse.argument_load = max(0, warehouse.argument_load - size)
        self._admit_waiting()
        if warehouse is not None:
            _admit_process_waiting(warehouse)

    def _withdraw_admission(self, waiting: asyncio.Future[LeaseAdmission]) -> None:
        """The call that waited no longer wants its admission: the next in line may fit, here
        and in the process."""
        warehouse = self.connection.warehouse
        queues: list[deque[_WaitingAdmission]] = [self._admissions]
        if warehouse is not None:
            queues.append(warehouse.argument_waiting)
        for queue in queues:
            for entry in queue:
                if entry.future is waiting:
                    self._stop_waiting(entry)
                    return
        self._admit_waiting()
        if warehouse is not None:
            _admit_process_waiting(warehouse)

    async def load_arguments(
        self, handles: Sequence[TensorLease], extra_bytes: int = 0
    ) -> tuple[list[Any], LeaseAdmission]:
        """Load the leased arguments of a call this side runs: admitted against
        ``maximum_argument_load`` first, then loaded within the read window. The admission is
        the caller's to release when the call ends; the handles end with it
        (:meth:`end_handles`). ``extra_bytes`` are admitted with the handles."""
        size = extra_bytes + sum(handle.head.byte_length for handle in handles)
        waiting = self.admit_arguments(size)
        try:
            admission = await waiting
        except asyncio.CancelledError:
            if waiting.done() and not waiting.cancelled() and waiting.exception() is None:
                waiting.result().release()
            else:
                self._withdraw_admission(waiting)
            raise
        try:
            tensors = await self._load_each(handles, release=False)
        except BaseException:
            admission.release()
            raise
        return tensors, admission

    async def load_result(
        self, handles: Sequence[TensorLease], extra_bytes: int = 0
    ) -> list[Any]:
        """Load the leased tensors of a result (docs/tensor-arguments.md, "Caller", step 4):
        above ``maximum_result_load`` together nothing is read, every lease is released and the
        load fails with the Management error ``PARSER_LIMIT_EXCEEDED``. Each lease is released
        as its load completes; a load that fails releases the rest."""
        size = extra_bytes + sum(handle.head.byte_length for handle in handles)
        maximum = self.connection.maximum_result_load
        if maximum > 0 and size > maximum:
            self.release_handles(handles)
            raise AsyncException(
                ErrorType.MANAGEMENT,
                ExceptionCode.PARSER_LIMIT_EXCEEDED,
                f"The leased result is {size} bytes, above maximumResultLoad ({maximum}).",
            )
        return await self._load_each(handles, release=True)

    async def _load_each(self, handles: Sequence[TensorLease], *, release: bool) -> list[Any]:
        if not handles:
            return []
        result: asyncio.Future[list[Any]] = asyncio.get_running_loop().create_future()
        tensors: list[Any] = [None] * len(handles)
        remaining = len(handles)

        def loaded(index: int, handle: TensorLease, done: asyncio.Future[Any]) -> None:
            nonlocal remaining
            failure: BaseException | None = (
                _transfer_failed(f"The load of lease {handle.lease_id} was stopped.")
                if done.cancelled()
                else done.exception()
            )
            if result.done():
                return
            if failure is not None:
                if release:
                    self.release_handles(handles)
                else:
                    for other in handles:
                        self._cancel_load(other)
                result.set_exception(failure)
                return
            tensors[index] = done.result()
            if release:
                self.release_handles([handle])
            remaining -= 1
            if remaining == 0:
                result.set_result([tensor for tensor in tensors if tensor is not None])

        for index, handle in enumerate(handles):
            load = handle._record.owner._load(handle._record)
            load.add_done_callback(functools.partial(loaded, index, handle))
        try:
            return await result
        except asyncio.CancelledError:
            for handle in handles:
                self._cancel_load(handle)
            raise

    def stop_reads(self, handles: Sequence[TensorLease]) -> None:
        """Stop the reads of handles of a call at its deadline, those in flight and any later
        one, without ending the leases: what they have loaded stays readable
        (docs/call-deadline.md, "Node", steps 3 and 5)."""
        for handle in handles:
            record = handle._record
            if record.owner is self:
                record.stopped = True
                self._fail_transfers(record, _read_stopped(record))

    def _cancel_load(self, handle: TensorLease) -> None:
        """Stop the load of a handle that is no longer wanted, without ending the lease."""
        record = handle._record
        loading = record.loading
        if loading is not None and not loading.finished:
            record.owner._fail(loading, _transfer_failed(f"The load of lease {record.id} was stopped."))

    # ---- the session ------------------------------------------------------------------------

    def close(self) -> None:
        """The connection closed (docs/tensor-arguments.md, "Failure, timeout and connection
        loss"): both tables end, loads and reads fail with ``TRANSFER_FAILED``, waiting
        admissions fail, and every handle of the session is dead. The next session allocates
        ids from the start."""
        session = self._session
        session.ended = True
        self._session = _LeaseSession()

        guard, self._guard = self._guard, None
        if guard is not None and not guard.done() and guard is not _current_task():
            guard.cancel()
        self._waiting.clear()
        self._pending_reads = 0
        for lease in list(self._owned.values()):
            self._end_owned(lease)
        self._owned.clear()
        self._next_id = 0

        # The window goes first: failing a transfer frees slots, and a read that had waited for
        # one would otherwise start on the closed connection. A transfer of the closed session
        # stops at its next slot, and the next session has a window of its own.
        self._window = None
        closed = _transfer_failed("Connection closed.")
        for record in list(self._held.values()):
            if record.state != "live":
                continue
            record.state = "ended"
            self._fail_transfers(record, closed)
        self._held.clear()
        self._window_outstanding = 0

        # The calls of the session leave both counts: those that wait, here or for the process,
        # fail; what the process counted for those in progress is given back.
        warehouse = self.connection.warehouse
        admissions, self._admissions = list(self._admissions), deque()
        if warehouse is not None:
            mine = [entry for entry in warehouse.argument_waiting if entry.owner is self]
            for entry in mine:
                warehouse.argument_waiting.remove(entry)
            admissions += mine
        for entry in admissions:
            if entry.timer is not None:
                entry.timer.cancel()
                entry.timer = None
            entry.counted = False
            if not entry.future.done():
                entry.future.set_exception(closed)
        self._admitted_argument_bytes = 0
        if warehouse is not None:
            warehouse.argument_load = max(
                0, warehouse.argument_load - self._process_argument_bytes
            )
            self._process_argument_bytes = 0
            _admit_process_waiting(warehouse)


def _admit_process_waiting(warehouse: Warehouse) -> None:
    """Admit the calls at the head of the process queue (docs/tensor-arguments.md, "Limits and
    memory bounds", "The process bounds"): first come first served across the connections of a
    warehouse, in the order their connections admitted them; no call passes the one at the
    head."""
    maximum = warehouse.maximum_argument_load
    waiting = warehouse.argument_waiting
    freed: list[ConnectionLeases] = []
    while waiting:
        entry: _WaitingAdmission = waiting[0]
        if entry.future.done():  # given up while it waited for the process
            waiting.popleft()
            if entry.timer is not None:
                entry.timer.cancel()
                entry.timer = None
            entry.owner._uncount(entry)
            freed.append(entry.owner)
            continue
        if maximum > 0 and warehouse.argument_load + entry.bytes > maximum:
            break
        waiting.popleft()
        warehouse.argument_load += entry.bytes
        entry.owner._grant(entry, warehouse)
    for owner in freed:
        owner._admit_waiting()


def _current_task() -> asyncio.Task[Any] | None:
    with contextlib.suppress(RuntimeError):
        return asyncio.current_task()
    return None


__all__ = [
    "ConnectionLeases",
    "HeldKind",
    "LeaseAdmission",
    "LeaseCopies",
    "TensorLease",
    "lease_copies_of",
]
