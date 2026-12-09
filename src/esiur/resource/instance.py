"""A hosted resource's identity and change stream (port of esiur-ts ``Instance``)."""

from __future__ import annotations

import datetime as dt
import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import Tensor, TensorRegion
from esiur.data.quantized import validate_quantized_value
from esiur.data.ragged import describe_held, region_target
from esiur.data.tensor import _numpy, describe_missing_region, region_fits
from esiur.data.tru import tensor_element_name

from .cursor import ResourceCursor
from .hosted import HostedType
from .members import Event, Property
from .resource import Resource

if TYPE_CHECKING:
    from .stores import Store
    from .warehouse import Warehouse

logger = logging.getLogger("esiur.resource")

_NEVER = dt.datetime.fromtimestamp(0, dt.timezone.utc)


@dataclass(frozen=True, slots=True)
class PropertyModified:
    resource: Resource
    index: int
    value: Any
    age: int
    cursor: ResourceCursor
    recorded_at: dt.datetime
    #: The part that changed, for a region update; ``None`` for a whole-value modification.
    #: ``value`` is the whole value either way.
    region: TensorRegion | None = None
    #: The age the property had just before a region update; 0 for a whole value.
    base_age: int = 0


@dataclass(frozen=True, slots=True)
class EventOccurred:
    resource: Resource
    index: int
    value: Any
    cursor: ResourceCursor
    recorded_at: dt.datetime


PropertyListener = Callable[[PropertyModified], None]
EventListener = Callable[[EventOccurred], None]


class Instance:
    """What a warehouse knows about one resource: its id, name and store, its type, and the
    ordered stream of changes it has made. Every property change and every raised event takes
    the next revision of the stream; a peer compares revisions to drop what it has seen."""

    def __init__(
        self,
        warehouse: Warehouse,
        instance_id: int,
        name: str,
        resource: Resource,
        store: Store,
        hosted: HostedType,
    ) -> None:
        self.warehouse = warehouse
        self.id = instance_id
        self.name = name
        self.resource = resource
        self.store = store
        self.type = hosted
        #: Free-form state stores and managers keep per resource (the memory store keeps the
        #: resource's link here).
        self.variables: dict[str, Any] = {}
        self.is_destroyed = False

        self._cursor = ResourceCursor(uuid.uuid4(), 0)
        self._ages = [0] * len(hosted.properties)
        self._dates: list[dt.datetime | None] = [None] * len(hosted.properties)
        self._property_listeners: list[PropertyListener] = []
        self._event_listeners: list[EventListener] = []
        self._destroy_listeners: list[Callable[[Resource], None]] = []
        resource.add_destroy_handler(self._on_destroy)

    def __repr__(self) -> str:
        return f"<Instance #{self.id} {self.link!r} {self.type.name}>"

    # ---- identity -------------------------------------------------------------------------

    @property
    def link(self) -> str | None:
        """The path a peer resolves to reach this resource, such as ``sys/greeter``."""
        if self.resource is self.store:
            return self.name  # a store's link is its own name
        store_name = self.store.instance.name if self.store.instance is not None else ""
        return f"{store_name}/{self.store.link(self.resource)}"

    @property
    def cursor(self) -> ResourceCursor:
        """The position of the latest change."""
        return self._cursor

    @property
    def generation(self) -> uuid.UUID:
        return self._cursor.generation

    @property
    def age(self) -> int:
        return self._cursor.revision

    # ---- per-property state ---------------------------------------------------------------

    def age_of(self, index: int) -> int:
        """The revision at which property ``index`` last changed (0 if it never has)."""
        return self._ages[index] if 0 <= index < len(self._ages) else 0

    def modified_at(self, index: int) -> dt.datetime:
        """When property ``index`` last changed; the epoch if it never has."""
        date = self._dates[index] if 0 <= index < len(self._dates) else None
        return date or _NEVER

    def value_of(self, index: int) -> Any:
        """The current value of property ``index``."""
        return getattr(self.resource, self.type.properties[index].attribute)

    # ---- changes --------------------------------------------------------------------------

    def modified(self, property_: Property[Any], value: Any) -> None:
        """A property changed (the descriptor calls this from its setter). A QuantizedTensor
        that breaks its own rules is refused before it is stored or sent
        (docs/tensor-quantized.md, "Validation")."""
        validate_quantized_value(value)
        index = self._index_of_property(property_)
        if index < 0:
            return
        cursor = self._next_cursor()
        now = dt.datetime.now(dt.timezone.utc)
        self._ages[index] = cursor.revision
        self._dates[index] = now
        self.store.modify(self.resource, index, value, cursor.revision, now)
        change = PropertyModified(self.resource, index, value, cursor.revision, cursor, now)
        for listener in list(self._property_listeners):
            self._call(listener, change)

    def modified_region(
        self, name: str | Property[Any], offset: Sequence[int], size: Sequence[int]
    ) -> None:
        """Part of a tensor property was changed in place: publish only that part.

        Change the elements first, then name the region::

            self.weights[row, :] = 0
            self.instance.modified_region("weights", (row, 0), (1, columns))

        The region is copied out of the tensor here, takes the next revision like any
        modification, and reaches attached peers as a ``PropertyRegionModified``. A region
        never changes the shape; assign the property to replace the tensor."""
        index = self._index_of_property(name)
        if index < 0:
            raise AttributeError(f"{self.type.name} has no property '{name}'.")
        property_ = self.type.properties[index]
        whole = self.value_of(index)
        # A region of a ragged property is a region of its values tensor
        # (docs/tensor-ragged.md, "Region updates and region writes").
        tensor = region_target(whole)
        if tensor is None:
            raise ValueError(f"Property `{property_.name}` holds no tensor to take a region of.")
        if not region_fits(tensor.shape, offset, size):
            raise ValueError(
                f"Property `{property_.name}` is {describe_held(whole)} and "
                f"{describe_missing_region(offset, size)}."
            )
        # Copied once, so nothing downstream keeps a reference into the live tensor.
        region = TensorRegion(tuple(offset), tensor.copy_region(offset, size))
        self._commit_region(index, whole, region)

    def _commit_region(self, index: int, whole: Any, region: TensorRegion) -> int:
        """The tail of a region modification: the next revision, the store and the
        notification. The region is already separate from the tensor. Returns the revision."""
        base_age = self._ages[index]
        cursor = self._next_cursor()
        now = dt.datetime.now(dt.timezone.utc)
        self._ages[index] = cursor.revision
        self._dates[index] = now
        self.store.modify_region(self.resource, index, region, whole, cursor.revision, now)
        change = PropertyModified(
            self.resource, index, whole, cursor.revision, cursor, now, region, base_age
        )
        for listener in list(self._property_listeners):
            self._call(listener, change)
        return cursor.revision

    def write_region(
        self,
        index: int,
        offset: Sequence[int],
        elements: Tensor,
        base_age: int | None = None,
        sender: Any = None,
    ) -> int:
        """Apply a region write of a client: the checks, the resource's own say, the elements
        and the modification, as one step. Returns the revision the write was given.

        The property has to be declared ``region_writable``, hold a tensor of the element type
        of ``elements``, and have a region of their shape at ``offset``. With ``base_age`` the
        write is refused with ``REVISION_CONFLICT`` unless the property is at that revision.
        ``elements`` becomes the region of the notification and must not be changed afterwards."""
        property_ = self.type.properties[index]
        name = property_.name
        if not getattr(property_, "region_writable", False):
            raise ValueError(f"Property `{name}` does not accept region writes.")
        whole = self.value_of(index)
        tensor = region_target(whole)
        if tensor is None:
            raise ValueError(f"Property `{name}` holds no tensor to take a region of.")
        if tensor.element != elements.element:
            raise ValueError(
                f"Property `{name}` is {describe_held(whole)} and cannot take a region of "
                f"Tensor<{tensor_element_name(elements.element)}>."
            )
        if not region_fits(tensor.shape, offset, elements.shape):
            raise ValueError(
                f"Property `{name}` is {describe_held(whole)} and "
                f"{describe_missing_region(offset, elements.shape)}."
            )
        current = self._ages[index]
        if base_age is not None and base_age != current:
            raise AsyncException(
                ErrorType.EXCEPTION,
                ExceptionCode.REVISION_CONFLICT,
                f"Property `{name}` is at revision {current} and the write builds on "
                f"revision {base_age}.",
            )
        region = TensorRegion(tuple(offset), elements)
        # The resource sees the write before anything has changed.
        hook = getattr(self.resource, "on_region_writing", None)
        if callable(hook):
            hook(name, region, sender)
        _assign_region(whole, tensor, region)
        return self._commit_region(index, whole, region)

    def read_region(
        self, index: int, offset: Sequence[int], size: Sequence[int]
    ) -> tuple[int, Tensor]:
        """Copy a region out of a tensor property, together with the age the property has at
        that moment. A reply the caller sends before it yields to the event loop is therefore
        in order with the notifications of the property."""
        name = self.type.properties[index].name
        whole = self.value_of(index)
        tensor = region_target(whole)
        if tensor is None:
            raise ValueError(f"Property `{name}` holds no tensor to take a region of.")
        if not region_fits(tensor.shape, offset, size):
            raise ValueError(
                f"Property `{name}` is {describe_held(whole)} and "
                f"{describe_missing_region(offset, size)}."
            )
        return self._ages[index], tensor.copy_region(offset, size)

    def event_occurred(self, event: Event, value: Any) -> None:
        """An exported event was raised; a QuantizedTensor that breaks its own rules is
        refused before it is sent."""
        validate_quantized_value(value)
        try:
            index = self.type.events.index(event)
        except ValueError:
            return
        cursor = self._next_cursor()
        occurrence = EventOccurred(
            self.resource, index, value, cursor, dt.datetime.now(dt.timezone.utc)
        )
        for listener in list(self._event_listeners):
            self._call(listener, occurrence)

    def _index_of_property(self, property_: Property[Any] | str) -> int:
        """The index of a property, given the descriptor, its attribute or its exported name."""
        properties = self.type.properties
        for index, candidate in enumerate(properties):
            if candidate is property_:
                return index
        if isinstance(property_, str):
            for index, candidate in enumerate(properties):
                if property_ in (candidate.attribute, candidate.name):
                    return index
        return -1

    def _next_cursor(self) -> ResourceCursor:
        self._cursor = ResourceCursor(self._cursor.generation, self._cursor.revision + 1)
        return self._cursor

    @staticmethod
    def _call(listener: Callable[[Any], None], argument: Any) -> None:
        try:
            listener(argument)
        except Exception:
            logger.exception("A resource change listener failed")

    # ---- listeners ------------------------------------------------------------------------

    def add_property_listener(self, listener: PropertyListener) -> None:
        self._property_listeners.append(listener)

    def remove_property_listener(self, listener: PropertyListener) -> None:
        if listener in self._property_listeners:
            self._property_listeners.remove(listener)

    def add_event_listener(self, listener: EventListener) -> None:
        self._event_listeners.append(listener)

    def remove_event_listener(self, listener: EventListener) -> None:
        if listener in self._event_listeners:
            self._event_listeners.remove(listener)

    def add_destroy_listener(self, listener: Callable[[Resource], None]) -> None:
        self._destroy_listeners.append(listener)

    def remove_destroy_listener(self, listener: Callable[[Resource], None]) -> None:
        if listener in self._destroy_listeners:
            self._destroy_listeners.remove(listener)

    def _on_destroy(self, resource: Resource) -> None:
        self.is_destroyed = True
        for listener in list(self._destroy_listeners):
            self._call(listener, resource)


def _assign_region(whole: Any, tensor: Tensor, region: TensorRegion) -> None:
    """Write a region into the value a property holds. ``tensor`` is ``whole`` as a tensor; for
    an ``ndarray`` that is not C-contiguous it is a copy, so the array itself is written."""
    if not isinstance(whole, Tensor):
        numpy = _numpy()
        if numpy is not None and isinstance(whole, numpy.ndarray):
            if not whole.flags.writeable:
                raise TypeError(f"{tensor} is read-only; assign into a copy() of it.")
            box = tuple(
                slice(start, start + extent)
                for start, extent in zip(region.offset, region.value.shape, strict=True)
            )
            whole[box] = region.value.to_numpy()
            return
    tensor.assign_region(region)
