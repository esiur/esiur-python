"""The positions of a call's arguments and of its result where a tensor may travel as a head
(esiur-dotnet ``docs/tensor-arguments.md``, "Where a head is valid", positions 5 to 8; port of
esiur-ts ``protocol/EpCallLeases.ts``): the value itself, or a field of a record or an element of
a tuple that is the value. A sender finds the tensors and handles there and puts what it decided
in their place; a receiver puts handles or tensors where the reader left a
:class:`~esiur.data.LeaseRef`.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from esiur.data import ParserError, TypeDefKind, TypedTuple, TypeRegistry
from esiur.data.lease_ref import LeaseRef
from esiur.data.ragged import RaggedTensor
from esiur.data.tensor import is_tensor
from esiur.data.tru import TUPLE_IDENTIFIERS, Tru, TruComposite, TruTypeDef
from esiur.data.wellknown import well_known_by_id, well_known_definition_of
from esiur.data.wire_notes import copy_wire_notes

from .leases import TensorLease


def is_leasable(value: Any) -> bool:
    """A tensor (a :class:`~esiur.data.Tensor` or an ``ndarray``), a ragged value, whose values
    tensor is leased with its offsets in the head (docs/tensor-ragged.md, "Leases"), or a
    :class:`TensorLease`."""
    return isinstance(value, TensorLease | RaggedTensor) or is_tensor(value)


@dataclass(eq=False)
class LeaseSlot:
    """A tensor or a handle where a head may be, and what is composed in its place."""

    #: What the code gave.
    value: Any
    #: What stands there when the value is rebuilt: the value itself until it is decided.
    replacement: Any = None

    def __post_init__(self) -> None:
        self.replacement = self.value


@dataclass(eq=False)
class LeasePositions:
    """The slots of one value, and the value with their replacements in place."""

    slots: list[LeaseSlot] = field(default_factory=list)
    _rebuild: Callable[[], Any] | None = None
    _value: Any = None

    def rebuild(self) -> Any:
        """The value with every slot's replacement in place. A record or a tuple is copied, never
        changed."""
        return self._value if self._rebuild is None else self._rebuild()


def lease_positions(value: Any, registry: TypeRegistry | None) -> LeasePositions:
    """The slots of a value in position 5 or 7: the value when it is a tensor or a handle, the
    elements of a :class:`~esiur.data.TypedTuple` and the fields of a registered record that are.
    Nothing deeper."""
    if is_leasable(value):
        slot = LeaseSlot(value)
        return LeasePositions([slot], lambda: slot.replacement, value)

    if isinstance(value, TypedTuple):
        slots = [LeaseSlot(element) if is_leasable(element) else None for element in value.values]
        present = [slot for slot in slots if slot is not None]
        if not present:
            return LeasePositions([], None, value)

        def rebuild_tuple() -> Any:
            return TypedTuple(
                value.elements,
                tuple(
                    slot.replacement if slot is not None else element
                    for slot, element in zip(slots, value.values, strict=True)
                ),
            )

        return LeasePositions(present, rebuild_tuple, value)

    # A well-known record (docs/tensor-quantized.md) has its definition built in, with or
    # without a registry.
    definition = well_known_definition_of(value)
    if definition is None and registry is not None:
        definition = registry.definition_of(value)
    if definition is not None and definition.kind == TypeDefKind.RECORD:
        fields = [
            (prop.name, LeaseSlot(field_value) if is_leasable(field_value) else None)
            for prop in definition.properties
            for field_value in (getattr(value, prop.name, None),)
        ]
        present = [slot for _, slot in fields if slot is not None]
        if not present:
            return LeasePositions([], None, value)

        def rebuild_record() -> Any:
            # A copy: the record the code gave is not changed.
            copied = copy.copy(value)
            for name, slot in fields:
                if slot is not None:
                    definition.set_property(copied, name, slot.replacement)
            # A relayed built-in record keeps the fields that arrived outside their declaration.
            copy_wire_notes(value, copied)
            return copied

        return LeasePositions(present, rebuild_record, value)

    return LeasePositions([], None, value)


def replace_lease_refs(value: Any, replace: Callable[[LeaseRef], Any]) -> Any:
    """Put what ``replace`` gives in place of each :class:`~esiur.data.LeaseRef` a reader left in
    a value of position 5 or 7: the value itself, an element of a tuple or a field of a record.
    Returns the value, or what replaces it (a tuple is rebuilt)."""
    if isinstance(value, LeaseRef):
        return replace(value)
    if isinstance(value, tuple):
        if any(isinstance(item, LeaseRef) for item in value):
            return tuple(replace(item) if isinstance(item, LeaseRef) else item for item in value)
        return value
    if isinstance(value, list | dict | str | bytes) or value is None:
        return value
    for name, field_value in _fields_of(value):
        if isinstance(field_value, LeaseRef):
            object.__setattr__(value, name, replace(field_value))
    return value


def _fields_of(value: Any) -> list[tuple[str, Any]]:
    """The fields a record read from the wire was given."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [(f.name, getattr(value, f.name, None)) for f in dataclasses.fields(value)]
    found: dict[str, Any] = {}
    if hasattr(value, "__dict__"):
        found.update(vars(value))
    for klass in type(value).__mro__:
        for name in getattr(klass, "__slots__", ()):
            if isinstance(name, str) and hasattr(value, name):
                found.setdefault(name, getattr(value, name))
    return list(found.items())


def lease_handles(value: Any, registry: TypeRegistry | None) -> list[TensorLease]:
    """The handles among the slots of a value."""
    return [
        slot.value
        for slot in lease_positions(value, registry).slots
        if isinstance(slot.value, TensorLease)
    ]


def declared_at(declared: Tru | None, member: int | None, registry: Any) -> Tru | None:
    """The type declared at the place of a head: ``declared`` itself, or the type of field
    ``member`` of the record, or of element ``member`` of the tuple, it declares."""
    if member is None or declared is None:
        return declared
    if isinstance(declared, TruTypeDef):
        definition = _record_definition(declared, registry)
        if definition is not None and member < len(definition.properties):
            field_type: Tru | None = definition.properties[member].value_type
            return field_type
        return None
    if isinstance(declared, TruComposite) and declared.identifier in TUPLE_IDENTIFIERS.values():
        return declared.sub_types[member] if member < len(declared.sub_types) else None
    return None


def place_of_head(start: str, declared: Tru | None, member: int | None, registry: Any) -> str:
    """How a member names the place of a head in its errors: the argument or the return value,
    or a field or an element of it."""
    if member is None:
        return start
    lowered = start[:1].lower() + start[1:]
    if isinstance(declared, TruTypeDef):
        definition = _record_definition(declared, registry)
        if definition is not None and member < len(definition.properties):
            return f"Field `{definition.properties[member].name}` of {lowered}"
    return f"Element {member} of {lowered}"


def _record_definition(declared: TruTypeDef, registry: Any) -> Any:
    well_known = well_known_by_id(declared.type_id)
    if well_known is not None:
        return well_known
    if registry is None or declared.remote:
        return None
    try:
        return registry.by_id(declared.type_id)
    except (KeyError, LookupError, ParserError):
        return None


__all__ = [
    "LeasePositions",
    "LeaseSlot",
    "declared_at",
    "is_leasable",
    "lease_handles",
    "lease_positions",
    "place_of_head",
    "replace_lease_refs",
]
