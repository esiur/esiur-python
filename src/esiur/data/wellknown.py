"""Well-known definitions (docs/tensor-quantized.md, "Well-known definitions").

A well-known definition is a TypeDef that every library carries built in, with an id in the range
reserved for them, ``0xFFFFFFFFFFFFFF00`` to ``0xFFFFFFFFFFFFFFFF``, and a name, a kind and members
fixed by the protocol documents, not derived from a class. The table here is module-level, one per
process and independent of any :class:`~esiur.data.registry.TypeRegistry`, because connections
default to ``registry=None``: it is consulted with or without one, by the record composer, the
TRU and record readers, the lease positions, the signature names, ``TypeDefById`` and
registration (which refuses the range).

A reference to a well-known definition is always ``LocalType64`` and its id, on a connection or
not. A definition with an id in the range is never fetched from a peer, cached or synced.

A well-known definition is frozen at 4.0: peers know it from their library, not from each other,
so its fields are never changed. A later form is a new definition with a new id.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .guard import ParserError
from .quantized import QuantizedTensor
from .registry import TypeDefinition, TypeDefProperty
from .tru import WELL_KNOWN_TYPEDEF_FIRST, TruIdentifier, TruPrimitive, TruTensor, is_well_known_id
from .typedefinfo import TypeDefKind

#: The last TypeDef id of the reserved range.
WELL_KNOWN_TYPEDEF_LAST = 0xFFFF_FFFF_FFFF_FFFF
#: ``Esiur.QuantizedTensor``.
QUANTIZED_TENSOR_TYPEDEF_ID = 0xFFFF_FFFF_FFFF_FF01
#: The name of the well-known record ``QuantizedTensor``.
QUANTIZED_TENSOR_NAME = "Esiur.QuantizedTensor"

# The fixed TypeDefInfo of Esiur.QuantizedTensor, the bytes the `wellKnown` fixture pins. They are
# held as they are, never composed here: every library answers TypeDefById with these bytes.

#: The canonical form (docs/typedef-sync.md): ``Id`` 0 and no ``Signature``. The signature is
#: computed from it.
_QUANTIZED_TENSOR_CANONICAL = bytes.fromhex(
    "910149900146510301c91008000801080208040806080708080809d1012e09010800491545736975722e5175616e7469"
    "7a656454656e736f72080152010b8824510301c90c080008010802080308040805c911080049044178697309008a0183"
    "09000900c826c90c080008010802080308040805c91608014909426c6f636b53697a6509008a010809000900c824c90c"
    "080008010802080308040805c914080249075061636b696e6709008a010309000900c824c90c08000801080208030804"
    "0805c914080349055363616c6509008a03490aff09000900c823c90c080008010802080308040805c913080449065661"
    "6c75657309008a010109000900c822c90c080008010802080308040805c91208054905576964746809008a0108090009"
    "00c826c90c080008010802080308040805c916080649095a65726f506f696e7409008a010109000900424242"
)
#: The ``TypeDefById`` answer: the id and the signature in place.
_QUANTIZED_TENSOR_ANSWER = bytes.fromhex(
    "91015b900158510301c91208000801080208040806080708080809080ad1013e09012001ffffffffffffff4915457369"
    "75722e5175616e74697a656454656e736f72080152010b8824510301c90c080008010802080308040805c91108004904"
    "4178697309008a018309000900c826c90c080008010802080308040805c91608014909426c6f636b53697a6509008a01"
    "0809000900c824c90c080008010802080308040805c914080249075061636b696e6709008a010309000900c824c90c08"
    "0008010802080308040805c914080349055363616c6509008a03490aff09000900c823c90c0800080108020803080408"
    "05c9130804490656616c75657309008a010109000900c822c90c080008010802080308040805c9120805490557696474"
    "6809008a010809000900c826c90c080008010802080308040805c916080649095a65726f506f696e7409008a01010900"
    "090042424220c9ca59f651860602"
)
#: The signature of ``Esiur.QuantizedTensor``: the hash of the canonical form.
_QUANTIZED_TENSOR_SIGNATURE = 0x2068651F659CAC9


@dataclass(frozen=True, slots=True)
class WellKnownInfo:
    """The fixed ``TypeDefInfo`` of a well-known definition."""

    #: The canonical form: ``Id`` 0 and no ``Signature``.
    canonical: bytes
    #: The ``TypeDefById`` answer: the id and the signature in place.
    answer: bytes
    #: The signature, computed from the canonical form.
    signature: int


def _quantized_tensor() -> TypeDefinition:
    """``Esiur.QuantizedTensor``: the fields in the order of the table of
    docs/tensor-quantized.md, built by hand, never from the class."""
    fields = (
        TypeDefProperty("Axis", TruPrimitive(TruIdentifier.UINT8, True)),
        TypeDefProperty("BlockSize", TruPrimitive(TruIdentifier.UINT32)),
        TypeDefProperty("Packing", TruPrimitive(TruIdentifier.UINT8)),
        TypeDefProperty("Scale", TruTensor(TruIdentifier.FLOAT32, None)),
        TypeDefProperty("Values", TruPrimitive(TruIdentifier.DYNAMIC)),
        TypeDefProperty("Width", TruPrimitive(TruIdentifier.UINT32)),
        TypeDefProperty("ZeroPoint", TruPrimitive(TruIdentifier.DYNAMIC)),
    )
    return TypeDefinition(
        QUANTIZED_TENSOR_TYPEDEF_ID,
        TypeDefKind.RECORD,
        QUANTIZED_TENSOR_NAME,
        fields,
        (),
        QuantizedTensor,
    )


_DEFINITIONS: dict[int, TypeDefinition] = {QUANTIZED_TENSOR_TYPEDEF_ID: _quantized_tensor()}
_INFOS: dict[int, WellKnownInfo] = {
    QUANTIZED_TENSOR_TYPEDEF_ID: WellKnownInfo(
        _QUANTIZED_TENSOR_CANONICAL, _QUANTIZED_TENSOR_ANSWER, _QUANTIZED_TENSOR_SIGNATURE
    )
}
_BY_TYPE: dict[type, TypeDefinition] = {
    definition.python_type: definition
    for definition in _DEFINITIONS.values()
    if definition.python_type is not None
}
_BY_NAME: dict[str, TypeDefinition] = {d.name: d for d in _DEFINITIONS.values()}


def well_known_by_id(type_id: int) -> TypeDefinition | None:
    """The built-in definition with this id, or ``None`` when it is not one this library has."""
    return _DEFINITIONS.get(type_id) if is_well_known_id(type_id) else None


def well_known_info(type_id: int) -> WellKnownInfo | None:
    """The fixed ``TypeDefInfo`` of the built-in definition with this id, or ``None``."""
    return _INFOS.get(type_id)


def well_known_by_name(name: str) -> TypeDefinition | None:
    """The built-in definition of this name, or ``None``."""
    return _BY_NAME.get(name)


def well_known_by_type(cls: type) -> TypeDefinition | None:
    """The built-in definition of a class, or ``None`` when the class is not one."""
    return _BY_TYPE.get(cls)


def well_known_definition_of(value: Any) -> TypeDefinition | None:
    """The built-in definition of a value, by its exact type, or ``None``."""
    return _BY_TYPE.get(type(value))


def resolve_well_known(type_id: int) -> TypeDefinition:
    """The built-in definition of a ``LocalType64`` id in the reserved range.

    Raises :class:`~esiur.data.guard.ParserError`
    ``TypeDef 18446744073709551362 is reserved and not known here.`` for an id in the range that
    this library has no definition for."""
    definition = well_known_by_id(type_id)
    if definition is None:
        raise ParserError(f"TypeDef {type_id} is reserved and not known here.")
    return definition


def refuse_well_known_registration(type_id: int | None, name: str) -> None:
    """Refuse a local registration that would take a well-known id or name: ``ValueError``
    ``TypeDef id 18446744073709551361 is reserved for well-known definitions.`` or
    ``TypeDef name Esiur.QuantizedTensor is reserved for a well-known definition.``"""
    if type_id is not None and is_well_known_id(type_id):
        raise ValueError(f"TypeDef id {type_id} is reserved for well-known definitions.")
    if name in _BY_NAME:
        raise ValueError(f"TypeDef name {name} is reserved for a well-known definition.")


def well_known_ids() -> tuple[int, ...]:
    """The ids of every built-in definition."""
    return tuple(_DEFINITIONS)


__all__ = [
    "QUANTIZED_TENSOR_NAME",
    "QUANTIZED_TENSOR_TYPEDEF_ID",
    "WELL_KNOWN_TYPEDEF_FIRST",
    "WELL_KNOWN_TYPEDEF_LAST",
    "WellKnownInfo",
    "is_well_known_id",
    "refuse_well_known_registration",
    "resolve_well_known",
    "well_known_by_id",
    "well_known_by_name",
    "well_known_by_type",
    "well_known_definition_of",
    "well_known_ids",
    "well_known_info",
]
