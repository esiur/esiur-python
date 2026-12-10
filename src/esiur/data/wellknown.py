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
so its fields are never changed. A later form is a new definition with a new id. Until then the
wire is open: ``Esiur.QuantizedTensor`` got its six fields (``Blocks`` in place of ``Axis`` and
``BlockSize``, a ``Dynamic`` ``Scale``) on 2026-12-10 (docs/pre-freeze-changes.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .guard import ParserError
from .quantized import QuantizedTensor
from .registry import TypeDefinition, TypeDefProperty
from .tru import (
    WELL_KNOWN_TYPEDEF_FIRST,
    TruComposite,
    TruIdentifier,
    TruPrimitive,
    is_well_known_id,
)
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
    "91012190011e510301c91008000801080208040806080708080809d1010609010800491545736975722e5175616e7469"
    "7a656454656e736f7208014ae48827510301c90c080008010802080308040805c91408004906426c6f636b7309008a02"
    "c80809000900c824c90c080008010802080308040805c914080149075061636b696e6709008a010309000900c822c90c"
    "080008010802080308040805c912080249055363616c6509008a010109000900c823c90c080008010802080308040805"
    "c9130803490656616c75657309008a010109000900c822c90c080008010802080308040805c912080449055769647468"
    "09008a010809000900c826c90c080008010802080308040805c916080549095a65726f506f696e7409008a0101090009"
    "00424242"
)
#: The ``TypeDefById`` answer: the id and the signature in place.
_QUANTIZED_TENSOR_ANSWER = bytes.fromhex(
    "910133900130510301c91208000801080208040806080708080809080ad1011609012001ffffffffffffff4915457369"
    "75722e5175616e74697a656454656e736f7208014ae48827510301c90c080008010802080308040805c9140800490642"
    "6c6f636b7309008a02c80809000900c824c90c080008010802080308040805c914080149075061636b696e6709008a01"
    "0309000900c822c90c080008010802080308040805c912080249055363616c6509008a010109000900c823c90c080008"
    "010802080308040805c9130803490656616c75657309008a010109000900c822c90c080008010802080308040805c912"
    "08044905576964746809008a010809000900c826c90c080008010802080308040805c916080549095a65726f506f696e"
    "7409008a01010900090042424220f27300acdee1c656"
)
#: The signature of ``Esiur.QuantizedTensor``: the hash of the canonical form.
_QUANTIZED_TENSOR_SIGNATURE = 0x56C6E1DEAC0073F2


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
        TypeDefProperty(
            "Blocks",
            TruComposite(
                TruIdentifier.TYPED_LIST, (TruPrimitive(TruIdentifier.UINT32),), nullable=True
            ),
        ),
        TypeDefProperty("Packing", TruPrimitive(TruIdentifier.UINT8)),
        TypeDefProperty("Scale", TruPrimitive(TruIdentifier.DYNAMIC)),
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


# ---- the note of a decoded well-known record ------------------------------------------------
#
# A well-known record is validated wherever it is decoded, at any depth of a received value
# (docs/tensor-quantized.md, "Validation"). The record parser counts each one it decodes, and a
# receiver that reads the count before and after it decodes a message knows whether the message
# held one: only then does it walk the value. Two messages decoded at the same time (in two
# threads) can each see the other's record, which costs a walk and never misses a record.

_decoded_records = 0


def note_well_known_record() -> None:
    """Note that the parser decoded a well-known record (internal: the record parser calls it)."""
    global _decoded_records
    _decoded_records += 1


def well_known_records_decoded() -> int:
    """The number of well-known records the parser has decoded so far in this process. A
    message whose decoding left it unchanged holds none."""
    return _decoded_records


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
    "well_known_records_decoded",
]
