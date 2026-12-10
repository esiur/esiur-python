"""Compose Python values into TDUs and parse TDUs back into Python values.

Python <-> wire mapping for self-describing (dynamic) values::

    None                         Null
    bool                         True / False
    int                          narrowest of Int8/16/32/64 (UInt64 above 2**63; wrap in
                                 Int128/UInt128 or the width classes to pin a width)
    float                        Infinity token for NaN/inf, else the narrowest of
                                 Int8/Int16/Int32/Float32/Float64 that holds it exactly
    str                          String (UTF-8)
    bytes / bytearray            RawData
    datetime                     DateTime (naive values are taken as UTC)
    uuid.UUID                    UUID
    decimal.Decimal              Decimal128 (scale 0..28, 96-bit mantissa)
    list / tuple                 List
    dict                         Map
    ResourceLink                 ResourceLink
    TypedList / TypedMap /       Typed (0x80) with TypedList / TypedMap / TupleN metadata;
    TypedTuple                   decode to list / dict / tuple. A list of Float32 or Float64
                                 is one packed block of little-endian elements
    Tensor / numpy.ndarray       Typed (0x80) with a Tensor descriptor, then the elements;
                                 decodes to an ndarray when NumPy is installed, else a Tensor
    Tru                          TRU (0x82)

    IndexedStructure             Typed (0x80) ``TypedMap<UInt8, dynamic>``, sparse
    TypeDefInfo                  TypeDef (0x81) wrapping its structure
    registered record / enum     Typed (0x80) with a ``TruTypeDef``; needs ``types=`` (a
                                 :class:`~esiur.data.registry.TypeRegistry`) on both sides

Resources and resource references that need a connection are not decoded here.
"""

from __future__ import annotations

import array
import contextlib
import contextvars
import datetime as _dt
import decimal
import math
import numbers
import struct
import sys
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from .guard import (
    DEFAULT_MAXIMUM_ALLOCATION_SIZE,
    DEFAULT_MAXIMUM_COLLECTION_ITEMS,
    DEFAULT_MAXIMUM_PAYLOAD_LENGTH,
    DEFAULT_MAXIMUM_TYPE_METADATA_DEPTH,
    DEFAULT_MAXIMUM_VALUE_DEPTH,
    ParserError,
    ParserLimitError,
    ensure_allocation,
    ensure_collection_count,
    ensure_remote_allocation,
)
from .gvwie import (
    GROUP_INT16,
    GROUP_INT32,
    GROUP_INT64,
    GROUP_UINT16,
    GROUP_UINT32,
    GROUP_UINT64,
    GroupCodec,
)
from .lease_ref import LeaseRef
from .ragged import RaggedTensor, parse_ragged_content
from .registry import TypeDefinition, TypeRegistry
from .structure import IndexedStructure, to_indexed_map
from .tdu import ParsedTdu, TduClass, compose_tdu, framed_header
from .tdu import TduIdentifier as Id
from .tensor import Tensor, as_tensor, tensor_value
from .tensor_head import TensorHead, try_read_head
from .tru import (
    TUPLE_IDENTIFIERS,
    Tru,
    TruComposite,
    TruIdentifier,
    TruRagged,
    TruTensor,
    TruTypeDef,
    can_use_type_of_target,
    tuple_identifier,
)
from .typed import TypedList, TypedMap, TypedTuple
from .typedefinfo import TypeDefInfo, TypeDefKind
from .values import NotModified, ResourceId, ResourceLink
from .wellknown import note_well_known_record, well_known_by_id, well_known_definition_of
from .widths import (
    Char16,
    Float32,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
)
from .wire_notes import (
    WireFieldNote,
    arrived_outside_integer_declaration,
    note_record_fields,
    note_wire_field,
    wire_field_note,
)

_EPOCH = _dt.datetime(1, 1, 1, tzinfo=_dt.timezone.utc)
_TICKS_PER_SECOND = 10_000_000
_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_TWO_96 = 1 << 96


# ---------------------------------------------------------------- compose --


def _signed(value: int, *widths: int) -> bytes | None:
    for width in widths:
        low, high = -(1 << (8 * width - 1)), (1 << (8 * width - 1)) - 1
        if low <= value <= high:
            ident = {1: Id.INT8, 2: Id.INT16, 4: Id.INT32, 8: Id.INT64}[width]
            return compose_tdu(ident, value.to_bytes(width, "little", signed=True))
    return None


def _unsigned(value: int, *widths: int) -> bytes | None:
    for width in widths:
        if value < (1 << (8 * width)):
            ident = {1: Id.UINT8, 2: Id.UINT16, 4: Id.UINT32, 8: Id.UINT64}[width]
            return compose_tdu(ident, value.to_bytes(width, "little"))
    return None


def _compose_signed(value: int, max_width: int) -> bytes:
    widths = tuple(w for w in (1, 2, 4, 8) if w <= max_width)
    out = _signed(value, *widths)
    if out is None:
        raise OverflowError(f"value {value} does not fit in Int{max_width * 8}")
    return out


def _compose_unsigned(value: int, max_width: int) -> bytes:
    if value < 0:
        raise OverflowError(f"value {value} is negative; unsigned expected")
    widths = tuple(w for w in (1, 2, 4, 8) if w <= max_width)
    out = _unsigned(value, *widths)
    if out is None:
        raise OverflowError(f"value {value} does not fit in UInt{max_width * 8}")
    return out


def _compose_int(value: int) -> bytes:
    if _INT64_MIN <= value <= _INT64_MAX:
        return _compose_signed(value, 8)
    if 0 <= value <= _UINT64_MAX:
        return _compose_unsigned(value, 8)
    raise OverflowError("integer exceeds the 64-bit range; wrap it in Int128 or UInt128")


def _compose_float(value: float, allow_float32_exact: bool = True) -> bytes:
    if math.isnan(value) or math.isinf(value):
        return compose_tdu(Id.INFINITY)
    if value == math.trunc(value):
        out = _signed(int(value), 1, 2, 4)
        if out is not None:
            return out
    if allow_float32_exact:
        try:
            packed = struct.pack("<f", value)
        except OverflowError:
            packed = None
        if packed is not None and struct.unpack("<f", packed)[0] == value:
            return compose_tdu(Id.FLOAT32, packed)
    return compose_tdu(Id.FLOAT64, struct.pack("<d", value))


def _compose_float32(value: float) -> bytes:
    if math.isnan(value) or math.isinf(value):
        return compose_tdu(Id.INFINITY)
    if value == math.trunc(value):
        out = _signed(int(value), 1, 2)
        if out is not None:
            return out
    return compose_tdu(Id.FLOAT32, struct.pack("<f", value))


def _to_ticks(value: _dt.datetime) -> int:
    if value.tzinfo is None:
        value = value.replace(tzinfo=_dt.timezone.utc)
    delta = value - _EPOCH
    return (delta.days * 86400 + delta.seconds) * _TICKS_PER_SECOND + delta.microseconds * 10


def _compose_decimal(value: decimal.Decimal) -> bytes:
    if not value.is_finite():
        raise ValueError("Decimal128 cannot represent NaN or infinity")
    sign, digits, exponent = value.as_tuple()
    assert isinstance(exponent, int)
    mantissa = int("".join(map(str, digits)) or "0")
    scale = 0
    if exponent > 0:
        mantissa *= 10**exponent
    else:
        scale = -exponent
    if scale > 28 or mantissa >= _TWO_96:
        raise OverflowError("value does not fit in Decimal128 (96-bit mantissa, scale <= 28)")
    negative = bool(sign) and mantissa != 0
    if scale == 0:
        out = _signed(-mantissa if negative else mantissa, 1, 2, 4, 8)
        if out is not None:
            return out
    flags = (scale << 16) | (0x80000000 if negative else 0)
    lo, mid, hi = mantissa & 0xFFFFFFFF, (mantissa >> 32) & 0xFFFFFFFF, mantissa >> 64
    return compose_tdu(Id.DECIMAL128, struct.pack("<4I", flags, hi, lo, mid))


_TYPES: contextvars.ContextVar[TypeRegistry | None] = contextvars.ContextVar(
    "esiur_compose_types", default=None
)


#: Maps an object that stands for a resource to the reference to write, or ``None`` for any
#: other object. The connection supplies one, since which side owns a resource is its business.
ResourceComposer = Callable[[Any], ResourceId | None]

_RESOURCES: contextvars.ContextVar[ResourceComposer | None] = contextvars.ContextVar(
    "esiur_compose_resources", default=None
)


#: The peer's ``MaximumAllocationSize`` while a value is composed for it; 0 is no limit.
_REMOTE_ALLOCATION: contextvars.ContextVar[int] = contextvars.ContextVar(
    "esiur_compose_remote_allocation", default=0
)


def compose(
    value: Any,
    *,
    types: TypeRegistry | None = None,
    resources: ResourceComposer | None = None,
    maximum_allocation_size: int = 0,
) -> bytes:
    """Encode ``value`` as one self-describing TDU. Registered records and enums need the
    ``types`` registry that registered them; ``resources`` recognises resource objects (a
    :class:`ResourceId` is always written as the reference it is). With the peer's
    ``maximum_allocation_size`` a tensor it would refuse raises
    :class:`~esiur.data.guard.RemoteParserLimitError` before anything is sent."""
    with _composing(types, resources, maximum_allocation_size):
        return _compose_tdu(value, 0).composed


@contextlib.contextmanager
def _composing(
    types: TypeRegistry | None,
    resources: ResourceComposer | None,
    maximum_allocation_size: int = 0,
) -> Iterator[None]:
    """The context a value is composed in: the type registry, the resource composer and the
    peer's allocation limit. The lease composers compose several values in one."""
    types_token = _TYPES.set(types)
    resources_token = _RESOURCES.set(resources)
    allocation_token = _REMOTE_ALLOCATION.set(maximum_allocation_size)
    try:
        yield
    finally:
        _REMOTE_ALLOCATION.reset(allocation_token)
        _RESOURCES.reset(resources_token)
        _TYPES.reset(types_token)


_RESOURCE_IDENTIFIERS = (
    (0xFF, Id.LOCAL_RESOURCE8, Id.REMOTE_RESOURCE8, "<B"),
    (0xFFFF, Id.LOCAL_RESOURCE16, Id.REMOTE_RESOURCE16, "<H"),
    (0xFFFF_FFFF, Id.LOCAL_RESOURCE32, Id.REMOTE_RESOURCE32, "<I"),
)


def _as_resource(value: Any) -> ResourceId | None:
    if isinstance(value, ResourceId):
        return value
    composer = _RESOURCES.get()
    return composer(value) if composer is not None else None


def _compose_resource(reference: ResourceId) -> _Tdu:
    """A resource reference in the narrowest of the 8, 16 and 32-bit forms."""
    for limit, local, remote, fmt in _RESOURCE_IDENTIFIERS:
        if 0 <= reference.id <= limit:
            return _make(local if reference.local else remote, struct.pack(fmt, reference.id))
    raise ValueError("A resource id must fit in 32 bits.")


def _resource_list(items: Sequence[Any]) -> _Tdu | None:
    """A non-empty list made only of resources is written as a ``ResourceList``."""
    if not items or _as_resource(items[0]) is None:
        return None
    references = [_as_resource(item) for item in items]
    if any(reference is None for reference in references):
        return None
    return _make(
        Id.RESOURCE_LIST,
        b"".join(_compose_resource(r).composed for r in references if r is not None),
    )


@dataclass(slots=True)
class _Tdu:
    """A composed TDU plus what a parent needs to know about it: its identifier, its type
    metadata (plain ``Typed`` only) and where the value payload starts."""

    composed: bytes
    identifier: int
    metadata: Tru | None = None
    content_offset: int = 0
    #: A tensor head (docs/tensor-large.md, "Head"). A container writes a head in its complete
    #: typed form, never as ``TypeOfTarget`` or ``TypeContinuation``, and the item after it in
    #: its own form too (docs/tensor-arguments.md, "Where a head is valid").
    head: bool = False

    def match_type(self, other: _Tdu) -> bool:
        """Port of ``Tdu.matchType``: whether ``other`` allows this one to be written as a
        ``TypeContinuation`` (same identifier, and for plain Typed the same metadata)."""
        if self.identifier != other.identifier or self.identifier >> 6 != TduClass.TYPED:
            return False
        if self.identifier != Id.TYPED:
            return True  # TypeDef / TRU carry no metadata: the identifier says it all
        return (
            self.metadata is not None
            and other.metadata is not None
            and self.metadata.match(other.metadata)
        )


def _make(identifier: int, payload: bytes | memoryview, metadata: Tru | None = None) -> _Tdu:
    if identifier >> 6 == TduClass.FIXED:
        return _Tdu(bytes([identifier]) + payload, identifier, None, 1)
    if identifier != Id.TYPED:
        header = framed_header(identifier, len(payload))
        return _Tdu(header + payload, identifier, None, len(header))
    if metadata is None:
        raise ValueError("Metadata must be provided for typed TDUs.")
    meta = metadata.compose()
    header = framed_header(identifier, len(meta) + len(payload))
    return _Tdu(header + meta + payload, identifier, metadata, len(header) + len(meta))


def _wrap(composed: bytes) -> _Tdu:
    first = composed[0]
    return _Tdu(composed, first if first >> 6 == TduClass.FIXED else first & 0xC7)


def _compose_tdu(value: Any, depth: int) -> _Tdu:
    """Compose one value. A :class:`LeaseRef` composes only inside :func:`_leased_scope`, as
    its head, where a leased value may be."""
    scope = _LEASES.get()
    if scope is not None:
        return _compose_in_lease_scope(scope, value, depth)
    if isinstance(value, LeaseRef):
        raise TypeError(
            "A leased tensor is composed only as an argument of a call or as the value of a "
            "Leased reply."
        )
    return _compose_value(value, depth)


# ---- leased values (docs/tensor-arguments.md) ------------------------------------------------


@dataclass(slots=True)
class _LeaseScope:
    #: The lease ids of the heads written so far, in byte order.
    ids: list[int]
    #: For every value being composed, outermost first: the heads written directly inside it.
    frames: list[int]


_LEASES: contextvars.ContextVar[_LeaseScope | None] = contextvars.ContextVar(
    "esiur_compose_leases", default=None
)

_MISPLACED_LEASE = (
    "A leased tensor is an argument, the value of a Leased reply, or a field or element of a "
    "record or tuple that is one; it cannot be inside anything else."
)


@contextlib.contextmanager
def _leased_scope() -> Iterator[list[int]]:
    """Compose, inside the block, the values where a leased value may be
    (docs/tensor-arguments.md, "Where a head is valid"): each value composed with
    :func:`_compose_tdu` may be a :class:`LeaseRef`, or a record or tuple with ``LeaseRef``
    fields or elements, and nothing deeper. A ``LeaseRef`` is written as its head, always in the
    complete typed form; a :class:`TensorHead` that is no lease is refused. The list yielded
    receives the ids in the order of the heads in the bytes."""
    scope = _LeaseScope([], [])
    token = _LEASES.set(scope)
    try:
        yield scope.ids
    finally:
        _LEASES.reset(token)


def _compose_in_lease_scope(scope: _LeaseScope, value: Any, depth: int) -> _Tdu:
    level = len(scope.frames)
    if isinstance(value, LeaseRef):
        if level > 1:
            raise ValueError(_MISPLACED_LEASE)
        # One level down: the value around it has to be a record or a tuple, checked when it
        # ends.
        if level == 1:
            scope.frames[0] += 1
        scope.ids.append(value.lease_id)
        return _compose_head(value.head)
    if isinstance(value, TensorHead):
        raise TypeError(
            "A tensor head that no lease serves is neither an argument nor a returned value."
        )
    scope.frames.append(0)
    try:
        tdu = _compose_value(value, depth)
    finally:
        heads = scope.frames.pop()
    if heads > 0 and not (level == 0 and _holds_members(tdu)):
        raise ValueError(_MISPLACED_LEASE)
    return tdu


def _holds_members(tdu: _Tdu) -> bool:
    """A record or a tuple: what may hold a head one level down."""
    if tdu.identifier != Id.TYPED:
        return False
    tru = tdu.metadata
    return isinstance(tru, TruTypeDef) or (
        isinstance(tru, TruComposite) and tru.identifier in TUPLE_IDENTIFIERS.values()
    )


def _compose_head(head: TensorHead) -> _Tdu:
    """The descriptor of the tensor and no elements; for a ragged head, the ragged descriptor
    and the offsets (docs/tensor-ragged.md, "Heads"), which the peer has to be willing to
    allocate."""
    if head.ragged is not None:
        ensure_remote_allocation(
            head.ragged.content_length, _REMOTE_ALLOCATION.get(), "ragged tensor head"
        )
        tdu = _make(Id.TYPED, head.ragged.content_bytes(), head.ragged.descriptor)
    else:
        tdu = _make(Id.TYPED, b"", head.descriptor)
    tdu.head = True
    return tdu


def _compose_value(value: Any, depth: int) -> _Tdu:
    if depth > DEFAULT_MAXIMUM_VALUE_DEPTH:
        raise ParserLimitError("Value nesting is too deep.")
    if isinstance(value, TypedList):
        payload = _compose_typed_array(value.values, value.element, depth)
        return _make(Id.TYPED, payload, TruComposite(TruIdentifier.TYPED_LIST, (value.element,)))
    if isinstance(value, TypedMap):
        return _compose_typed_map(value, depth)
    if isinstance(value, TypedTuple):
        return _compose_typed_tuple(value, depth)
    if isinstance(value, Tru):
        return _make(Id.TRU, value.compose())
    if isinstance(value, RaggedTensor):
        # Its own descriptor, every size fixed or ragged, then the offsets and the elements as
        # one block (docs/tensor-ragged.md, "Value"), which the peer has to be willing to
        # allocate.
        ensure_remote_allocation(value.content_length, _REMOTE_ALLOCATION.get(), "ragged tensor")
        return _make(Id.TYPED, value.content_bytes(), value.descriptor)
    tensor = as_tensor(value)
    if tensor is not None:
        # Its own descriptor, every size fixed, then the elements as one block, which the peer
        # has to be willing to allocate.
        ensure_remote_allocation(tensor.data.nbytes, _REMOTE_ALLOCATION.get(), "tensor")
        return _make(Id.TYPED, tensor.to_bytes(), tensor.descriptor)
    if isinstance(value, TensorHead):
        # The descriptor and no elements. A receiver reads it only as the state of a property.
        return _compose_head(value)
    if isinstance(value, TypeDefInfo):
        # The TypeDef slot wraps the structure's complete Typed TDU.
        return _make(Id.TYPEDEF, _compose_tdu(to_indexed_map(value), depth + 1).composed)
    if isinstance(value, IndexedStructure):
        return _compose_tdu(to_indexed_map(value), depth + 1)
    # A well-known record (docs/tensor-quantized.md) composes with or without a registry.
    definition = well_known_definition_of(value)
    if definition is not None:
        return _compose_defined(value, definition, depth)
    types = _TYPES.get()
    if types is not None:
        definition = types.definition_of(value)
        if definition is not None:
            return _compose_defined(value, definition, depth)
    if isinstance(value, dict):
        return _compose_array([x for pair in value.items() for x in pair], Id.MAP, depth)
    if isinstance(value, (list, tuple)):
        return _resource_list(value) or _compose_array(value, Id.LIST, depth)
    reference = _as_resource(value)
    if reference is not None:
        return _compose_resource(reference)
    return _wrap(_compose_plain(value))


def _compose_defined(value: Any, definition: TypeDefinition, depth: int) -> _Tdu:
    """A registered record (each property in definition order) or enum (its constant index)."""
    metadata = TruTypeDef(definition.id)
    if definition.kind == TypeDefKind.ENUM:
        index = definition.constant_index(value)
        if index is None:
            return _wrap(compose_tdu(Id.NULL))  # not a constant of the enum: like esiur-ts
        return _make(Id.TYPED, bytes([index]), metadata)
    parts: list[bytes] = []
    well_known = well_known_by_id(definition.id) is definition
    for prop in definition.properties:
        field = getattr(value, prop.name)
        if well_known:
            # A field that did not arrive as its declared integer type is written as it arrived,
            # so a relay passes on what the node that binds the record has to judge
            # (docs/tensor-quantized.md, rule 0 of "Validation").
            note = wire_field_note(value, prop.name)
            if note is not None and note.data is not None:
                parts.append(note.data)
                continue
            # A Python int carries no width: the integer fields of a well-known record are
            # written as their declared unsigned type, or as received when out of its range.
            field = _declared_width(field, prop.value_type)
        tdu = _compose_tdu(field, depth + 1)
        # A head is written in full, even where the declared field fixes every size.
        if (
            not tdu.head
            and tdu.identifier == Id.TYPED
            and prop.value_type is not None
            and tdu.metadata is not None
            and can_use_type_of_target(prop.value_type, tdu.metadata)
        ):
            parts.append(compose_tdu(Id.TYPE_OF_TARGET, tdu.composed[tdu.content_offset :]))
        else:
            parts.append(tdu.composed)
    return _make(Id.TYPED, b"".join(parts), metadata)


def _declared_width(value: Any, declared: Tru | None) -> Any:
    """An integer field cast to its declared ``UInt8`` or ``UInt32``, and a list of integers to
    its declared ``TypedList<UInt32>`` (docs/tensor-quantized.md, "QuantizedTensor"); anything
    else as it is: a Python ``int`` carries no width and would compose as a signed ``Int8``, and
    a plain ``list`` as a ``List``. A field out of the declared range, as a record decoded from a
    peer may hold, is written as it was received, so a relay forwards it and the node that binds
    it refuses it by rule 0: an integer in the narrowest integer type that holds it, unsigned
    when positive and signed when negative, and a list with an item out of range, or one that is
    not an integer, by the general composer."""
    if declared is None or isinstance(value, bool):
        return value
    if isinstance(declared, TruComposite):
        if declared.identifier != TruIdentifier.TYPED_LIST:
            return value
        element = declared.sub_types[0]
        if element.identifier != TruIdentifier.UINT32 or not isinstance(value, list | tuple):
            return value
        items: list[int] = []
        for item in value:
            integer = _integral(item)
            if integer is None or not 0 <= integer <= 0xFFFF_FFFF:
                return value
            items.append(integer)
        return TypedList(element, items)
    if declared.identifier == TruIdentifier.UINT8:
        maximum = 0xFF
    elif declared.identifier == TruIdentifier.UINT32:
        maximum = 0xFFFF_FFFF
    else:
        return value
    integer = _integral(value)
    if integer is None:
        return value
    if 0 <= integer <= maximum:
        return UInt8(integer) if maximum == 0xFF else UInt32(integer)
    if not isinstance(value, int):
        return value
    if integer < 0:
        return _narrowest_signed(integer) if integer >= _INT64_MIN else value
    return _narrowest_unsigned(integer) if integer <= _UINT64_MAX else value


def _integral(value: Any) -> int | None:
    """The integer a value is, by value: an ``int`` or a ``float`` with a finite integral value.
    ``None`` for anything else, ``bool`` included."""
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _narrowest_signed(integer: int) -> Any:
    for kind, bits in ((Int8, 8), (Int16, 16), (Int32, 32)):
        if integer >= -(1 << (bits - 1)):
            return kind(integer)
    return Int64(integer)


def _narrowest_unsigned(integer: int) -> Any:
    for kind, bits in ((UInt8, 8), (UInt16, 16), (UInt32, 32)):
        if integer < 1 << bits:
            return kind(integer)
    return UInt64(integer)


def _compose_array(items: Iterable[Any], identifier: int, depth: int) -> _Tdu:
    """A self-describing array. Consecutive Typed elements of one shape collapse their
    metadata into a ``TypeContinuation``, as esiur-ts and esiur-dotnet do."""
    return _make(identifier, _join([_compose_tdu(item, depth + 1) for item in items], None))


def _join(items: Sequence[_Tdu], declared: Tru | None) -> bytes:
    """The content of a container whose items are ``items``, composed: an item whose type is
    the one the container declares (``declared``, ``None`` for a dynamic container) is written
    as ``TypeOfTarget``, one whose type is that of the item before it as ``TypeContinuation``,
    and any other in full. A tensor head is always written in full, and the item after it is not
    a continuation of it (docs/tensor-arguments.md, "Where a head is valid")."""
    parts: list[bytes] = []
    previous: _Tdu | None = None
    for tdu in items:
        if (
            declared is not None
            and not tdu.head
            and tdu.identifier == Id.TYPED
            and tdu.metadata is not None
            and can_use_type_of_target(declared, tdu.metadata)
        ):
            # The element has exactly the declared type: its metadata is implied. A tensor
            # qualifies only when the declaration fixes every size (docs/tensor-type.md,
            # "Inside other values"); ``match_type`` compares tensor descriptors shape included.
            parts.append(compose_tdu(Id.TYPE_OF_TARGET, tdu.composed[tdu.content_offset :]))
        elif previous is not None and not tdu.head and tdu.match_type(previous):
            parts.append(compose_tdu(Id.TYPE_CONTINUATION, tdu.composed[tdu.content_offset :]))
        else:
            parts.append(tdu.composed)
        previous = None if tdu.head else tdu
    return b"".join(parts)


_GVWIE: dict[int, tuple[GroupCodec, int]] = {
    TruIdentifier.INT16: (GROUP_INT16, 2),
    TruIdentifier.INT32: (GROUP_INT32, 4),
    TruIdentifier.INT64: (GROUP_INT64, 8),
    TruIdentifier.UINT16: (GROUP_UINT16, 2),
    TruIdentifier.UINT32: (GROUP_UINT32, 4),
    TruIdentifier.UINT64: (GROUP_UINT64, 8),
}


def _typed_int(value: Any, kind: str, low: int, high: int) -> int:
    candidate = getattr(value, "value", value)
    if kind == "Char" and isinstance(candidate, str) and len(candidate) == 1:
        candidate = ord(candidate)
    if isinstance(candidate, bool) or not isinstance(candidate, int):
        raise TypeError(f"Typed {kind} values must be integers; received {type(value).__name__}.")
    if not low <= candidate <= high:
        raise OverflowError(f"value {candidate} does not fit in {kind}")
    return candidate


def _compose_typed_element(value: Any, element: Tru, depth: int) -> _Tdu:
    """Primitive elements keep the collection's declared width instead of narrowing."""
    ident = element.identifier
    if ident == TruIdentifier.UINT8:
        return _make(Id.UINT8, bytes([_typed_int(value, "UInt8", 0, 0xFF)]))
    if ident == TruIdentifier.INT8:
        v = _typed_int(value, "Int8", -0x80, 0x7F)
        return _make(Id.INT8, v.to_bytes(1, "little", signed=True))
    if ident == TruIdentifier.CHAR:
        v = _typed_int(value, "Char", 0, 0xFFFF)
        return _make(Id.CHAR16, v.to_bytes(2, "little"))
    return _compose_tdu(value, depth + 1)


_PACKED_FLOATS: dict[int, tuple[str, int]] = {
    TruIdentifier.FLOAT32: ("f", 4),
    TruIdentifier.FLOAT64: ("d", 8),
}
_QUIET_NAN32 = bytes.fromhex("0000c07f")


def _is_packed_float(element: Tru) -> bool:
    """A list of non-nullable Float32 or Float64 travels as one block of raw elements."""
    return not element.nullable and element.identifier in _PACKED_FLOATS


def _pack_floats(values: Any, element: Tru) -> bytes:
    """The content of a packed float list. An ``array.array`` or an ``ndarray`` of the element
    type is copied as it is, so every bit pattern survives. Python floats are rounded to the
    element type; a NaN in a Float32 list becomes the one quiet NaN."""
    code, width = _PACKED_FLOATS[element.identifier]
    name = "Float32" if width == 4 else "Float64"
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(values, numpy.ndarray):
        if values.dtype.kind == "f" and values.dtype.itemsize == width and values.ndim == 1:
            return bytes(numpy.ascontiguousarray(values, dtype=f"<f{width}").data)
        values = values.tolist()
    elif isinstance(values, array.array) and values.typecode == code:
        if sys.byteorder == "little":
            return values.tobytes()
        swapped = array.array(code, values)
        swapped.byteswap()
        return swapped.tobytes()

    numbers: list[float] = []
    for value in values:
        number = getattr(value, "value", value)
        if isinstance(number, bool) or not isinstance(number, int | float):
            raise TypeError(
                f"Typed {name} values must be numbers; received {type(value).__name__}."
            )
        numbers.append(float(number))
    if width == 8:
        return struct.pack(f"<{len(numbers)}d", *numbers)
    try:
        if not any(math.isnan(number) for number in numbers):
            return struct.pack(f"<{len(numbers)}f", *numbers)
    except OverflowError:
        pass  # a magnitude beyond Float32 rounds to an infinity, element by element
    parts: list[bytes] = []
    for number in numbers:
        if math.isnan(number):
            parts.append(_QUIET_NAN32)
            continue
        try:
            parts.append(struct.pack("<f", number))
        except OverflowError:
            parts.append(struct.pack("<f", math.copysign(math.inf, number)))
    return b"".join(parts)


def _compose_typed_array(values: Sequence[Any], element: Tru, depth: int) -> bytes:
    spec = _GVWIE.get(element.identifier)
    if spec is not None:
        return spec[0].encode(getattr(v, "value", v) for v in values)
    if _is_packed_float(element):
        return _pack_floats(values, element)

    return _join([_compose_typed_element(value, element, depth) for value in values], element)


def _compose_typed_map(value: TypedMap, depth: int) -> _Tdu:
    keys = _compose_typed_array([k for k, _ in value.entries], value.key_type, depth)
    values = _compose_typed_array([v for _, v in value.entries], value.value_type, depth)
    payload = compose_tdu(Id.TYPE_OF_TARGET, keys) + compose_tdu(Id.TYPE_OF_TARGET, values)
    metadata = TruComposite(TruIdentifier.TYPED_MAP, (value.key_type, value.value_type))
    return _make(Id.TYPED, payload, metadata)


def _compose_typed_tuple(value: TypedTuple, depth: int) -> _Tdu:
    parts: list[bytes] = []
    for target, item in zip(value.elements, value.values, strict=True):
        tdu = _compose_tdu(item, depth + 1)
        # A head is written in full, even where the declared element fixes every size.
        if (
            not tdu.head
            and tdu.identifier == Id.TYPED
            and tdu.metadata is not None
            and can_use_type_of_target(target, tdu.metadata)
        ):
            parts.append(compose_tdu(Id.TYPE_OF_TARGET, tdu.composed[tdu.content_offset :]))
        else:
            parts.append(tdu.composed)
    metadata = TruComposite(tuple_identifier(len(value.elements)), tuple(value.elements))
    return _make(Id.TYPED, b"".join(parts), metadata)


def _compose_plain(value: Any) -> bytes:
    if value is None:
        return compose_tdu(Id.NULL)
    if value is NotModified:
        return compose_tdu(Id.NOT_MODIFIED)

    # Width wrappers first: they are not ints, but Int128/UInt128 are.
    if isinstance(value, Int128):
        return compose_tdu(Id.INT128, int(value).to_bytes(16, "little", signed=True))
    if isinstance(value, UInt128):
        return compose_tdu(Id.UINT128, int(value).to_bytes(16, "little"))
    if isinstance(value, bool):
        return compose_tdu(Id.TRUE if value else Id.FALSE)
    if isinstance(value, int):
        return _compose_int(value)
    if isinstance(value, float):
        return _compose_float(value)
    if isinstance(value, UInt8):
        return _compose_unsigned(value.value, 1)
    if isinstance(value, Int8):
        return compose_tdu(Id.INT8, (value.value & 0xFF).to_bytes(1, "little"))
    if isinstance(value, UInt16):
        return _compose_unsigned(value.value, 2)
    if isinstance(value, Int16):
        return _compose_signed(value.value, 2)
    if isinstance(value, UInt32):
        return _compose_unsigned(value.value, 4)
    if isinstance(value, Int32):
        return _compose_signed(value.value, 4)
    if isinstance(value, UInt64):
        return _compose_unsigned(value.value, 8)
    if isinstance(value, Int64):
        return _compose_signed(value.value, 8)
    if isinstance(value, Float32):
        return _compose_float32(value.value)
    if isinstance(value, Char16):
        return compose_tdu(Id.CHAR16, (value.value & 0xFFFF).to_bytes(2, "little"))

    if isinstance(value, ResourceLink):  # before str: it is a str subclass
        return compose_tdu(Id.RESOURCE_LINK, value.encode("utf-8"))
    if isinstance(value, str):
        return compose_tdu(Id.STRING, value.encode("utf-8"))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return compose_tdu(Id.RAW_DATA, bytes(value))
    if isinstance(value, _dt.datetime):
        return compose_tdu(Id.DATETIME, _to_ticks(value).to_bytes(8, "little", signed=True))
    if isinstance(value, uuid.UUID):
        return compose_tdu(Id.UUID, value.bytes)
    if isinstance(value, decimal.Decimal):
        return _compose_decimal(value)

    raise TypeError(f"Cannot compose a value of type {type(value).__name__}.")


# ------------------------------------------------------------------ parse --


def _fixed(fmt: str) -> Callable[[ParsedTdu], Any]:
    size = struct.calcsize(fmt)

    def parser(t: ParsedTdu) -> Any:
        return struct.unpack_from(fmt, t.data, t.payload_offset)[0] if size else None

    return parser


def _int_le(signed: bool) -> Callable[[ParsedTdu], int]:
    return lambda t: int.from_bytes(t.payload, "little", signed=signed)


def _datetime(t: ParsedTdu) -> _dt.datetime:
    ticks = struct.unpack_from("<q", t.data, t.payload_offset)[0]
    try:
        return _EPOCH + _dt.timedelta(microseconds=ticks // 10)
    except OverflowError as error:
        raise ParserError("DateTime is out of range.") from error


def _decimal(t: ParsedTdu) -> decimal.Decimal:
    flags, hi, lo, mid = struct.unpack_from("<4I", t.data, t.payload_offset)
    scale = (flags >> 16) & 0xFF
    if scale > 28:
        raise ParserError("Decimal128 scale is out of range.")
    mantissa = (hi << 64) | (mid << 32) | lo
    digits = tuple(int(c) for c in str(mantissa))
    return decimal.Decimal((1 if flags & 0x80000000 and mantissa else 0, digits, -scale))


def _resource(local: bool, fmt: str) -> Callable[[ParsedTdu], ResourceId]:
    return lambda t: ResourceId(local, struct.unpack_from(fmt, t.data, t.payload_offset)[0])


def _utf8(t: ParsedTdu) -> str:
    try:
        return bytes(t.data[t.payload_offset : t.payload_offset + t.payload_length]).decode("utf-8")
    except UnicodeDecodeError as error:
        raise ParserError("String is not valid UTF-8.") from error


_FIXED: dict[int, Callable[[ParsedTdu], Any]] = {
    Id.NULL: lambda t: None,
    Id.FALSE: lambda t: False,
    Id.TRUE: lambda t: True,
    Id.NOT_MODIFIED: lambda t: NotModified,
    Id.INFINITY: lambda t: math.inf,
    Id.UINT8: _fixed("<B"),
    Id.INT8: _fixed("<b"),
    Id.CHAR8: _fixed("<B"),
    Id.LOCAL_RESOURCE8: _resource(True, "<B"),
    Id.REMOTE_RESOURCE8: _resource(False, "<B"),
    Id.UINT16: _fixed("<H"),
    Id.INT16: _fixed("<h"),
    Id.CHAR16: _fixed("<H"),
    Id.LOCAL_RESOURCE16: _resource(True, "<H"),
    Id.REMOTE_RESOURCE16: _resource(False, "<H"),
    Id.UINT32: _fixed("<I"),
    Id.INT32: _fixed("<i"),
    Id.FLOAT32: _fixed("<f"),
    Id.LOCAL_RESOURCE32: _resource(True, "<I"),
    Id.REMOTE_RESOURCE32: _resource(False, "<I"),
    Id.UINT64: _fixed("<Q"),
    Id.INT64: _fixed("<q"),
    Id.FLOAT64: _fixed("<d"),
    Id.DATETIME: _datetime,
    Id.UINT128: lambda t: UInt128(_int_le(False)(t)),
    Id.INT128: lambda t: Int128(_int_le(True)(t)),
    Id.DECIMAL128: _decimal,
    Id.UUID: lambda t: uuid.UUID(bytes=t.payload),
}


@dataclass(frozen=True, slots=True)
class _Limits:
    payload: int
    items: int
    allocation: int
    metadata_depth: int
    types: TypeRegistry | None = None


def _parse_child(data: bytes | memoryview, offset: int, ends: int, lim: _Limits) -> ParsedTdu:
    tdu = ParsedTdu.parse(data, offset, ends, lim.payload, lim.metadata_depth)
    if not tdu.valid:
        raise ParserError("Truncated value inside a collection.")
    return tdu


def _inherit(current: ParsedTdu, previous: ParsedTdu) -> None:
    """A TypeContinuation takes the type of the element before it."""
    current.tdu_class = previous.tdu_class
    current.identifier = previous.identifier
    current.index = previous.index
    current.exponent = previous.exponent
    current.metadata = previous.metadata


def _implied_typed(current: ParsedTdu, metadata: Tru) -> None:
    """A TypeOfTarget element is a Typed value whose metadata is the declared type."""
    current.tdu_class = TduClass.TYPED
    current.identifier = Id.TYPED
    current.index = 0
    current.metadata = metadata


def _parse_array(
    tdu: ParsedTdu,
    depth: int,
    lim: _Limits,
    state_index: int | None = None,
    allow_ragged: bool = False,
) -> list[Any]:
    """The items of a list. ``state_index`` names the one item that is the state of a property
    and may therefore be a tensor head, and a ragged head where ``allow_ragged`` is true;
    everywhere else a head stays a parse error."""
    items: list[Any] = []
    offset = tdu.payload_offset
    ends = offset + tdu.payload_length
    previous: ParsedTdu | None = None
    while offset < ends:
        current = _parse_child(tdu.data, offset, ends, lim)
        # A head is recognized only in its complete typed form, so before a TypeContinuation
        # takes the type of the item before it.
        head = (
            try_read_head(current, allow_ragged, lim.allocation)
            if len(items) == state_index
            else None
        )
        if current.identifier == Id.TYPE_CONTINUATION and previous is not None:
            _inherit(current, previous)
        items.append(head if head is not None else _parse_tdu(current, depth + 1, lim))
        ensure_collection_count(len(items), lim.items)
        offset += current.total_length
        previous = current
    return items


def _parse_typed_array(tdu: ParsedTdu, element: Tru, depth: int, lim: _Limits) -> list[Any]:
    spec = _GVWIE.get(element.identifier)
    if spec is not None:
        codec, size = spec
        ensure_allocation(tdu.payload_length * size, lim.allocation, "typed array")

        def guard(count: int) -> None:
            ensure_collection_count(count, lim.items)
            ensure_allocation(count * size, lim.allocation, "typed array")

        end = tdu.payload_offset + tdu.payload_length
        return codec.decode(tdu.data, tdu.payload_offset, end, guard)

    if _is_packed_float(element):
        code, width = _PACKED_FLOATS[element.identifier]
        if tdu.payload_length % width:
            raise ParserError(
                f"A packed float list of {tdu.payload_length} bytes is not a whole number of "
                f"{width}-byte elements."
            )
        count = tdu.payload_length // width
        ensure_collection_count(count, lim.items)
        ensure_allocation(tdu.payload_length, lim.allocation, "typed array")
        return list(struct.unpack_from(f"<{count}{code}", tdu.data, tdu.payload_offset))

    items: list[Any] = []
    offset = tdu.payload_offset
    ends = offset + tdu.payload_length
    previous: ParsedTdu | None = None
    while offset < ends:
        current = _parse_child(tdu.data, offset, ends, lim)
        if current.identifier == Id.TYPE_CONTINUATION and previous is not None:
            _inherit(current, previous)
        elif current.identifier == Id.TYPE_OF_TARGET:
            _implied_typed(current, element)
        items.append(_parse_tdu(current, depth + 1, lim))
        ensure_collection_count(len(items), lim.items)
        offset += current.total_length
        previous = current
    return items


def _parse_typed_map(
    tdu: ParsedTdu, key_type: Tru, value_type: Tru, depth: int, lim: _Limits
) -> dict[Any, Any]:
    ends = tdu.payload_offset + tdu.payload_length
    keys_tdu = _parse_child(tdu.data, tdu.payload_offset, ends, lim)
    values_tdu = _parse_child(tdu.data, keys_tdu.payload_offset + keys_tdu.payload_length, ends, lim)
    if keys_tdu.identifier != Id.TYPE_OF_TARGET or values_tdu.identifier != Id.TYPE_OF_TARGET:
        raise ParserError("A typed map holds a keys array followed by a values array.")
    keys = _parse_typed_array(keys_tdu, key_type, depth + 1, lim)
    values = _parse_typed_array(values_tdu, value_type, depth + 1, lim)
    if len(keys) != len(values):
        raise ParserError("A typed map has a different number of keys and values.")
    try:
        return dict(zip(keys, values, strict=True))
    except TypeError as error:
        raise ParserError("A map key is not hashable.") from error


def _parse_typed_tuple(
    tdu: ParsedTdu,
    sub_types: Sequence[Tru],
    depth: int,
    lim: _Limits,
    on_head: HeadReader | None = None,
) -> tuple[Any, ...]:
    results: list[Any] = []
    offset = tdu.payload_offset
    ends = offset + tdu.payload_length
    for at, sub_type in enumerate(sub_types):
        current = _parse_child(tdu.data, offset, ends, lim)
        # As for the fields of a record: a head in its complete typed form only.
        head = try_read_head(current, True, lim.allocation) if on_head is not None else None
        if on_head is not None and head is not None:
            results.append(on_head(head, at))
        else:
            if current.identifier == Id.TYPE_OF_TARGET:
                _implied_typed(current, sub_type)
            results.append(_parse_tdu(current, depth + 1, lim))
        offset += current.total_length
    return tuple(results)


def _parse_tensor(tdu: ParsedTdu, tru: TruTensor, lim: _Limits) -> Any:
    """The descriptor gives the element type and the shape; the content is the elements and
    nothing else. A tensor is one object, so it is bounded by the allocation limit (checked
    before anything is read) and not by the collection limit. Nothing is copied: the tensor is
    a view over the bytes it was parsed from."""
    if not tru.is_fixed:
        raise ParserError(
            "A tensor value needs a descriptor with a fixed rank and fixed sizes; "
            f"received {tru}."
        )
    length = tru.content_length
    # A head (docs/tensor-large.md, "Head") outside the positions that read one is a value that
    # cannot be decoded: a parse error, whatever its size (docs/tensor-arguments.md, "Where a
    # head is valid"), and never a reason to refuse it as too large.
    if tdu.payload_length == 0 and length > 0:
        raise ParserError(f"{tru} requires {length} content bytes; none follow the descriptor.")
    ensure_allocation(length, lim.allocation, "tensor")
    if tdu.payload_length != length:
        raise ParserError(
            f"Tensor content is {tdu.payload_length} bytes; {tru} requires exactly {length}."
        )
    view = memoryview(tdu.data)[tdu.payload_offset : tdu.payload_offset + length]
    return tensor_value(Tensor(tru.element, tru.sizes or (), view))  # type: ignore[arg-type]


def _parse_typed(tdu: ParsedTdu, depth: int, lim: _Limits) -> Any:
    tru = tdu.metadata
    if isinstance(tru, TruTensor):
        return _parse_tensor(tdu, tru, lim)
    if isinstance(tru, TruRagged):
        # docs/tensor-ragged.md, "Validation of a value": one object, bounded by the allocation
        # limit and not by the collection limit; its offsets are not items.
        return parse_ragged_content(
            tru, tdu.data, tdu.payload_offset, tdu.payload_length, lim.allocation
        )
    if isinstance(tru, TruComposite):
        ident = tru.identifier
        if ident == TruIdentifier.TYPED_LIST:
            return _parse_typed_array(tdu, tru.sub_types[0], depth, lim)
        if ident == TruIdentifier.TYPED_MAP:
            return _parse_typed_map(tdu, tru.sub_types[0], tru.sub_types[1], depth, lim)
        if ident in TUPLE_IDENTIFIERS.values():
            return _parse_typed_tuple(tdu, tru.sub_types, depth, lim)
        raise ParserError(f"Unsupported typed value with TRU identifier 0x{ident:02x}.")
    if isinstance(tru, TruTypeDef):
        return _parse_defined(tdu, tru, depth, lim)
    raise ParserError("Unknown TRU.")


def _parse_defined(tdu: ParsedTdu, tru: TruTypeDef, depth: int, lim: _Limits) -> Any:
    # A well-known definition is built in: no registry is asked, and none is needed. The TRU
    # reader has already refused a RemoteType64 reference to one and an id it does not know.
    well_known = well_known_by_id(tru.type_id)
    if well_known is not None and not tru.remote:
        return _parse_record(tdu, well_known, depth, lim)
    if tru.remote:
        raise ParserError("Remote type definitions require a connection.")
    if lim.types is None:
        raise ParserError(
            f"TypeDef {tru.type_id} cannot be decoded without a TypeRegistry (types=...)."
        )
    definition = lim.types.by_id(tru.type_id)
    if definition.kind == TypeDefKind.ENUM:
        if tdu.payload_length != 1:
            raise ParserError("An enum value is a single constant index.")
        return definition.constant_value(tdu.data[tdu.payload_offset])
    if definition.kind != TypeDefKind.RECORD:
        raise NotImplementedError("Typed resource values need the resource layer.")
    return _parse_record(tdu, definition, depth, lim)


def _parse_record(
    tdu: ParsedTdu,
    definition: TypeDefinition,
    depth: int,
    lim: _Limits,
    on_head: HeadReader | None = None,
) -> Any:
    ensure_collection_count(len(definition.properties), lim.items)
    offset = tdu.payload_offset
    ends = offset + tdu.payload_length
    values: list[Any] = []
    previous: ParsedTdu | None = None
    # Rule 0 of docs/tensor-quantized.md, "Validation", goes by wire type: for a well-known
    # record, an integer field that arrived as anything but an integer is noted with the
    # record, and its ``validate`` reads the note. The parser itself refuses nothing.
    well_known = well_known_by_id(definition.id) is definition
    notes: list[tuple[str, WireFieldNote]] = []
    for at, prop in enumerate(definition.properties):
        current = _parse_child(tdu.data, offset, ends, lim)
        continued = current.identifier == Id.TYPE_CONTINUATION
        # A field of a record in a position that leases (docs/tensor-arguments.md) may be a
        # head, in its complete typed form only: it is read before a short form takes another's
        # type.
        head = try_read_head(current, True, lim.allocation) if on_head is not None else None
        if on_head is not None and head is not None:
            values.append(on_head(head, at))
        else:
            if current.identifier == Id.TYPE_CONTINUATION and previous is not None:
                _inherit(current, previous)
            elif current.identifier == Id.TYPE_OF_TARGET:
                if prop.value_type is None:
                    raise ParserError(
                        f"Property '{prop.name}' has no declared type for an implied value."
                    )
                _implied_typed(current, prop.value_type)
            values.append(_parse_tdu(current, depth + 1, lim))
            # A head is a tensor, which the value itself says; only a decoded field is noted.
            if well_known and arrived_outside_integer_declaration(
                prop.value_type, current.identifier, current.metadata
            ):
                arrived = (
                    None
                    if continued
                    else bytes(tdu.data[offset : offset + current.total_length])
                )
                notes.append((prop.name, WireFieldNote(values[-1], arrived)))
        offset += current.total_length
        previous = current
    if offset != ends:
        raise ParserError(f"Record '{definition.name}' has data after its last property.")
    instance = definition.create()
    for prop, value in zip(definition.properties, values, strict=True):
        definition.set_property(instance, prop.name, value)
    for name, note in notes:
        note_wire_field(instance, name, note)
    # The notes a receiver's check of a well-known record at any depth goes by
    # (docs/tensor-quantized.md, "A record inside another value"): that the message held one,
    # and the fields of the other records, which the check walks.
    if well_known:
        note_well_known_record()
    elif not isinstance(instance, list | tuple | dict):
        note_record_fields(type(instance), tuple(prop.name for prop in definition.properties))
    return instance


def _parse_typedef(tdu: ParsedTdu, depth: int, lim: _Limits) -> TypeDefInfo:
    end = tdu.payload_offset + tdu.payload_length
    inner = ParsedTdu.parse(tdu.data, tdu.payload_offset, end, lim.payload, lim.metadata_depth)
    if not inner.valid or inner.total_length != tdu.payload_length:
        raise ParserError("The TypeDef payload contains trailing or incomplete data.")
    return TypeDefInfo.from_map(_parse_tdu(inner, depth + 1, lim))


def _parse_tru(tdu: ParsedTdu, lim: _Limits) -> Tru:
    end = tdu.payload_offset + tdu.payload_length
    tru, size = Tru.parse(tdu.data, tdu.payload_offset, end, maximum_depth=lim.metadata_depth)
    if size != tdu.payload_length:
        raise ParserError("The TRU payload contains trailing or incomplete data.")
    return tru


def _parse_tdu(tdu: ParsedTdu, depth: int, lim: _Limits) -> Any:
    if depth > DEFAULT_MAXIMUM_VALUE_DEPTH:
        raise ParserLimitError("Value nesting is too deep.")
    cls = tdu.tdu_class
    if cls == TduClass.FIXED:
        parser = _FIXED.get(tdu.identifier)
        if parser is None:
            raise ParserError(f"Unsupported fixed TDU 0x{tdu.identifier:02x}.")
        return parser(tdu)
    if cls == TduClass.DYNAMIC:
        ident = tdu.identifier
        if ident == Id.RAW_DATA:
            return tdu.payload
        if ident == Id.STRING:
            return _utf8(tdu)
        if ident == Id.RESOURCE_LINK:
            return ResourceLink(_utf8(tdu))
        if ident in (Id.LIST, Id.RESOURCE_LIST, Id.RECORD_LIST, Id.MAP_LIST):
            return _parse_array(tdu, depth, lim)
        if ident == Id.MAP:
            flat = _parse_array(tdu, depth, lim)
            if len(flat) % 2:
                raise ParserError("Map has a key without a value.")
            try:
                return {flat[i]: flat[i + 1] for i in range(0, len(flat), 2)}
            except TypeError as error:
                raise ParserError("A map key is not hashable.") from error
        raise ParserError(f"Unsupported dynamic TDU 0x{ident:02x}.")
    if cls == TduClass.TYPED:
        if tdu.index == 0:
            return _parse_typed(tdu, depth, lim)
        if tdu.index == 1:
            return _parse_typedef(tdu, depth, lim)
        if tdu.index == 2:
            return _parse_tru(tdu, lim)
        raise ParserError(f"Unsupported typed TDU 0x{tdu.identifier:02x}.")
    raise ParserError("Unsupported TDU class.")


def parse_with_length(
    data: bytes | memoryview,
    offset: int = 0,
    *,
    maximum_payload_length: int = DEFAULT_MAXIMUM_PAYLOAD_LENGTH,
    maximum_collection_items: int = DEFAULT_MAXIMUM_COLLECTION_ITEMS,
    maximum_allocation_size: int = DEFAULT_MAXIMUM_ALLOCATION_SIZE,
    maximum_type_metadata_depth: int = DEFAULT_MAXIMUM_TYPE_METADATA_DEPTH,
    types: TypeRegistry | None = None,
) -> tuple[Any, int]:
    """Decode one value at ``offset``; returns ``(value, bytes_consumed)``. Registered records
    and enums need the ``types`` registry that registered them."""
    lim = _Limits(
        maximum_payload_length,
        maximum_collection_items,
        maximum_allocation_size,
        maximum_type_metadata_depth,
        types,
    )
    tdu = ParsedTdu.parse(data, offset, len(data), lim.payload, lim.metadata_depth)
    if not tdu.valid:
        raise ParserError("Incomplete value.")
    return _parse_tdu(tdu, 0, lim), tdu.total_length


def parse(
    data: bytes | memoryview,
    offset: int = 0,
    *,
    types: TypeRegistry | None = None,
    **limits: int,
) -> Any:
    """Decode one value at ``offset``."""
    return parse_with_length(data, offset, types=types, **limits)[0]


def _limits(types: TypeRegistry | None, limits: dict[str, int]) -> _Limits:
    return _Limits(
        limits.get("maximum_payload_length", DEFAULT_MAXIMUM_PAYLOAD_LENGTH),
        limits.get("maximum_collection_items", DEFAULT_MAXIMUM_COLLECTION_ITEMS),
        limits.get("maximum_allocation_size", DEFAULT_MAXIMUM_ALLOCATION_SIZE),
        limits.get("maximum_type_metadata_depth", DEFAULT_MAXIMUM_TYPE_METADATA_DEPTH),
        types,
    )


def parse_state_with_length(
    data: bytes | memoryview,
    offset: int = 0,
    *,
    types: TypeRegistry | None = None,
    **limits: int,
) -> tuple[Any, int]:
    """Decode the state of a property at ``offset``: any value, or a tensor or a ragged value
    without its elements, which is returned as a :class:`~esiur.data.TensorHead`. Returns
    ``(value, bytes_consumed)``. A head is read only as the value itself, never inside it."""
    lim = _limits(types, limits)
    tdu = ParsedTdu.parse(data, offset, len(data), lim.payload, lim.metadata_depth)
    if not tdu.valid:
        raise ParserError("Incomplete value.")
    head = try_read_head(tdu, True, lim.allocation)
    if head is not None:
        return head, tdu.total_length
    return _parse_tdu(tdu, 0, lim), tdu.total_length


#: What a reader does with a head it finds where a head may be: ``member`` is the field of the
#: record or the element of the tuple that holds it, or ``None`` when the head is the item
#: itself. What it returns stands in the decoded value where the head was.
HeadReader = Callable[[TensorHead, int | None], Any]


def _parse_leased_item(
    current: ParsedTdu,
    previous: ParsedTdu | None,
    depth: int,
    lim: _Limits,
    on_head: HeadReader,
) -> Any:
    """Decode one item where a leased value may be (docs/tensor-arguments.md, "Where a head is
    valid"): an argument of a call, or the value of a ``Leased`` reply. The item may be a head;
    a record or a tuple may hold heads as fields or elements, one level down and no deeper.
    Anything else, and everything inside, is decoded as :func:`_parse_tdu` decodes it, which
    never reads a head. A head is recognized only in its complete typed form, so ``current`` is
    looked at before a ``TypeContinuation`` takes the type of ``previous``."""
    head = try_read_head(current, True, lim.allocation)
    if head is not None:
        return on_head(head, None)
    if current.identifier == Id.TYPE_CONTINUATION and previous is not None:
        _inherit(current, previous)
    if current.tdu_class == TduClass.TYPED and current.identifier == Id.TYPED:
        tru = current.metadata
        if isinstance(tru, TruTypeDef) and not tru.remote:
            # A well-known record has its definition built in, so it is read here with or
            # without a registry (docs/tensor-quantized.md, "Heads and leases").
            definition = well_known_by_id(tru.type_id)
            if definition is None and lim.types is not None:
                definition = lim.types.by_id(tru.type_id)
            if definition is not None and definition.kind == TypeDefKind.RECORD:
                return _parse_record(current, definition, depth, lim, on_head)
        elif isinstance(tru, TruComposite) and tru.identifier in TUPLE_IDENTIFIERS.values():
            return _parse_typed_tuple(current, tru.sub_types, depth, lim, on_head)
    return _parse_tdu(current, depth, lim)


class UndecodableValue:
    """Stands for the value of a notification that this version cannot decode (a TDU or TRU
    identifier it does not know, and the like). ``error`` says why."""

    __slots__ = ("error",)

    def __init__(self, error: Exception) -> None:
        self.error = error

    def __repr__(self) -> str:
        return f"<undecodable value: {self.error}>"


def parse_notification(
    data: bytes | memoryview,
    offset: int = 0,
    *,
    value_index: int,
    allow_head: bool = False,
    allow_ragged: bool = False,
    types: TypeRegistry | None = None,
    **limits: int,
) -> Any:
    """Decode the list of values of a property or event notification, whose item
    ``value_index`` is the value.

    The items before the value are decoded as :func:`parse` decodes them. The value is first
    delimited and then decoded: one that cannot be decoded is returned as an
    :class:`UndecodableValue` instead of failing the whole notification, while a value that
    passes a parser limit still raises :class:`ParserLimitError`. With ``allow_head`` the value
    is the state of a property and may be a :class:`~esiur.data.TensorHead`; a ragged head too
    with ``allow_ragged``, which is true for a ``PropertyModified`` and false for a
    ``PropertyRegionModified``, whose value is a region (docs/tensor-ragged.md, "Heads"). Items
    after the
    value are additions this version does not know: they are not decoded and not returned.
    A value that is not a plain list is decoded as :func:`parse` decodes it."""
    lim = _limits(types, limits)
    tdu = ParsedTdu.parse(data, offset, len(data), lim.payload, lim.metadata_depth)
    if not tdu.valid:
        raise ParserError("Incomplete value.")
    if tdu.tdu_class != TduClass.DYNAMIC or tdu.identifier != Id.LIST:
        return _parse_tdu(tdu, 0, lim)

    items: list[Any] = []
    at = tdu.payload_offset
    ends = at + tdu.payload_length
    previous: ParsedTdu | None = None
    while at < ends and len(items) <= value_index:
        if len(items) < value_index:
            current = _parse_child(tdu.data, at, ends, lim)
            if current.identifier == Id.TYPE_CONTINUATION and previous is not None:
                _inherit(current, previous)
            items.append(_parse_tdu(current, 1, lim))
            at += current.total_length
            previous = current
            continue
        # The value: where it ends is known before anything in it is understood.
        measured = ParsedTdu.measure(tdu.data, at, ends, lim.payload)
        if not measured.valid:
            raise ParserError("Truncated value inside a collection.")
        try:
            current = _parse_child(tdu.data, at, ends, lim)
            # A head only in its complete typed form, as in _parse_array.
            head = try_read_head(current, allow_ragged, lim.allocation) if allow_head else None
            if current.identifier == Id.TYPE_CONTINUATION and previous is not None:
                _inherit(current, previous)
            items.append(head if head is not None else _parse_tdu(current, 1, lim))
        except ParserLimitError:
            raise
        except (ParserError, NotImplementedError) as error:
            items.append(UndecodableValue(error))
    return items


def parse_with_state(
    data: bytes | memoryview,
    offset: int = 0,
    *,
    state_index: int,
    allow_ragged: bool = True,
    types: TypeRegistry | None = None,
    **limits: int,
) -> Any:
    """Decode the list of values of a property notification, whose item ``state_index`` is the
    state of the property and may be a :class:`~esiur.data.TensorHead`; a ragged head only with
    ``allow_ragged``, which is false for the ``Value`` of a ``PropertyRegionModified``
    (docs/tensor-ragged.md, "Heads"). A value that is not a plain list is decoded as
    :func:`parse` decodes it."""
    lim = _limits(types, limits)
    tdu = ParsedTdu.parse(data, offset, len(data), lim.payload, lim.metadata_depth)
    if not tdu.valid:
        raise ParserError("Incomplete value.")
    if tdu.tdu_class == TduClass.DYNAMIC and tdu.identifier == Id.LIST:
        return _parse_array(tdu, 0, lim, state_index, allow_ragged)
    return _parse_tdu(tdu, 0, lim)
