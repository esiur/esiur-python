"""Type-Representation Units (port of esiur-ts ``Tru`` / C# ``Tru``).

A Tru says how a value's type maps onto the wire. It is one header byte,
``(0x80 if nullable) | identifier``. Identifiers below 0x40 are primitives. Identifiers
from 0x40 set bit 6, and bits 3-5 then give the number of sub-types that follow inline
(``TypedList`` = 1, ``TypedMap``/``Tuple2`` = 2, ... ``Tuple7`` = 7). A count of zero
means a TypeDef reference whose id follows, little-endian, in the width the identifier
names (``LocalType8`` ... ``RemoteType64``).

:class:`TruTypeDef` carries only the id; resolving it to a definition is the job of a
:class:`~esiur.data.typedef.TypeRegistry`.
"""

from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass

from .guard import (
    DEFAULT_MAXIMUM_TYPE_METADATA_DEPTH,
    ParserError,
    ensure_type_metadata_depth,
)
from .signature import name64, name_hash_source


class TruIdentifier(enum.IntEnum):
    VOID = 0x0
    DYNAMIC = 0x1
    BOOL = 0x2
    UINT8 = 0x3
    INT8 = 0x4
    CHAR = 0x5
    UINT16 = 0x6
    INT16 = 0x7
    UINT32 = 0x8
    INT32 = 0x9
    FLOAT32 = 0xA
    UINT64 = 0xB
    INT64 = 0xC
    FLOAT64 = 0xD
    DATETIME = 0xE
    UINT128 = 0xF
    INT128 = 0x10
    DECIMAL = 0x11
    STRING = 0x12
    RAW_DATA = 0x13
    RESOURCE = 0x14
    RECORD = 0x15
    LIST = 0x16
    MAP = 0x17
    #: IEEE-754 binary16. Valid only as the element type of a tensor.
    FLOAT16 = 0x18
    #: bfloat16, the upper half of an IEEE-754 binary32. Valid only as the element type of a
    #: tensor.
    BFLOAT16 = 0x19
    #: OCP E4M3 (PyTorch and ml_dtypes ``float8_e4m3fn``): bias 7, no infinities, NaN only at
    #: ``S.1111.111``. Valid only as the element type of a tensor.
    FLOAT8_E4M3 = 0x1A
    #: OCP E5M2 (``float8_e5m2``), the upper byte of an IEEE-754 binary16. Valid only as the
    #: element type of a tensor.
    FLOAT8_E5M2 = 0x1B

    LOCAL_TYPE8 = 0x40
    REMOTE_TYPE8 = 0x41
    LOCAL_TYPE16 = 0x42
    REMOTE_TYPE16 = 0x43
    LOCAL_TYPE32 = 0x44
    REMOTE_TYPE32 = 0x45
    LOCAL_TYPE64 = 0x46
    REMOTE_TYPE64 = 0x47

    TYPED_LIST = 0x48
    #: An element type and a shape; a composite with bytes after its sub-type.
    TENSOR = 0x49
    #: A ragged tensor (docs/tensor-ragged.md): an element type and a shape whose ragged
    #: dimensions are marked; like ``TENSOR``, a composite with bytes after its sub-type.
    RAGGED = 0x4A

    TUPLE2 = 0x50
    TYPED_MAP = 0x51
    TUPLE3 = 0x58
    TUPLE4 = 0x60
    TUPLE5 = 0x68
    TUPLE6 = 0x70
    TUPLE7 = 0x78


TUPLE_IDENTIFIERS = {
    2: TruIdentifier.TUPLE2,
    3: TruIdentifier.TUPLE3,
    4: TruIdentifier.TUPLE4,
    5: TruIdentifier.TUPLE5,
    6: TruIdentifier.TUPLE6,
    7: TruIdentifier.TUPLE7,
}

_TYPE_ID_WIDTH = {
    TruIdentifier.LOCAL_TYPE8: (1, False),
    TruIdentifier.REMOTE_TYPE8: (1, True),
    TruIdentifier.LOCAL_TYPE16: (2, False),
    TruIdentifier.REMOTE_TYPE16: (2, True),
    TruIdentifier.LOCAL_TYPE32: (4, False),
    TruIdentifier.REMOTE_TYPE32: (4, True),
    TruIdentifier.LOCAL_TYPE64: (8, False),
    TruIdentifier.REMOTE_TYPE64: (8, True),
}
_LOCAL_BY_WIDTH = {1: TruIdentifier.LOCAL_TYPE8, 2: TruIdentifier.LOCAL_TYPE16,
                   4: TruIdentifier.LOCAL_TYPE32, 8: TruIdentifier.LOCAL_TYPE64}
_REMOTE_BY_WIDTH = {1: TruIdentifier.REMOTE_TYPE8, 2: TruIdentifier.REMOTE_TYPE16,
                    4: TruIdentifier.REMOTE_TYPE32, 8: TruIdentifier.REMOTE_TYPE64}


def tuple_identifier(count: int) -> TruIdentifier:
    try:
        return TUPLE_IDENTIFIERS[count]
    except KeyError:
        raise ValueError("Tuples must have between 2 and 7 elements.") from None


class Tru:
    """Base of the Tru shapes. Instances are immutable and hashable."""

    __slots__ = ()

    identifier: int
    nullable: bool

    def compose(self) -> bytes:
        raise NotImplementedError

    def match(self, other: Tru) -> bool:
        """Same type, ignoring nullability."""
        raise NotImplementedError

    def to_nullable(self) -> Tru:
        return dataclasses.replace(self, nullable=True)  # type: ignore[type-var]

    @property
    def _header(self) -> int:
        return (0x80 if self.nullable else 0) | int(self.identifier)

    @classmethod
    def parse(
        cls,
        data: bytes | memoryview,
        offset: int = 0,
        ends: int | None = None,
        *,
        maximum_depth: int = DEFAULT_MAXIMUM_TYPE_METADATA_DEPTH,
    ) -> tuple[Tru, int]:
        """Parse a Tru at ``offset``; returns it and the number of bytes consumed."""
        limit = len(data) if ends is None else ends
        return _parse(data, offset, limit, 1, maximum_depth)


@dataclass(frozen=True, slots=True)
class TruPrimitive(Tru):
    identifier: int
    nullable: bool = False

    def compose(self) -> bytes:
        # A tensor writes its element byte itself, so this is only reached for an element-only
        # type used as a type of its own, which no parser accepts.
        if self.identifier in ELEMENT_ONLY_TYPES:
            raise ValueError(_outside_tensor(self.identifier))
        return bytes([self._header])

    def match(self, other: Tru) -> bool:
        return isinstance(other, TruPrimitive) and other.identifier == self.identifier

    def __str__(self) -> str:
        return _name(self.identifier) + ("?" if self.nullable else "")


#: Element types of a tensor: identifier -> (name, bytes per element).
TENSOR_ELEMENTS: dict[int, tuple[str, int]] = {
    TruIdentifier.BOOL: ("Bool", 1),
    TruIdentifier.UINT8: ("UInt8", 1),
    TruIdentifier.INT8: ("Int8", 1),
    TruIdentifier.UINT16: ("UInt16", 2),
    TruIdentifier.INT16: ("Int16", 2),
    TruIdentifier.UINT32: ("UInt32", 4),
    TruIdentifier.INT32: ("Int32", 4),
    TruIdentifier.FLOAT32: ("Float32", 4),
    TruIdentifier.UINT64: ("UInt64", 8),
    TruIdentifier.INT64: ("Int64", 8),
    TruIdentifier.FLOAT64: ("Float64", 8),
    TruIdentifier.FLOAT16: ("Float16", 2),
    TruIdentifier.BFLOAT16: ("BFloat16", 2),
    TruIdentifier.FLOAT8_E4M3: ("Float8E4M3", 1),
    TruIdentifier.FLOAT8_E5M2: ("Float8E5M2", 1),
}

#: Element types that exist only as the element of a tensor: no value of its own, no typed list,
#: map or tuple of them. The next tensor-only type is one more entry here.
ELEMENT_ONLY_TYPES = frozenset(
    {
        TruIdentifier.FLOAT16,
        TruIdentifier.BFLOAT16,
        TruIdentifier.FLOAT8_E4M3,
        TruIdentifier.FLOAT8_E5M2,
    }
)


def is_tensor_only(identifier: int) -> bool:
    """Whether ``identifier`` is valid only as the element type of a tensor (``Float16``,
    ``BFloat16`` and the two FP8 types)."""
    return identifier in ELEMENT_ONLY_TYPES

#: Highest rank a tensor can have.
MAXIMUM_TENSOR_RANK = 8
_ANY_RANK = 0xFF
_FREE_SIZE = 0xFFFF_FFFF


def tensor_element_size(identifier: int) -> int:
    """Bytes per element of a tensor element type, or 0 when ``identifier`` is not one."""
    found = TENSOR_ELEMENTS.get(identifier)
    return found[1] if found is not None else 0


def tensor_element_name(identifier: int) -> str:
    found = TENSOR_ELEMENTS.get(identifier)
    return found[0] if found is not None else _name(identifier)


@dataclass(frozen=True, slots=True)
class TruTensor(Tru):
    """The Tru of a tensor: an element type and a shape.

    ``sizes`` has one entry per dimension, ``None`` for a free size; ``sizes=None`` is a
    declaration that accepts any rank. The descriptor of a value has every size fixed."""

    element: int
    sizes: tuple[int | None, ...] | None = None
    nullable: bool = False

    def __post_init__(self) -> None:
        element = self.element
        if isinstance(element, Tru):
            if not isinstance(element, TruPrimitive):
                raise ValueError(f"{element} is not a tensor element type.")  # noqa: TRY004
            if element.nullable:
                raise ValueError("A tensor element type cannot be nullable.")
            element = element.identifier
        if tensor_element_size(element) == 0:
            raise ValueError(f"{_name(element)} is not a tensor element type.")
        object.__setattr__(self, "element", int(element))
        if self.sizes is not None:
            sizes = tuple(self.sizes)
            if len(sizes) > MAXIMUM_TENSOR_RANK:
                raise ValueError(
                    f"A tensor has at most {MAXIMUM_TENSOR_RANK} dimensions; received {len(sizes)}."
                )
            for size in sizes:
                if size is not None and (
                    isinstance(size, bool) or not isinstance(size, int) or not 0 <= size < _FREE_SIZE
                ):
                    raise ValueError(f"Invalid tensor size {size}.")
            object.__setattr__(self, "sizes", sizes)

    @property
    def identifier(self) -> int:  # type: ignore[override]
        return TruIdentifier.TENSOR

    @property
    def rank(self) -> int | None:
        """Number of dimensions, or ``None`` when the declaration accepts any rank."""
        return None if self.sizes is None else len(self.sizes)

    @property
    def element_size(self) -> int:
        return tensor_element_size(self.element)

    @property
    def is_fixed(self) -> bool:
        """True when the rank is known and no size is free, as in the descriptor of a value."""
        return self.sizes is not None and all(size is not None for size in self.sizes)

    @property
    def content_length(self) -> int:
        """Byte length of the elements of a value with this descriptor."""
        if self.sizes is None or not self.is_fixed:
            raise ValueError(f"{self} has a free size or rank and no content length.")
        total = self.element_size
        for size in self.sizes:
            assert size is not None
            total *= size
        return total

    def compose(self) -> bytes:
        if self.sizes is None:
            return bytes([self._header, self.element, _ANY_RANK])
        return bytes([self._header, self.element, len(self.sizes)]) + b"".join(
            (_FREE_SIZE if size is None else size).to_bytes(4, "little") for size in self.sizes
        )

    def match(self, other: Tru) -> bool:
        """Exact structural comparison: a free size equals only a free size. Whether a
        declaration admits a value is :meth:`accepts`."""
        return (
            isinstance(other, TruTensor)
            and other.element == self.element
            and other.sizes == self.sizes
        )

    def accepts(self, value: Tru) -> bool:
        """Whether this declaration accepts a value with the descriptor ``value``: equal
        element types, an equal rank or a free one, and every size equal or free."""
        if not isinstance(value, TruTensor) or value.element != self.element:
            return False
        if self.sizes is None:
            return True
        if value.sizes is None or len(value.sizes) != len(self.sizes):
            return False
        return all(
            mine is None or mine == theirs
            for mine, theirs in zip(self.sizes, value.sizes, strict=True)
        )

    def __str__(self) -> str:
        shape = (
            ""
            if self.sizes is None
            else "[" + ",".join("*" if size is None else str(size) for size in self.sizes) + "]"
        )
        return f"Tensor<{tensor_element_name(self.element)}>{shape}" + ("?" if self.nullable else "")


#: The marker of a ragged dimension, in a declaration and in the shape of a value alike
#: (docs/tensor-ragged.md). ``None`` is a free size, in a declaration only.
RAGGED = "~"
#: Wire value of a ragged dimension; fixed sizes of a ragged descriptor go up to ``0xFFFFFFFD``.
_RAGGED_SIZE = 0xFFFF_FFFE
#: Lowest rank a ragged tensor can have: the rows and one ragged dimension.
MINIMUM_RAGGED_RANK = 2


@dataclass(frozen=True, slots=True)
class TruRagged(Tru):
    """The Tru of a ragged tensor (docs/tensor-ragged.md, "Type descriptor"): an element type
    and a shape whose ragged dimensions have no size.

    ``sizes`` has one entry per dimension: a size, :data:`RAGGED` (``"~"``) for a ragged
    dimension, or ``None`` for a free size; ``sizes=None`` is a declaration that accepts any
    rank. Dimension 0 is never ragged, and at least one dimension is. The descriptor of a value
    has every size fixed or ragged."""

    element: int
    sizes: tuple[int | str | None, ...] | None = None
    nullable: bool = False

    def __post_init__(self) -> None:
        element = self.element
        if isinstance(element, Tru):
            if not isinstance(element, TruPrimitive):
                raise ValueError(f"{element} is not a tensor element type.")  # noqa: TRY004
            if element.nullable:
                raise ValueError("A tensor element type cannot be nullable.")
            element = element.identifier
        if tensor_element_size(element) == 0:
            raise ValueError(f"{_name(element)} is not a tensor element type.")
        object.__setattr__(self, "element", int(element))
        if self.sizes is None:
            return
        sizes = tuple(self.sizes)
        if not MINIMUM_RAGGED_RANK <= len(sizes) <= MAXIMUM_TENSOR_RANK:
            raise ValueError(f"Ragged tensor rank {len(sizes)} is outside 2 to 8.")
        for size in sizes:
            if size is None or size == RAGGED:
                continue
            if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size < _RAGGED_SIZE:
                raise ValueError(f"Invalid ragged tensor size {size!r}.")
        if sizes[0] == RAGGED:
            raise ValueError("Dimension 0 of a ragged tensor cannot be ragged.")
        if RAGGED not in sizes:
            raise ValueError("A ragged tensor has at least one ragged dimension.")
        object.__setattr__(self, "sizes", sizes)

    @property
    def identifier(self) -> int:  # type: ignore[override]
        return TruIdentifier.RAGGED

    @property
    def rank(self) -> int | None:
        """Number of dimensions, or ``None`` when the declaration accepts any rank."""
        return None if self.sizes is None else len(self.sizes)

    @property
    def element_size(self) -> int:
        return tensor_element_size(self.element)

    @property
    def is_fixed(self) -> bool:
        """True when the rank is known and every size is fixed or ragged, as in the descriptor
        of a value."""
        return self.sizes is not None and all(size is not None for size in self.sizes)

    @property
    def ragged_dimensions(self) -> tuple[int, ...]:
        """The ragged dimensions, in order."""
        return tuple(i for i, size in enumerate(self.sizes or ()) if size == RAGGED)

    def compose(self) -> bytes:
        if self.sizes is None:
            return bytes([self._header, self.element, _ANY_RANK])
        return bytes([self._header, self.element, len(self.sizes)]) + b"".join(
            (
                _FREE_SIZE if size is None else _RAGGED_SIZE if size == RAGGED else int(size)
            ).to_bytes(4, "little")
            for size in self.sizes
        )

    def match(self, other: Tru) -> bool:
        """Exact structural comparison: a ragged dimension equals only a ragged one and a free
        size only a free one. Whether a declaration admits a value is :meth:`accepts`."""
        return (
            isinstance(other, TruRagged)
            and other.element == self.element
            and other.sizes == self.sizes
        )

    def accepts(self, value: Tru) -> bool:
        """Whether this declaration accepts a value with the descriptor ``value``: equal element
        types, a free or equal rank, every dimension ragged in both or in neither, and every
        declared size free or equal to the value's. A ragged declaration accepts no tensor."""
        if not isinstance(value, TruRagged) or value.element != self.element:
            return False
        if self.sizes is None:
            return True
        if value.sizes is None or len(value.sizes) != len(self.sizes):
            return False
        for mine, theirs in zip(self.sizes, value.sizes, strict=True):
            if (mine == RAGGED) != (theirs == RAGGED):
                return False
            if mine is not None and mine != theirs:
                return False
        return True

    def __str__(self) -> str:
        shape = (
            ""
            if self.sizes is None
            else "[" + ",".join("*" if size is None else str(size) for size in self.sizes) + "]"
        )
        suffix = "?" if self.nullable else ""
        return f"Ragged<{tensor_element_name(self.element)}>{shape}{suffix}"


def can_use_type_of_target(declared: Tru, value: Tru) -> bool:
    """Whether a container may leave out a value's descriptor and write it as ``TypeOfTarget``.

    For every type but a tensor the declared descriptor is the whole type. A tensor's shape
    lives in the value's descriptor, so the declaration can stand in for it only when it has
    every size fixed and equals the value's. The same holds for a ragged tensor, whose ragged
    dimensions are ragged in both; its offsets are in its content (docs/tensor-ragged.md,
    "Inside other values")."""
    if isinstance(declared, TruTensor) or isinstance(value, TruTensor):
        return isinstance(declared, TruTensor) and declared.is_fixed and declared.match(value)
    if isinstance(declared, TruRagged) or isinstance(value, TruRagged):
        return isinstance(declared, TruRagged) and declared.is_fixed and declared.match(value)
    return declared.match(value)


@dataclass(frozen=True, slots=True)
class TruComposite(Tru):
    """A typed list, map or tuple, carrying its element types inline."""

    identifier: int
    sub_types: tuple[Tru, ...]
    nullable: bool = False

    def compose(self) -> bytes:
        return bytes([self._header]) + b"".join(sub.compose() for sub in self.sub_types)

    def match(self, other: Tru) -> bool:
        return (
            isinstance(other, TruComposite)
            and other.identifier == self.identifier
            and len(other.sub_types) == len(self.sub_types)
            and all(a.match(b) for a, b in zip(self.sub_types, other.sub_types, strict=True))
        )

    def __str__(self) -> str:
        inner = ",".join(str(sub) for sub in self.sub_types)
        return f"{_name(self.identifier)}<{inner}>" + ("?" if self.nullable else "")


@dataclass(frozen=True, slots=True)
class TruTypeDef(Tru):
    """A reference to a registered record, enum or resource type, by id."""

    type_id: int
    nullable: bool = False
    remote: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.type_id < (1 << 64):
            raise OverflowError("TypeDef id must fit in 64 bits.")

    @property
    def identifier(self) -> int:  # type: ignore[override]
        width = next(w for w in (1, 2, 4, 8) if self.type_id < (1 << (8 * w)))
        # A well-known definition is always LocalType64: its id means the same to every peer
        # (docs/tensor-quantized.md, "Well-known definitions").
        remote = self.remote and not is_well_known_id(self.type_id)
        return (_REMOTE_BY_WIDTH if remote else _LOCAL_BY_WIDTH)[width]

    def compose(self) -> bytes:
        name_of = name_hash_source()
        if name_of is not None:
            # Signature mode: the hash of the referenced name, written with the widest
            # identifier, so the result never depends on a TypeDef id or its width. A
            # well-known definition is named by the built-in table, whatever ``name_of`` knows.
            header = (0x80 if self.nullable else 0) | TruIdentifier.LOCAL_TYPE64
            name = _well_known_name(self.type_id) or name_of(self.type_id)
            return bytes([header]) + name64(name).to_bytes(8, "little")
        ident = self.identifier
        width = _TYPE_ID_WIDTH[TruIdentifier(ident)][0]
        return bytes([self._header]) + self.type_id.to_bytes(width, "little")

    def match(self, other: Tru) -> bool:
        return isinstance(other, TruTypeDef) and other.type_id == self.type_id

    def __str__(self) -> str:
        name = _well_known_name(self.type_id)
        if name is not None:
            return name + ("?" if self.nullable else "")
        return f"{'remote:' if self.remote else ''}type#{self.type_id}" + (
            "?" if self.nullable else ""
        )


#: The first TypeDef id of the range reserved for well-known definitions
#: (docs/tensor-quantized.md, "Well-known definitions"); the range runs to 2**64 - 1.
WELL_KNOWN_TYPEDEF_FIRST = 0xFFFF_FFFF_FFFF_FF00


def is_well_known_id(type_id: int) -> bool:
    """Whether a TypeDef id is in the range reserved for well-known definitions."""
    return WELL_KNOWN_TYPEDEF_FIRST <= type_id < (1 << 64)


def _well_known_name(type_id: int) -> str | None:
    """The name of the built-in definition with this id, or ``None``."""
    if not is_well_known_id(type_id):
        return None
    # Imported here: the table is built from Trus, so it cannot be imported by this module.
    from .wellknown import well_known_by_id

    definition = well_known_by_id(type_id)
    return None if definition is None else definition.name


def _check_well_known_reference(type_id: int, remote: bool) -> None:
    """A reference to an id in the reserved range is ``LocalType64`` to a built-in definition;
    anything else is a parse error."""
    if not is_well_known_id(type_id):
        return
    if remote:
        raise ParserError(f"TypeDef {type_id} is well-known and is referenced as LocalType64.")
    if _well_known_name(type_id) is None:
        raise ParserError(f"TypeDef {type_id} is reserved and not known here.")


def _outside_tensor(identifier: int) -> str:
    """``Float16 is valid only as the element type of a tensor.``, for an element-only type."""
    return f"{tensor_element_name(identifier)} is valid only as the element type of a tensor."


def _parse_tensor(
    data: bytes | memoryview, start: int, ends: int, nullable: bool, depth: int, maximum_depth: int
) -> tuple[Tru, int]:
    # The element is a sub-type, one level below the tensor.
    ensure_type_metadata_depth(depth + 1, maximum_depth)
    if ends - start < 3:
        raise ParserError("Truncated tensor type descriptor.")
    element = data[start + 1]
    if element & 0x80:
        raise ParserError("A tensor element type cannot be nullable.")
    if tensor_element_size(element) == 0:
        raise ParserError(f"TRU 0x{element:x} is not a tensor element type.")
    rank = data[start + 2]
    if rank == _ANY_RANK:
        return TruTensor(element, None, nullable), 3
    if rank > MAXIMUM_TENSOR_RANK:
        raise ParserError(f"Tensor rank {rank} exceeds the maximum of {MAXIMUM_TENSOR_RANK}.")
    if ends - (start + 3) < rank * 4:
        raise ParserError("Truncated tensor type descriptor.")
    sizes: list[int | None] = []
    for i in range(rank):
        at = start + 3 + i * 4
        size = int.from_bytes(data[at : at + 4], "little")
        sizes.append(None if size == _FREE_SIZE else size)
    return TruTensor(element, tuple(sizes), nullable), 3 + rank * 4


def _parse_ragged(
    data: bytes | memoryview, start: int, ends: int, nullable: bool, depth: int, maximum_depth: int
) -> tuple[Tru, int]:
    """A ragged tensor Tru whose header is at ``start``, with the checks of
    docs/tensor-ragged.md ("Type descriptor") in their order."""
    # The element is a sub-type, one level below the ragged tensor.
    ensure_type_metadata_depth(depth + 1, maximum_depth)
    # 1. The header, the element and the rank.
    if ends - start < 3:
        raise ParserError("Truncated ragged tensor type descriptor.")
    # 2 and 3: the checks of the tensor parser, with its messages.
    element = data[start + 1]
    if element & 0x80:
        raise ParserError("A tensor element type cannot be nullable.")
    if tensor_element_size(element) == 0:
        raise ParserError(f"TRU 0x{element:x} is not a tensor element type.")
    # 4. Any rank: complete, no size follows.
    rank = data[start + 2]
    if rank == _ANY_RANK:
        return TruRagged(element, None, nullable), 3
    # 5. A rank outside 2 to 8.
    if not MINIMUM_RAGGED_RANK <= rank <= MAXIMUM_TENSOR_RANK:
        raise ParserError(f"Ragged tensor rank {rank} is outside 2 to 8.")
    # 6. The sizes.
    if ends - (start + 3) < rank * 4:
        raise ParserError("Truncated ragged tensor type descriptor.")
    sizes: list[int | str | None] = []
    for i in range(rank):
        at = start + 3 + i * 4
        size = int.from_bytes(data[at : at + 4], "little")
        sizes.append(None if size == _FREE_SIZE else RAGGED if size == _RAGGED_SIZE else size)
    # 7 and 8: the structure.
    if sizes[0] == RAGGED:
        raise ParserError("Dimension 0 of a ragged tensor cannot be ragged.")
    if RAGGED not in sizes:
        raise ParserError("A ragged tensor has at least one ragged dimension.")
    return TruRagged(element, tuple(sizes), nullable), 3 + rank * 4


def _name(identifier: int) -> str:
    if identifier in ELEMENT_ONLY_TYPES:
        return TENSOR_ELEMENTS[identifier][0]
    try:
        return TruIdentifier(identifier).name.title().replace("_", "")
    except ValueError:
        return f"0x{identifier:02x}"


def _parse(
    data: bytes | memoryview, offset: int, ends: int, depth: int, maximum_depth: int
) -> tuple[Tru, int]:
    ensure_type_metadata_depth(depth, maximum_depth)
    if offset >= ends:
        raise ParserError("Truncated TRU.")
    start = offset
    header = data[offset]
    offset += 1
    nullable = bool(header & 0x80)
    identifier = header & 0x7F

    if not header & 0x40:
        if identifier in ELEMENT_ONLY_TYPES:
            raise ParserError(_outside_tensor(identifier))
        return TruPrimitive(identifier, nullable), 1

    # A tensor has bytes after its sub-type, so it is read before the general composite rule.
    if identifier == TruIdentifier.TENSOR:
        return _parse_tensor(data, start, ends, nullable, depth, maximum_depth)
    if identifier == TruIdentifier.RAGGED:
        return _parse_ragged(data, start, ends, nullable, depth, maximum_depth)

    sub_count = (header >> 3) & 0x7
    if sub_count == 0:
        try:
            width, remote = _TYPE_ID_WIDTH[TruIdentifier(identifier)]
        except (ValueError, KeyError):
            raise ParserError(f"Invalid TRU TypeDef identifier 0x{identifier:02x}.") from None
        if ends - offset < width:
            raise ParserError("Truncated TRU TypeDef id.")
        type_id = int.from_bytes(data[offset : offset + width], "little")
        # The reserved range is resolved before any registry or fetch is asked.
        _check_well_known_reference(type_id, remote)
        return TruTypeDef(type_id, nullable, remote), 1 + width

    subs: list[Tru] = []
    for _ in range(sub_count):
        sub, size = _parse(data, offset, ends, depth + 1, maximum_depth)
        subs.append(sub)
        offset += size
    return TruComposite(identifier, tuple(subs), nullable), offset - start
