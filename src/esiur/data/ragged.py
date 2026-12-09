"""Ragged tensors (esiur-dotnet ``docs/tensor-ragged.md``; port of esiur-ts ``RaggedTensor``).

A batch of rows of different length as one value: the elements of every row concatenated in
row-major order (the *values tensor*) and, for each ragged dimension, a list of offsets. This is
the layout of Arrow's list arrays, TensorFlow's ``RaggedTensor`` and ``torch.nested`` (jagged)::

    batch = RaggedTensor.from_rows([numpy.array([101, 7592, 102]), numpy.array([101, 102])])
    str(batch)            # 'Ragged<Int64>[2,~]'
    batch.offsets         # (array([0, 3, 5], dtype=uint32),)
    batch.rows()          # [array([101, 7592, 102]), array([101, 102])], views of values

On the wire it is a ``Typed`` TDU whose descriptor is its :class:`~esiur.data.TruRagged`
(TRU ``0x4A``), followed by the offsets of each ragged dimension, outermost first, and then the
elements, little-endian with no padding.

A received ragged value is a :class:`RaggedTensor` whatever the NumPy mapping. With NumPy its
``offsets`` are read-only ``ndarray`` of ``<u4`` and its ``values`` the ``ndarray`` a tensor would
be, both views over the packet; without NumPy they are :class:`~esiur.data.Tensor`. Nothing is
copied on receipt.
"""

from __future__ import annotations

import importlib
import operator
import struct
import sys
from collections.abc import Sequence
from typing import Any

from . import tensor as _tensors
from .guard import ParserError, ensure_allocation
from .tdu import ParsedTdu, TduClass, TduIdentifier, framed_header
from .tensor import (
    _ML_DTYPES,
    Tensor,
    TensorRegion,
    _ml_dtypes,
    _numpy,
    as_tensor,
    describe_missing_region,
    region_fits,
)
from .tru import (
    RAGGED,
    Tru,
    TruIdentifier,
    TruRagged,
    TruTensor,
    tensor_element_name,
    tensor_element_size,
)

#: The largest value an unsigned 64-bit count holds; every count here saturates at it.
SATURATED = (1 << 64) - 1
#: The largest offset: ``0xFFFFFFFF`` would be the free size as the first size of the values
#: tensor.
LARGEST_OFFSET = 0xFFFF_FFFE

_NOT_A_STORED_RAGGED_TENSOR = "The bytes are not a stored ragged tensor."
_NUMPY_NEEDED = "RaggedTensor.{} needs NumPy (pip install esiur[numpy])."


def _saturate(value: int) -> int:
    return min(SATURATED, value)


def _entries(data: memoryview) -> Sequence[int]:
    """The ``UInt32`` entries of little-endian bytes, without a copy on a little-endian host."""
    if sys.byteorder == "little" and struct.calcsize("I") == 4:
        return data.cast("B").cast("I")
    return struct.unpack(f"<{len(data) // 4}I", data)


def _check_offsets(dimension: int, data: memoryview, entries: int, error: type[Exception]) -> int:
    """Check one offset list by rule 3 of "Validation of a value", after its count: it starts
    at 0, never decreases and stays at or below ``0xFFFFFFFE``, entry by entry. Returns the last
    offset."""
    numpy = _numpy()
    if numpy is not None:
        offsets = numpy.frombuffer(data, dtype="<u4", count=entries)
        first = int(offsets[0])
        if first != 0:
            raise error(f"Offsets of dimension {dimension} start at {first}, not 0.")
        if entries > 1:
            # Not numpy.diff, which wraps on <u4.
            bad = (offsets[1:] < offsets[:-1]) | (offsets[1:] > LARGEST_OFFSET)
            if bad.any():
                entry = int(bad.argmax()) + 1
                _refuse_entry(dimension, entry, int(offsets[entry]), int(offsets[entry - 1]), error)
        return int(offsets[-1])
    values = _entries(data[: entries * 4])
    first = values[0]
    if first != 0:
        raise error(f"Offsets of dimension {dimension} start at {first}, not 0.")
    previous = 0
    for entry in range(1, entries):
        offset = values[entry]
        if offset < previous or offset > LARGEST_OFFSET:
            _refuse_entry(dimension, entry, offset, previous, error)
        previous = offset
    return previous


def _refuse_entry(
    dimension: int, entry: int, offset: int, previous: int, error: type[Exception]
) -> None:
    if offset < previous:
        raise error(
            f"Offsets of dimension {dimension} decrease at entry {entry}: {offset} after "
            f"{previous}."
        )
    raise error(
        f"Offsets of dimension {dimension} reach {offset} at entry {entry}; an offset is at most "
        f"{LARGEST_OFFSET}."
    )


def _values_tail(descriptor: TruRagged) -> tuple[int, ...]:
    """The sizes of the values tensor after its first: those after the last ragged dimension."""
    sizes = descriptor.sizes or ()
    last = max(descriptor.ragged_dimensions)
    return tuple(int(size) for size in sizes[last + 1 :])  # type: ignore[arg-type]


def _read_offset_lists(
    descriptor: TruRagged, data: memoryview, length: int
) -> tuple[list[tuple[int, int]], int, int, tuple[int, ...]]:
    """Read the offsets of a ragged content by rule 3 (their count, then entry by entry): where
    each list lies and its entries, the bytes they take, the element count (saturated) and the
    shape of the values tensor."""
    lists: list[tuple[int, int]] = []
    position = 0
    count = 1
    values_first = 0
    for dimension, size in enumerate(descriptor.sizes or ()):
        if size != RAGGED:
            count = _saturate(count * int(size))  # type: ignore[arg-type]
            continue
        needed = _saturate(count + 1)
        fit = (length - position) // 4
        if needed > fit:
            raise ParserError(
                f"{descriptor} needs {needed} offsets for dimension {dimension}; {fit} fit in "
                "the rest of the content."
            )
        last = _check_offsets(
            dimension, data[position : position + needed * 4], needed, ParserError
        )
        lists.append((position, needed))
        position += needed * 4
        count = last
        values_first = last
    return lists, position, count, (values_first, *_values_tail(descriptor))


def _read_layout(
    descriptor: TruRagged, data: memoryview, length: int, maximum_allocation_size: int
) -> tuple[list[tuple[int, int]], int, tuple[int, ...]]:
    """The checks of "Validation of a value" in their order, rule 2 being the allocation limit."""
    # 1. A fixed rank and every size fixed or ragged.
    if not descriptor.is_fixed:
        raise ParserError(
            "A ragged tensor value needs a descriptor with a fixed rank and fixed sizes; "
            f"received {descriptor}."
        )
    # 2. The content length, before anything is read or allocated.
    ensure_allocation(length, maximum_allocation_size, "ragged tensor")
    lists, position, elements, values_shape = _read_offset_lists(descriptor, data, length)
    # 4. The offsets and nothing else, with elements to come: a head outside a head position.
    if position == length and elements > 0:
        raise ParserError(
            f"{descriptor} has {elements} elements; only its offsets follow the descriptor."
        )
    # 5. The rest is the elements, exactly.
    required = _saturate(position + _saturate(elements * descriptor.element_size))
    if length != required:
        raise ParserError(
            f"{descriptor} with these offsets requires {required} content bytes; {length} follow "
            "the descriptor."
        )
    return lists, position, values_shape


def parse_ragged_content(
    descriptor: TruRagged, data: bytes | memoryview, start: int, length: int,
    maximum_allocation_size: int,
) -> RaggedTensor:
    """Decode the content of a ragged TDU, by the checks of "Validation of a value" in their
    order. The offsets and the values are views over ``data``; under
    :func:`~esiur.data.set_writable_tensors` the content is copied once first."""
    content = memoryview(data)[start : start + length]
    lists, position, values_shape = _read_layout(
        descriptor, content, length, maximum_allocation_size
    )
    if _tensors._writable_tensors and content.readonly:
        content = memoryview(bytearray(content))
    offsets = tuple(
        Tensor(TruIdentifier.UINT32, (entries,), content[at : at + entries * 4])
        for at, entries in lists
    )
    values = Tensor(descriptor.element, values_shape, content[position:])
    return RaggedTensor._trusted(descriptor, offsets, values)


def read_ragged_head(
    descriptor: TruRagged, data: bytes | memoryview, start: int, length: int
) -> RaggedHead | None:
    """The content of a TDU as a ragged head (docs/tensor-ragged.md, "Heads"): a fixed ragged
    descriptor whose content is its offsets and nothing else, valid by rules 1 to 3, and whose
    element count is above 0. ``None`` when it is not a head, which the value parser then reads
    or refuses. The offsets are copied."""
    if not descriptor.is_fixed:
        return None
    content = memoryview(data)[start : start + length]
    try:
        lists, position, elements, _ = _read_offset_lists(descriptor, content, length)
    except ParserError:
        return None
    if position != length or elements == 0:
        return None
    copied = bytes(content)
    offsets = tuple(
        Tensor(TruIdentifier.UINT32, (entries,), memoryview(copied)[at : at + entries * 4])
        for at, entries in lists
    )
    return RaggedHead(descriptor, offsets)


# ---- the parts of a value ------------------------------------------------------------------


def _offset_list(value: Any) -> Tensor:
    """One offset list as a ``Tensor<UInt32>`` of rank 1: a tensor of that type is kept, a
    sequence of integers (NumPy integers among them) or an integer ``ndarray`` is copied."""
    if isinstance(value, Tensor) and value.element == TruIdentifier.UINT32 and value.rank == 1:
        return value
    tensor = as_tensor(value) if not isinstance(value, list | tuple | range) else None
    items = tensor.values() if tensor is not None else list(value)
    for position, item in enumerate(items):
        offset: int | None = None
        if not isinstance(item, bool):
            try:
                offset = operator.index(item)
            except TypeError:
                offset = None
        if offset is None or not 0 <= offset <= 0xFFFF_FFFF:
            raise ValueError(f"The offset {item!r} is not an unsigned 32-bit integer.")
        items[position] = offset
    return Tensor(TruIdentifier.UINT32, (len(items),), struct.pack(f"<{len(items)}I", *items))


def _check_parts(descriptor: TruRagged, lists: Sequence[Tensor]) -> tuple[int, ...]:
    """Check offset lists against a fixed descriptor by the counting rule of "Value" and rule 3:
    one list per ragged dimension, each of the count before it plus one entries, starting at 0,
    never decreasing, at most ``0xFFFFFFFE``. Returns the shape of the values tensor."""
    ragged = descriptor.ragged_dimensions
    if len(lists) != len(ragged):
        raise ValueError(
            f"{descriptor} has {len(ragged)} ragged dimensions; {len(lists)} offset lists are "
            "given."
        )
    count = 1
    at = 0
    first = 0
    for dimension, size in enumerate(descriptor.sizes or ()):
        if size != RAGGED:
            count *= int(size)  # type: ignore[arg-type]
            continue
        offsets = lists[at]
        at += 1
        if len(offsets.data) // 4 != count + 1:
            raise ValueError(
                f"{descriptor} needs {count + 1} offsets for dimension {dimension}; "
                f"{len(offsets.data) // 4} are given."
            )
        count = _check_offsets(dimension, offsets.data, count + 1, ValueError)
        first = count
    return (first, *_values_tail(descriptor))


def _mapped(tensor: Tensor) -> Any:
    """A tensor as a decoded one is handed to the application (see ``tensor_value``), without
    the copy of :func:`~esiur.data.set_writable_tensors`, which the parser has made already."""
    if _tensors._numpy_mapping is False or _numpy() is None:
        return tensor
    if tensor.element in _ML_DTYPES.values() and _ml_dtypes() is None:
        return tensor
    return tensor.to_numpy()


def _mapped_offsets(offsets: Tensor) -> Any:
    """An offset list as the application sees it: a read-only ``ndarray`` of ``<u4`` under the
    NumPy mapping, the ``Tensor<UInt32>`` otherwise."""
    if _tensors._numpy_mapping is False or _numpy() is None:
        return offsets
    array = offsets.to_numpy()
    if array.flags.writeable:
        array = array.view()
        array.flags.writeable = False
    return array


def _list_bytes(lists: Sequence[Tensor]) -> bytes:
    return b"".join(bytes(offsets.data) for offsets in lists)


def _element_of(element: int | Tru) -> int:
    identifier = element.identifier if isinstance(element, Tru) else int(element)
    if tensor_element_size(identifier) == 0:
        raise ValueError(f"{tensor_element_name(identifier)} is not a tensor element type.")
    return identifier


class RaggedHead:
    """What the head of a ragged value carries besides its values tensor (docs/tensor-ragged.md,
    "Heads"): the ragged descriptor, every size fixed or ragged, and the offsets, which travel
    with the head. The elements are read as regions of the values tensor."""

    __slots__ = ("_lists", "descriptor", "offsets")

    def __init__(self, descriptor: TruRagged, offsets: Sequence[Tensor]) -> None:
        #: The descriptor of the ragged value.
        self.descriptor = descriptor
        self._lists = tuple(offsets)
        #: One offset list per ragged dimension, outermost first, of the type of
        #: :attr:`RaggedTensor.offsets`.
        self.offsets: tuple[Any, ...] = tuple(_mapped_offsets(o) for o in self._lists)

    @property
    def content_length(self) -> int:
        """The content length of the head as it travels: the bytes of its offsets."""
        return sum(len(offsets.data) for offsets in self._lists)

    def content_bytes(self) -> bytes:
        """The offsets as they travel: every list, outermost first, little-endian."""
        return _list_bytes(self._lists)

    def offset_values(self, dimension: int) -> Sequence[int]:
        """The entries of offset list ``dimension`` (0 for the outermost ragged dimension)."""
        return _entries(self._lists[dimension].data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RaggedHead):
            return NotImplemented
        return self.descriptor == other.descriptor and self.content_bytes() == other.content_bytes()

    def __hash__(self) -> int:
        return hash((self.descriptor, self.content_bytes()))

    def __repr__(self) -> str:
        return f"<ragged head {self.descriptor}>"


class RaggedListError(ValueError):
    """A list refused by rule 2r of docs/tensor-ragged.md ("Casting"). The message is the
    reason alone, the same in every library: ``item [1] is not a list``."""


class RaggedTensor:
    """A ragged tensor (docs/tensor-ragged.md): a batch of rows of different length as one
    value.

    ``shape`` has a size for each uniform dimension and :data:`~esiur.data.typed.RAGGED`
    (``"~"``) for each ragged one; dimension 0, the row count, is never ragged. ``values`` holds
    the elements of all rows in row-major order: its first size is the number of items at the
    last ragged dimension and its other sizes are the dimensions after it. Each ragged dimension
    ``d`` has an offset list in ``offsets``: item ``i`` of the dimension before it holds the
    entries ``offsets[i]`` to ``offsets[i + 1]`` of ``d``.

    ``offsets`` is a tuple of read-only ``ndarray`` of ``<u4`` and ``values`` the ``ndarray`` a
    tensor would be (``ml_dtypes`` for ``BFloat16`` and FP8), under the NumPy mapping; without
    it they are :class:`~esiur.data.Tensor`. :attr:`values_tensor` is the values tensor as a
    :class:`~esiur.data.Tensor` in either case."""

    __slots__ = ("_lists", "_values", "element", "offsets", "shape", "values")

    element: int
    shape: tuple[int | str, ...]
    offsets: tuple[Any, ...]
    values: Any

    def __init__(
        self,
        element: int | Tru,
        shape: Sequence[int | str],
        offsets: Sequence[Any],
        values: Any,
    ) -> None:
        """``element`` the element type, ``shape`` 2 to 8 sizes with ``"~"`` for a ragged
        dimension (never dimension 0), ``offsets`` one list per ragged dimension, outermost
        first (a sequence of integers, an integer ``ndarray`` or a ``Tensor<UInt32>``), and
        ``values`` the elements as a tensor of the shape the offsets give (a
        :class:`~esiur.data.Tensor` or an ``ndarray``, which is not copied when it is
        C-contiguous and little-endian). Raises ``ValueError`` when the parts do not make a
        ragged tensor."""
        descriptor = TruRagged(element, tuple(shape))  # type: ignore[arg-type]
        if not descriptor.is_fixed:
            raise ValueError("The shape of a ragged tensor value cannot have a free size.")
        lists = tuple(_offset_list(offsets_) for offsets_ in offsets)
        values_shape = _check_parts(descriptor, lists)
        tensor = as_tensor(values)
        if tensor is None:
            raise TypeError("The values of a ragged tensor are a tensor.")
        expected = TruTensor(descriptor.element, values_shape)
        if tensor.descriptor != expected:
            raise ValueError(
                f"{descriptor} with these offsets has the values {expected}; received "
                f"{tensor.descriptor}."
            )
        self._set(descriptor, lists, tensor)

    def _set(self, descriptor: TruRagged, lists: tuple[Tensor, ...], values: Tensor) -> None:
        self.element = descriptor.element
        self.shape = tuple(descriptor.sizes or ())  # type: ignore[arg-type]
        self._lists = lists
        self._values = values
        self.offsets = tuple(_mapped_offsets(offsets) for offsets in lists)
        self.values = _mapped(values)

    @classmethod
    def _trusted(
        cls, descriptor: TruRagged, lists: tuple[Tensor, ...], values: Tensor
    ) -> RaggedTensor:
        """A value whose parts have been checked already."""
        value = cls.__new__(cls)
        value._set(descriptor, lists, values)
        return value

    @classmethod
    def from_bytes(
        cls,
        element: int | Tru,
        shape: Sequence[int | str],
        offsets: Sequence[Any],
        elements: bytes | bytearray | memoryview,
    ) -> RaggedTensor:
        """A ragged tensor from its offsets and its elements as they travel (little-endian,
        row-major). The elements are not copied."""
        descriptor = TruRagged(element, tuple(shape))  # type: ignore[arg-type]
        if not descriptor.is_fixed:
            raise ValueError("The shape of a ragged tensor value cannot have a free size.")
        lists = tuple(_offset_list(offsets_) for offsets_ in offsets)
        values_shape = _check_parts(descriptor, lists)
        return cls._trusted(descriptor, lists, Tensor(descriptor.element, values_shape, elements))

    # ---- description --------------------------------------------------------------------

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def row_count(self) -> int:
        """The number of rows: the size of dimension 0."""
        return int(self.shape[0])

    @property
    def element_size(self) -> int:
        return tensor_element_size(self.element)

    @property
    def descriptor(self) -> TruRagged:
        """The descriptor of this value: its element type and its shape."""
        return TruRagged(self.element, self.shape)

    @property
    def values_tensor(self) -> Tensor:
        """The values tensor as a :class:`~esiur.data.Tensor`, whatever the NumPy mapping."""
        return self._values

    @property
    def offset_lists(self) -> tuple[Tensor, ...]:
        """The offset lists as ``Tensor<UInt32>``, whatever the NumPy mapping."""
        return self._lists

    def offset_values(self, dimension: int) -> Sequence[int]:
        """The entries of offset list ``dimension`` (0 for the outermost ragged dimension)."""
        return _entries(self._lists[dimension].data)

    @property
    def offset_bytes(self) -> int:
        """Bytes of the offsets as they travel: 4 per entry, every list together."""
        return sum(len(offsets.data) for offsets in self._lists)

    @property
    def content_length(self) -> int:
        """The content length as it travels: the offset bytes and the element bytes."""
        return self.offset_bytes + len(self._values.data)

    def content_bytes(self) -> bytes:
        """The content as it travels: every offset list, outermost first, then the elements."""
        return _list_bytes(self._lists) + bytes(self._values.to_bytes())

    def __str__(self) -> str:
        """``Ragged<Int32>[2,~]``."""
        return str(self.descriptor)

    def __repr__(self) -> str:
        return f"<{self.descriptor} with values {self._values}>"

    def describe_with_values(self) -> str:
        """How a region message names the value:
        ``Ragged<Int32>[2,~] with values Tensor<Int32>[4]``."""
        return f"{self} with values {self._values}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RaggedTensor):
            return NotImplemented
        return (
            self.element == other.element
            and self.shape == other.shape
            and _list_bytes(self._lists) == _list_bytes(other._lists)
            and bytes(self._values.to_bytes()) == bytes(other._values.to_bytes())
        )

    __hash__ = None  # type: ignore[assignment]

    # ---- copies and regions -------------------------------------------------------------

    def with_values(self, values: Tensor) -> RaggedTensor:
        """The same rows over other elements, of the values tensor's element type and shape.
        Nothing is copied; a region update makes a new object this way, so code comparing
        references sees a change."""
        if not isinstance(values, Tensor) or values.descriptor != self._values.descriptor:
            raise ValueError(f"{self.describe_with_values()} cannot take the values {values}.")
        return RaggedTensor._trusted(self.descriptor, self._lists, values)

    def copy(self) -> RaggedTensor:
        """A copy of the whole value, offsets and elements, that shares nothing with this one;
        its values are writable."""
        lists = tuple(
            Tensor(TruIdentifier.UINT32, offsets.shape, bytes(offsets.data))
            for offsets in self._lists
        )
        return RaggedTensor._trusted(self.descriptor, lists, self._values.copy())

    def copy_region(self, offset: Sequence[int], size: Sequence[int]) -> Tensor:
        """Copy a region of the values tensor: ``offset`` and ``size`` have its rank. A region
        never changes the offsets."""
        if not region_fits(self._values.shape, offset, size):
            raise ValueError(
                f"{self.describe_with_values()} {describe_missing_region(offset, size)}."
            )
        return self._values.copy_region(offset, size)

    def assign_region(self, region: TensorRegion) -> None:
        """Assign a region of the values tensor in place; the offsets never change."""
        elements = getattr(region, "value", None)
        if not isinstance(elements, Tensor):
            raise TypeError("A region needs the tensor of its elements.")
        if elements.element != self.element:
            raise TypeError(
                f"{self.describe_with_values()} cannot take a region of "
                f"{tensor_element_name(elements.element)}: the element type of a tensor is never "
                "converted."
            )
        if not region_fits(self._values.shape, region.offset, elements.shape):
            raise ValueError(
                f"{self.describe_with_values()} "
                f"{describe_missing_region(region.offset, elements.shape)}."
            )
        self._values.assign_region(region)

    def slice_rows(self, first: int, count: int) -> RaggedTensor:
        """Rows ``first`` to ``first + count`` as a ragged value of their own, with the offsets
        rebased to 0 and the elements copied."""
        rows = self.row_count
        if (
            isinstance(first, bool) or not isinstance(first, int)
            or isinstance(count, bool) or not isinstance(count, int)
            or first < 0 or count < 0 or first + count > rows
        ):
            raise ValueError(f"{self} has {rows} rows; there are no {count} rows from row {first}.")
        offset, size, rebased = ragged_rows_region(self.shape, self._lists, first, count)
        return RaggedTensor(
            self.element, (count, *self.shape[1:]), rebased, self._values.copy_region(offset, size)
        )

    # ---- stored form --------------------------------------------------------------------

    def compose(self) -> bytes:
        """The value as one binary value: its descriptor, its offsets and its elements, the
        bytes a connection sends for it (docs/tensor-ragged.md, "Stored form")."""
        meta = self.descriptor.compose()
        content = self.content_bytes()
        return framed_header(TduIdentifier.TYPED, len(meta) + len(content)) + meta + content

    @classmethod
    def parse(cls, data: bytes | bytearray | memoryview) -> RaggedTensor:
        """Read a ragged tensor from the bytes :meth:`compose` gives: exactly one ragged value
        with a fixed descriptor that fills them. Anything else is refused with ``ValueError``
        ``The bytes are not a stored ragged tensor.`` The value has its own copy of the bytes."""
        try:
            if len(data) > 0:
                copied = bytes(data)
                tdu = ParsedTdu.parse(copied, 0, len(copied), 0)
                descriptor = tdu.metadata
                if (
                    tdu.tdu_class == TduClass.TYPED
                    and tdu.identifier == TduIdentifier.TYPED
                    and isinstance(descriptor, TruRagged)
                    and descriptor.is_fixed
                    and tdu.total_length == len(copied)
                ):
                    return parse_ragged_content(
                        descriptor, copied, tdu.payload_offset, tdu.payload_length, 0
                    )
        except ValueError as error:
            raise ValueError(_NOT_A_STORED_RAGGED_TENSOR) from error
        raise ValueError(_NOT_A_STORED_RAGGED_TENSOR)

    # ---- rows ---------------------------------------------------------------------------

    def rows(self) -> list[Any]:
        """The rows, as views of :attr:`values` (no copy): for one ragged dimension a list of
        arrays (or :class:`~esiur.data.Tensor`) of rank ``rank - 1``; for more, nested lists
        of them, one level per dimension before the last ragged one."""
        values = self.values
        tensor = self._values
        width = self.element_size
        tail = tensor.shape[1:]
        inner = width
        for size in tail:
            inner *= size
        ragged = self.descriptor.ragged_dimensions
        last = ragged[-1]
        entries = {dimension: self.offset_values(i) for i, dimension in enumerate(ragged)}

        def leaf(start: int, end: int) -> Any:
            if isinstance(values, Tensor):
                data = tensor.data[start * inner : end * inner]
                return Tensor(self.element, (end - start, *tail), data)
            return values[start:end]

        def children(dimension: int, item: int) -> range:
            size = self.shape[dimension]
            if size == RAGGED:
                offsets = entries[dimension]
                return range(offsets[item], offsets[item + 1])
            return range(item * int(size), (item + 1) * int(size))

        def node(dimension: int, item: int) -> Any:
            span = children(dimension, item)
            if dimension == last:
                return leaf(span.start, span.stop)
            return [node(dimension + 1, child) for child in span]

        return [node(1, row) for row in range(self.row_count)]

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[Any],
        element: int | Tru | None = None,
        shape: Sequence[int | str | None] | None = None,
    ) -> RaggedTensor:
        """A ragged tensor of rows, with one copy of the elements.

        Without ``shape``, ``rows`` is a sequence of arrays (``ndarray`` or
        :class:`~esiur.data.Tensor`) of rank ``r - 1`` whose trailing shapes are equal, or of
        lists of numbers, and the result is ``Ragged<E>[len(rows),~,...]``. With ``shape``, a
        declaration shape such as ``(None, RAGGED, RAGGED)`` naming the ragged dimensions,
        ``rows`` nests to its rank, each item a list or an array of the remaining dimensions
        (the structure of rule 2r, docs/tensor-ragged.md "Casting"). With ``element=None`` the
        element is that of the first row's array by the NumPy mapping. Raises ``ValueError``
        with the reason of rule 2r for rows that do not make the value."""
        rows = list(rows)
        if element is None:
            if not rows:
                raise ValueError("from_rows needs an element when there are no rows.")
            first = as_tensor(rows[0])
            if first is None:
                raise TypeError(
                    "from_rows takes the element from the first row's array; give the element "
                    "for rows of numbers."
                )
            identifier = first.element
        else:
            identifier = _element_of(element)
        if shape is None:
            rank = 2
            if rows:
                first_tensor = as_tensor(rows[0])
                if first_tensor is not None:
                    rank = first_tensor.rank + 1
                else:
                    probe: Any = rows[0]
                    while isinstance(probe, list | tuple) and probe:
                        probe = probe[0]
                        rank += 1 if isinstance(probe, list | tuple) else 0
            declared = TruRagged(identifier, (None, RAGGED, *([None] * (rank - 2))))
        else:
            declared = TruRagged(identifier, tuple(shape))
        try:
            value = ragged_from_list(declared, rows)
        except RaggedListError as error:
            raise ValueError(str(error)) from None
        if not declared.accepts(value.descriptor):
            raise ValueError(f"{value} is not {declared}.")
        return value

    # ---- padded arrays ------------------------------------------------------------------

    def _one_ragged_dimension(self, who: str) -> None:
        ragged = self.descriptor.ragged_dimensions
        if ragged != (1,):
            count = len(ragged)
            raise ValueError(
                f"{self} has {count} ragged dimension{'' if count == 1 else 's'}; {who} holds "
                "one, at dimension 1."
            )

    def to_padded(self, pad: Any = 0, side: str = "right") -> tuple[Any, Any]:
        """The rows padded to the longest: ``(array, mask)``, an ``ndarray`` of the values'
        dtype of shape ``[rows, longest, ...]`` and a ``bool`` mask of shape
        ``[rows, longest]``, true where an element is. ``side="left"`` pads on the left, the
        padding of batched generation. Needs NumPy, and ml_dtypes for ``BFloat16`` and FP8;
        handles one ragged dimension, at 1."""
        numpy = _numpy()
        if numpy is None:
            raise ImportError(_NUMPY_NEEDED.format("to_padded"))
        _check_side(side)
        if self.element in _ML_DTYPES.values() and _ml_dtypes() is None:
            raise ImportError(
                f"RaggedTensor.to_padded of {tensor_element_name(self.element)} needs ml_dtypes "
                "(pip install esiur[ml])."
            )
        self._one_ragged_dimension("to_padded")
        values = self._values.to_numpy()
        offsets = numpy.frombuffer(self._lists[0].data, dtype="<u4").astype(numpy.int64)
        lengths = offsets[1:] - offsets[:-1]
        rows = self.row_count
        longest = int(lengths.max()) if rows else 0
        tail = values.shape[1:]
        array = numpy.full((rows, longest, *tail), pad, dtype=values.dtype)
        positions = numpy.arange(longest)
        if side == "right":
            mask = positions[None, :] < lengths[:, None]
        else:
            mask = positions[None, :] >= (longest - lengths)[:, None]
        array[mask] = values
        return array, mask

    @classmethod
    def from_padded(
        cls,
        array: Any,
        mask: Any = None,
        lengths: Any = None,
        side: str = "right",
    ) -> RaggedTensor:
        """A ragged tensor ``Ragged<E>[rows,~,...]`` of the rows of a padded array, with one
        copy of the elements. ``array`` has rank 2 or more and a dtype that is an element type.
        Give exactly one of ``mask`` (any integer or bool array of the array's first two sizes,
        nonzero being true, as a tokenizer's ``attention_mask``) and ``lengths`` (one per row).
        ``side="left"`` reads rows padded on the left. Needs NumPy."""
        numpy = _numpy()
        if numpy is None:
            raise ImportError(_NUMPY_NEEDED.format("from_padded"))
        if (mask is None) == (lengths is None):
            raise ValueError(
                "from_padded takes a mask or lengths, not both."
                if mask is not None
                else "from_padded needs a mask or lengths."
            )
        _check_side(side)
        if isinstance(array, Tensor):
            array = array.to_numpy()
        array = numpy.asarray(array)
        if array.ndim < 2:
            raise ValueError(f"from_padded takes an array of rank 2 or more, not {array.ndim}.")
        element = _tensors._array_element(array)
        rows, width = int(array.shape[0]), int(array.shape[1])
        if mask is not None:
            mask = numpy.asarray(mask)
            if mask.shape != (rows, width):
                raise ValueError(
                    f"The mask has shape {tuple(mask.shape)}; the array needs {(rows, width)}."
                )
            present = mask != 0
            counts = present.sum(axis=1).astype(numpy.int64)
            positions = numpy.arange(width)
            expected = (
                positions[None, :] < counts[:, None]
                if side == "right"
                else positions[None, :] >= (width - counts)[:, None]
            )
            wrong = (present != expected).any(axis=1)
            if wrong.any():
                raise ValueError(
                    f"Row {int(wrong.argmax())} of the mask is not padded on the {side}."
                )
        else:
            counts = numpy.asarray(lengths, dtype=numpy.int64).reshape(-1)
            if len(counts) != rows:
                raise ValueError(f"from_padded has {len(counts)} lengths for {rows} rows.")
            outside = (counts < 0) | (counts > width)
            if outside.any():
                row = int(outside.argmax())
                raise ValueError(f"Length {int(counts[row])} of row {row} is outside 0 to {width}.")
            positions = numpy.arange(width)
            expected = (
                positions[None, :] < counts[:, None]
                if side == "right"
                else positions[None, :] >= (width - counts)[:, None]
            )
        values = numpy.ascontiguousarray(array[expected])
        offsets = numpy.concatenate(([0], numpy.cumsum(counts))).tolist()
        return cls(element, (rows, RAGGED, *array.shape[2:]), [offsets], values)

    # ---- torch.nested -------------------------------------------------------------------

    def to_torch_nested(self) -> Any:
        """A ``torch.nested`` tensor in the jagged layout (``esiur[torch]``):
        ``nested_tensor_from_jagged(values, offsets)``, the values from
        :func:`~esiur.data.torch_tensors.to_torch` (shared when writable, copied when read-only,
        as a received value's are) and the offsets widened to ``int64``. One ragged dimension,
        at 1, and at least one row."""
        self._one_ragged_dimension("torch.nested")
        if self.row_count == 0:
            raise ValueError(f"{self} has no rows; torch.nested needs at least one.")
        torch = _torch_nested()
        from .torch_tensors import to_torch

        values = to_torch(self._values)
        offsets = to_torch(
            Tensor.from_values(TruIdentifier.INT64, (self.row_count + 1,), self.offset_values(0))
        )
        return torch.nested.nested_tensor_from_jagged(values, offsets)

    @classmethod
    def from_torch_nested(cls, nested: Any) -> RaggedTensor:
        """A ragged tensor of a ``torch.nested`` tensor on the CPU (``esiur[torch]``). A jagged
        one gives its values, shared when :func:`~esiur.data.torch_tensors.from_torch` can share
        them, and its offsets, rebased to 0 and narrowed to ``UInt32``; one with holes is
        refused. A strided one is taken row by row, with one copy of the elements."""
        torch = _torch_nested()
        from .torch_tensors import from_torch

        if nested.layout == torch.strided:
            # The element comes from the nested tensor, so a batch with no rows has one too.
            return cls.from_rows(
                [from_torch(row) for row in nested.unbind()], _torch_element(nested.dtype)
            )
        if nested.lengths() is not None:
            raise ValueError(
                "This nested tensor has lengths beside its offsets; RaggedTensor holds rows "
                "without holes."
            )
        offsets = [int(offset) for offset in nested.offsets().tolist()]
        first, last = offsets[0], offsets[-1]
        rebased = [offset - first for offset in offsets]
        if rebased[-1] > LARGEST_OFFSET:
            raise ValueError(
                f"The offsets of this nested tensor reach {rebased[-1]}; an offset is at most "
                f"{LARGEST_OFFSET}."
            )
        values = from_torch(nested.values()[first:last])
        return cls(values.element, (len(offsets) - 1, RAGGED, *values.shape[1:]), [rebased], values)


def _torch_nested() -> Any:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        raise ImportError("PyTorch is not installed (pip install esiur[torch]).") from None
    if not hasattr(getattr(torch, "nested", None), "nested_tensor_from_jagged"):
        raise ImportError("torch.nested with the jagged layout is not available in this torch.")
    return torch


def _torch_element(dtype: Any) -> int:
    """The element type of a ``torch`` dtype, refused by name as ``from_torch`` refuses it."""
    from .torch_tensors import TORCH_DTYPES

    name = str(dtype).removeprefix("torch.")
    for element, torch_name in TORCH_DTYPES.items():
        if torch_name == name:
            return element
    raise TypeError(f"from_torch_nested: {name} is not an element type.")


def _check_side(side: str) -> None:
    if side not in ("right", "left"):
        raise ValueError(f'side is "right" or "left", not "{side}".')


# ---- rows of a value as regions of its values tensor ----------------------------------------


def ragged_row_run(
    shape: Sequence[int | str], offsets: Sequence[Any], first: int, count: int
) -> tuple[int, int, list[list[int]]]:
    """The run of the values tensor's first dimension that rows ``first`` to ``first + count``
    of dimension 0 take, whatever the nesting (docs/tensor-ragged.md, "Region updates and
    region writes"), and the offsets of those rows rebased to 0. ``offsets`` are the lists of a
    value or a head (``Tensor<UInt32>`` or sequences of integers). The rows must exist."""
    start, end = first, first + count
    rebased: list[list[int]] = []
    at = 0
    for size in shape[1:]:
        if size == RAGGED:
            listed = offsets[at]
            entries = _entries(listed.data) if isinstance(listed, Tensor) else listed
            at += 1
            base = int(entries[start])
            rebased.append([int(entry) - base for entry in entries[start : end + 1]])
            start, end = int(entries[start]), int(entries[end])
            if at == len(offsets):
                break
        else:
            start *= int(size)
            end *= int(size)
    return start, end, rebased


def ragged_rows_region(
    shape: Sequence[int | str], offsets: Sequence[Any], first: int, count: int
) -> tuple[tuple[int, ...], tuple[int, ...], list[list[int]]]:
    """The region of the values tensor that rows ``first`` to ``first + count`` take:
    ``(offset, size, rebased offsets)``, offset and size of the values tensor's rank."""
    start, end, rebased = ragged_row_run(shape, offsets, first, count)
    last = max(i for i, size in enumerate(shape) if size == RAGGED)
    tail = tuple(int(size) for size in shape[last + 1 :])
    return (start, *(0 for _ in tail)), (end - start, *tail), rebased


def ragged_length_mismatch(
    shape: Sequence[int | str], held: Sequence[Sequence[int]], given: Sequence[Sequence[int]]
) -> tuple[list[int], int, int] | None:
    """The first list of ``given`` whose length differs from ``held``, outermost ragged
    dimension first and in row-major order (``SetRows``): the position of the item as rule 2r
    writes it, index 0 being the first row given, the given length and the held one; ``None``
    when every length is the same. Both have the shape ``shape`` and offsets rebased to 0."""
    paths: list[list[int]] = [[row] for row in range(int(shape[0]))]
    at = 0
    for size in shape[1:]:
        if at >= len(held):
            break
        if size != RAGGED:
            paths = [[*path, i] for path in paths for i in range(int(size))]
            continue
        mine, theirs = held[at], given[at]
        at += 1
        inner: list[list[int]] = []
        for item, path in enumerate(paths):
            want = mine[item + 1] - mine[item]
            have = theirs[item + 1] - theirs[item]
            if want != have:
                return path, have, want
            inner.extend([*path, i] for i in range(want))
        paths = inner
    return None


def ragged_of_head(head: RaggedHead, values: Tensor) -> RaggedTensor:
    """The ragged value of a head whose values tensor has been read."""
    descriptor = head.descriptor
    sizes: tuple[int | str, ...] = tuple(descriptor.sizes or ())  # type: ignore[arg-type]
    _, end, _ = ragged_row_run(sizes, head._lists, 0, int(sizes[0]))
    expected = TruTensor(descriptor.element, (end, *_values_tail(descriptor)))
    if values.descriptor != expected:
        raise ValueError(f"{descriptor} with these offsets has no values {values}.")
    return RaggedTensor._trusted(descriptor, head._lists, values)


def ragged_region_value_message(value: RaggedTensor) -> str:
    """The refusal of a ragged value as the ``Value`` of a region (docs/tensor-ragged.md,
    "Heads"): ``The value of a region is a tensor, not Ragged<Int32>[2,~].``"""
    return f"The value of a region is a tensor, not {value}."


def region_target(value: Any) -> Tensor | None:
    """The tensor a region of a held value addresses: the tensor, or the values tensor of a
    ragged value; ``None`` for anything else."""
    if isinstance(value, RaggedTensor):
        return value._values
    return as_tensor(value)


def describe_held(value: Any) -> str:
    """How a region message names a held value: ``Tensor<Int32>[4]``, or
    ``Ragged<Int32>[2,~] with values Tensor<Int32>[4]``."""
    if isinstance(value, RaggedTensor):
        return value.describe_with_values()
    tensor = as_tensor(value)
    return str(tensor if tensor is not None else value)


def over_values(held: Any, values: Tensor) -> Any:
    """A held value over a new object of its elements, so code comparing references sees a
    change: the tensor as a decoded one is handed over, or a ragged value with the same
    offsets."""
    if isinstance(held, RaggedTensor):
        return held.with_values(values)
    return _tensors.tensor_value(values)


def decoded_value(value: Any) -> Any:
    """What a loaded tensor or ragged value is handed to the application as: a ragged value as
    it is, a tensor as a decoded one (an ``ndarray`` under the NumPy mapping)."""
    if isinstance(value, RaggedTensor):
        return value
    return _tensors.tensor_value(value)


def value_descriptor(value: Any) -> TruTensor | TruRagged | None:
    """The descriptor of a tensor or a ragged value; ``None`` for anything else."""
    if isinstance(value, RaggedTensor):
        return value.descriptor
    return _tensors.tensor_descriptor(value)


# ---- rule 2r: a list for a declared ragged tensor -------------------------------------------


def _position(path: Sequence[int]) -> str:
    return "[" + ",".join(str(index) for index in path) + "]"


def ragged_from_list(declared: TruRagged, items: Any) -> RaggedTensor:
    """The ragged value of ``declared`` that nested lists stand for (rule 2r of
    docs/tensor-ragged.md, "Casting"): the list nests to the declared rank; at each depth an
    item is a list, or a tensor (``ndarray``) that holds the remaining dimensions when none of
    them after its first is ragged. A dimension the declaration marks ragged may vary, any other
    is the same for every item; a free uniform size comes from the first item, in row-major
    order, that has an entry at that depth. Dimension 0 is the length of the list.

    Raises :class:`RaggedListError` whose message is the reason of rule 2r."""
    if declared.sizes is None:
        raise RaggedListError(f"{declared} has no declared rank for a list to nest to")
    sizes = declared.sizes
    rank = len(sizes)
    element = declared.element
    name = tensor_element_name(element)
    resolved: list[int | None] = [size if isinstance(size, int) else None for size in sizes]
    offsets: list[list[int]] = [[0] for _ in sizes]
    # The elements in row-major order: runs of numbers, and tensors as blocks.
    parts: list[Any] = []
    numbers: list[Any] = []
    number_paths: list[list[int]] = []

    def entries_of(path: list[int], dimension: int, length: int) -> None:
        if dimension == 0:
            resolved[0] = length
        elif sizes[dimension] == RAGGED:
            listed = offsets[dimension]
            listed.append(listed[-1] + length)
        elif resolved[dimension] is None:
            resolved[dimension] = length
        elif resolved[dimension] != length:
            raise RaggedListError(
                f"item {_position(path)} has {length} entries where dimension {dimension} is "
                f"{resolved[dimension]}"
            )

    def needed(dimension: int) -> str:
        rest = ["*" if size is None else str(size) for size in sizes[dimension + 1 :]]
        return f"Tensor<{name}>[{','.join(['*', *rest])}]"

    def flush() -> None:
        if numbers:
            parts.append(_pack_numbers(element, name, numbers, number_paths))
            numbers.clear()
            number_paths.clear()

    def tensor_item(tensor: Tensor, path: list[int], dimension: int) -> None:
        rest = sizes[dimension + 1 :]
        if RAGGED in rest:
            raise RaggedListError(f"item {_position(path)} is not a list")
        if (
            tensor.element != element
            or tensor.rank != rank - dimension
            or any(
                isinstance(size, int) and tensor.shape[i + 1] != size for i, size in enumerate(rest)
            )
        ):
            raise RaggedListError(
                f"item {_position(path)} is {tensor} where {needed(dimension)} is needed"
            )
        entries_of(path, dimension, tensor.shape[0])
        before = tensor.shape[0]
        for j in range(dimension + 1, rank):
            size = tensor.shape[j - dimension]
            if before > 0 and sizes[j] is None:
                inner = [*path, *([0] * (j - dimension))]
                if resolved[j] is None:
                    resolved[j] = size
                elif resolved[j] != size:
                    raise RaggedListError(
                        f"item {_position(inner)} has {size} entries where dimension {j} is "
                        f"{resolved[j]}"
                    )
            before *= size
        flush()
        parts.append(bytes(tensor.to_bytes()))

    def visit(node: Any, path: list[int], dimension: int) -> None:
        if node is None:
            raise RaggedListError(f"item {_position(path)} is null")
        if dimension == rank:
            if isinstance(node, list | tuple | str | bytes) or as_tensor_safe(node) is not None:
                raise RaggedListError(f"item {_position(path)} does not convert to {name}")
            numbers.append(node)
            number_paths.append(path)
            return
        if dimension > 0:
            try:
                tensor = as_tensor(node)
            except TypeError:
                raise RaggedListError(
                    f"item {_position(path)} does not convert to {name}"
                ) from None
            if tensor is not None:
                tensor_item(tensor, path, dimension)
                return
        if not isinstance(node, list | tuple):
            raise RaggedListError(f"item {_position(path)} is not a list")
        entries_of(path, dimension, len(node))
        for i, item in enumerate(node):
            visit(item, [*path, i], dimension + 1)

    visit(items, [], 0)
    flush()
    for dimension in range(1, rank):
        if sizes[dimension] is None and resolved[dimension] is None:
            raise RaggedListError(f"dimension {dimension} has no item to take its size from")
    ragged = declared.ragged_dimensions
    for dimension in ragged:
        if offsets[dimension][-1] > LARGEST_OFFSET:
            raise RaggedListError(f"dimension {dimension} has more than {LARGEST_OFFSET} entries")
    shape = tuple(RAGGED if size == RAGGED else resolved[i] for i, size in enumerate(sizes))
    last = ragged[-1]
    tail = (int(size) for size in shape[last + 1 :])  # type: ignore[arg-type]
    values_shape = (offsets[last][-1], *tail)
    lists = tuple(
        Tensor(
            TruIdentifier.UINT32,
            (len(offsets[dimension]),),
            struct.pack(f"<{len(offsets[dimension])}I", *offsets[dimension]),
        )
        for dimension in ragged
    )
    descriptor = TruRagged(element, shape)
    values = Tensor(element, values_shape, bytearray(b"".join(parts)))
    return RaggedTensor._trusted(descriptor, lists, values)


def as_tensor_safe(value: Any) -> Tensor | None:
    try:
        return as_tensor(value)
    except TypeError:
        return None


def _pack_numbers(element: int, name: str, numbers: list[Any], paths: list[list[int]]) -> bytes:
    """Numbers as elements, each converted as :meth:`Tensor.from_values` converts it; the
    first that does not convert is named by its position."""
    try:
        return bytes(Tensor.from_values(element, (len(numbers),), numbers).to_bytes())
    except ValueError:
        pass
    for number, path in zip(numbers, paths, strict=True):
        try:
            Tensor.from_values(element, (1,), [number])
        except ValueError:
            raise RaggedListError(f"item {_position(path)} does not convert to {name}") from None
    raise RaggedListError(f"the items do not convert to {name}")  # pragma: no cover


__all__ = [
    "LARGEST_OFFSET",
    "RAGGED",
    "RaggedHead",
    "RaggedListError",
    "RaggedTensor",
    "decoded_value",
    "describe_held",
    "parse_ragged_content",
    "ragged_from_list",
    "ragged_length_mismatch",
    "ragged_of_head",
    "ragged_region_value_message",
    "ragged_row_run",
    "ragged_rows_region",
    "read_ragged_head",
    "region_target",
    "value_descriptor",
]
