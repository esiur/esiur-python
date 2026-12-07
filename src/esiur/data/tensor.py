"""Tensors: an element type, a shape and the elements in row-major (C) order.

On the wire a tensor is one descriptor and one contiguous block of little-endian elements.
:class:`Tensor` holds exactly that block, so it works without NumPy::

    weights = Tensor.from_values(t.f32, (2, 3), [0.5, 0.25, 1, 2, 3, 4])
    compose(weights)

With NumPy installed (``pip install esiur[numpy]``) a ``numpy.ndarray`` is composed as a tensor
and a received tensor is decoded as a read-only ``ndarray`` over the packet, without a copy.
:func:`set_numpy_mapping` turns that off (or on) explicitly.
"""

from __future__ import annotations

import importlib
import struct
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from .tdu import ParsedTdu, TduClass, TduIdentifier, framed_header
from .tru import (
    TENSOR_ELEMENTS,
    Tru,
    TruIdentifier,
    TruTensor,
    tensor_element_name,
    tensor_element_size,
)

#: Element type -> (``struct`` code, NumPy dtype, name in the JSON form).
_FORMATS: dict[int, tuple[str, str, str]] = {
    TruIdentifier.BOOL: ("?", "bool", "bool"),
    TruIdentifier.UINT8: ("B", "u1", "uint8"),
    TruIdentifier.INT8: ("b", "i1", "int8"),
    TruIdentifier.UINT16: ("H", "<u2", "uint16"),
    TruIdentifier.INT16: ("h", "<i2", "int16"),
    TruIdentifier.UINT32: ("I", "<u4", "uint32"),
    TruIdentifier.INT32: ("i", "<i4", "int32"),
    TruIdentifier.FLOAT32: ("f", "<f4", "float32"),
    TruIdentifier.UINT64: ("Q", "<u8", "uint64"),
    TruIdentifier.INT64: ("q", "<i8", "int64"),
    TruIdentifier.FLOAT64: ("d", "<f8", "float64"),
    TruIdentifier.FLOAT16: ("e", "<f2", "float16"),
}

#: NumPy ``(kind, itemsize)`` -> element type.
_NUMPY_KINDS: dict[tuple[str, int], int] = {
    ("b", 1): TruIdentifier.BOOL,
    ("u", 1): TruIdentifier.UINT8,
    ("i", 1): TruIdentifier.INT8,
    ("u", 2): TruIdentifier.UINT16,
    ("i", 2): TruIdentifier.INT16,
    ("u", 4): TruIdentifier.UINT32,
    ("i", 4): TruIdentifier.INT32,
    ("f", 4): TruIdentifier.FLOAT32,
    ("u", 8): TruIdentifier.UINT64,
    ("i", 8): TruIdentifier.INT64,
    ("f", 8): TruIdentifier.FLOAT64,
    ("f", 2): TruIdentifier.FLOAT16,
}

_NOT_A_STORED_TENSOR = "The bytes are not a stored tensor."

# None: decode to ndarray when NumPy can be imported. True / False: always / never.
_numpy_mapping: bool | None = None
_numpy_module: Any = None
_numpy_missing = False


def set_numpy_mapping(enabled: bool | None) -> None:
    """Choose what a received tensor is decoded as: ``True`` a ``numpy.ndarray`` (NumPy must be
    installed), ``False`` a :class:`Tensor`, ``None`` (the default) an ``ndarray`` when NumPy is
    installed and a :class:`Tensor` otherwise."""
    global _numpy_mapping
    if enabled and _numpy() is None:
        raise ImportError("NumPy is not installed (pip install esiur[numpy]).")
    _numpy_mapping = enabled


def _numpy() -> Any:
    """The NumPy module, or ``None`` when it is not installed."""
    global _numpy_module, _numpy_missing
    if _numpy_module is None and not _numpy_missing:
        try:
            _numpy_module = importlib.import_module("numpy")
        except ImportError:
            _numpy_missing = True
    return _numpy_module


def _element_identifier(element: int | Tru) -> int:
    identifier = element.identifier if isinstance(element, Tru) else int(element)
    if tensor_element_size(identifier) == 0:
        raise ValueError(f"{tensor_element_name(identifier)} is not a tensor element type.")
    return identifier


def _extents(values: Any) -> str:
    """How an offset or a size reads in an error message: as it was given."""
    if isinstance(values, list | tuple):
        return "[" + ",".join(str(value) for value in values) + "]"
    return "(none)"


def _is_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def region_fits(shape: Sequence[int], offset: Any, size: Any) -> bool:
    """Whether a region of ``size`` at ``offset`` lies inside ``shape`` in every dimension."""
    if not isinstance(offset, list | tuple) or not isinstance(size, list | tuple):
        return False
    if len(offset) != len(shape) or len(size) != len(shape):
        return False
    for whole, start, extent in zip(shape, offset, size, strict=True):
        if not _is_index(start) or not _is_index(extent):
            return False
        if start < 0 or extent < 0 or extent > whole or start > whole - extent:
            return False
    return True


def describe_missing_region(offset: Any, size: Any) -> str:
    """``has no region of size [1,4] at offset [1,0]``: the end of the sentence every library
    says for a region a tensor does not have."""
    return f"has no region of size {_extents(size)} at offset {_extents(offset)}"


def _region_runs(
    shape: Sequence[int], offset: Sequence[int], size: Sequence[int]
) -> Iterator[tuple[int, int, int]]:
    """A region as contiguous runs of the row-major order: where each run starts in the whole
    tensor, where it starts in the region, and its number of elements. Dimensions the region
    covers whole are merged into the run. The region must be known to fit the shape."""
    rank = len(shape)
    if any(extent == 0 for extent in size):
        return
    if rank == 0:
        yield 0, 0, 1
        return

    # The run starts at the last dimension the region does not cover whole.
    run_dimension = rank - 1
    while run_dimension > 0 and offset[run_dimension] == 0 and size[run_dimension] == shape[run_dimension]:
        run_dimension -= 1
    inner = 1
    for extent in shape[run_dimension + 1 :]:
        inner *= extent
    count = size[run_dimension] * inner
    index = [0] * run_dimension
    region_start = 0
    while True:
        start = 0
        for i in range(run_dimension):
            start = start * shape[i] + offset[i] + index[i]
        start = (start * shape[run_dimension] + offset[run_dimension]) * inner
        yield start, region_start, count
        region_start += count
        dimension = run_dimension - 1
        while dimension >= 0:
            index[dimension] += 1
            if index[dimension] < size[dimension]:
                break
            index[dimension] = 0
            dimension -= 1
        if dimension < 0:
            return


class Tensor:
    """A block of numbers: an element type, a shape, and the elements as they travel
    (little-endian, row-major, no padding).

    ``data`` is any bytes-like object of ``product(shape) * element_size`` bytes; it is not
    copied. Build one from Python numbers with :meth:`from_values` and from an ``ndarray`` with
    :meth:`from_numpy`; read one with :meth:`values`, :meth:`tolist` or :meth:`to_numpy`."""

    __slots__ = ("_data", "element", "shape")

    def __init__(self, element: int | Tru, shape: Iterable[int], data: Any) -> None:
        # TruTensor validates the element type and the shape (rank and size range).
        descriptor = TruTensor(element, tuple(shape))  # type: ignore[arg-type]
        if not descriptor.is_fixed:
            raise ValueError("The shape of a tensor value cannot have a free size.")
        #: The element type, a :class:`TruIdentifier`.
        self.element: int = descriptor.element
        #: The size of each dimension; empty for a rank-0 tensor, which has one element.
        self.shape: tuple[int, ...] = tuple(descriptor.sizes or ())  # type: ignore[arg-type]

        view = data if isinstance(data, memoryview) else memoryview(data)
        if view.format != "B" or view.ndim != 1:
            view = view.cast("B")
        width = descriptor.element_size
        name = tensor_element_name(self.element)
        if len(view) % width:
            raise ValueError(f"{len(view)} bytes is not a whole number of {name} elements.")
        if len(view) != descriptor.content_length:
            raise ValueError(
                f"A tensor of shape {_extents(self.shape)} has "
                f"{descriptor.content_length // width} elements; the data has {len(view) // width}."
            )
        self._data = view

    # ---- construction -------------------------------------------------------------------

    @classmethod
    def from_values(cls, element: int | Tru, shape: Iterable[int], values: Iterable[Any]) -> Tensor:
        """A tensor from its elements as Python numbers, in row-major order."""
        identifier = _element_identifier(element)
        items = list(values)
        try:
            packed = struct.pack(f"<{len(items)}{_FORMATS[identifier][0]}", *items)
        except struct.error as error:
            raise ValueError(
                f"The values are not all {tensor_element_name(identifier)} elements: {error}."
            ) from None
        return cls(identifier, shape, bytearray(packed))

    @classmethod
    def from_numpy(cls, array: Any) -> Tensor:
        """A tensor over the elements of an ``ndarray``. A C-contiguous little-endian array is
        not copied, so the tensor and the array share their elements."""
        numpy = _numpy()
        if numpy is None or not isinstance(array, numpy.ndarray):
            raise TypeError("Tensor.from_numpy takes a numpy.ndarray.")
        element = _NUMPY_KINDS.get((array.dtype.kind, array.dtype.itemsize))
        if element is None:
            raise TypeError(f"NumPy dtype {array.dtype} is not a tensor element type.")
        shape = array.shape
        flat = numpy.ascontiguousarray(array, dtype=_FORMATS[element][1]).reshape(-1)
        return cls(element, shape, memoryview(flat.view(numpy.uint8)))

    # ---- description --------------------------------------------------------------------

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def element_size(self) -> int:
        return tensor_element_size(self.element)

    @property
    def descriptor(self) -> TruTensor:
        """The descriptor of this value: its element type and its shape, every size fixed."""
        return TruTensor(self.element, self.shape)

    @property
    def data(self) -> memoryview:
        """The elements as bytes: little-endian, row-major. Read-only when its source is."""
        return self._data

    @property
    def writable(self) -> bool:
        return not self._data.readonly

    def __str__(self) -> str:
        return str(self.descriptor)

    def __repr__(self) -> str:
        return f"<{self.descriptor}>"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Tensor):
            return NotImplemented
        return (
            self.element == other.element
            and self.shape == other.shape
            and self._data == other._data
        )

    __hash__ = None  # type: ignore[assignment]

    # ---- elements -----------------------------------------------------------------------

    def to_bytes(self) -> bytes | memoryview:
        """The elements as they are sent. A view over :attr:`data`, except for ``Bool``, whose
        bytes are normalized to 0 and 1."""
        if self.element == TruIdentifier.BOOL:
            return bytes(1 if byte else 0 for byte in self._data)
        return self._data

    def values(self) -> list[Any]:
        """The elements as Python numbers, in row-major order."""
        count = len(self._data) // self.element_size
        return list(struct.unpack_from(f"<{count}{_FORMATS[self.element][0]}", self._data))

    def tolist(self) -> Any:
        """The elements as nested lists, one level per dimension; a number for rank 0."""
        flat = self.values()
        if not self.shape:
            return flat[0]

        def nest(start: int, dimension: int) -> tuple[Any, int]:
            if dimension == len(self.shape) - 1:
                return flat[start : start + self.shape[dimension]], start + self.shape[dimension]
            rows = []
            for _ in range(self.shape[dimension]):
                row, start = nest(start, dimension + 1)
                rows.append(row)
            return rows, start

        return nest(0, 0)[0]

    def to_numpy(self) -> Any:
        """An ``ndarray`` over the same elements; nothing is copied. It is read-only when
        :attr:`data` is, as for a tensor that was received."""
        numpy = _numpy()
        if numpy is None:
            raise ImportError("NumPy is not installed (pip install esiur[numpy]).")
        return numpy.frombuffer(self._data, dtype=_FORMATS[self.element][1]).reshape(self.shape)

    def copy(self) -> Tensor:
        """A tensor with its own, writable copy of the elements."""
        return Tensor(self.element, self.shape, bytearray(self._data))

    def with_same_buffer(self) -> Tensor:
        """A new tensor object over the same elements."""
        return Tensor(self.element, self.shape, self._data)

    # ---- regions ------------------------------------------------------------------------

    def copy_region(self, offset: Sequence[int], size: Sequence[int]) -> Tensor:
        """Copy a rectangular part into a new tensor of shape ``size``. ``offset`` and ``size``
        have one entry per dimension; a size of 0 is a region without elements."""
        if not region_fits(self.shape, offset, size):
            raise ValueError(f"{self} {describe_missing_region(offset, size)}.")
        width = self.element_size
        count = 1
        for extent in size:
            count *= extent
        out = bytearray(count * width)
        for whole_start, region_start, length in _region_runs(self.shape, offset, size):
            out[region_start * width : (region_start + length) * width] = self._data[
                whole_start * width : (whole_start + length) * width
            ]
        return Tensor(self.element, size, out)

    def assign_region(self, region: TensorRegion) -> None:
        """Assign the elements of a region into this tensor at the region's offset. Nothing
        outside the region changes, and the shape never does."""
        elements = getattr(region, "value", None)
        if not isinstance(elements, Tensor):
            raise TypeError("A region needs the tensor of its elements.")
        if elements.element != self.element:
            raise TypeError(
                f"{self} cannot take a region of {tensor_element_name(elements.element)}: "
                "the element type of a tensor is never converted."
            )
        if not region_fits(self.shape, region.offset, elements.shape):
            raise ValueError(f"{self} {describe_missing_region(region.offset, elements.shape)}.")
        if self._data.readonly:
            raise TypeError(f"{self} is read-only; assign into a copy() of it.")
        width = self.element_size
        for whole_start, region_start, length in _region_runs(
            self.shape, region.offset, elements.shape
        ):
            self._data[whole_start * width : (whole_start + length) * width] = elements._data[
                region_start * width : (region_start + length) * width
            ]

    # ---- stored form --------------------------------------------------------------------

    def compose(self) -> bytes:
        """The tensor as one binary value: its descriptor followed by its elements, the same
        bytes a connection sends for it. This is the form a store keeps a tensor in."""
        meta = self.descriptor.compose()
        elements = self.to_bytes()
        return framed_header(TduIdentifier.TYPED, len(meta) + len(elements)) + meta + elements

    @classmethod
    def parse(cls, data: bytes | bytearray | memoryview) -> Tensor:
        """Read a tensor from the bytes :meth:`compose` gives. Anything that is not exactly one
        tensor is refused. The tensor has its own copy of the elements."""
        try:
            if len(data) > 0:
                if isinstance(data, bytearray):
                    data = bytes(data)
                tdu = ParsedTdu.parse(data, 0, len(data), 0)
                descriptor = tdu.metadata
                if (
                    tdu.tdu_class == TduClass.TYPED
                    and tdu.identifier == TduIdentifier.TYPED
                    and isinstance(descriptor, TruTensor)
                    and descriptor.is_fixed
                    and tdu.total_length == len(data)
                    and tdu.payload_length == descriptor.content_length
                ):
                    return cls(descriptor.element, descriptor.sizes or (), bytearray(tdu.payload))  # type: ignore[arg-type]
        except ValueError as error:
            raise ValueError(_NOT_A_STORED_TENSOR) from error
        raise ValueError(_NOT_A_STORED_TENSOR)


@dataclass(frozen=True, slots=True)
class TensorRegion:
    """A rectangular part of a tensor: where it starts, one entry per dimension, and its
    elements, whose shape is the size of the region. It is what a ``PropertyRegionModified``
    notification carries."""

    offset: tuple[int, ...]
    value: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.offset, list | tuple):
            raise TypeError("The offset of a region is a sequence, one entry per dimension.")
        if not isinstance(self.value, Tensor):
            raise TypeError("A region needs the tensor of its elements.")
        if len(self.offset) != self.value.rank:
            raise ValueError(
                f"An offset of {len(self.offset)} dimensions does not place {self.value}."
            )
        for start in self.offset:
            if not _is_index(start):
                raise ValueError("An offset is a list of integers.")
            if start < 0:
                raise ValueError("An offset cannot be negative.")
        object.__setattr__(self, "offset", tuple(self.offset))

    @property
    def size(self) -> tuple[int, ...]:
        """The extent of the region in each dimension: the shape of :attr:`value`."""
        return self.value.shape

    def fits_into(self, whole: Tensor) -> bool:
        """Whether this region lies inside a tensor and has its element type."""
        return (
            isinstance(whole, Tensor)
            and whole.element == self.value.element
            and region_fits(whole.shape, self.offset, self.value.shape)
        )

    def __str__(self) -> str:
        return f"{self.value} at {_extents(self.offset)}"


def as_tensor(value: Any) -> Tensor | None:
    """``value`` as a :class:`Tensor` when it is one or is a ``numpy.ndarray`` (which is not
    copied when it is C-contiguous and little-endian); ``None`` for anything else."""
    if isinstance(value, Tensor):
        return value
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.ndarray):
        return Tensor.from_numpy(value)
    return None


def is_tensor(value: Any) -> bool:
    """Whether ``value`` is a :class:`Tensor` or a ``numpy.ndarray``."""
    if isinstance(value, Tensor):
        return True
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(value, numpy.ndarray)


def tensor_value(tensor: Tensor) -> Any:
    """What a decoded tensor is handed to the application as: an ``ndarray`` under the NumPy
    mapping (see :func:`set_numpy_mapping`), the :class:`Tensor` otherwise."""
    if _numpy_mapping is False:
        return tensor
    if _numpy() is None:
        return tensor
    return tensor.to_numpy()


def describe_tensor_mismatch(declared: Tru | None, value: Any) -> str | None:
    """Why a declared type does not accept a tensor, as the end of a sentence that starts with
    the member: ``is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].``
    ``None`` when the tensor is accepted, and when the declaration or the value is not a tensor."""
    if not isinstance(declared, TruTensor):
        return None
    tensor = as_tensor(value)
    if tensor is None or declared.accepts(tensor.descriptor):
        return None
    text = str(declared)
    if declared.nullable:
        text = text[:-1]
    return f"is declared {text} and cannot hold {tensor}."


class TensorDeclarationError(TypeError):
    """A tensor met a declared type that does not accept it: another element type, or a shape
    the declaration does not admit. The message names the member, the declaration and the
    value."""


def dtype_name(element: int | Tru) -> str:
    """The name of an element type in the JSON form and in NumPy: ``"float32"``."""
    return _FORMATS[_element_identifier(element)][2]


__all__ = [
    "TENSOR_ELEMENTS",
    "Tensor",
    "TensorDeclarationError",
    "TensorRegion",
    "as_tensor",
    "describe_missing_region",
    "describe_tensor_mismatch",
    "dtype_name",
    "is_tensor",
    "region_fits",
    "set_numpy_mapping",
    "tensor_value",
]
