"""Tensors: an element type, a shape and the elements in row-major (C) order.

On the wire a tensor is one descriptor and one contiguous block of little-endian elements.
:class:`Tensor` holds exactly that block, so it works without NumPy::

    weights = Tensor.from_values(t.f32, (2, 3), [0.5, 0.25, 1, 2, 3, 4])
    compose(weights)

With NumPy installed (``pip install esiur[numpy]``) a ``numpy.ndarray`` is composed as a tensor
and a received tensor is decoded as a read-only ``ndarray`` over the packet, without a copy.
:func:`set_numpy_mapping` turns that off (or on) explicitly.

NumPy has no bfloat16. A ``BFloat16`` tensor becomes an ``ndarray`` of ``ml_dtypes.bfloat16`` when
``ml_dtypes`` is installed (``pip install esiur[ml]``) and stays a :class:`Tensor` otherwise; it
is never handed over as ``uint16``. :func:`bfloat16_bits` and :func:`bfloat16_value` convert
between a Python float and the bits of an element.

The two FP8 elements, ``Float8E4M3`` (OCP E4M3, ``float8_e4m3fn``) and ``Float8E5M2`` (OCP E5M2,
``float8_e5m2``), are handed over the same way: as an ``ndarray`` of ``ml_dtypes.float8_e4m3fn``
or ``ml_dtypes.float8_e5m2`` when ml_dtypes is installed, as a :class:`Tensor` otherwise, and
never as ``uint8``. :func:`float8_e4m3_bits` and :func:`float8_e5m2_bits` narrow a number to the
bits of an element (docs/tensor-quantized.md, "Narrowing"); :func:`float8_e4m3_value` and
:func:`float8_e5m2_value` widen them back, exactly.

A :class:`Tensor` speaks the array protocols itself, without the NumPy mapping:
``numpy.asarray(t)`` (``__array__``), ``numpy.from_dlpack(t)`` and ``torch.from_dlpack(t)``
(``__dlpack__``, no NumPy needed) and, on Python 3.12 and later, ``memoryview(t)``
(``__buffer__``). A received tensor is read-only; :func:`set_writable_tensors` gives each one its
own, writable buffer.
"""

from __future__ import annotations

import importlib
import math
import struct
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, cast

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
    # Bit patterns; NumPy knows the dtype only once ml_dtypes is imported.
    TruIdentifier.BFLOAT16: ("H", "bfloat16", "bfloat16"),
    # Bit patterns too, one byte each; the NumPy names are those of ml_dtypes.
    TruIdentifier.FLOAT8_E4M3: ("B", "float8_e4m3fn", "float8_e4m3fn"),
    TruIdentifier.FLOAT8_E5M2: ("B", "float8_e5m2", "float8_e5m2"),
}

#: The element types whose NumPy dtype comes from ml_dtypes, by its name. A dtype is looked up
#: here by name before :data:`_NUMPY_KINDS`: ``ml_dtypes.float8_e5m2`` has kind ``f`` and
#: itemsize 1, and the 4-bit types have kind ``V``, so the kind alone would map them wrongly or
#: not at all.
_ML_DTYPES: dict[str, int] = {
    "bfloat16": TruIdentifier.BFLOAT16,
    "float8_e4m3fn": TruIdentifier.FLOAT8_E4M3,
    "float8_e5m2": TruIdentifier.FLOAT8_E5M2,
}

#: ml_dtypes types that are not element types, with the reason when there is more to say than
#: the name (docs/tensor-quantized.md, "Python"). Any other ml_dtypes type is refused by name too.
_REFUSED_DTYPES: dict[str, str] = {
    "float8_e4m3": "float8_e4m3 is not an element type; Float8E4M3 is float8_e4m3fn.",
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

#: Element type -> its buffer format (``Tensor.__buffer__``): the native format of the element,
#: which is the wire's on a little-endian host. BFloat16 and FP8 have none.
_BUFFER_FORMATS: dict[int, str] = {
    element: formats[0]
    for element, formats in _FORMATS.items()
    if element
    not in (TruIdentifier.BFLOAT16, TruIdentifier.FLOAT8_E4M3, TruIdentifier.FLOAT8_E5M2)
}
_PYBUF_WRITABLE = 0x1

_NOT_A_STORED_TENSOR = "The bytes are not a stored tensor."

# None: decode to ndarray when NumPy can be imported. True / False: always / never.
_numpy_mapping: bool | None = None
# Received tensors get their own, writable copy of their elements.
_writable_tensors = False
_numpy_module: Any = None
_numpy_missing = False
_ml_dtypes_module: Any = None
_ml_dtypes_missing = False


def set_numpy_mapping(enabled: bool | None) -> None:
    """Choose what a received tensor is decoded as: ``True`` a ``numpy.ndarray`` (NumPy must be
    installed), ``False`` a :class:`Tensor`, ``None`` (the default) an ``ndarray`` when NumPy is
    installed and a :class:`Tensor` otherwise. A ``BFloat16`` tensor is an ``ndarray`` only when
    ``ml_dtypes`` is installed as well, and a :class:`Tensor` otherwise."""
    global _numpy_mapping
    if enabled and _numpy() is None:
        raise ImportError("NumPy is not installed (pip install esiur[numpy]).")
    _numpy_mapping = enabled


def set_writable_tensors(enabled: bool) -> None:
    """Choose whether a received tensor is writable. By default (``False``) it is a read-only
    view over the packet it arrived in, and nothing is copied: the packet is an immutable
    snapshot, and the view stays valid for as long as it is held. With ``True`` each received
    tensor gets its own buffer, one copy of its elements, and is writable, as is the
    ``ndarray`` over it.

    A writable tensor is what PyTorch takes without a warning or a copy: ``torch.from_numpy``
    warns about a read-only array; PyTorch ignores the read-only flag of DLPack 1.0, so
    ``torch.from_dlpack`` would give a writable tensor over the packet; and NumPy refuses to
    export a read-only array to a DLPack consumer that does not ask for version 1.0, as older
    PyTorch and NumPy 1.x do not. Writing to a received tensor changes this node's copy only.

    Tensors received before the call are not changed; a tensor property of a proxy that a
    region update copied is writable either way."""
    global _writable_tensors
    _writable_tensors = bool(enabled)


def _numpy() -> Any:
    """The NumPy module, or ``None`` when it is not installed."""
    global _numpy_module, _numpy_missing
    if _numpy_module is None and not _numpy_missing:
        try:
            _numpy_module = importlib.import_module("numpy")
        except ImportError:
            _numpy_missing = True
    return _numpy_module


def _ml_dtypes() -> Any:
    """The ``ml_dtypes`` module, which gives NumPy its ``bfloat16``, or ``None`` when it is not
    installed."""
    global _ml_dtypes_module, _ml_dtypes_missing
    if _ml_dtypes_module is None and not _ml_dtypes_missing:
        try:
            _ml_dtypes_module = importlib.import_module("ml_dtypes")
        except ImportError:
            _ml_dtypes_missing = True
    return _ml_dtypes_module


def _ml_dtype_element(dtype: Any) -> int | None:
    """The element type of a NumPy dtype that comes from ml_dtypes, by its name: ``None`` for a
    dtype that is not one of ml_dtypes. Raises ``TypeError``, naming it, for an ml_dtypes type
    that is not an element type (``float8_e4m3``, the FNUZ types, the 4-bit types, ...)."""
    module = getattr(getattr(dtype, "type", None), "__module__", "") or ""
    name = str(dtype.name)
    element = _ML_DTYPES.get(name)
    from_ml_dtypes = module.split(".")[0] == "ml_dtypes"
    if element is not None and (from_ml_dtypes or dtype.kind == "V"):
        if dtype.itemsize != tensor_element_size(element):
            raise TypeError(f"NumPy dtype {name} is not a tensor element type.")
        return element
    if name in _REFUSED_DTYPES:
        raise TypeError(_REFUSED_DTYPES[name])
    if from_ml_dtypes:
        raise TypeError(f"{name} is not an element type.")
    return None


# ---- float8 ------------------------------------------------------------------------------

#: The smallest normal E4M3, 2^-6, and E5M2, 2^-14.
_E4M3_SMALLEST_NORMAL = math.ldexp(1.0, -6)
_E5M2_SMALLEST_NORMAL = math.ldexp(1.0, -14)


def _float8_operand(value: Any) -> tuple[int, float | None]:
    """The sign bit (0x80 or 0) and the binary64 magnitude of a number to narrow, ``None`` for
    a magnitude beyond binary64 (an ``int`` too large for it). A NaN is returned as NaN, its
    sign read from its bits."""
    if isinstance(value, str | bytes | bytearray):
        raise TypeError(f"a float8 element is a number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        # An int beyond binary64 is beyond every float8 as well.
        return (0x80 if value < 0 else 0), None
    double: int = struct.unpack("<Q", struct.pack("<d", number))[0]
    return (0x80 if double >> 63 else 0), abs(number)


def float8_e4m3_bits(value: float, saturate: bool = False) -> int:
    """The ``Float8E4M3`` (OCP E4M3, ``float8_e4m3fn``) bit pattern nearest to ``value``, a tie
    going to the even significand (docs/tensor-quantized.md, "Narrowing"). The number is narrowed
    from binary64 directly, never through binary32 or binary16, so it rounds once; a number that
    is not a float (an ``int``, a ``Fraction``) is converted to binary64 first.

    * A magnitude above 464 and an infinity overflow: by default to the NaN of the sign, ``0x7F``
      or ``0xFF``; with ``saturate``, to ±448, ``0x7E`` or ``0xFE``. 464 itself rounds to 448.
    * A magnitude of 2^-10 (half the smallest subnormal) or below is a zero of the sign.
    * A NaN is the NaN of its sign, ``0x7F`` or ``0xFF``, whatever its payload and with or
      without ``saturate``."""
    sign, magnitude = _float8_operand(value)
    if magnitude is not None and math.isnan(magnitude):
        # saturate does not change a NaN.
        return sign | 0x7F
    if magnitude is None or magnitude > 464:
        # An infinity is above 464 too.
        return sign | (0x7E if saturate else 0x7F)
    if magnitude == 0:
        return sign
    if magnitude < _E4M3_SMALLEST_NORMAL:
        # A count of 2^-9 units. One that rounds up to 8 is the smallest normal number, which
        # is the same bits. Scaling by a power of two is exact; round() ties to even.
        return sign | round(math.ldexp(magnitude, 9))
    # A normal number: frexp gives magnitude = m * 2^e with m in [0.5, 1).
    exponent = math.frexp(magnitude)[1] - 1
    significand = round(math.ldexp(magnitude, 3 - exponent))  # in [8, 16]
    if significand == 16:
        significand = 8
        exponent += 1
    return sign | ((exponent + 7) << 3) | (significand - 8)


def float8_e4m3_value(bits: int) -> float:
    """The value of a ``Float8E4M3`` bit pattern. Exact: exponent 0 is the subnormal
    ``m × 2^-9``, exponents 1 to 15 are ``(1 + m/8) × 2^(e-7)``, and ``S.1111.111`` is a NaN of
    sign S."""
    if not 0 <= bits <= 0xFF:
        raise ValueError(f"{bits} is not a float8 bit pattern (0 to 0xFF).")
    negative = bool(bits & 0x80)
    exponent = (bits >> 3) & 0xF
    fraction = bits & 0x7
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, -1.0 if negative else 1.0)
    if exponent == 0:
        magnitude = math.ldexp(fraction, -9)
    else:
        magnitude = math.ldexp(8 + fraction, exponent - 10)
    return -magnitude if negative else magnitude


def float8_e5m2_bits(value: float, saturate: bool = False) -> int:
    """The ``Float8E5M2`` (OCP E5M2, ``float8_e5m2``) bit pattern nearest to ``value``, a tie
    going to the even significand (docs/tensor-quantized.md, "Narrowing"). The number is narrowed
    from binary64 directly, never through binary32 or binary16, so it rounds once; a number that
    is not a float is converted to binary64 first.

    * A magnitude of 61440 or more (halfway between 57344 and 2^16) overflows: by default to the
      infinity of the sign, ``0x7C`` or ``0xFC``; with ``saturate``, to ±57344, ``0x7B`` or
      ``0xFB``. An infinity is kept, or with ``saturate`` becomes ±57344.
    * A magnitude of 2^-17 (half the smallest subnormal) or below is a zero of the sign.
    * A NaN is the quiet NaN of its sign, ``0x7E`` or ``0xFE``, whatever its payload and with or
      without ``saturate``."""
    sign, magnitude = _float8_operand(value)
    if magnitude is not None and math.isnan(magnitude):
        # The quiet NaN of the sign, whatever the payload; saturate does not change it.
        return sign | 0x7E
    if magnitude is None or magnitude >= 61440:
        return sign | (0x7B if saturate else 0x7C)
    if magnitude == 0:
        return sign
    if magnitude < _E5M2_SMALLEST_NORMAL:
        # A count of 2^-16 units; one that rounds up to 4 is the smallest normal number.
        return sign | round(math.ldexp(magnitude, 16))
    exponent = math.frexp(magnitude)[1] - 1
    significand = round(math.ldexp(magnitude, 2 - exponent))  # in [4, 8]
    if significand == 8:
        significand = 4
        exponent += 1
    return sign | ((exponent + 15) << 2) | (significand - 4)


def float8_e5m2_value(bits: int) -> float:
    """The value of a ``Float8E5M2`` bit pattern: the value of the binary16 whose upper byte
    it is. Exact; exponent 31 is an infinity or, with a fraction, a NaN of the sign."""
    if not 0 <= bits <= 0xFF:
        raise ValueError(f"{bits} is not a float8 bit pattern (0 to 0xFF).")
    value: float = struct.unpack("<e", (bits << 8).to_bytes(2, "little"))[0]
    return value


def _float8_narrower(element: int) -> Any:
    return float8_e4m3_bits if element == TruIdentifier.FLOAT8_E4M3 else float8_e5m2_bits


def _float8_widener(element: int) -> Any:
    return float8_e4m3_value if element == TruIdentifier.FLOAT8_E4M3 else float8_e5m2_value


def _is_float8(element: int) -> bool:
    return element in (TruIdentifier.FLOAT8_E4M3, TruIdentifier.FLOAT8_E5M2)


# ---- bfloat16 ----------------------------------------------------------------------------

#: Halfway between the largest finite bfloat16, (2 - 2^-7) * 2^127, and 2^128: 2^128 - 2^119.
_BFLOAT16_OVERFLOW = math.ldexp(1.0, 128) - math.ldexp(1.0, 119)
#: The smallest normal bfloat16 (and binary32), 2^-126.
_BFLOAT16_SMALLEST_NORMAL = math.ldexp(1.0, -126)


def bfloat16_bits(value: float) -> int:
    """The bfloat16 bit pattern nearest to ``value``, a tie going to the even significand.

    The number is rounded once, from binary64, not through binary32. A magnitude of
    ``2**128 - 2**119`` or more is an infinity of its sign; below ``2**-126`` the result is
    subnormal, and half the smallest subnormal or less is a zero that keeps its sign. A NaN keeps
    its sign and the top seven bits of its fraction, the lowest set when those are all zero. A
    number that is not a float (an ``int`` above ``2**53``, a ``Fraction``) is converted to
    binary64 first, as a JSON number is (docs/tensor-bfloat16.md)."""
    if isinstance(value, str | bytes | bytearray):
        raise TypeError(f"a bfloat16 element is a number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        # An int beyond binary64 is beyond bfloat16 as well.
        return 0xFF80 if value < 0 else 0x7F80
    if math.isnan(number):
        double: int = struct.unpack("<Q", struct.pack("<d", number))[0]
        payload = (double >> 45) & 0x7F
        return ((double >> 48) & 0x8000) | 0x7F80 | (payload or 1)
    sign = 0x8000 if math.copysign(1.0, number) < 0 else 0
    magnitude = abs(number)
    if magnitude == 0:
        return sign
    if magnitude >= _BFLOAT16_OVERFLOW:
        return sign | 0x7F80
    if magnitude < _BFLOAT16_SMALLEST_NORMAL:
        # A count of 2^-133 units. One that rounds up to 128 is the smallest normal number,
        # which is the same bits. Scaling by a power of two is exact; round() ties to even.
        return sign | round(math.ldexp(magnitude, 133))
    # A normal number: frexp gives magnitude = m * 2^e with m in [0.5, 1).
    exponent = math.frexp(magnitude)[1] - 1
    significand = round(math.ldexp(magnitude, 7 - exponent))  # in [128, 256]
    if significand == 256:
        significand = 128
        exponent += 1
    return sign | ((exponent + 127) << 7) | (significand - 128)


def bfloat16_value(bits: int) -> float:
    """The value of a bfloat16 bit pattern. Exact: every bfloat16 is a binary32 (a NaN stays a
    NaN of its sign, though a Python float may not keep its payload)."""
    if not 0 <= bits <= 0xFFFF:
        raise ValueError(f"{bits} is not a bfloat16 bit pattern (0 to 0xFFFF).")
    value: float = struct.unpack("<f", (bits << 16).to_bytes(4, "little"))[0]
    return value


def bfloat16_from_float32_bits(bits: int) -> int:
    """The bfloat16 bits of binary32 ``bits``: round to nearest, ties to even, on the low 16
    bits. A NaN keeps its sign and the top seven bits of its payload; when those are zero the
    lowest is set, so that it stays a NaN."""
    if not 0 <= bits <= 0xFFFF_FFFF:
        raise ValueError(f"{bits} is not a binary32 bit pattern (0 to 0xFFFFFFFF).")
    upper = bits >> 16
    if bits & 0x7F80_0000 == 0x7F80_0000 and bits & 0x7F_FFFF:
        return upper if upper & 0x7F else upper | 1
    rest = bits & 0xFFFF
    if rest > 0x8000 or (rest == 0x8000 and upper & 1):
        upper += 1
    return upper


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
        """A tensor from its elements as Python numbers, in row-major order. For ``BFloat16``
        each number is rounded to the nearest bfloat16 by :func:`bfloat16_bits`, and for the FP8
        types by :func:`float8_e4m3_bits` and :func:`float8_e5m2_bits` with the default rule: an
        overflow is NaN in ``Float8E4M3`` and an infinity in ``Float8E5M2``."""
        identifier = _element_identifier(element)
        items = list(values)
        try:
            if identifier == TruIdentifier.BFLOAT16:
                # Each number rounds once to the nearest bfloat16 (see bfloat16_bits).
                items = [bfloat16_bits(item) for item in items]
            elif _is_float8(identifier):
                narrow = _float8_narrower(identifier)
                items = [narrow(item) for item in items]
            packed = struct.pack(f"<{len(items)}{_FORMATS[identifier][0]}", *items)
        except (struct.error, TypeError, ValueError) as error:
            raise ValueError(
                f"The values are not all {tensor_element_name(identifier)} elements: {error}."
            ) from None
        return cls(identifier, shape, bytearray(packed))

    @classmethod
    def from_numpy(cls, array: Any) -> Tensor:
        """A tensor over the elements of an ``ndarray``. A C-contiguous little-endian array is
        not copied, so the tensor and the array share their elements. An array of
        ``ml_dtypes.bfloat16`` is a ``BFloat16`` tensor, and arrays of
        ``ml_dtypes.float8_e4m3fn`` and ``ml_dtypes.float8_e5m2`` are ``Float8E4M3`` and
        ``Float8E5M2`` tensors. Any other ml_dtypes type is refused by name."""
        numpy = _numpy()
        if numpy is None or not isinstance(array, numpy.ndarray):
            raise TypeError("Tensor.from_numpy takes a numpy.ndarray.")
        element = _array_element(array)
        if element == TruIdentifier.BFLOAT16:
            bits = numpy.ascontiguousarray(array).reshape(-1).view(numpy.uint16)
            bits = bits.astype("<u2", copy=False)
            return cls(TruIdentifier.BFLOAT16, array.shape, memoryview(bits.view(numpy.uint8)))
        if _is_float8(element):
            raw = numpy.ascontiguousarray(array).reshape(-1).view(numpy.uint8)
            return cls(element, array.shape, memoryview(raw))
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
        """The elements as Python numbers, in row-major order. ``BFloat16`` elements are
        widened exactly to floats (:func:`bfloat16_value`)."""
        count = len(self._data) // self.element_size
        items = list(struct.unpack_from(f"<{count}{_FORMATS[self.element][0]}", self._data))
        if self.element == TruIdentifier.BFLOAT16:
            return [bfloat16_value(bits) for bits in items]
        if _is_float8(self.element):
            widen = _float8_widener(self.element)
            return [widen(bits) for bits in items]
        return items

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
        :attr:`data` is, as for a tensor that was received. A ``BFloat16`` tensor needs
        ``ml_dtypes`` and gives an array of ``ml_dtypes.bfloat16``."""
        numpy = _numpy()
        if numpy is None:
            raise ImportError("NumPy is not installed (pip install esiur[numpy]).")
        if self.element == TruIdentifier.BFLOAT16:
            ml_dtypes = _ml_dtypes()
            if ml_dtypes is None:
                # Never as uint16: it would read back as integers and be sent as UInt16.
                raise ImportError(
                    "A BFloat16 tensor needs ml_dtypes to be an ndarray (pip install esiur[ml])."
                )
            bits = numpy.frombuffer(self._data, dtype="<u2")
            if sys.byteorder != "little":
                bits = bits.astype("=u2")
            return bits.view(ml_dtypes.bfloat16).reshape(self.shape)
        if _is_float8(self.element):
            ml_dtypes = _ml_dtypes()
            if ml_dtypes is None:
                # Never as uint8: it would read back as integers and be sent as UInt8.
                raise ImportError(
                    f"A {tensor_element_name(self.element)} tensor needs ml_dtypes to be an "
                    "ndarray (pip install esiur[ml])."
                )
            dtype = getattr(ml_dtypes, _FORMATS[self.element][1])
            return numpy.frombuffer(self._data, dtype=numpy.uint8).view(dtype).reshape(self.shape)
        return numpy.frombuffer(self._data, dtype=_FORMATS[self.element][1]).reshape(self.shape)

    # ---- array protocols ----------------------------------------------------------------

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        """``numpy.asarray(t)`` and ``numpy.array(t)``: the :meth:`to_numpy` view, with NumPy 2
        semantics for ``dtype`` and ``copy``. ``copy=None`` copies only to convert to another
        ``dtype``; ``copy=False`` refuses to (``ValueError``); ``copy=True`` always gives a
        new, writable array. The view is read-only when :attr:`data` is, as for a received
        tensor (see :func:`set_writable_tensors`).

        ``BFloat16``, ``Float8E4M3`` and ``Float8E5M2`` are arrays of the ``ml_dtypes`` type of
        the same name. Without ml_dtypes they have no NumPy dtype: with no ``dtype`` they raise
        ``ImportError``, as :meth:`to_numpy` does (never ``uint16`` or ``uint8``, which would
        read back as integers); with a floating ``dtype``, such as
        ``numpy.asarray(t, dtype=numpy.float32)``, they are widened exactly (a copy)."""
        numpy = _numpy()
        if numpy is None:
            raise ImportError("NumPy is not installed (pip install esiur[numpy]).")
        if self.element in _ML_DTYPES.values() and _ml_dtypes() is None:
            if dtype is None:
                raise ImportError(
                    f"A {tensor_element_name(self.element)} tensor needs ml_dtypes to be an "
                    "ndarray (pip install esiur[ml]); or ask for a dtype, such as "
                    "numpy.asarray(t, dtype=numpy.float32)."
                )
            if copy is False:
                raise ValueError(
                    f"A {tensor_element_name(self.element)} tensor cannot be a {dtype} array "
                    "without a copy."
                )
            return self._widened(numpy).astype(dtype, copy=False)
        array = self.to_numpy()
        if dtype is not None and numpy.dtype(dtype) != array.dtype:
            if copy is False:
                raise ValueError(
                    f"{self} cannot be a {numpy.dtype(dtype)} array without a copy."
                )
            return array.astype(dtype)
        return array.copy() if copy else array

    def _widened(self, numpy: Any) -> Any:
        """The elements of a ``BFloat16`` or FP8 tensor as ``float32``, exactly, without
        ml_dtypes."""
        if self.element == TruIdentifier.BFLOAT16:
            bits = numpy.frombuffer(self._data, dtype="<u2").astype(numpy.uint32) << 16
            return bits.view(numpy.float32).reshape(self.shape)
        widen = _float8_widener(self.element)
        table = numpy.array([widen(bits) for bits in range(256)], dtype=numpy.float32)
        return table[numpy.frombuffer(self._data, dtype=numpy.uint8)].reshape(self.shape)

    def __dlpack_device__(self) -> tuple[int, int]:
        """``(kDLCPU, 0)``: the elements are in host memory."""
        return (1, 0)

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        """A DLPack capsule over the elements, for ``torch.from_dlpack(t)``,
        ``numpy.from_dlpack(t)`` and any other consumer; NumPy is not needed. Nothing is copied
        unless ``copy`` is true (or this host is big-endian and an element has more than one
        byte). Every element type is exported: ``BFloat16`` as ``kDLBfloat``, ``Float8E4M3`` as
        ``kDLFloat8_e4m3fn``, ``Float8E5M2`` as ``kDLFloat8_e5m2`` and ``Bool`` as ``kDLBool``;
        a consumer that does not know a type refuses it.

        A consumer that passes ``max_version`` of 1.0 or later gets a versioned capsule
        (DLPack 1.x), which says when the elements are read-only, as they are for a received
        tensor. NumPy honours that flag; PyTorch ignores it, so a ``torch`` tensor made from a
        read-only tensor must not be written to. An older consumer gets the legacy capsule,
        which cannot say so, and a read-only tensor is then refused with ``BufferError``
        unless ``copy=True``. :func:`set_writable_tensors` makes received tensors writable,
        which every consumer takes as it is."""
        from . import _dlpack

        if stream is not None:
            raise ValueError("A tensor is on the CPU; DLPack stream must be None.")
        if dl_device is not None and tuple(dl_device) != (_dlpack.CPU, 0):
            raise BufferError(f"A tensor is on the CPU; it cannot be exported to {dl_device}.")
        versioned = max_version is not None and max_version[0] >= 1
        swap = sys.byteorder == "big" and self.element_size > 1
        if copy is False and swap:
            raise BufferError("The elements are little-endian; this host needs a copy.")
        if copy or swap:
            source: Any = _dlpack.native_copy(self._data, self.element_size)
            flags = _dlpack.IS_COPIED
        else:
            if self._data.readonly and not versioned:
                raise BufferError(
                    f"{self} is read-only, and the consumer asked for a DLPack version that "
                    "cannot say so. Pass copy=True, or see esiur.data.set_writable_tensors."
                )
            source = self._data
            flags = _dlpack.READ_ONLY if self._data.readonly else 0
        return _dlpack.capsule(source, self.element, self.shape, versioned, flags)

    def __buffer__(self, flags: int) -> memoryview:
        """``memoryview(t)`` (Python 3.12 and later): a view of the elements with their format
        and shape, such as ``"f"`` and ``(2, 3)``; nothing is copied, and it is read-only when
        :attr:`data` is. Python 3.10 and 3.11 do not call this method: there, :attr:`data`
        is the buffer (the bytes of the elements), and ``memoryview(t.data).cast("f", t.shape)``
        is the typed view.

        ``BFloat16`` and the FP8 types have no buffer format, and are refused with
        ``BufferError``; :attr:`data` gives their bits. Their bits as ``"H"`` or ``"B"`` would
        be integers to every reader, and NumPy reads a buffer before ``__array__``, so
        ``numpy.asarray(t)`` would be ``uint16``: refused, it falls back to :meth:`__array__`
        and gets the ml_dtypes type. A tensor of more than one byte per element is refused on
        a big-endian host, where its little-endian elements have no native format, and a
        tensor with a dimension of size 0 and a rank above one, which a memoryview cannot
        shape."""
        code = _BUFFER_FORMATS.get(self.element)
        name = tensor_element_name(self.element)
        if code is None:
            raise BufferError(f"{name} has no buffer format; Tensor.data gives its bits.")
        if sys.byteorder == "big" and self.element_size > 1:
            raise BufferError(f"{name} elements are little-endian; Tensor.data gives the bytes.")
        if flags & _PYBUF_WRITABLE and self._data.readonly:
            raise BufferError(f"{self} is read-only.")
        data: Any = self._data  # the format is known only at run time
        if 0 in self.shape:
            if self.rank > 1:
                raise BufferError(f"{self} has no elements; a memoryview cannot take its shape.")
            return cast(memoryview, data.cast(code))
        return cast(memoryview, data.cast(code, self.shape))

    def __release_buffer__(self, view: memoryview) -> None:
        view.release()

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


def _array_element(array: Any) -> int:
    """The element type of an ``ndarray``, as :meth:`Tensor.from_numpy` takes it."""
    dtype = array.dtype
    # By name first: the ml_dtypes types are told apart by name, not by kind and size.
    named = _ml_dtype_element(dtype)
    if named is not None:
        return int(named)
    element = _NUMPY_KINDS.get((dtype.kind, dtype.itemsize))
    if element is None:
        raise TypeError(f"NumPy dtype {dtype} is not a tensor element type.")
    return element


def tensor_descriptor(value: Any) -> TruTensor | None:
    """The descriptor of a tensor (a :class:`Tensor` or a ``numpy.ndarray``) without converting
    an array: nothing is copied, even for an array that is not contiguous. ``None`` for anything
    else; ``TypeError`` for an array whose dtype is not a tensor element type."""
    if isinstance(value, Tensor):
        return value.descriptor
    numpy = sys.modules.get("numpy")
    if numpy is None or not isinstance(value, numpy.ndarray):
        return None
    return TruTensor(_array_element(value), tuple(int(size) for size in value.shape))


def tensor_byte_length(value: Any) -> int:
    """Bytes of the elements of a tensor (a :class:`Tensor` or a ``numpy.ndarray``), as they
    travel, without converting an array: nothing is copied, even for an array that is not
    contiguous. Raises ``TypeError`` for anything else, and for an array whose dtype is not a
    tensor element type."""
    if isinstance(value, Tensor):
        return len(value.data)
    numpy = sys.modules.get("numpy")
    if numpy is None or not isinstance(value, numpy.ndarray):
        raise TypeError("A tensor is a Tensor or a numpy.ndarray.")
    _array_element(value)
    return int(value.size) * int(value.dtype.itemsize)


def is_tensor(value: Any) -> bool:
    """Whether ``value`` is a :class:`Tensor` or a ``numpy.ndarray``."""
    if isinstance(value, Tensor):
        return True
    numpy = sys.modules.get("numpy")
    return numpy is not None and isinstance(value, numpy.ndarray)


def tensor_value(tensor: Tensor) -> Any:
    """What a decoded tensor is handed to the application as: an ``ndarray`` under the NumPy
    mapping (see :func:`set_numpy_mapping`), the :class:`Tensor` otherwise. A ``BFloat16`` or
    FP8 tensor stays a :class:`Tensor` when ``ml_dtypes`` is not installed. Under
    :func:`set_writable_tensors` a read-only tensor is copied first."""
    if _writable_tensors and tensor.data.readonly:
        tensor = tensor.copy()
    if _numpy_mapping is False:
        return tensor
    if _numpy() is None:
        return tensor
    if tensor.element in _ML_DTYPES.values() and _ml_dtypes() is None:
        return tensor
    return tensor.to_numpy()


def describe_tensor_mismatch(declared: Tru | None, value: Any) -> str | None:
    """Why a declared type does not accept a tensor, as the end of a sentence that starts with
    the member: ``is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].``
    ``None`` when the tensor is accepted, and when the declaration or the value is not a tensor.
    A ragged declaration or value is described the same way:
    ``is declared Ragged<Int32>[*,~] and cannot hold Tensor<Int32>[2,3].``"""
    from .ragged import value_descriptor
    from .tru import TruRagged

    if not isinstance(declared, TruTensor | TruRagged):
        return None
    # The descriptor alone: an array that is not contiguous is not copied to check it. A ragged
    # declaration accepts no tensor and a tensor declaration no ragged value
    # (docs/tensor-ragged.md, "Type descriptor").
    descriptor = value_descriptor(value)
    if descriptor is None or declared.accepts(descriptor):
        return None
    text = str(declared)
    if declared.nullable:
        text = text[:-1]
    return f"is declared {text} and cannot hold {descriptor}."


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
    "bfloat16_bits",
    "bfloat16_from_float32_bits",
    "bfloat16_value",
    "describe_missing_region",
    "describe_tensor_mismatch",
    "dtype_name",
    "float8_e4m3_bits",
    "float8_e4m3_value",
    "float8_e5m2_bits",
    "float8_e5m2_value",
    "is_tensor",
    "region_fits",
    "set_numpy_mapping",
    "set_writable_tensors",
    "tensor_byte_length",
    "tensor_descriptor",
    "tensor_value",
]
