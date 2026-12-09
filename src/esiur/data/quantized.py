"""``Esiur.QuantizedTensor``: quantized values and the parameters that give them meaning
(docs/tensor-quantized.md of esiur-dotnet).

The record is a well-known definition: every library has it built in, as TypeDef
``0xFFFFFFFFFFFFFF01``, so it travels without a definition fetch and a connection without a
registry composes and decodes it. Its seven fields are named as on the wire (``Axis``,
``BlockSize``, ...), since the record codec reads and sets a field by its wire name::

    real[i] = (Values[i] - ZeroPoint[j]) * Scale[j]          ZeroPoint None counts as 0

The codec never validates a record; :meth:`QuantizedTensor.validate` checks it by the rules of
"Validation", from element types and shapes alone, and :meth:`~QuantizedTensor.dequantize`,
:meth:`~QuantizedTensor.from_leased` and the conversions validate first.

The conversions take and return NumPy arrays and PyTorch tensors. NumPy is needed by
:meth:`~QuantizedTensor.dequantize` and the conversions; ``torch`` is imported only inside the
PyTorch conversions and ``onnx`` never: the ONNX conversion works on the arrays
``onnx.numpy_helper`` gives and takes. The 4-bit and FP8 arrays are those of ``ml_dtypes``.
"""

from __future__ import annotations

import asyncio
import importlib
import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, NoReturn

from .ragged import RaggedTensor
from .tensor import (
    _FORMATS,
    Tensor,
    TensorDeclarationError,
    _ml_dtypes,
    _numpy,
    as_tensor,
    float8_e4m3_bits,
    float8_e4m3_value,
    float8_e5m2_bits,
    float8_e5m2_value,
    tensor_descriptor,
)
from .tensor_head import TensorHead
from .torch_tensors import to_torch
from .tru import Tru, TruIdentifier, TruTensor, tensor_element_name
from .widths import Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64


class QuantizedPacking:
    """The codes of :attr:`QuantizedTensor.Packing` (docs/tensor-quantized.md, "Packing"). Codes
    4 to 255 are reserved: a record with one still decodes and validates by the reduced rules,
    and only the helpers that unpack or dequantize refuse it. A plain ``int``, not an enum, as on
    the wire."""

    #: ``Values`` holds one element per element.
    NONE = 0
    #: 4 bits, two's complement, -8 to 7; the first element in the low nibble.
    INT4 = 1
    #: 4 bits, 0 to 15; the first element in the low nibble.
    UINT4 = 2
    #: OCP MX FP4: 1 sign, 2 exponent bits with bias 1, 1 fraction bit; ±0.5 to ±6, no NaN or
    #: infinity; the first element in the low nibble.
    FLOAT4_E2M1 = 3


_PACKING_NAMES = ("none", "Int4", "UInt4", "Float4E2M1")

#: The element types ``Values`` may have (rule 1 of "Validation").
_QUANTIZED_ELEMENTS = frozenset(
    {
        TruIdentifier.INT8,
        TruIdentifier.UINT8,
        TruIdentifier.INT16,
        TruIdentifier.UINT16,
        TruIdentifier.INT32,
        TruIdentifier.FLOAT8_E4M3,
        TruIdentifier.FLOAT8_E5M2,
    }
)

#: The integer elements and their range.
_INTEGER_RANGES: dict[int, tuple[int, int]] = {
    TruIdentifier.INT8: (-128, 127),
    TruIdentifier.UINT8: (0, 255),
    TruIdentifier.INT16: (-32768, 32767),
    TruIdentifier.UINT16: (0, 65535),
    TruIdentifier.INT32: (-(1 << 31), (1 << 31) - 1),
}

_FLOAT8 = (TruIdentifier.FLOAT8_E4M3, TruIdentifier.FLOAT8_E5M2)

#: ONNX ``TensorProto`` data types of the ``Values`` elements, and of the packings.
_ONNX_TYPES: dict[int, int] = {
    TruIdentifier.UINT8: 2,
    TruIdentifier.INT8: 3,
    TruIdentifier.UINT16: 4,
    TruIdentifier.INT16: 5,
    TruIdentifier.INT32: 6,
    TruIdentifier.FLOAT8_E4M3: 17,
    TruIdentifier.FLOAT8_E5M2: 19,
}
_ONNX_PACKED_TYPES: dict[int, int] = {
    QuantizedPacking.UINT4: 21,
    QuantizedPacking.INT4: 22,
    QuantizedPacking.FLOAT4_E2M1: 23,
}
#: ONNX types that are refused by name.
_ONNX_REFUSED_TYPES: dict[int, str] = {
    18: "float8e4m3fnuz",
    20: "float8e5m2fnuz",
    25: "uint2",
    26: "int2",
}
#: NumPy names of the ``Values`` elements.
_VALUE_DTYPES: dict[str, int] = {
    "int8": TruIdentifier.INT8,
    "uint8": TruIdentifier.UINT8,
    "int16": TruIdentifier.INT16,
    "uint16": TruIdentifier.UINT16,
    "int32": TruIdentifier.INT32,
    "float8_e4m3fn": TruIdentifier.FLOAT8_E4M3,
    "float8_e5m2": TruIdentifier.FLOAT8_E5M2,
}
#: ml_dtypes names of the 4-bit types and their packing.
_PACKED_DTYPES: dict[str, int] = {
    "int4": QuantizedPacking.INT4,
    "uint4": QuantizedPacking.UINT4,
    "float4_e2m1fn": QuantizedPacking.FLOAT4_E2M1,
}
_PACKED_NAMES = {packing: name for name, packing in _PACKED_DTYPES.items()}


class QuantizedTensorError(TensorDeclarationError):
    """A :class:`QuantizedTensor` that breaks a rule of "Validation"
    (docs/tensor-quantized.md). The message is the rule's, the same in every library, so it is
    passed on as it is: at a member boundary a refusal is answered with Execution
    ``RuntimeException`` and this message."""


def _fail(message: str) -> NoReturn:
    raise QuantizedTensorError(f"QuantizedTensor {message}")


def _descriptor_of(field: Any) -> TruTensor | str | None:
    """The element and shape of a field as a descriptor: from the tensor, or from the head of a
    lease (a ``TensorLease`` handle, a :class:`~esiur.data.LeaseRef`) or a
    :class:`~esiur.data.TensorHead`. ``None`` for ``None``; the name of the type for anything
    else."""
    if field is None:
        return None
    if isinstance(field, TensorHead):
        # A ragged head names its ragged descriptor, which rule 1 refuses.
        return field.descriptor if field.ragged is None else str(field)
    if isinstance(field, RaggedTensor):
        # Rule 1 refuses a ragged value by its descriptor (docs/tensor-ragged.md, "Quantized
        # tensors").
        return str(field)
    try:
        descriptor = tensor_descriptor(field)
    except TypeError:
        return type(field).__name__
    if descriptor is not None:
        return descriptor
    head = getattr(field, "head", None)
    if isinstance(head, TensorHead):
        return head.descriptor if head.ragged is None else str(head)
    return type(field).__name__


def _shape(descriptor: TruTensor) -> tuple[int, ...]:
    return tuple(size or 0 for size in descriptor.sizes or ())


def _listed(shape: Sequence[int]) -> str:
    return "[" + ",".join(str(size) for size in shape) + "]"


#: The largest value of a field declared ``UInt8`` (``Axis``, ``Packing``).
_UINT8_MAX = 0xFF
#: The largest value of a field declared ``UInt32`` (``BlockSize``, ``Width``).
_UINT32_MAX = 0xFFFFFFFF


#: The width wrappers an integer field may hold when a record is built in code.
_INTEGER_WRAPPERS = (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)


def _integer_value(value: Any) -> int | None:
    """The integer a field holds, whatever integer type it was decoded or built as: an ``int``
    (``Int128`` and ``UInt128`` too), a width wrapper, or a ``float`` with a finite integral
    value. ``None`` for anything else, ``bool`` included."""
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, _INTEGER_WRAPPERS):
        return int(value.value)
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _named(value: Any) -> str:
    """A value that is not an integer, named by its text (rule 0 pins no text for it)."""
    if isinstance(value, float):
        return str(value)
    return repr(value)


def _integer_field(name: str, value: Any, maximum: int, nullable: bool = False) -> int | None:
    """Rule 0 for one field: the value, whatever type it was decoded as, is an integer from 0
    to ``maximum`` (``None`` too where ``nullable``); the result is a plain ``int``."""
    allowed = f"{'null or ' if nullable else ''}an integer from 0 to {maximum}"
    if value is None:
        if nullable:
            return None
        _fail(f"`{name}` must be {allowed}, not Null.")
    number = _integer_value(value)
    if number is not None and 0 <= number <= maximum:
        return number
    _fail(f"`{name}` must be {allowed}, not {number if number is not None else _named(value)}.")


class _IntegerFields(NamedTuple):
    """The integer fields of a record after rule 0, as plain ``int`` values."""

    axis: int | None
    block_size: int
    packing: int
    width: int


def _integer_fields(record: QuantizedTensor) -> _IntegerFields:
    """Rule 0 of "Validation": ``Axis``, ``BlockSize``, ``Packing`` and ``Width`` in that order,
    by value, so a field a peer sent as another integer type passes when its value is in
    range."""
    axis = _integer_field("Axis", record.Axis, _UINT8_MAX, nullable=True)
    block_size = _integer_field("BlockSize", record.BlockSize, _UINT32_MAX)
    packing = _integer_field("Packing", record.Packing, _UINT8_MAX)
    width = _integer_field("Width", record.Width, _UINT32_MAX)
    assert block_size is not None and packing is not None and width is not None
    return _IntegerFields(axis, block_size, packing, width)


@dataclass(eq=False)
class QuantizedTensor:
    """``Esiur.QuantizedTensor`` (docs/tensor-quantized.md): quantized values and their scale,
    zero point, axis, block size and packing, ``real[i] = (Values[i] - ZeroPoint[j]) * Scale[j]``.

    * Per tensor: ``Scale`` has rank 0, ``Axis`` is ``None``, ``BlockSize`` is 0.
    * Per axis: ``Scale`` has rank 1 and the logical size of dimension ``Axis``.
    * Blocked: ``Scale`` has the logical shape except at ``Axis``, where it is
      ``ceil(D / BlockSize)``.

    The tensor fields hold a :class:`~esiur.data.Tensor` or a ``numpy.ndarray``; under the handle
    API a field that was a head holds a ``TensorLease`` (:meth:`from_leased` loads them). The four
    integer fields hold plain ``int`` values and are written as their declared unsigned types. A
    decoded record keeps them as the wire gave them (a peer may send ``BlockSize`` as a ``UInt64``
    or ``Null`` in ``Width``): rule 0 of :meth:`validate` checks them by value, and a field out of
    its declared range is written again as it was received.

    The fields are named as on the wire and declared in the order of the definition, which is
    frozen at 4.0: a later form is a new definition with a new id, never a change to this one. A
    record is checked by :meth:`validate` where it meets a member, never by the parser, and it is
    not copied when it is set: it must not be changed in place afterwards."""

    #: The dimension of the logical shape the scale runs along; ``None`` when the scale is per
    #: tensor.
    Axis: int | None = None
    #: Elements per block along ``Axis`` for blocked quantization; 0 when not blocked.
    BlockSize: int = 0
    #: How ``Values`` is packed (:class:`QuantizedPacking`); 0 when it is not.
    Packing: int = 0
    #: The scale: a ``Float32`` tensor of rank 0 (per tensor), 1 (per axis) or the logical rank
    #: (blocked).
    Scale: Any = None
    #: The quantized values: a tensor of ``Int8``, ``UInt8``, ``Int16``, ``UInt16``, ``Int32`` or
    #: an FP8 type; ``UInt8`` rows of 4-bit codes with a packing.
    Values: Any = None
    #: The logical size of the last dimension when ``Packing`` is not 0; 0 otherwise.
    Width: int = 0
    #: A tensor of the shape of ``Scale``, or ``None`` for zero.
    ZeroPoint: Any = None

    # ---- validation ---------------------------------------------------------------------

    def validate(self) -> None:
        """Check the record by the rules of "Validation", in their order, from the element
        types and shapes alone: no element is read. A field that is a lease (a ``TensorLease``,
        a ``LeaseRef``) or a head is checked by the element and shape of its head. For a packing
        code this library does not know, the check is reduced to rule 1, ``Values`` of ``UInt8``
        with rank 1 or more, ``Width`` 0 only for an empty last dimension, and rule 3.

        Rule 0 comes first: ``Axis`` (``None`` or 0 to 255), ``BlockSize`` (0 to 4294967295),
        ``Packing`` (0 to 255) and ``Width`` (0 to 4294967295) hold integers in range, of
        whatever integer type they were decoded as; a ``float`` with an integral value passes too.

        Raises :class:`QuantizedTensorError` with the message of the first rule that fails."""
        # Rule 0: the integer fields, whatever integer type they were decoded as.
        axis, block_size, packing, width = _integer_fields(self)

        # Rule 1: the element of Values.
        values = _descriptor_of(self.Values)
        if values is None:
            _fail("`Values` must be a tensor of a quantized element type, not Null.")
        if isinstance(values, str):
            _fail(f"`Values` must be a tensor of a quantized element type, not {values}.")
        assert isinstance(values, TruTensor)
        if values.element not in _QUANTIZED_ELEMENTS:
            _fail(
                "`Values` must be a tensor of a quantized element type, not "
                f"{tensor_element_name(values.element)}."
            )

        # Rule 2: the packing and the width.
        known = packing < len(_PACKING_NAMES)
        named = f"packing {_PACKING_NAMES[packing] if known else packing}"
        shape = _shape(values)
        logical = shape
        if packing != 0:
            if values.element != TruIdentifier.UINT8 or not shape:
                _fail(
                    f"`Values` with {named} must be a tensor of UInt8 of rank 1 or more, "
                    f"not {values}."
                )
            last = shape[-1]
            if known:
                needed = (width + 1) // 2
                if last != needed:
                    _fail(
                        f"`Values` with {named} and width {width} must have {needed} in its last "
                        f"dimension, not {last}."
                    )
            elif width == 0 and last != 0:
                _fail(f"`Width` 0 with {named} needs 0 in the last dimension of `Values`, not {last}.")
            logical = (*shape[:-1], width)
        elif width != 0:
            _fail(f"`Width` must be 0 without a packing, not {width}.")

        # Rule 3: a scale, and an axis inside the values.
        scale = _descriptor_of(self.Scale)
        if scale is None:
            _fail("`Scale` must not be null.")
        if isinstance(scale, str):
            _fail(f"`Scale` must be a tensor of Float32, not {scale}.")
        assert isinstance(scale, TruTensor)
        # The field is declared Tensor<Float32>; a scale of another element, which only a record
        # built in code can hold, is refused rather than widened unrounded.
        if scale.element != TruIdentifier.FLOAT32:
            _fail(f"`Scale` must be a tensor of Float32, not {scale}.")
        if axis is not None and axis >= len(logical):
            _fail(f"`Axis` {axis} is outside values of rank {len(logical)}.")

        if not known:
            return

        # Rule 4: the scale has one of the three forms, chosen by its rank and the block size.
        scale_shape = _shape(scale)
        if not scale_shape:
            if axis is not None or block_size != 0:
                _fail("`Scale` of rank 0 must have a null `Axis` and block size 0.")
        elif axis is None:
            _fail(f"`Scale` of rank {len(scale_shape)} needs an `Axis`.")
        elif block_size == 0:
            if len(scale_shape) != 1 or scale_shape[0] != logical[axis]:
                _fail(
                    f"`Scale` is {scale} and the values have {logical[axis]} along axis {axis}."
                )
        else:
            needed_shape = tuple(
                -(-size // block_size) if i == axis else size for i, size in enumerate(logical)
            )
            if scale_shape != needed_shape:
                _fail(
                    f"`Scale` is {scale}; block size {block_size} on axis {axis} of "
                    f"{_listed(logical)} needs {_listed(needed_shape)}."
                )

        # Rule 5: the zero point.
        zero_point = _descriptor_of(self.ZeroPoint)
        if packing == QuantizedPacking.FLOAT4_E2M1:
            if zero_point is not None:
                _fail("`ZeroPoint` must be null with packing Float4E2M1.")
            return
        element = (
            TruIdentifier.INT8
            if packing == QuantizedPacking.INT4
            else TruIdentifier.UINT8
            if packing == QuantizedPacking.UINT4
            else values.element
        )
        if zero_point is not None and (
            isinstance(zero_point, str)
            or zero_point.element != element
            or _shape(zero_point) != scale_shape
        ):
            _fail(
                f"`ZeroPoint` must be null or a tensor of {tensor_element_name(element)} with "
                f"shape {_listed(scale_shape)}."
            )

    # ---- the values ---------------------------------------------------------------------

    @property
    def logical_shape(self) -> tuple[int, ...]:
        """The shape of the values: that of ``Values``, with the last dimension set to ``Width``
        when they are packed."""
        values = _descriptor_of(self.Values)
        if not isinstance(values, TruTensor):
            raise TypeError("QuantizedTensor `Values` is not a tensor.")
        shape = _shape(values)
        fields = _integer_fields(self)
        if fields.packing and shape:
            return (*shape[:-1], fields.width)
        return shape

    def dequantize(self) -> Any:
        """The real values, ``(Values[i] - ZeroPoint[j]) * Scale[j]``, as a ``numpy.ndarray`` of
        ``float32`` in the logical shape (docs/tensor-quantized.md, "Dequantization"). Evaluated
        in one order, so the bits are those of every library: value and zero point widened to
        binary64 and subtracted (exact), multiplied by the scale widened to binary64 (one
        rounding), and the product rounded once to ``float32``, nearest even. Packed 4-bit values
        are unpacked first. This is ONNX ``DequantizeLinear``.

        Raises :class:`QuantizedTensorError` with the message of :meth:`validate`, and
        ``ValueError`` ``Packing 9 is not known here.`` for a packing code this library does not
        know."""
        self.validate()
        numpy = _require_numpy("dequantize")
        axis, block_size, packing, width = _integer_fields(self)
        _known_packing(packing)
        values = _loaded(self.Values, "Values")
        scale = _loaded(self.Scale, "Scale")
        zero_point = _loaded(self.ZeroPoint, "ZeroPoint")
        assert values is not None and scale is not None
        logical = self.logical_shape

        real_values = _widened(values) if packing == 0 else _unpacked(values, packing, width)
        scales = _expanded(_widened(scale), logical, axis, block_size)
        zeros: Any = (
            0.0
            if zero_point is None
            else _expanded(_widened(zero_point), logical, axis, block_size)
        )
        with numpy.errstate(all="ignore"):
            real = (real_values - zeros) * scales
            # One rounding, binary64 to binary32, nearest even.
            # (ascontiguousarray would make a rank-0 result rank 1.)
            return numpy.broadcast_to(real, logical).astype(numpy.float32, order="C")

    # ---- the handle API -----------------------------------------------------------------

    @classmethod
    async def from_leased(cls, record: QuantizedTensor) -> QuantizedTensor:
        """A record received under the handle API (caller step 5 of docs/tensor-arguments.md),
        with a ``TensorLease`` handle in each field that was a head, made whole: it is validated
        against the heads first, so a record that fails loads nothing, then every leased field is
        loaded, all at once. The result is a new record with no handle left in it; the handles
        stay the caller's to release.

        Raises :class:`QuantizedTensorError` with the message of :meth:`validate`, ``TypeError``
        for a field that is a lease reference with no handle, and the error of a load."""
        record.validate()
        axis, block_size, packing, width = _integer_fields(record)

        async def load(field: Any, name: str) -> Any:
            if field is None or as_tensor_like(field):
                return field
            loader = getattr(field, "load", None)
            if not callable(loader):
                raise TypeError(
                    f"QuantizedTensor `{name}` is a lease reference with no handle to load it "
                    "from."
                )
            return await loader()

        scale, values, zero_point = await asyncio.gather(
            load(record.Scale, "Scale"),
            load(record.Values, "Values"),
            load(record.ZeroPoint, "ZeroPoint"),
        )
        return cls(
            Axis=axis,
            BlockSize=block_size,
            Packing=packing,
            Scale=scale,
            Values=values,
            Width=width,
            ZeroPoint=zero_point,
        )

    # ---- PyTorch ------------------------------------------------------------------------

    @classmethod
    def from_torch(cls, q: Any, strict: bool = False) -> QuantizedTensor:
        """A record from a PyTorch quantized tensor (``qint8``, ``quint8`` or ``qint32``, per
        tensor or per channel): ``Values`` from ``int_repr()``, ``Scale`` from ``q_scale()`` or
        ``q_per_channel_scales()``, ``ZeroPoint`` from the zero points (``None`` when all are 0)
        and ``Axis`` from ``q_per_channel_axis()``.

        PyTorch keeps scales as binary64; the record keeps ``Float32``, rounded to nearest even,
        which can change a scale in its last bits. With ``strict`` a scale that does not survive
        that rounding is refused. ``torch`` is imported here."""
        torch = importlib.import_module("torch")
        numpy = _require_numpy("from_torch")
        if not isinstance(q, torch.Tensor):
            raise TypeError("from_torch takes a torch.Tensor.")
        dtype_name = str(q.dtype).removeprefix("torch.")
        if dtype_name in ("float8_e4m3fnuz", "float8_e5m2fnuz"):
            raise TypeError(f"from_torch: {dtype_name} is not an element type.")
        if dtype_name in ("float8_e4m3fn", "float8_e5m2"):
            raise TypeError(
                f"from_torch: a {dtype_name} tensor is not quantized; give it with its scale to "
                "from_float8."
            )
        if not q.is_quantized:
            raise TypeError(f"from_torch: a {dtype_name} tensor is not quantized.")
        elements = {
            "qint8": TruIdentifier.INT8,
            "quint8": TruIdentifier.UINT8,
            "qint32": TruIdentifier.INT32,
        }
        element = elements.get(dtype_name)
        if element is None:
            raise TypeError(f"from_torch: {dtype_name} is not supported in this version.")
        scheme = str(q.qscheme()).removeprefix("torch.")
        values = numpy.array(q.int_repr().detach().cpu().numpy(), order="C")
        if scheme in ("per_tensor_affine", "per_tensor_symmetric"):
            scales = numpy.asarray(float(q.q_scale()), dtype=numpy.float64)
            zeros = numpy.asarray(int(q.q_zero_point()), dtype=numpy.int64)
            axis: int | None = None
        elif scheme in ("per_channel_affine", "per_channel_symmetric"):
            scales = q.q_per_channel_scales().detach().cpu().to(torch.float64).numpy()
            zeros = q.q_per_channel_zero_points().detach().cpu().to(torch.int64).numpy()
            axis = int(q.q_per_channel_axis())
        elif scheme == "per_channel_affine_float_qparams":
            raise TypeError(
                "from_torch: per_channel_affine_float_qparams is refused: the zero point is a "
                "float."
            )
        else:
            raise TypeError(f"from_torch: qscheme {scheme} is not supported.")
        scale = _float32_scale(scales, strict, "from_torch")
        record = cls(
            Axis=axis,
            BlockSize=0,
            Packing=0,
            Scale=scale,
            Values=_tensor_of(values, element),
            Width=0,
            ZeroPoint=_zero_point(zeros, element, "from_torch"),
        )
        record.validate()
        return record

    def to_torch(self) -> Any:
        """The PyTorch quantized tensor of a record whose ``Values`` is ``Int8``, ``UInt8`` or
        ``Int32``, per tensor or per axis, with ``BlockSize`` 0 and no packing. The scale widens
        to binary64 exactly. Any other record is refused with
        ``to_torch: PyTorch has no quantized tensor for this record.``"""
        self.validate()
        fields = _integer_fields(self)
        values = _loaded(self.Values, "Values")
        scale = _loaded(self.Scale, "Scale")
        zero_point = _loaded(self.ZeroPoint, "ZeroPoint")
        assert values is not None and scale is not None
        torch_types: dict[int, str] = {
            TruIdentifier.INT8: "int8",
            TruIdentifier.UINT8: "uint8",
            TruIdentifier.INT32: "int32",
        }
        if (
            values.element not in torch_types
            or fields.packing
            or fields.block_size
            or scale.rank > 1
        ):
            raise ValueError("to_torch: PyTorch has no quantized tensor for this record.")
        torch = importlib.import_module("torch")
        numpy = _require_numpy("to_torch")
        ints = numpy.frombuffer(values.data, dtype=_FORMATS[values.element][1]).reshape(
            values.shape
        )
        int_repr = torch.from_numpy(numpy.array(ints, dtype=torch_types[values.element]))
        scales = _widened(scale)
        zeros = (
            numpy.zeros(scale.shape, dtype=numpy.int64)
            if zero_point is None
            else _widened(zero_point).astype(numpy.int64)
        )
        if scale.rank == 0:
            return torch._make_per_tensor_quantized_tensor(
                int_repr, float(scales), int(zeros)
            )
        return torch._make_per_channel_quantized_tensor(
            int_repr,
            torch.from_numpy(numpy.array(scales, dtype=numpy.float64)),
            torch.from_numpy(numpy.array(zeros, dtype=numpy.int64)),
            fields.axis or 0,
        )

    @classmethod
    def from_float8(
        cls, values: Any, scale: Any, axis: int | None = None, block_size: int = 0
    ) -> QuantizedTensor:
        """A record from FP8 values and a separate scale, the scaled-matmul convention of
        PyTorch (the real value is the element times the scale): ``values`` a
        ``torch.float8_e4m3fn`` or ``torch.float8_e5m2`` tensor (or an ``ndarray`` of the
        ml_dtypes type of the same name), ``scale`` a tensor, an array or a number. The scale is
        per tensor (rank 0), per axis or blocked along ``axis`` (per-token-group scales);
        ``ZeroPoint`` is ``None``. ``axis`` is taken as by :func:`quantize_linear`. A
        two-dimensional block scale is expanded by the caller."""
        numpy = _require_numpy("from_float8")
        array = _plain_array(values)
        element = _VALUE_DTYPES.get(str(array.dtype))
        if element not in _FLOAT8:
            raise TypeError(
                f"from_float8: the values are {array.dtype}, not float8_e4m3fn or float8_e5m2."
            )
        scales = _plain_array(scale, numpy.float64)
        per_axis = _scheme("from_float8", "values", array.shape, scales.shape, axis, block_size, True)
        if per_axis is None:
            scales = scales.reshape(())
        record = cls(
            Axis=per_axis,
            BlockSize=0 if per_axis is None else block_size,
            Packing=0,
            Scale=_float32_scale(scales, False, "from_float8"),
            Values=_tensor_of(array, element),
            Width=0,
            ZeroPoint=None,
        )
        record.validate()
        return record

    def to_float8(self) -> tuple[Any, Any]:
        """The inverse of :meth:`from_float8`: for FP8 ``Values`` with ``ZeroPoint`` ``None``,
        the pair ``(values, scale)`` as ``torch`` tensors, the values as ``float8_e4m3fn`` or
        ``float8_e5m2`` and the scale as ``float32`` in the record's shape. Any other record is
        refused with ``to_float8: the record holds no FP8 values.``"""
        self.validate()
        values = _loaded(self.Values, "Values")
        scale = _loaded(self.Scale, "Scale")
        assert values is not None and scale is not None
        if (
            values.element not in _FLOAT8
            or self.ZeroPoint is not None
            or _integer_fields(self).packing
        ):
            raise ValueError("to_float8: the record holds no FP8 values.")
        torch = importlib.import_module("torch")
        numpy = _require_numpy("to_float8")
        fp8 = to_torch(values, copy=True)
        scales = numpy.frombuffer(scale.data, dtype="<f4").astype(numpy.float32)
        return fp8, torch.from_numpy(scales.reshape(scale.shape))

    # ---- ONNX ---------------------------------------------------------------------------

    @classmethod
    def from_onnx(
        cls,
        y: Any,
        y_scale: Any,
        y_zero_point: Any = None,
        axis: int = 1,
        block_size: int = 0,
        y_type: int | None = None,
    ) -> QuantizedTensor:
        """A record from the inputs and attributes of ONNX ``DequantizeLinear`` (the outputs of
        ``QuantizeLinear``), as NumPy arrays in the form ``onnx.numpy_helper.to_array`` gives:

        * ``y`` of ``int8``, ``uint8``, ``int16``, ``uint16``, ``int32``, ``float8_e4m3fn`` or
          ``float8_e5m2`` is ``Values`` of the same element. ``y`` of ``ml_dtypes.int4``,
          ``uint4`` or ``float4_e2m1fn``, unpacked in the logical shape, is packed into rows of
          ``UInt8`` with packing ``Int4``, ``UInt4`` or ``Float4E2M1``; so is an ``int8`` or
          ``uint8`` array of the values or 4-bit codes when ``y_type`` names the ``TensorProto``
          type (22, 21 or 23). The FNUZ types, ``int2``, ``uint2`` and the 6-bit types are
          refused by name.
        * ``y_scale`` of ``float32``, ``float16``, ``bfloat16`` or ``float8_e8m0fnu`` widens to
          ``Float32`` exactly; its type is lost (see :meth:`onnx_parameters`).
        * ``y_zero_point`` absent or all zeros is ``None``.
        * The record is per tensor when ``y_scale`` is a scalar, whatever ``axis`` and
          ``block_size`` are, or when it has shape ``[1]``, ``block_size`` is 0, and ``axis`` is
          outside the rank of ``y`` or ``y.shape[axis]`` is not 1. Otherwise ``axis`` (negative
          from the end) is normalized and must be inside ``y``, and the record is per axis or
          blocked."""
        _require_numpy("from_onnx")
        array = _plain_array(y)
        name = str(array.dtype)
        refused = _ONNX_REFUSED_TYPES.get(y_type) if y_type is not None else None
        if refused is not None:
            raise TypeError(f"from_onnx: {refused} is not an element type.")
        packing = 0
        element: int | None = None
        codes: Any = None
        if name in _PACKED_DTYPES:
            packing = _PACKED_DTYPES[name]
            if y_type is not None and y_type != _ONNX_PACKED_TYPES[packing]:
                raise TypeError(f"from_onnx: y_type {y_type} is not the type of a y of {name}.")
            codes = _codes_of(array, packing)
        elif y_type in (21, 22, 23):
            if name not in ("int8", "uint8"):
                raise TypeError(
                    f"from_onnx: y_type {y_type} takes 4-bit values in an int8 or uint8 array, "
                    f"not {name}."
                )
            packing = {22: QuantizedPacking.INT4, 21: QuantizedPacking.UINT4}.get(
                y_type, QuantizedPacking.FLOAT4_E2M1
            )
            codes = _codes_of_integers(array, packing)
        else:
            element = _VALUE_DTYPES.get(name)
            if element is None:
                _refuse_dtype_name("from_onnx", name)
                raise TypeError(f"from_onnx: y of {name} is not a quantized element type.")
            if y_type is not None and y_type != _ONNX_TYPES[element]:
                raise TypeError(f"from_onnx: y_type {y_type} is not the type of a y of {name}.")

        if block_size < 0:
            raise ValueError("from_onnx: block_size must be 0 or more.")
        scales = _plain_array(y_scale)
        per_axis = _scheme("from_onnx", "y", array.shape, scales.shape, axis, block_size, False)
        zeros = None if y_zero_point is None else _plain_array(y_zero_point)
        if per_axis is None:
            scales = scales.reshape(())
            if zeros is not None and zeros.size == 1:
                zeros = zeros.reshape(())
        scale = _float32_scale(scales, False, "from_onnx")

        if packing:
            if not array.shape:
                raise ValueError("from_onnx: a 4-bit y of rank 0 cannot be packed into rows.")
            values = _tensor_of(_packed(codes), TruIdentifier.UINT8)
            width = int(array.shape[-1])
            zero_element = (
                TruIdentifier.INT8
                if packing == QuantizedPacking.INT4
                else TruIdentifier.UINT8
            )
            zero_point = (
                None if zeros is None else _zero_point(_packed_zeros(zeros), zero_element, "from_onnx")
            )
        else:
            assert element is not None
            values = _tensor_of(array, element)
            width = 0
            zero_point = None if zeros is None else _zero_point(zeros, element, "from_onnx")
        record = cls(
            Axis=per_axis,
            BlockSize=0 if per_axis is None else int(block_size),
            Packing=packing,
            Scale=scale,
            Values=values,
            Width=width,
            ZeroPoint=zero_point,
        )
        record.validate()
        return record

    def onnx_parameters(self, scale_dtype: Any = None) -> dict[str, Any]:
        """The inputs and attributes of ONNX ``DequantizeLinear`` for this record, as a ``dict``
        of NumPy arrays and numbers in the form ``onnx.numpy_helper.from_array`` takes:

        * ``y``: the values in the logical shape; 4-bit values unpacked, as ``ml_dtypes.int4``,
          ``uint4`` or ``float4_e2m1fn``, which ``from_array`` packs as ONNX does;
        * ``y_scale``: the scale in the record's shape (rank 0 per tensor), as ``scale_dtype``
          (``float32``, the default, ``float16`` or ``bfloat16``): the record keeps only
          ``Float32``, so a model whose ``DequantizeLinear`` produced ``float16`` names the type
          again;
        * ``y_zero_point``: the zero points, zeros of the element type when ``ZeroPoint`` is
          ``None``, since ONNX infers the output type from it;
        * ``axis``: ``Axis``, or 1 (ONNX's default, which a per-tensor scale ignores);
        * ``block_size``: ``BlockSize``;
        * ``output_dtype``: the ``TensorProto`` type of ``y``."""
        self.validate()
        numpy = _require_numpy("onnx_parameters")
        axis, block_size, packing, width = _integer_fields(self)
        _known_packing(packing)
        values = _loaded(self.Values, "Values")
        scale = _loaded(self.Scale, "Scale")
        zero_point = _loaded(self.ZeroPoint, "ZeroPoint")
        assert values is not None and scale is not None
        target = _scale_dtype(scale_dtype)
        scales = numpy.frombuffer(scale.data, dtype="<f4").astype(numpy.float32)
        y_scale = scales.reshape(scale.shape).astype(target)

        if packing:
            ml_dtypes = _require_ml_dtypes("onnx_parameters")
            codes = _codes(values, packing, width)
            name = _PACKED_NAMES[packing]
            dtype = getattr(ml_dtypes, name)
            y = _from_codes(codes, packing).astype(dtype)
            if packing == QuantizedPacking.FLOAT4_E2M1 or zero_point is None:
                zeros = numpy.zeros(scale.shape, dtype=dtype)
            else:
                zeros = _widened(zero_point).astype(numpy.int8).astype(dtype)
            output = _ONNX_PACKED_TYPES[packing]
        else:
            y = numpy.array(_array_view(values))
            zeros = (
                numpy.zeros(scale.shape, dtype=y.dtype)
                if zero_point is None
                else numpy.array(_array_view(zero_point))
            )
            output = _ONNX_TYPES[values.element]
        return {
            "y": y,
            "y_scale": y_scale,
            "y_zero_point": zeros,
            "axis": 1 if axis is None else axis,
            "block_size": block_size,
            "output_dtype": output,
        }


def validate_quantized_value(value: Any) -> None:
    """The member-boundary check of docs/tensor-quantized.md ("Validation"): a value that is
    itself a :class:`QuantizedTensor` is validated, whatever the member declares; anything else,
    a record nested in a list, a map, a tuple or another record included, passes unchecked.

    Raises :class:`QuantizedTensorError` with the rule's message."""
    if isinstance(value, QuantizedTensor):
        value.validate()


def validate_quantized_arguments(arguments: Any) -> None:
    """:func:`validate_quantized_value` for each argument of a call: a sequence, or a mapping of
    argument index to value (the indexed form)."""
    if isinstance(arguments, QuantizedTensor):
        arguments.validate()
        return
    if isinstance(arguments, dict):
        items: Any = arguments.values()
    elif isinstance(arguments, list | tuple):
        items = arguments
    else:
        items = getattr(arguments, "values", None)
        items = items() if callable(items) else ()
    for item in items:
        validate_quantized_value(item)


def passes_quantized_rules(value: Any) -> bool:
    """Whether a value passes :func:`validate_quantized_value`."""
    try:
        validate_quantized_value(value)
    except QuantizedTensorError:
        return False
    return True


def as_tensor_like(value: Any) -> bool:
    """Whether a field holds a tensor (a :class:`Tensor` or an ``ndarray``), not a lease."""
    try:
        return tensor_descriptor(value) is not None
    except TypeError:
        return False


# ---- quantize_linear -----------------------------------------------------------------------


def quantize_linear(
    x: Any,
    scale: Any,
    zero_point: Any = None,
    axis: int | None = None,
    block_size: int = 0,
    element: Any = None,
    saturate: bool = True,
) -> QuantizedTensor:
    """ONNX ``QuantizeLinear`` in NumPy, with the division in binary64: a
    :class:`QuantizedTensor` of ``element`` (one of the seven ``Values`` elements, as a ``t``
    type, a :class:`~esiur.data.TruIdentifier` or a NumPy name; ``uint8`` by default, as in
    ONNX, or the type of ``zero_point``). ``ZeroPoint`` is ``None`` when every zero point is 0.

    * Integer elements: ``x / scale`` rounded to an integer, nearest even, plus the zero point,
      clamped to the element's range (``saturate`` does not apply); an infinite quotient clamps,
      a NaN one is refused with ``quantize_linear: x / scale is NaN at index 3.``
    * FP8 elements: ``x / scale`` plus the zero point, narrowed once by the rule of
      docs/tensor-quantized.md ("Narrowing"), saturating by default as ONNX does.

    ``axis=None`` is allowed only with a rank-0 scale and ``block_size`` 0; a given ``axis`` is
    normalized and checked as by :meth:`QuantizedTensor.from_onnx`. The scale is used as given,
    zero or negative. The result is never packed: 4-bit output is refused."""
    numpy = _require_numpy("quantize_linear")
    zeros_given = None if zero_point is None else _plain_array(zero_point)
    target = _element_of(element, zeros_given)
    source = _plain_array(x)
    xs = source.astype(numpy.float64)
    scales_given = _plain_array(scale)
    if block_size < 0:
        raise ValueError("quantize_linear: block_size must be 0 or more.")
    if axis is None and (scales_given.ndim != 0 or block_size != 0):
        raise ValueError(f"quantize_linear: a scale of rank {scales_given.ndim} needs an axis.")
    per_axis = _scheme("quantize_linear", "x", xs.shape, scales_given.shape, axis, block_size, False)
    if per_axis is None:
        scales_given = scales_given.reshape(())
        if zeros_given is not None and zeros_given.size == 1:
            zeros_given = zeros_given.reshape(())
    block = 0 if per_axis is None else block_size
    scale_tensor = _float32_scale(scales_given, False, "quantize_linear")
    divisor = _expanded(scales_given.astype(numpy.float64), xs.shape, per_axis, block)
    zero_tensor = (
        None
        if zeros_given is None
        else _zero_point(zeros_given, target, "quantize_linear", keep_zeros=True)
    )
    zeros: Any = (
        0.0
        if zero_tensor is None
        else _expanded(_widened(zero_tensor), xs.shape, per_axis, block)
    )
    with numpy.errstate(all="ignore"):
        quotient = numpy.broadcast_to(xs / divisor, xs.shape)
    if target in _FLOAT8:
        narrow = float8_e4m3_bits if target == TruIdentifier.FLOAT8_E4M3 else float8_e5m2_bits
        with numpy.errstate(all="ignore"):
            shifted = numpy.broadcast_to(quotient + zeros, xs.shape).reshape(-1)
        bits = numpy.fromiter(
            (narrow(float(item), saturate) for item in shifted), dtype=numpy.uint8, count=shifted.size
        )
        values = Tensor(target, xs.shape, bytearray(bits.tobytes()))
    else:
        flat = quotient.reshape(-1)
        nan = numpy.flatnonzero(numpy.isnan(flat))
        if nan.size:
            raise ValueError(f"quantize_linear: x / scale is NaN at index {int(nan[0])}.")
        low, high = _INTEGER_RANGES[target]
        with numpy.errstate(all="ignore"):
            rounded = numpy.clip(numpy.rint(quotient) + zeros, low, high)
        ints = numpy.broadcast_to(rounded, xs.shape).astype(_FORMATS[target][1])
        values = _tensor_of(ints, target)
    record = QuantizedTensor(
        Axis=per_axis,
        BlockSize=block,
        Packing=0,
        Scale=scale_tensor,
        Values=values,
        Width=0,
        ZeroPoint=None if zero_tensor is None or _all_zero(zero_tensor) else zero_tensor,
    )
    record.validate()
    return record


# ---- helpers -------------------------------------------------------------------------------


def _require_numpy(who: str) -> Any:
    numpy = _numpy()
    if numpy is None:
        raise ImportError(f"{who} needs NumPy (pip install esiur[numpy]).")
    return numpy


def _require_ml_dtypes(who: str) -> Any:
    ml_dtypes = _ml_dtypes()
    if ml_dtypes is None:
        raise ImportError(f"{who} needs ml_dtypes (pip install esiur[ml]).")
    return ml_dtypes


def _known_packing(packing: int) -> None:
    if not 0 <= packing < len(_PACKING_NAMES):
        raise ValueError(f"Packing {packing} is not known here.")


def _loaded(field: Any, name: str) -> Tensor | None:
    """A field whose elements are here, as a :class:`Tensor`; a lease has to go through
    :meth:`QuantizedTensor.from_leased`."""
    if field is None:
        return None
    tensor = as_tensor(field)
    if tensor is None:
        raise ValueError(
            f"QuantizedTensor `{name}` is a lease; load the record with from_leased first."
        )
    return tensor


_FLOAT8_TABLES: dict[int, Any] = {}
_FLOAT4_VALUES = tuple(
    (-1.0 if code & 0x8 else 1.0)
    * (
        (code & 0x1) * 0.5
        if (code >> 1) & 0x3 == 0
        else (1 + (code & 0x1) / 2) * 2.0 ** (((code >> 1) & 0x3) - 1)
    )
    for code in range(16)
)


def _float8_table(element: int) -> Any:
    """Every FP8 bit pattern widened to binary64, exactly, by the helpers."""
    table = _FLOAT8_TABLES.get(element)
    if table is None:
        numpy = _require_numpy("FP8 widening")
        widen = float8_e4m3_value if element == TruIdentifier.FLOAT8_E4M3 else float8_e5m2_value
        table = numpy.array([widen(bits) for bits in range(256)], dtype=numpy.float64)
        _FLOAT8_TABLES[element] = table
    return table


def _widened(tensor: Tensor) -> Any:
    """The elements of a tensor as binary64, exactly, in its shape."""
    numpy = _require_numpy("widening")
    if tensor.element in _FLOAT8:
        bits = numpy.frombuffer(tensor.data, dtype=numpy.uint8)
        return _float8_table(tensor.element)[bits].reshape(tensor.shape)
    if tensor.element in _INTEGER_RANGES or tensor.element in (
        TruIdentifier.FLOAT32,
        TruIdentifier.FLOAT64,
        TruIdentifier.FLOAT16,
    ):
        raw = numpy.frombuffer(tensor.data, dtype=_FORMATS[tensor.element][1])
        return raw.astype(numpy.float64).reshape(tensor.shape)
    return numpy.array(tensor.values(), dtype=numpy.float64).reshape(tensor.shape)


def _codes(values: Tensor, packing: int, width: int) -> Any:
    """The 4-bit codes of packed values, one per element of the logical shape."""
    numpy = _require_numpy("unpacking")
    shape = values.shape
    row_bytes = shape[-1]
    rows = math.prod(shape[:-1])
    packed = numpy.frombuffer(values.data, dtype=numpy.uint8).reshape(rows, row_bytes)
    nibbles = numpy.stack((packed & 0x0F, packed >> 4), axis=-1).reshape(rows, row_bytes * 2)
    return nibbles[:, :width].reshape((*shape[:-1], width))


def _from_codes(codes: Any, packing: int) -> Any:
    """4-bit codes as binary64 values."""
    numpy = _require_numpy("unpacking")
    if packing == QuantizedPacking.INT4:
        signed = codes.astype(numpy.int16)
        return numpy.where(signed >= 8, signed - 16, signed).astype(numpy.float64)
    if packing == QuantizedPacking.UINT4:
        return codes.astype(numpy.float64)
    return numpy.array(_FLOAT4_VALUES, dtype=numpy.float64)[codes]


def _unpacked(values: Tensor, packing: int, width: int) -> Any:
    return _from_codes(_codes(values, packing, width), packing)


def _expanded(parameter: Any, logical: Sequence[int], axis: int | None, block_size: int) -> Any:
    """A scale or zero point laid out to broadcast against values of the logical shape."""
    numpy = _require_numpy("dequantize")
    if parameter.ndim == 0 or axis is None:
        return parameter.reshape(())
    if block_size == 0:
        shape = [1] * len(logical)
        shape[axis] = logical[axis]
        return parameter.reshape(shape)
    repeated = numpy.repeat(parameter, block_size, axis=axis)
    return repeated.take(numpy.arange(logical[axis]), axis=axis)


def _plain_array(value: Any, dtype: Any = None) -> Any:
    """An ``ndarray`` from an ``ndarray``, a :class:`Tensor`, a ``torch`` tensor or a number."""
    numpy = _require_numpy("conversion")
    if isinstance(value, Tensor):
        return value.to_numpy() if dtype is None else value.to_numpy().astype(dtype)
    if type(value).__module__.split(".")[0] == "torch":
        return _torch_array(value, dtype)
    array = numpy.asarray(value)
    return array if dtype is None else array.astype(dtype)


def _torch_array(value: Any, dtype: Any) -> Any:
    """A torch tensor as an ``ndarray``; the FP8 types through their bytes, as ml_dtypes."""
    numpy = _require_numpy("conversion")
    torch = importlib.import_module("torch")
    tensor = value.detach().cpu().contiguous()
    name = str(tensor.dtype).removeprefix("torch.")
    if name in ("float8_e4m3fn", "float8_e5m2"):
        ml_dtypes = _require_ml_dtypes("conversion")
        bits = tensor.view(torch.uint8).numpy()
        array = bits.view(getattr(ml_dtypes, name))
    elif name in ("float8_e4m3fnuz", "float8_e5m2fnuz"):
        raise TypeError(f"{name} is not an element type.")
    elif name == "bfloat16":
        array = tensor.to(torch.float32).numpy()
    else:
        array = tensor.numpy()
    return array if dtype is None else numpy.asarray(array).astype(dtype)


def _array_view(tensor: Tensor) -> Any:
    """A tensor as an ``ndarray``; the FP8 ones need ml_dtypes."""
    if tensor.element in _FLOAT8:
        _require_ml_dtypes("onnx_parameters")
    return tensor.to_numpy()


def _tensor_of(array: Any, element: int) -> Tensor:
    """A tensor of ``element`` holding a copy of ``array``'s elements."""
    numpy = _require_numpy("conversion")
    if element in _FLOAT8:
        bits = numpy.array(array, order="C").reshape(-1).view(numpy.uint8)
        return Tensor(element, array.shape, bytearray(bits.tobytes()))
    # numpy.array keeps a rank-0 array rank 0, as ascontiguousarray does not.
    typed = numpy.array(array, dtype=_FORMATS[element][1], order="C")
    return Tensor(element, typed.shape, bytearray(typed.tobytes()))


def _float32_scale(scales: Any, strict: bool, who: str) -> Tensor:
    """A scale as a ``Float32`` tensor: exact from ``float32``, ``float16``, ``bfloat16`` and
    ``float8_e8m0fnu``, rounded to nearest even from binary64 (refused with ``strict`` when that
    changes it)."""
    numpy = _require_numpy("conversion")
    array = numpy.asarray(scales)
    name = str(array.dtype)
    if array.dtype.kind not in "fiu" and name not in ("bfloat16", "float8_e8m0fnu"):
        raise TypeError(f"{who}: a scale of {name} is not a float scale.")
    narrowed = array.astype(numpy.float32)
    if strict:
        wide = array.astype(numpy.float64)
        with numpy.errstate(all="ignore"):
            changed = (narrowed.astype(numpy.float64) != wide) & ~(
                numpy.isnan(wide) & numpy.isnan(narrowed)
            )
        if numpy.any(changed):
            first = float(wide.reshape(-1)[int(numpy.flatnonzero(changed.reshape(-1))[0])])
            raise ValueError(f"{who}: the scale {first!r} does not round-trip through Float32.")
    return _tensor_of(narrowed, TruIdentifier.FLOAT32)


def _all_zero(tensor: Tensor) -> bool:
    numpy = _require_numpy("conversion")
    return bool(numpy.all(_widened(tensor) == 0))


def _zero_point(zeros: Any, element: int, who: str, keep_zeros: bool = False) -> Tensor | None:
    """A zero point as a tensor of ``element``: ``None`` when every zero point is 0 (unless
    ``keep_zeros``); one outside the element's range is refused."""
    numpy = _require_numpy("conversion")
    array = numpy.asarray(zeros)
    if element in _FLOAT8:
        if str(array.dtype) == _FORMATS[element][1]:
            tensor = _tensor_of(array, element)
        else:
            narrow = float8_e4m3_bits if element == TruIdentifier.FLOAT8_E4M3 else float8_e5m2_bits
            flat = array.astype(numpy.float64).reshape(-1)
            bits = numpy.array([narrow(float(item)) for item in flat], dtype=numpy.uint8)
            tensor = Tensor(element, array.shape, bytearray(bits.tobytes()))
    else:
        low, high = _INTEGER_RANGES[element]
        wide = array.astype(numpy.float64)
        if wide.size and (
            numpy.any(numpy.isnan(wide)) or wide.min() < low or wide.max() > high
            or numpy.any(wide != numpy.trunc(wide))
        ):
            raise ValueError(
                f"{who}: a zero point is outside {tensor_element_name(element)}."
            )
        tensor = _tensor_of(array.astype(numpy.int64), element)
    if not keep_zeros and _all_zero(tensor):
        return None
    return tensor


def _packed_zeros(zeros: Any) -> Any:
    """The zero points of 4-bit values as integers (``int4`` and ``uint4`` arrays widen)."""
    numpy = _require_numpy("conversion")
    if str(zeros.dtype) in ("int4", "uint4"):
        return zeros.astype(numpy.int16)
    if str(zeros.dtype) == "float4_e2m1fn":
        return zeros.view(numpy.uint8) & 0x0F
    return zeros


def _codes_of(array: Any, packing: int) -> Any:
    """The 4-bit codes of an ml_dtypes ``int4``, ``uint4`` or ``float4_e2m1fn`` array."""
    numpy = _require_numpy("conversion")
    return numpy.array(array, order="C").view(numpy.uint8) & 0x0F


def _codes_of_integers(array: Any, packing: int) -> Any:
    """The 4-bit codes of an ``int8`` or ``uint8`` array that holds 4-bit values (``int4``,
    ``uint4``) or codes (``float4e2m1``)."""
    numpy = _require_numpy("conversion")
    wide = array.astype(numpy.int16)
    low, high = (-8, 7) if packing == QuantizedPacking.INT4 else (0, 15)
    if wide.size and (wide.min() < low or wide.max() > high):
        name = _PACKED_NAMES[packing]
        raise ValueError(f"from_onnx: a value of y is outside {name}.")
    return (wide & 0x0F).astype(numpy.uint8)


def _packed(codes: Any) -> Any:
    """4-bit codes in the logical shape packed into rows: two per byte, the first in the low
    nibble, each row padded to a whole byte."""
    numpy = _require_numpy("conversion")
    shape = codes.shape
    width = shape[-1]
    rows = math.prod(shape[:-1])
    flat = codes.reshape(rows, width).astype(numpy.uint8)
    if width % 2:
        flat = numpy.concatenate((flat, numpy.zeros((rows, 1), dtype=numpy.uint8)), axis=1)
    pairs = flat.reshape(rows, flat.shape[1] // 2, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    return packed.reshape((*shape[:-1], (width + 1) // 2))


def _scheme(
    who: str,
    noun: str,
    shape: Sequence[int],
    scale_shape: Sequence[int],
    axis: int | None,
    block_size: int,
    axis_required: bool,
) -> int | None:
    """``None`` for a per-tensor record, else the normalized axis (docs/tensor-quantized.md,
    "Per tensor or not")."""
    rank = len(shape)
    if axis_required and axis is None and (len(scale_shape) != 0 or block_size != 0):
        raise ValueError(f"{who}: a scale of rank {len(scale_shape)} needs an axis.")
    if len(scale_shape) == 0:
        return None
    assert axis is not None
    normalized = axis + rank if axis < 0 else axis
    inside = 0 <= normalized < rank
    if tuple(scale_shape) == (1,) and block_size == 0 and (not inside or shape[normalized] != 1):
        return None
    if not inside:
        raise ValueError(f"{who}: axis {axis} is outside {noun} of rank {rank}.")
    return normalized


def _scale_dtype(scale_dtype: Any) -> Any:
    numpy = _require_numpy("onnx_parameters")
    name = "float32" if scale_dtype is None else str(getattr(scale_dtype, "__name__", scale_dtype))
    if hasattr(scale_dtype, "dtype") or isinstance(scale_dtype, numpy.dtype):
        name = str(numpy.dtype(scale_dtype))
    if name == "float32":
        return numpy.float32
    if name == "float16":
        return numpy.float16
    if name == "bfloat16":
        return _require_ml_dtypes("onnx_parameters").bfloat16
    raise ValueError(
        f"onnx_parameters: scale_dtype {name} is not float32, float16 or bfloat16."
    )


def _refuse_dtype_name(who: str, name: str) -> None:
    """Refuse an ml_dtypes type by name, as :class:`Tensor` does."""
    if name == "float8_e4m3":
        raise TypeError(f"{who}: float8_e4m3 is not an element type; Float8E4M3 is float8_e4m3fn.")
    if name.startswith(("float8_", "float6_", "int2", "uint2", "float4_")):
        raise TypeError(f"{who}: {name} is not an element type.")


def _element_of(element: Any, zeros: Any) -> int:
    """The ``Values`` element :func:`quantize_linear` produces."""
    if element is None:
        if zeros is not None and str(zeros.dtype) in _VALUE_DTYPES:
            return _VALUE_DTYPES[str(zeros.dtype)]
        return TruIdentifier.UINT8
    if isinstance(element, Tru):
        identifier = element.identifier
    elif isinstance(element, int):
        identifier = int(element)
    else:
        if isinstance(element, str):
            name = element
        else:
            numpy = _require_numpy("quantize_linear")
            try:
                name = str(numpy.dtype(element))
            except TypeError:
                name = str(getattr(element, "__name__", element))
        if name in _PACKED_DTYPES:
            raise ValueError(
                f"quantize_linear: {name} values are not produced in this version; build the "
                "record with from_onnx."
            )
        if name not in _VALUE_DTYPES:
            raise ValueError(f"quantize_linear: {name} is not a quantized element type.")
        identifier = _VALUE_DTYPES[name]
    if identifier not in _QUANTIZED_ELEMENTS:
        raise ValueError(
            f"quantize_linear: {tensor_element_name(identifier)} is not a quantized element type."
        )
    return identifier


__all__ = [
    "QuantizedPacking",
    "QuantizedTensor",
    "QuantizedTensorError",
    "passes_quantized_rules",
    "quantize_linear",
    "validate_quantized_arguments",
    "validate_quantized_value",
]
