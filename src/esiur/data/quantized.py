"""``Esiur.QuantizedTensor``: quantized values and the parameters that give them meaning
(docs/tensor-quantized.md of esiur-dotnet).

The record is a well-known definition: every library has it built in, as TypeDef
``0xFFFFFFFFFFFFFF01``, so it travels without a definition fetch and a connection without a
registry composes and decodes it. Its six fields are named as on the wire (``Blocks``,
``Packing``, ...), since the record codec reads and sets a field by its wire name::

    real[i] = (Values[i] - ZeroPoint[j]) * Scale[j]          ZeroPoint None counts as 0

``Blocks`` has one item per dimension of the logical shape: the elements one scale covers along
that dimension, or 0 when one scale covers all of it; ``None`` when the scale is per tensor.
``Scale`` has the logical shape without the dimensions whose block is 0, and
``ceil(D[d] / Blocks[d])`` in each of the others.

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
from .wire_notes import record_fields_of, wire_field_note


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

#: The element types ``Scale`` may have (rule 3 of "Validation").
_SCALE_ELEMENTS = frozenset(
    {
        TruIdentifier.FLOAT16,
        TruIdentifier.BFLOAT16,
        TruIdentifier.FLOAT32,
        TruIdentifier.FLOAT64,
    }
)
_SCALE_ELEMENT_NAMES = "Float16, BFloat16, Float32 or Float64"
#: NumPy names of the ``Scale`` elements.
_SCALE_DTYPES = frozenset({"float16", "bfloat16", "float32", "float64"})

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


class _NotATensor:
    """Stands for a field that holds neither a tensor nor ``None``: a number or a string, for
    instance. It has no name that is the same in every library, so its message has no tail."""


_NOT_A_TENSOR = _NotATensor()


def _descriptor_of(field: Any) -> TruTensor | str | _NotATensor | None:
    """The element and shape of a field as a descriptor: from the tensor, or from the head of a
    lease (a ``TensorLease`` handle, a :class:`~esiur.data.LeaseRef`) or a
    :class:`~esiur.data.TensorHead`. ``None`` for ``None``; the descriptor of a ragged value, or
    of a head or handle of one, as text; :data:`_NOT_A_TENSOR` for anything else."""
    if field is None:
        return None
    if isinstance(field, TensorHead):
        # A ragged head names its ragged descriptor, which rules 1 and 3 refuse.
        return field.descriptor if field.ragged is None else str(field)
    if isinstance(field, RaggedTensor):
        # A ragged value is refused by its descriptor (docs/tensor-ragged.md, "Quantized
        # tensors").
        return str(field)
    try:
        descriptor = tensor_descriptor(field)
    except TypeError:
        return _NOT_A_TENSOR
    if descriptor is not None:
        return descriptor
    head = getattr(field, "head", None)
    if isinstance(head, TensorHead):
        return head.descriptor if head.ragged is None else str(head)
    return _NOT_A_TENSOR


def _shape(descriptor: TruTensor) -> tuple[int, ...]:
    return tuple(size or 0 for size in descriptor.sizes or ())


def _listed(shape: Sequence[int]) -> str:
    return "[" + ",".join(str(size) for size in shape) + "]"


#: The largest value of a field declared ``UInt8`` (``Packing``).
_UINT8_MAX = 0xFF
#: The largest value of a field declared ``UInt32`` (``Width``, an item of ``Blocks``).
_UINT32_MAX = 0xFFFFFFFF


#: The width wrappers an integer field may hold when a record is built in code.
_INTEGER_WRAPPERS = (Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64)


def _integer_value(value: Any) -> int | None:
    """The integer a field holds, by value: an ``int`` (``Int128`` and ``UInt128`` too, and a
    NumPy integer), a width wrapper, or a ``float`` with a finite integral value, which only a
    field set in code can still hold here (a float that arrived from the wire is noted by the
    parser and refused before its value is looked at). ``None`` for anything else: a fraction, a
    decimal, a string, and ``bool``, which is an ``int`` in Python and is refused by name."""
    if isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, _INTEGER_WRAPPERS):
        inner = value.value
        return None if isinstance(inner, bool) or not isinstance(inner, int) else int(inner)
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _integer_field(record: QuantizedTensor, name: str, maximum: int) -> int:
    """Rule 0 for ``Packing`` or ``Width``: the field was sent as an integer type and its value
    is from 0 to ``maximum``. An integer out of range is named in decimal; anything else (a
    float, a decimal, a ``Bool``, a string, ``Null``) gets the message with no tail, the same in
    every library. The wire type is judged first, so a float that arrived is never named,
    whatever its value."""
    value = getattr(record, name)
    integer = None if wire_field_note(record, name) is not None else _integer_value(value)
    if integer is None:
        _fail(f"`{name}` must be an integer from 0 to {maximum}.")
    if not 0 <= integer <= maximum:
        _fail(f"`{name}` must be an integer from 0 to {maximum}, not {integer}.")
    return integer


def _blocks_field(record: QuantizedTensor) -> list[int] | None:
    """Rule 0 for ``Blocks``: ``None``, or a list sent as a typed list of an integer type whose
    items are from 0 to 4294967295. Every failure has the one message, and no item is named."""
    value = record.Blocks
    if value is None:
        return None
    if wire_field_note(record, "Blocks") is None and isinstance(value, list | tuple):
        blocks: list[int] = []
        for item in value:
            integer = _integer_value(item)
            if integer is None or not 0 <= integer <= _UINT32_MAX:
                break
            blocks.append(integer)
        else:
            return blocks
    _fail(f"`Blocks` must be null or a list of integers from 0 to {_UINT32_MAX}.")


class _IntegerFields(NamedTuple):
    """The integer fields of a record after rule 0, as plain ``int`` values."""

    blocks: list[int] | None
    packing: int
    width: int


def _integer_fields(record: QuantizedTensor) -> _IntegerFields:
    """Rule 0 of "Validation": ``Packing``, ``Width`` and ``Blocks`` in that order. A decoded
    field is judged by the type it was sent as, which the record parser noted, then by value; a
    field set in code by value alone."""
    packing = _integer_field(record, "Packing", _UINT8_MAX)
    width = _integer_field(record, "Width", _UINT32_MAX)
    blocks = _blocks_field(record)
    return _IntegerFields(blocks, packing, width)


def _scale_shape(logical: Sequence[int], blocks: Sequence[int] | None) -> tuple[int, ...]:
    """The shape ``Scale`` has for these blocks of the logical shape: every dimension whose
    block is 0 dropped, and ``ceil(D[d] / Blocks[d])`` in each that is left. ``None`` blocks give
    rank 0."""
    if blocks is None:
        return ()
    return tuple(
        -(-size // block) for size, block in zip(logical, blocks, strict=True) if block != 0
    )


@dataclass(eq=False)
class QuantizedTensor:
    """``Esiur.QuantizedTensor`` (docs/tensor-quantized.md): quantized values and their scale,
    zero point, blocks and packing, ``real[i] = (Values[i] - ZeroPoint[j]) * Scale[j]``.

    * Per tensor: ``Blocks`` is ``None`` and ``Scale`` has rank 0.
    * Per axis ``a``: ``Blocks`` is 1 at ``a`` and 0 elsewhere (:meth:`per_axis`), and ``Scale``
      has rank 1 and the logical size of dimension ``a``.
    * Blocked by ``b`` along ``a``: ``Blocks`` is ``b`` at ``a`` and 1 elsewhere
      (:meth:`blocked`), and ``Scale`` has the logical shape except at ``a``, where it is
      ``ceil(D / b)``.
    * Blocks in several dimensions: ``Blocks`` ``[2, 3]`` for values ``[4, 6]`` has a ``Scale``
      of ``[2, 2]``.

    The tensor fields hold a :class:`~esiur.data.Tensor` or a ``numpy.ndarray``; under the handle
    API a field that was a head holds a ``TensorLease`` (:meth:`from_leased` loads them).
    ``Packing`` and ``Width`` hold plain ``int`` values and ``Blocks`` a plain ``list`` of them
    (or ``None``); they are written as their declared unsigned types. A decoded record keeps its
    fields as the wire gave them (a peer may send ``Width`` as a ``UInt64``, ``Null`` in
    ``Packing`` or a list of floats in ``Blocks``): rule 0 of :meth:`validate` checks them by the
    type they were sent as, then by value, and a field that fails is written again as it was
    received. A list of zeros in ``Blocks`` means what ``None`` means and is kept as it is.

    The fields are named as on the wire and declared in the order of the definition, which is
    frozen at 4.0: a later form is a new definition with a new id, never a change to this one. A
    record is checked by :meth:`validate` where it meets a member, never by the parser, and it is
    not copied when it is set: it must not be changed in place afterwards."""

    #: One item per dimension of the logical shape: the elements one scale covers along that
    #: dimension, or 0 when one scale covers all of it. ``None`` when the scale is per tensor.
    Blocks: list[int] | None = None
    #: How ``Values`` is packed (:class:`QuantizedPacking`); 0 when it is not.
    Packing: int = 0
    #: The scale: a tensor of ``Float16``, ``BFloat16``, ``Float32`` or ``Float64`` with one
    #: element per block: the logical shape without the dimensions whose block is 0, and
    #: ``ceil(D[d] / Blocks[d])`` in each of the others.
    Scale: Any = None
    #: The quantized values: a tensor of ``Int8``, ``UInt8``, ``Int16``, ``UInt16``, ``Int32`` or
    #: an FP8 type; ``UInt8`` rows of 4-bit codes with a packing.
    Values: Any = None
    #: The logical size of the last dimension when ``Packing`` is not 0; 0 otherwise.
    Width: int = 0
    #: A tensor of the shape of ``Scale``, or ``None`` for zero.
    ZeroPoint: Any = None

    # ---- blocks -------------------------------------------------------------------------

    @staticmethod
    def per_axis(rank: int, axis: int) -> list[int]:
        """The ``Blocks`` of a per-axis record: one scale per element along ``axis`` of a logical
        shape of ``rank`` dimensions, 1 at ``axis`` and 0 elsewhere. ``Scale`` then has rank 1
        and the size of that dimension. A per-tensor record has ``Blocks`` ``None``.

        Raises ``ValueError`` ``Axis 3 is outside rank 2.``"""
        return [block if d == axis else 0 for d, block in enumerate(_blocked(rank, axis, 1))]

    @staticmethod
    def blocked(rank: int, axis: int, block_size: int) -> list[int]:
        """The ``Blocks`` of a record blocked along one axis: one scale per ``block_size``
        elements along ``axis`` and per element along every other dimension, ``block_size`` at
        ``axis`` and 1 elsewhere. ``Scale`` then has the logical shape except at ``axis``, where
        it is ``ceil(D / block_size)``.

        Raises ``ValueError`` ``Axis 3 is outside rank 2.`` or
        ``Block size 0 is not from 1 to 4294967295.``"""
        return _blocked(rank, axis, block_size)

    # ---- validation ---------------------------------------------------------------------

    def validate(self) -> None:
        """Check the record by the rules of "Validation", in their order, from the element
        types and shapes alone: no element is read. A field that is a lease (a ``TensorLease``,
        a ``LeaseRef``) or a head is checked by the element and shape of its head. For a packing
        code this library does not know, the check is reduced to rule 1, ``Values`` of ``UInt8``
        with rank 1 or more, ``Width`` 0 only for an empty last dimension, and rule 3.

        Rule 0 comes first: ``Packing`` (0 to 255), ``Width`` (0 to 4294967295) and ``Blocks``
        (``None`` or a list of integers from 0 to 4294967295), in that order, hold integers. A
        decoded field passes when it was sent as an integer type (for ``Blocks``, a typed list
        of one) and its value is in range: a float that arrived from the wire is refused,
        whatever its value. A field set in code is judged by value, as in esiur-ts: an ``int``,
        or a ``float`` with an integral value, in range passes; ``bool`` never does.

        Raises :class:`QuantizedTensorError` with the message of the first rule that fails."""
        # Rule 0: the integer fields, by the type they were sent as and then by value.
        blocks, packing, width = _integer_fields(self)

        # Rule 1: the element of Values.
        values = _descriptor_of(self.Values)
        if values is None:
            _fail("`Values` must be a tensor of a quantized element type, not Null.")
        if isinstance(values, _NotATensor):
            _fail("`Values` must be a tensor of a quantized element type.")
        if isinstance(values, str):
            _fail(f"`Values` must be a tensor of a quantized element type, not {values}.")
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

        # Rule 3: a scale of a floating element, and a block for each dimension. The field is
        # declared Dynamic, so a decoded record can hold anything here; a scale of another
        # element is refused, never converted.
        scale = _descriptor_of(self.Scale)
        if scale is None:
            _fail("`Scale` must not be null.")
        if isinstance(scale, _NotATensor):
            _fail(f"`Scale` must be a tensor of {_SCALE_ELEMENT_NAMES}.")
        if isinstance(scale, str) or scale.element not in _SCALE_ELEMENTS:
            _fail(f"`Scale` must be a tensor of {_SCALE_ELEMENT_NAMES}, not {scale}.")
        if blocks is not None and len(blocks) != len(logical):
            _fail(f"`Blocks` has {len(blocks)} items and the values have rank {len(logical)}.")

        if not known:
            return

        # Rule 4: one scale per block.
        scale_shape = _shape(scale)
        needed_shape = _scale_shape(logical, blocks)
        if scale_shape != needed_shape:
            _fail(
                f"`Scale` is {scale}; blocks {'null' if blocks is None else _listed(blocks)} of "
                f"{_listed(logical)} need {_listed(needed_shape)}."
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
            not isinstance(zero_point, TruTensor)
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
        binary64 and subtracted (exact), multiplied by the scale widened to binary64 (exact for
        each of its four elements; one rounding), and the product rounded once to ``float32``,
        nearest even, whatever the element of ``Scale``. The scale of an element is the one of
        its block: its index without the dimensions whose block is 0, and with
        ``floor(i[d] / Blocks[d])`` in each of the others. Packed 4-bit values are unpacked
        first. This is ONNX ``DequantizeLinear``.

        Raises :class:`QuantizedTensorError` with the message of :meth:`validate`, and
        ``ValueError`` ``Packing 9 is not known here.`` for a packing code this library does not
        know."""
        self.validate()
        numpy = _require_numpy("dequantize")
        blocks, packing, width = _integer_fields(self)
        _known_packing(packing)
        values = _loaded(self.Values, "Values")
        scale = _loaded(self.Scale, "Scale")
        zero_point = _loaded(self.ZeroPoint, "ZeroPoint")
        assert values is not None and scale is not None
        logical = self.logical_shape

        real_values = _widened(values) if packing == 0 else _unpacked(values, packing, width)
        scales = _expanded(_widened(scale), logical, blocks)
        zeros: Any = (
            0.0 if zero_point is None else _expanded(_widened(zero_point), logical, blocks)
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
        blocks, packing, width = _integer_fields(record)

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
            Blocks=blocks,
            Packing=packing,
            Scale=scale,
            Values=values,
            Width=width,
            ZeroPoint=zero_point,
        )

    # ---- PyTorch ------------------------------------------------------------------------

    @classmethod
    def from_torch(cls, q: Any) -> QuantizedTensor:
        """A record from a PyTorch quantized tensor (``qint8``, ``quint8`` or ``qint32``, per
        tensor or per channel): ``Values`` from ``int_repr()``, ``Scale`` from ``q_scale()`` or
        ``q_per_channel_scales()``, ``ZeroPoint`` from the zero points (``None`` when all are 0)
        and ``Blocks`` from ``q_per_channel_axis()`` (:meth:`per_axis`; ``None`` per tensor).

        PyTorch keeps scales as binary64, and so does the record: ``Scale`` is ``Float64``, with
        the bits PyTorch has. ``torch`` is imported here."""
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
            blocks: list[int] | None = None
        elif scheme in ("per_channel_affine", "per_channel_symmetric"):
            scales = q.q_per_channel_scales().detach().cpu().to(torch.float64).numpy()
            zeros = q.q_per_channel_zero_points().detach().cpu().to(torch.int64).numpy()
            blocks = cls.per_axis(values.ndim, int(q.q_per_channel_axis()))
        elif scheme == "per_channel_affine_float_qparams":
            raise TypeError(
                "from_torch: per_channel_affine_float_qparams is refused: the zero point is a "
                "float."
            )
        else:
            raise TypeError(f"from_torch: qscheme {scheme} is not supported.")
        record = cls(
            Blocks=blocks,
            Packing=0,
            Scale=_scale_tensor(scales, "from_torch"),
            Values=_tensor_of(values, element),
            Width=0,
            ZeroPoint=_zero_point(zeros, element, "from_torch"),
        )
        record.validate()
        return record

    def to_torch(self) -> Any:
        """The PyTorch quantized tensor of a record whose ``Values`` is ``Int8``, ``UInt8`` or
        ``Int32``, per tensor (``Blocks`` ``None`` or all zeros) or per axis (``Blocks`` 1 at one
        dimension and 0 elsewhere), with no packing. The scale, whatever its element, widens to
        binary64 exactly. Any other record, one blocked along an axis or in several dimensions
        included, is refused with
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
        form = _onnx_form(fields.blocks)
        if (
            values.element not in torch_types
            or fields.packing
            or form is None
            or form[1] != 0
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
            form[0] or 0,
        )

    @classmethod
    def from_float8(
        cls,
        values: Any,
        scale: Any,
        axis: int | None = None,
        block_size: int = 0,
        blocks: Sequence[int] | None = None,
    ) -> QuantizedTensor:
        """A record from FP8 values and a separate scale, the scaled-matmul convention of
        PyTorch (the real value is the element times the scale): ``values`` a
        ``torch.float8_e4m3fn`` or ``torch.float8_e5m2`` tensor (or an ``ndarray`` of the
        ml_dtypes type of the same name), ``scale`` a tensor, an array or a number. The scale
        keeps its type when it is ``float16``, ``bfloat16``, ``float32`` or ``float64`` (a Python
        number is ``Float64``); ``ZeroPoint`` is ``None``.

        The scale is per tensor (rank 0), per axis or blocked along ``axis`` (per-token-group
        scales), with ``axis`` taken as by :func:`quantize_linear`; or it is laid out by
        ``blocks``, one block size per dimension of ``values`` (:attr:`Blocks`), which also
        states blocks in several dimensions: block-wise FP8 weights with ``blocks=[128, 128]``
        have one scale per 128 by 128 block. ``blocks`` is given without ``axis`` and
        ``block_size``."""
        _require_numpy("from_float8")
        array = _plain_array(values)
        element = _VALUE_DTYPES.get(str(array.dtype))
        if element not in _FLOAT8:
            raise TypeError(
                f"from_float8: the values are {array.dtype}, not float8_e4m3fn or float8_e5m2."
            )
        scales = _plain_array(scale)
        if blocks is not None:
            if axis is not None or block_size != 0:
                raise ValueError("from_float8: blocks is given without axis and block_size.")
            given: list[int] | None = list(blocks)
        else:
            per_axis = _scheme(
                "from_float8", "values", array.shape, scales.shape, axis, block_size, True
            )
            given = _blocks_of(array.ndim, per_axis, block_size)
            if given is None:
                scales = scales.reshape(())
        record = cls(
            Blocks=given,
            Packing=0,
            Scale=_scale_tensor(scales, "from_float8"),
            Values=_tensor_of(array, element),
            Width=0,
            ZeroPoint=None,
        )
        record.validate()
        return record

    def to_float8(self) -> tuple[Any, Any]:
        """The inverse of :meth:`from_float8`: for FP8 ``Values`` with ``ZeroPoint`` ``None``,
        the pair ``(values, scale)`` as ``torch`` tensors, the values as ``float8_e4m3fn`` or
        ``float8_e5m2`` and the scale in its own type (``float16``, ``bfloat16``, ``float32`` or
        ``float64``) and the record's shape; how the scale lies over the values is
        :attr:`Blocks`. Any other record is refused with
        ``to_float8: the record holds no FP8 values.``"""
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
        return to_torch(values, copy=True), to_torch(scale, copy=True)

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
        * ``y_scale`` of ``float32``, ``float16``, ``bfloat16`` or ``float64`` is ``Scale`` of
          the same element, so :meth:`onnx_parameters` gives its type back. ``float8_e8m0fnu``
          widens to ``Float32`` exactly, since the record has no E8M0 scale.
        * ``y_zero_point`` absent or all zeros is ``None``.
        * The record is per tensor when ``y_scale`` is a scalar, whatever ``axis`` and
          ``block_size`` are, or when it has shape ``[1]``, ``block_size`` is 0, and ``axis`` is
          outside the rank of ``y`` or ``y.shape[axis]`` is not 1. Otherwise ``axis`` (negative
          from the end) is normalized and must be inside ``y``, and the record is per axis
          (:meth:`per_axis`) or, with a ``block_size``, blocked along it (:meth:`blocked`).
          ONNX states no blocks in several dimensions; such a record is built with
          ``Blocks``."""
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
        scale = _scale_tensor(scales, "from_onnx")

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
            Blocks=_blocks_of(array.ndim, per_axis, int(block_size)),
            Packing=packing,
            Scale=scale,
            Values=values,
            Width=width,
            ZeroPoint=zero_point,
        )
        record.validate()
        return record

    def onnx_parameters(self) -> dict[str, Any]:
        """The inputs and attributes of ONNX ``DequantizeLinear`` for this record, as a ``dict``
        of NumPy arrays and numbers in the form ``onnx.numpy_helper.from_array`` takes:

        * ``y``: the values in the logical shape; 4-bit values unpacked, as ``ml_dtypes.int4``,
          ``uint4`` or ``float4_e2m1fn``, which ``from_array`` packs as ONNX does;
        * ``y_scale``: the scale in the record's shape (rank 0 per tensor) and in its own type,
          ``float16``, ``bfloat16`` (ml_dtypes), ``float32`` or ``float64``;
        * ``y_zero_point``: the zero points, zeros of the element type when ``ZeroPoint`` is
          ``None``, since ONNX infers the output type from it;
        * ``axis``: the axis of a per-axis or blocked record, or 1 (ONNX's default, which a
          per-tensor scale ignores);
        * ``block_size``: the block size along ``axis``, 0 when the record is not blocked;
        * ``output_dtype``: the ``TensorProto`` type of ``y``.

        ONNX states one axis and one block size. A record it cannot state, with blocks in
        several dimensions (``Blocks`` ``[2, 3]``) or any other mix (``[0, 1, 2]``), is refused
        with ``ValueError``
        ``onnx_parameters: ONNX has one axis and one block size and cannot state blocks [2,3].``
        ``Blocks`` that are all zeros are a per-tensor scale. Blocks of 1 in every dimension of
        a rank of 2 or more are given as ``block_size`` 1 on ``axis`` 1; on rank 1, ``[1]`` is
        per axis."""
        self.validate()
        numpy = _require_numpy("onnx_parameters")
        blocks, packing, width = _integer_fields(self)
        _known_packing(packing)
        form = _onnx_form(blocks)
        if form is None:
            assert blocks is not None
            raise ValueError(
                "onnx_parameters: ONNX has one axis and one block size and cannot state blocks "
                f"{_listed(blocks)}."
            )
        axis, block_size = form
        values = _loaded(self.Values, "Values")
        scale = _loaded(self.Scale, "Scale")
        zero_point = _loaded(self.ZeroPoint, "ZeroPoint")
        assert values is not None and scale is not None
        if scale.element == TruIdentifier.BFLOAT16:
            _require_ml_dtypes("onnx_parameters")
        y_scale = numpy.array(scale.to_numpy())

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
    """The member-boundary check of docs/tensor-quantized.md ("Validation") on send, and on
    receipt for a message in which the parser decoded no well-known record: a value that is
    itself a :class:`QuantizedTensor` is validated, whatever the member declares; a record
    nested in a list, a map, a tuple or another record is not looked for
    (:func:`validate_quantized_deep` does that).

    Raises :class:`QuantizedTensorError` with the rule's message."""
    if isinstance(value, QuantizedTensor):
        value.validate()


def validate_quantized_deep(value: Any) -> None:
    """The check of "Validation" for a value this side received: every :class:`QuantizedTensor`
    in it, at any depth, in the order of the bytes, the first that breaks a rule giving the
    message. The walk goes through the items of a list, the values of a map, the elements of a
    tuple and the fields of a decoded record, and through nothing else: the keys of a map, a
    tensor, a ragged tensor, a resource and a lease hold no record. A ``QuantizedTensor`` is
    validated and not walked.

    A receiver calls this only for a message in which the parser decoded a well-known record
    (:func:`~esiur.data.wellknown.well_known_records_decoded`); any other message needs
    :func:`validate_quantized_value` at most (docs/tensor-quantized.md, "A record inside another
    value").

    Raises :class:`QuantizedTensorError` with the rule's message."""
    # A stack of its own: the nesting of a received value is bounded by its bytes only.
    stack: list[Any] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, QuantizedTensor):
            current.validate()
            continue
        if isinstance(current, list | tuple):
            items: Sequence[Any] = current
        elif isinstance(current, dict):
            items = list(current.values())
        else:
            fields = record_fields_of(type(current))
            if fields is None:
                continue
            items = [getattr(current, name, None) for name in fields]
        # Reversed, so the first item in the bytes is checked first.
        stack.extend(item for item in reversed(items) if _may_hold_record(item))


def _may_hold_record(value: Any) -> bool:
    """Whether the walk of :func:`validate_quantized_deep` goes into ``value``."""
    if value is None or isinstance(value, bool | int | float | str | bytes):
        return False
    return (
        isinstance(value, QuantizedTensor | list | tuple | dict)
        or record_fields_of(type(value)) is not None
    )


def validate_quantized_received(value: Any, nested: bool) -> None:
    """:func:`validate_quantized_value`, or :func:`validate_quantized_deep` when ``nested`` says
    that the parser decoded a well-known record in the message the value came in."""
    if nested:
        validate_quantized_deep(value)
    else:
        validate_quantized_value(value)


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
    ``Scale`` keeps the type of ``scale`` when that is ``float16``, ``bfloat16``, ``float32`` or
    ``float64``; a Python number is ``Float64``, the value the division uses.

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
    blocks = _blocks_of(xs.ndim, per_axis, block_size)
    scale_tensor = _scale_tensor(scales_given, "quantize_linear")
    divisor = _expanded(_widened(scale_tensor), xs.shape, blocks)
    zero_tensor = (
        None
        if zeros_given is None
        else _zero_point(zeros_given, target, "quantize_linear", keep_zeros=True)
    )
    zeros: Any = (
        0.0
        if zero_tensor is None
        else _expanded(_widened(zero_tensor), xs.shape, blocks)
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
        Blocks=blocks,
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
    if tensor.element == TruIdentifier.BFLOAT16:
        # A BFloat16 is the upper half of a binary32 (docs/tensor-bfloat16.md).
        bits = numpy.frombuffer(tensor.data, dtype="<u2").astype(numpy.uint32) << 16
        return bits.view(numpy.float32).astype(numpy.float64).reshape(tensor.shape)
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


def _expanded(parameter: Any, logical: Sequence[int], blocks: Sequence[int] | None) -> Any:
    """A scale or zero point laid out to broadcast against values of the logical shape: the
    element at index ``i`` meets the one of its block, ``floor(i[d] / Blocks[d])`` along each
    dimension whose block is not 0."""
    numpy = _require_numpy("dequantize")
    if blocks is None or not any(blocks):
        return parameter.reshape(())
    # A dimension whose block is 0 is not one of the parameter's: it has size 1 here.
    shaped = parameter.reshape(
        [-(-size // block) if block else 1 for size, block in zip(logical, blocks, strict=True)]
    )
    index = [
        numpy.arange(size) // block if block else numpy.zeros(1, dtype=numpy.intp)
        for size, block in zip(logical, blocks, strict=True)
    ]
    return shaped[numpy.ix_(*index)]


def _blocked(rank: int, axis: int, block_size: int) -> list[int]:
    if _integer_value(axis) is None or not 0 <= axis < rank:
        raise ValueError(f"Axis {axis} is outside rank {rank}.")
    if _integer_value(block_size) is None or not 1 <= block_size <= _UINT32_MAX:
        raise ValueError(f"Block size {block_size} is not from 1 to {_UINT32_MAX}.")
    return [int(block_size) if d == axis else 1 for d in range(rank)]


def _blocks_of(rank: int, axis: int | None, block_size: int) -> list[int] | None:
    """The ``Blocks`` of what ONNX states with an axis and a block size: ``None`` per tensor
    (``axis`` ``None``), per axis with ``block_size`` 0, blocked along ``axis`` otherwise."""
    if axis is None:
        return None
    if block_size == 0:
        return QuantizedTensor.per_axis(rank, axis)
    return QuantizedTensor.blocked(rank, axis, block_size)


def _onnx_form(blocks: Sequence[int] | None) -> tuple[int | None, int] | None:
    """The axis and block size ONNX states these blocks with: ``(None, 0)`` per tensor
    (``None``, or all zeros), ``(axis, 0)`` per axis (1 at ``axis`` and 0 elsewhere),
    ``(axis, block_size)`` blocked along one axis (``block_size`` at ``axis`` and 1 elsewhere;
    when every block is 1, on axis 1 as ONNX's default). ``None`` for any other blocks, which
    ONNX cannot state."""
    if blocks is None or not any(blocks):
        return None, 0
    rank = len(blocks)
    zeros = sum(1 for block in blocks if block == 0)
    if zeros == rank - 1:
        axis = next(d for d, block in enumerate(blocks) if block != 0)
        # On rank 1, a block of 1 is per axis and any other is blocked.
        if blocks[axis] == 1:
            return axis, 0
        return (axis, blocks[axis]) if rank == 1 else None
    if zeros:
        return None
    wide = [d for d, block in enumerate(blocks) if block != 1]
    if len(wide) > 1:
        return None
    return (wide[0], blocks[wide[0]]) if wide else (1, 1)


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


def _scale_tensor(scales: Any, who: str) -> Tensor:
    """A scale as a tensor that keeps its type: ``float16``, ``bfloat16``, ``float32`` and
    ``float64`` are the four ``Scale`` elements. ``float8_e8m0fnu`` widens to ``Float32``
    exactly, since the record has no E8M0 scale; an integer, and any other float NumPy has,
    becomes ``Float64``."""
    numpy = _require_numpy("conversion")
    array = numpy.asarray(scales)
    name = str(array.dtype)
    if name == "float8_e8m0fnu":
        array = array.astype(numpy.float32)
    elif name not in _SCALE_DTYPES:
        if array.dtype.kind not in "fiu":
            raise TypeError(f"{who}: a scale of {name} is not a float scale.")
        array = array.astype(numpy.float64)
    converted = Tensor.from_numpy(numpy.array(array, order="C"))
    # Its own, writable elements, as every tensor a conversion makes.
    return Tensor(converted.element, converted.shape, bytearray(converted.data))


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
    "validate_quantized_deep",
    "validate_quantized_received",
    "validate_quantized_value",
]
