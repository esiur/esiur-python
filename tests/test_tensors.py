"""Tensors on their own: the descriptor, the value, the codec rules around it, and the NumPy
mapping. The bytes shared with the other libraries are in ``test_tensor_fixture.py``."""

from __future__ import annotations

import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from esiur.data import (
    Float32,
    ParserError,
    ParserLimitError,
    Tensor,
    TensorRegion,
    Tru,
    TruIdentifier,
    TruTensor,
    TypedList,
    TypedMap,
    TypedTuple,
    TypeRegistry,
    as_tensor,
    bfloat16_bits,
    bfloat16_from_float32_bits,
    bfloat16_value,
    compose,
    is_tensor,
    parse,
    set_numpy_mapping,
    t,
)
from esiur.data import tensor as tensor_module
from esiur.data.tensor import describe_tensor_mismatch, dtype_name


@pytest.fixture(autouse=True)
def plain_tensors() -> Iterator[None]:
    """Decode to ``Tensor`` here, whether or not NumPy is installed."""
    set_numpy_mapping(False)
    yield
    set_numpy_mapping(None)


def sample() -> Tensor:
    return Tensor.from_values(t.f32, (2, 3), [0.5, 0.25, 1, 2, 3, 4])


# ---- the descriptor --------------------------------------------------------------------------


def test_the_documented_descriptor() -> None:
    declared = t.tensor(t.f32, (None, 768))
    assert declared.compose() == bytes.fromhex("490a02ffffffff00030000")
    assert str(declared) == "Tensor<Float32>[*,768]"
    assert str(t.tensor(t.u8)) == "Tensor<UInt8>"
    assert str(t.nullable(t.tensor(t.f16, (2,)))) == "Tensor<Float16>[2]?"
    assert t.nullable(declared).compose()[0] == 0xC9


def test_a_declaration_accepts_what_its_free_sizes_allow() -> None:
    declared = t.tensor(t.f32, (None, 4))
    assert declared.accepts(TruTensor(TruIdentifier.FLOAT32, (2, 4)))
    assert not declared.accepts(TruTensor(TruIdentifier.FLOAT32, (2, 3)))
    assert not declared.accepts(TruTensor(TruIdentifier.FLOAT32, (4,)))
    assert not declared.accepts(TruTensor(TruIdentifier.FLOAT64, (2, 4)))
    assert t.tensor(t.f32).accepts(TruTensor(TruIdentifier.FLOAT32, ()))
    # ``match`` stays an exact comparison.
    assert not declared.match(TruTensor(TruIdentifier.FLOAT32, (2, 4)))
    assert declared.match(t.tensor(t.f32, (None, 4)))
    assert not declared.is_fixed and TruTensor(TruIdentifier.FLOAT32, (2, 4)).is_fixed


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: t.tensor(t.string), "String is not a tensor element type."),
        (lambda: t.tensor(t.nullable(t.f32)), "A tensor element type cannot be nullable."),
        (lambda: t.tensor(t.list(t.f32)), "is not a tensor element type."),
        (lambda: t.tensor(t.f32, (1,) * 9), "A tensor has at most 8 dimensions; received 9."),
        (lambda: t.tensor(t.f32, (-1,)), "Invalid tensor size -1."),
        (lambda: t.tensor(t.f32, (0xFFFF_FFFF,)), "Invalid tensor size 4294967295."),
    ],
)
def test_descriptors_that_cannot_be_declared(build: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("?", r"\?")):
        build()


def test_float16_is_an_element_type_only() -> None:
    with pytest.raises(ValueError, match="only as the element type of a tensor"):
        compose(t.f16)
    with pytest.raises(ParserError, match="only as the element type of a tensor"):
        Tru.parse(b"\x18")
    with pytest.raises(ParserError, match="only as the element type of a tensor"):
        Tru.parse(bytes.fromhex("4818"))
    assert Tru.parse(bytes.fromhex("4918ff"))[0] == t.tensor(t.f16)


@pytest.mark.parametrize(
    "wire",
    [
        "19",  # a value of its own
        "99",  # nullable
        "4819",  # the element of a typed list
        "511219",  # the value of a typed map
        "501909",  # inside a tuple
    ],
)
def test_bfloat16_is_rejected_outside_a_tensor(wire: str) -> None:
    with pytest.raises(ParserError) as refused:
        Tru.parse(bytes.fromhex(wire))
    assert str(refused.value) == "BFloat16 is valid only as the element type of a tensor."


def test_bfloat16_is_an_element_type_only() -> None:
    message = "BFloat16 is valid only as the element type of a tensor."
    for build in (
        lambda: compose(t.bf16),
        lambda: compose(TypedList(t.bf16, [])),
        lambda: compose(TypedMap(t.i32, t.bf16, [])),
        lambda: compose(TypedTuple([t.bf16, t.i32], (1.0, 1))),
    ):
        with pytest.raises(ValueError) as refused:
            build()
        assert str(refused.value) == message
    assert str(t.bf16) == "BFloat16" and TruIdentifier.BFLOAT16 == 0x19
    assert Tru.parse(bytes.fromhex("4919ff"))[0] == t.tensor(t.bf16)
    # The check is shared with Float16, which keeps its own name.
    with pytest.raises(ValueError) as refused:
        compose(t.f16)
    assert str(refused.value) == "Float16 is valid only as the element type of a tensor."


def test_a_tensor_counts_two_levels_of_type_metadata() -> None:
    wire = bytes.fromhex("490a00")
    assert Tru.parse(wire, maximum_depth=2)[0] == t.tensor(t.f32, ())
    with pytest.raises(ParserLimitError):
        Tru.parse(wire, maximum_depth=1)


# ---- the value -------------------------------------------------------------------------------


def test_the_documented_value() -> None:
    wire = bytes.fromhex(
        "8823490a020200000003000000"
        "0000003f0000803e0000803f000000400000404000008040"
    )
    assert compose(sample()) == wire
    back = parse(wire)
    assert isinstance(back, Tensor)
    assert back == sample()
    assert (back.rank, back.shape, back.element_size) == (2, (2, 3), 4)
    assert back.values() == [0.5, 0.25, 1.0, 2.0, 3.0, 4.0]
    assert back.tolist() == [[0.5, 0.25, 1.0], [2.0, 3.0, 4.0]]
    assert str(back) == "Tensor<Float32>[2,3]" and dtype_name(back.element) == "float32"


def test_a_parsed_tensor_is_a_view_over_the_packet() -> None:
    wire = compose(sample())
    back = parse(wire)
    assert back.data.obj is wire and not back.writable
    with pytest.raises(TypeError, match="read-only"):
        back.assign_region(TensorRegion((0, 0), Tensor.from_values(t.f32, (1, 1), [9])))
    own = back.copy()
    own.assign_region(TensorRegion((0, 0), Tensor.from_values(t.f32, (1, 1), [9])))
    assert own.values()[0] == 9 and back.values()[0] == 0.5


def test_rank_zero_and_empty_tensors() -> None:
    scalar = Tensor.from_values(t.i64, (), [-5])
    assert parse(compose(scalar)).tolist() == -5
    empty = Tensor(t.u8, (3, 0), b"")
    back = parse(compose(empty))
    assert back.shape == (3, 0) and back.values() == []
    assert back.tolist() == [[], [], []]


def test_every_element_type_round_trips() -> None:
    cases: list[tuple[Tru, list[Any]]] = [
        (t.bool, [True, False, True]),
        (t.u8, [0, 255]),
        (t.i8, [-128, 127]),
        (t.u16, [0, 65535]),
        (t.i16, [-32768, 32767]),
        (t.u32, [0, 2**32 - 1]),
        (t.i32, [-(2**31), 2**31 - 1]),
        (t.u64, [0, 2**64 - 1]),
        (t.i64, [-(2**63), 2**63 - 1]),
        (t.f16, [0.5, -2.0, math.inf]),
        (t.bf16, [0.5, -2.0, math.inf]),
        (t.f32, [0.5, -2.0, math.inf]),
        (t.f64, [0.1, -2.0, -math.inf]),
    ]
    for element, values in cases:
        tensor = Tensor.from_values(element, (len(values),), values)
        assert parse(compose(tensor)).values() == values, str(element)


def test_bool_elements_are_sent_as_zero_and_one() -> None:
    tensor = Tensor(t.bool, (3,), bytes([0, 2, 255]))
    assert compose(tensor)[-3:] == bytes([0, 1, 1])
    assert parse(bytes.fromhex("880a490201030000000002ff")).values() == [False, True, True]


def test_data_that_does_not_fit_the_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \[2,3\] has 6 elements; the data has 5"):
        Tensor(t.f32, (2, 3), bytes(20))
    with pytest.raises(ValueError, match="7 bytes is not a whole number of Float32 elements"):
        Tensor(t.f32, (2,), bytes(7))
    with pytest.raises(ValueError, match="cannot have a free size"):
        Tensor(t.f32, (None,), b"")  # type: ignore[list-item]
    with pytest.raises(ValueError, match="not all UInt8 elements"):
        Tensor.from_values(t.u8, (1,), [256])


def test_a_tensor_is_bounded_by_the_allocation_limit_not_the_item_limit() -> None:
    wire = compose(Tensor(t.u8, (1000,), bytes(1000)))
    assert parse(wire, maximum_collection_items=10).shape == (1000,)
    with pytest.raises(ParserLimitError, match="tensor"):
        parse(wire, maximum_allocation_size=999)
    # A float list is still a list.
    packed = compose(TypedList(t.f32, [1.5] * 11))
    with pytest.raises(ParserLimitError):
        parse(packed, maximum_collection_items=10)


def test_the_stored_form_refuses_everything_but_one_tensor() -> None:
    stored = sample().compose()
    assert Tensor.parse(stored) == sample() and Tensor.parse(bytearray(stored)).writable
    for wrong in (b"", stored[:-1], stored + b"\x00", compose([sample()]), compose(3)):
        with pytest.raises(ValueError, match="The bytes are not a stored tensor."):
            Tensor.parse(wrong)


# ---- inside other values ---------------------------------------------------------------------


def test_a_declared_fixed_shape_leaves_out_the_descriptor() -> None:
    fixed = t.tensor(t.f32, (2, 3))
    free = t.tensor(t.f32, (None, 3))
    as_target = compose(TypedTuple([t.i32, fixed], (1, sample())))
    complete = compose(TypedTuple([t.i32, free], (1, sample())))
    assert len(complete) > len(as_target)
    for wire in (as_target, complete):
        number, tensor = parse(wire)
        assert number == 1 and tensor == sample()
    # A value of another shape than the fixed declaration is written complete.
    other = Tensor.from_values(t.f32, (1, 3), [1, 2, 3])
    assert parse(compose(TypedTuple([t.i32, fixed], (1, other))))[1] == other


def test_a_list_continues_only_an_equal_shape() -> None:
    a = Tensor.from_values(t.i16, (2,), [1, 2])
    b = Tensor.from_values(t.i16, (2,), [3, 4])
    c = Tensor.from_values(t.i16, (3,), [5, 6, 7])
    assert parse(compose([a, b, c])) == [a, b, c]
    assert parse(compose(TypedList(t.tensor(t.i16), [a, b, c]))) == [a, b, c]
    assert parse(compose(TypedMap(t.string, t.tensor(t.i16), {"a": a, "c": c}))) == {"a": a, "c": c}
    equal, different = compose([a, b]), compose([a, c])
    assert len(different) - len(equal) == len(c.descriptor.compose()) + 2


def test_a_record_field_declared_with_a_fixed_shape() -> None:
    @dataclass
    class Layer:
        name: str = ""
        weights: Any = None

    registry = TypeRegistry()
    registry.register_record(
        Layer, properties=[("name", t.string), ("weights", t.tensor(t.f32, (2, 3)))]
    )
    wire = compose(Layer("first", sample()), types=registry)
    back = parse(wire, types=registry)
    assert back.name == "first" and back.weights == sample()
    assert compose(sample())[2:13] not in wire  # the descriptor is implied by the declaration


# ---- float lists -----------------------------------------------------------------------------


def test_float_lists_are_packed() -> None:
    assert compose(TypedList(t.f32, [1.5])) == bytes.fromhex("8806480a0000c03f")
    assert compose(TypedList(t.f64, [1.5])) == bytes.fromhex("880a480d000000000000f83f")
    assert parse(compose(TypedList(t.f32, [1, 2.5, Float32(3.0)]))) == [1.0, 2.5, 3.0]
    assert parse(compose(TypedList(t.f32, []))) == []


def test_special_values_survive_in_a_packed_list() -> None:
    values = parse(compose(TypedList(t.f64, [math.nan, math.inf, -math.inf, -0.0])))
    assert math.isnan(values[0]) and values[1:3] == [math.inf, -math.inf]
    assert math.copysign(1, values[3]) == -1
    # A NaN that arrives as a Python float is the one quiet NaN in a Float32 list, and a
    # magnitude beyond Float32 is an infinity.
    wire = compose(TypedList(t.f32, [math.nan, 1e40, -1e40]))
    assert wire[-12:] == bytes.fromhex("0000c07f" "0000807f" "000080ff")


def test_a_nullable_float_list_keeps_one_value_per_element() -> None:
    wire = compose(TypedList(t.nullable(t.f32), [1.5, None]))
    assert parse(wire) == [1.5, None]
    assert struct.pack("<f", 1.5) in wire and len(wire) > 2 + 2 + 4


def test_values_that_are_not_numbers_are_refused_in_a_float_list() -> None:
    with pytest.raises(TypeError, match="Typed Float32 values must be numbers; received str."):
        compose(TypedList(t.f32, ["x"]))
    with pytest.raises(ParserError, match="not a whole number"):
        parse(bytes.fromhex("8809480a0000803f000080"))


# ---- declarations ----------------------------------------------------------------------------


def test_the_sentence_for_a_tensor_a_declaration_does_not_accept() -> None:
    wrong = Tensor.from_values(t.f32, (2, 3), [0] * 6)
    declared = t.tensor(t.f32, (None, 4))
    assert describe_tensor_mismatch(declared, wrong) == (
        "is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]."
    )
    assert describe_tensor_mismatch(t.nullable(declared), wrong) == (
        "is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]."
    )
    assert describe_tensor_mismatch(declared, Tensor.from_values(t.f32, (1, 4), [0] * 4)) is None
    # Only tensors are judged here.
    assert describe_tensor_mismatch(declared, None) is None
    assert describe_tensor_mismatch(t.string, wrong) is None


# ---- bfloat16 --------------------------------------------------------------------------------


def _float32(bits: int) -> float:
    value: float = struct.unpack("<f", struct.pack("<I", bits))[0]
    return value


def _is_nan_bits(bits: int) -> bool:
    return bits & 0x7F80 == 0x7F80 and bits & 0x7F != 0


def test_every_bfloat16_bit_pattern_round_trips_through_its_value() -> None:
    for bits in range(0x10000):
        value = bfloat16_value(bits)
        # Widening is exact: the bits shifted left by 16.
        assert struct.pack("<f", value) == struct.pack("<I", bits << 16) or math.isnan(value)
        assert bfloat16_from_float32_bits(bits << 16) == bits
        if _is_nan_bits(bits):
            assert math.isnan(value)
            # The payload survives; widening to a Python float may quiet a signalling NaN.
            assert bfloat16_bits(value) in (bits, bits | 0x40), hex(bits)
        else:
            assert bfloat16_bits(value) == bits, hex(bits)


def test_bfloat16_midpoints_round_to_even_and_round_once() -> None:
    for low in range(0x7F7F):
        for sign in (0, 0x8000):
            below, above = bfloat16_value(sign | low), bfloat16_value(sign | (low + 1))
            midpoint = (below + above) / 2  # exact in binary64
            even = low if low % 2 == 0 else low + 1
            assert bfloat16_bits(midpoint) == sign | even, hex(sign | low)
            # Off the midpoint by less than binary32 can tell: rounding through Float32 would
            # land on the midpoint.
            outward = math.nextafter(midpoint, math.copysign(math.inf, midpoint))
            inward = math.nextafter(midpoint, 0.0)
            assert bfloat16_bits(outward) == sign | (low + 1)
            assert bfloat16_bits(inward) == sign | low


@pytest.mark.parametrize(
    ("value", "bits"),
    [
        (1.0, 0x3F80),
        (-2.0, 0xC000),
        (-0.0, 0x8000),
        (0.0, 0x0000),
        (math.inf, 0x7F80),
        (-math.inf, 0xFF80),
        (math.nan, 0x7FC0),
        (-math.nan, 0xFFC0),
        # A NaN keeps its sign and the top 7 bits of its fraction, the lowest set if those are 0.
        (struct.unpack("<d", struct.pack("<Q", 0xFFFA000000000000))[0], 0xFFD0),
        (struct.unpack("<d", struct.pack("<Q", 0x7FF4000000000000))[0], 0x7FA0),
        (struct.unpack("<d", struct.pack("<Q", 0x7FF0000000000001))[0], 0x7F81),
        # 2^128 - 2^119, halfway between the largest finite value and 2^128, and just below.
        (math.ldexp(1, 128) - math.ldexp(1, 119), 0x7F80),
        (-(math.ldexp(1, 128) - math.ldexp(1, 119)), 0xFF80),
        (math.nextafter(math.ldexp(1, 128) - math.ldexp(1, 119), 0), 0x7F7F),
        (_float32(0x7F7FFFFF), 0x7F80),  # the largest Float32 is beyond the largest bfloat16
        (1e39, 0x7F80),
        (10**400, 0x7F80),  # an int beyond binary64
        (-(10**400), 0xFF80),
        # Subnormals, in units of 2^-133.
        (math.ldexp(1, -133), 0x0001),
        (math.ldexp(1, -134), 0x0000),  # a tie, to the even zero
        (math.nextafter(math.ldexp(1, -134), 1), 0x0001),
        (math.ldexp(3, -134), 0x0002),  # a tie, to the even 2
        (-1e-45, 0x8000),
        (math.nextafter(math.ldexp(1, -126), 0), 0x0080),  # rounds up to the smallest normal
        (5e-324, 0x0000),
        (1, 0x3F80),
        (True, 0x3F80),
    ],
)
def test_bfloat16_bits_of_special_values(value: float, bits: int) -> None:
    assert bfloat16_bits(value) == bits


@pytest.mark.parametrize(
    ("single", "bits"),
    [
        (0x3F808000, 0x3F80),  # a tie, to even
        (0x3F818000, 0x3F82),  # a tie, to even
        (0x3F808001, 0x3F81),
        (0x3F807FFF, 0x3F80),
        (0x7F7FFFFF, 0x7F80),  # rounds up to infinity
        (0xFF7F8000, 0xFF80),
        (0x7F800000, 0x7F80),
        (0x80000000, 0x8000),
        (0x00008000, 0x0000),
        (0x00018000, 0x0002),
        # A NaN keeps its sign and the top seven bits of its payload, and stays a NaN.
        (0x7FC12345, 0x7FC1),
        (0xFFA00001, 0xFFA0),
        (0x7F800001, 0x7F81),
        (0xFF80FFFF, 0xFF81),
    ],
)
def test_bfloat16_from_float32_bits(single: int, bits: int) -> None:
    assert bfloat16_from_float32_bits(single) == bits


def test_bfloat16_conversions_refuse_what_is_not_a_number_or_a_pattern() -> None:
    with pytest.raises(TypeError):
        bfloat16_bits("1.0")  # type: ignore[arg-type]
    for bits in (-1, 0x10000):
        with pytest.raises(ValueError, match="not a bfloat16 bit pattern"):
            bfloat16_value(bits)
    with pytest.raises(ValueError, match="not a binary32 bit pattern"):
        bfloat16_from_float32_bits(1 << 32)
    with pytest.raises(ValueError, match="The values are not all BFloat16 elements"):
        Tensor.from_values(t.bf16, (1,), ["1.0"])


def test_a_bfloat16_tensor_round_trips_with_its_bits() -> None:
    values = [1.0, -2.0, 0.5, math.inf, -0.0, math.ldexp(1, -133)]
    tensor = Tensor.from_values(t.bf16, (2, 3), values)
    wire = compose(tensor)
    # The descriptor of docs/tensor-bfloat16.md; 1.0 is 80 3F.
    assert wire[2:13] == bytes.fromhex("4919020200000003000000")
    assert wire[13:15] == bytes.fromhex("803f")
    back = parse(wire)
    assert isinstance(back, Tensor) and back == tensor
    assert back.element == TruIdentifier.BFLOAT16 and back.element_size == 2
    assert str(back) == "Tensor<BFloat16>[2,3]" and dtype_name(back.element) == "bfloat16"
    assert back.values() == values
    assert math.copysign(1, back.values()[4]) == -1
    assert back.tolist() == [values[:3], values[3:]]
    assert Tensor.parse(tensor.compose()) == tensor

    # Bit patterns travel unchanged: a NaN payload, both infinities, -0 and a subnormal.
    specials = bytes.fromhex("c57f807f80ff00800100")
    received = parse(compose(Tensor(t.bf16, (5,), specials)))
    assert bytes(received.data) == specials and received.element == TruIdentifier.BFLOAT16


def test_a_bfloat16_tensor_never_becomes_another_element_type() -> None:
    whole = Tensor.from_values(t.bf16, (2, 2), [1, 2, 3, 4])
    region = whole.copy_region((1, 0), (1, 2))
    assert region.element == TruIdentifier.BFLOAT16 and region.values() == [3, 4]
    whole.assign_region(TensorRegion((0, 0), Tensor.from_values(t.bf16, (1, 2), [5, 6])))
    assert whole.values() == [5, 6, 3, 4]
    same_bits = Tensor(t.u16, (1, 2), bytes(whole.copy_region((0, 0), (1, 2)).data))
    with pytest.raises(TypeError, match="cannot take a region of UInt16"):
        whole.assign_region(TensorRegion((0, 0), same_bits))
    assert describe_tensor_mismatch(t.tensor(t.bf16), same_bits) == (
        "is declared Tensor<BFloat16> and cannot hold Tensor<UInt16>[1,2]."
    )
    assert describe_tensor_mismatch(t.tensor(t.u16), whole) is not None


# ---- NumPy -----------------------------------------------------------------------------------


def test_numpy_arrays_are_tensors() -> None:
    numpy = pytest.importorskip("numpy")
    array = numpy.array([[0.5, 0.25, 1], [2, 3, 4]], dtype=numpy.float32)
    assert is_tensor(array) and compose(array) == compose(sample())

    set_numpy_mapping(True)
    back = parse(compose(array))
    assert isinstance(back, numpy.ndarray)
    assert back.dtype == numpy.float32 and back.shape == (2, 3)
    assert numpy.array_equal(back, array)
    assert not back.flags.writeable  # a view over the packet

    # Nothing is copied on the way out either.
    shared = as_tensor(array)
    assert shared is not None
    array[0, 0] = 7
    assert shared.values()[0] == 7


def test_numpy_dtypes_map_to_element_types() -> None:
    numpy = pytest.importorskip("numpy")
    set_numpy_mapping(True)
    for name in ("bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64",
                 "int64", "float16", "float32", "float64"):
        array = numpy.arange(6).reshape(2, 3).astype(name)
        back = parse(compose(array))
        assert back.dtype == numpy.dtype(name) and numpy.array_equal(back, array), name
        tensor = as_tensor(array)
        assert tensor is not None and dtype_name(tensor.element) == name
    assert parse(compose(numpy.array(2.5, dtype=numpy.float32))).shape == ()
    with pytest.raises(TypeError, match="NumPy dtype complex128 is not a tensor element type."):
        compose(numpy.zeros(2, dtype=numpy.complex128))


def test_numpy_arrays_that_are_not_contiguous_or_little_endian() -> None:
    numpy = pytest.importorskip("numpy")
    base = numpy.arange(12, dtype=numpy.int32).reshape(3, 4)
    column_major = numpy.asfortranarray(base)
    big_endian = base.astype(">i4")
    strided = numpy.arange(24, dtype=numpy.int32).reshape(3, 8)[:, ::2]
    assert compose(column_major) == compose(base) == compose(big_endian)
    assert parse(compose(strided)).tolist() == strided.tolist()


def test_a_bfloat16_tensor_without_ml_dtypes_stays_a_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    numpy = pytest.importorskip("numpy")
    monkeypatch.setattr(tensor_module, "_ml_dtypes", lambda: None)
    tensor = Tensor.from_values(t.bf16, (2,), [1.5, -2])
    for mapping in (None, True):
        set_numpy_mapping(mapping)
        back = parse(compose(tensor))
        # Never a uint16 array, which would read back as integers and be sent as UInt16.
        assert isinstance(back, Tensor) and back.element == TruIdentifier.BFLOAT16
        assert back.values() == [1.5, -2]
        # Other element types still map to NumPy.
        assert isinstance(parse(compose(sample())), numpy.ndarray)
    with pytest.raises(ImportError, match="ml_dtypes"):
        tensor.to_numpy()


def test_bfloat16_ndarrays_with_ml_dtypes() -> None:
    numpy = pytest.importorskip("numpy")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    set_numpy_mapping(None)
    bits = [0x3F80, 0xC000, 0x7FC5, 0x0001, 0x8000, 0x7F7F]
    array = numpy.array(bits, dtype=numpy.uint16).view(ml_dtypes.bfloat16).reshape(2, 3)
    tensor = Tensor(t.bf16, (2, 3), struct.pack("<6H", *bits))

    assert is_tensor(array) and compose(array) == compose(tensor)
    shared = as_tensor(array)
    assert shared is not None and shared.element == TruIdentifier.BFLOAT16
    assert dtype_name(shared.element) == "bfloat16"

    back = parse(compose(tensor))
    assert isinstance(back, numpy.ndarray) and back.dtype == ml_dtypes.bfloat16
    assert back.shape == (2, 3) and not back.flags.writeable
    assert back.view(numpy.uint16).reshape(-1).tolist() == bits  # the NaN payload too
    assert back[0, 0] == 1 and back[0, 1] == -2

    # Not contiguous, and rank 0.
    strided = array[:, ::2]
    assert parse(compose(strided)).view(numpy.uint16).tolist() == [[0x3F80, 0x7FC5]] + [
        [0x0001, 0x7F7F]
    ]
    scalar = numpy.array(0.5, dtype=ml_dtypes.bfloat16)
    assert parse(compose(scalar)).shape == () and compose(scalar)[-2:] == bytes.fromhex("003f")

    # Narrowing in NumPy agrees with this library, for numbers that are not NaN.
    singles = numpy.random.default_rng(7).integers(0, 2**32, 50_000, dtype=numpy.uint32)
    singles = singles[~numpy.isnan(singles.view(numpy.float32))]
    narrowed = singles.view(numpy.float32).astype(ml_dtypes.bfloat16).view(numpy.uint16)
    assert narrowed.tolist() == [bfloat16_from_float32_bits(int(s)) for s in singles]


def test_a_numpy_float_array_packs_into_a_float_list() -> None:
    numpy = pytest.importorskip("numpy")
    array = numpy.array([1.5, numpy.nan], dtype=numpy.float32)
    array.view(numpy.uint32)[1] = 0x7FC12345  # a NaN with a payload
    wire = compose(TypedList(t.f32, array))
    assert wire[-4:] == bytes.fromhex("4523c17f")
    assert compose(TypedList(t.f64, numpy.array([1.5], dtype=numpy.float32))) == compose(
        TypedList(t.f64, [1.5])
    )
