"""FP8 tensor elements and the well-known record ``QuantizedTensor`` (docs/tensor-quantized.md of
esiur-dotnet), on their own: the narrowing and widening helpers, the NumPy and ml_dtypes mapping,
the built-in definition, validation, dequantization and the PyTorch and ONNX conversions. The bytes
shared with the other libraries are in ``test_tensor_fixture.py`` and ``test_tensor_leases.py``.

``torch`` and ``onnx`` are never dependencies: the PyTorch tests skip when torch cannot be
imported, and the ONNX conversion works on the NumPy arrays ``onnx.numpy_helper`` gives.
"""

from __future__ import annotations

import decimal
import json
import math
import random
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from esiur.data import (
    QUANTIZED_TENSOR_TYPEDEF_ID,
    Float32,
    ParserError,
    QuantizedPacking,
    QuantizedTensor,
    QuantizedTensorError,
    Tensor,
    TensorHead,
    Tru,
    TruIdentifier,
    TruTypeDef,
    TypedList,
    TypedMap,
    TypedTuple,
    TypeRegistry,
    UInt16,
    compose,
    float8_e4m3_bits,
    float8_e4m3_value,
    float8_e5m2_bits,
    float8_e5m2_value,
    name64,
    parse,
    quantize_linear,
    set_numpy_mapping,
    signature_mode,
    t,
)
from esiur.data import tensor as tensor_module
from esiur.data.registry import TypeDefinition
from esiur.data.tensor import dtype_name
from esiur.data.tru import is_tensor_only, is_well_known_id
from esiur.data.typedefinfo import TypeDefKind
from esiur.data.wellknown import (
    QUANTIZED_TENSOR_NAME,
    refuse_well_known_registration,
    well_known_by_id,
    well_known_by_name,
    well_known_by_type,
)
from esiur.resource import Property, Resource, Warehouse, function

numpy = pytest.importorskip("numpy")
ml_dtypes = pytest.importorskip("ml_dtypes")

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "tensor-v1.json").read_text(encoding="utf-8")
)
QUANTIZED = {entry["name"]: entry for entry in FIXTURE["quantized"]}
DTYPES = {dtype_name(identifier): identifier for identifier in tensor_module.TENSOR_ELEMENTS}


@pytest.fixture(autouse=True)
def plain_tensors() -> Iterator[None]:
    """Decode to ``Tensor`` here, whatever is installed."""
    set_numpy_mapping(False)
    yield
    set_numpy_mapping(None)


def bits_of(value: float) -> int:
    result: int = struct.unpack("<Q", struct.pack("<d", value))[0]
    return result


def double(bits: int) -> float:
    value: float = struct.unpack("<d", bits.to_bytes(8, "little"))[0]
    return value


def tensor_of(value: dict[str, Any] | None) -> Tensor | None:
    if value is None:
        return None
    return Tensor(DTYPES[value["dtype"]], value["shape"], bytes.fromhex(value["data"]))


def record_of(name: str) -> QuantizedTensor:
    fields = QUANTIZED[name]["fields"]
    return QuantizedTensor(
        Blocks=fields["Blocks"],
        Packing=fields["Packing"],
        Scale=tensor_of(fields["Scale"]),
        Values=tensor_of(fields["Values"]),
        Width=fields["Width"],
        ZeroPoint=tensor_of(fields["ZeroPoint"]),
    )


def described(record: QuantizedTensor) -> dict[str, Any]:
    """A record's fields as the ``quantized`` vectors write them."""

    def tensor(field: Any) -> Any:
        if field is None:
            return None
        value = tensor_module.as_tensor(field)
        assert value is not None
        return {
            "dtype": dtype_name(value.element),
            "shape": list(value.shape),
            "data": bytes(value.to_bytes()).hex(),
        }

    return {
        "Blocks": record.Blocks,
        "Packing": record.Packing,
        "Scale": tensor(record.Scale),
        "Values": tensor(record.Values),
        "Width": record.Width,
        "ZeroPoint": tensor(record.ZeroPoint),
    }


def f32(*values: float) -> Tensor:
    return Tensor.from_values(t.f32, (len(values),), values)


# ---- the elements ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("element", "name", "code"),
    [(t.f8e4m3, "Float8E4M3", 0x1A), (t.f8e5m2, "Float8E5M2", 0x1B)],
)
def test_float8_is_an_element_type_only(element: Any, name: str, code: int) -> None:
    message = f"{name} is valid only as the element type of a tensor."
    assert element.identifier == code and str(element) == name
    assert is_tensor_only(code)
    for wire in (f"{code:02x}", f"{code | 0x80:02x}", f"48{code:02x}", f"5112{code:02x}", f"50{code:02x}09"):
        with pytest.raises(ParserError) as refused:
            Tru.parse(bytes.fromhex(wire))
        assert str(refused.value) == message
    for build in (
        lambda: compose(element),
        lambda: compose(TypedList(element, [])),
        lambda: compose(TypedMap(t.i32, element, [])),
        lambda: compose(TypedTuple([element, t.i32], (1.0, 1))),
    ):
        with pytest.raises(ValueError) as composed:
            build()
        assert str(composed.value) == message
    declared = t.tensor(element, (None, 4096))
    assert declared.compose().hex() == f"49{code:02x}02ffffffff00100000"
    assert str(declared) == f"Tensor<{name}>[*,4096]"
    assert Tru.parse(declared.compose())[0] == declared
    assert all(is_tensor_only(i) for i in (t.f16.identifier, t.bf16.identifier))
    assert not is_tensor_only(TruIdentifier.UINT8)


def test_the_documented_float8_tensors() -> None:
    e4m3 = Tensor.from_values(t.f8e4m3, (4,), [1, -2, 448, math.nan])
    assert compose(e4m3).hex() == "880b491a010400000038c07e7f"
    e5m2 = Tensor.from_values(t.f8e5m2, (5,), [1, -2, 57344, math.inf, double(0x7FF8000000000001)])
    assert compose(e5m2).hex() == "880c491b01050000003cc07b7c7e"
    back = parse(compose(e4m3))
    assert isinstance(back, Tensor) and back.element == TruIdentifier.FLOAT8_E4M3
    values = back.values()
    assert values[:3] == [1.0, -2.0, 448.0] and math.isnan(values[3])
    assert dtype_name(t.f8e4m3) == "float8_e4m3fn" and dtype_name(t.f8e5m2) == "float8_e5m2"


def test_the_documented_table_of_values() -> None:
    table = [
        (1.0, 0x38, 0x3C),
        (0.5, 0x30, 0x38),
        (-2.0, 0xC0, 0xC0),
        (-0.0, 0x80, 0x80),
        (448.0, 0x7E, None),
        (57344.0, None, 0x7B),
        (2.0**-6, 0x08, None),
        (2.0**-14, None, 0x04),
        (2.0**-9, 0x01, None),
        (2.0**-16, None, 0x01),
    ]
    for value, e4m3, e5m2 in table:
        if e4m3 is not None:
            assert float8_e4m3_bits(value) == e4m3
            assert float8_e4m3_value(e4m3) == value
        if e5m2 is not None:
            assert float8_e5m2_bits(value) == e5m2
            assert float8_e5m2_value(e5m2) == value
    assert math.copysign(1.0, float8_e4m3_value(0x80)) == -1.0
    for bits in range(256):
        widened = float8_e4m3_value(bits)
        assert math.isnan(widened) == (bits & 0x7F == 0x7F)
        widened = float8_e5m2_value(bits)
        assert math.isnan(widened) == (bits & 0x7F in (0x7D, 0x7E, 0x7F))
        assert math.isinf(widened) == (bits in (0x7C, 0xFC))


def test_every_float8_bit_pattern_widens_as_ml_dtypes_does_and_narrows_back() -> None:
    for element, widen, narrow in (
        (ml_dtypes.float8_e4m3fn, float8_e4m3_value, float8_e4m3_bits),
        (ml_dtypes.float8_e5m2, float8_e5m2_value, float8_e5m2_bits),
    ):
        reference = numpy.arange(256, dtype=numpy.uint8).view(element).astype(numpy.float64)
        for bits in range(256):
            widened = widen(bits)
            expected = float(reference[bits])
            if math.isnan(expected):
                assert math.isnan(widened)
                # The NaN keeps its sign: narrowing gives the NaN of that sign.
                assert narrow(widened) & 0x80 == bits & 0x80
            else:
                assert bits_of(widened) == bits_of(expected), hex(bits)
                assert narrow(widened) == bits
                assert narrow(widened, saturate=True) == (
                    bits if not math.isinf(widened) else (bits & 0x80) | 0x7B
                )


def test_narrowing_is_the_default_rule_of_ml_dtypes() -> None:
    # ml_dtypes 0.7.0 narrows binary64 directly, by the non-saturating rule; NaN aside, the
    # helpers agree with it everywhere, ties and subnormals included.
    rng = random.Random(20261209)
    numbers = [rng.uniform(-70000, 70000) for _ in range(2000)]
    numbers += [math.ldexp(rng.random(), rng.randint(-20, 17)) for _ in range(2000)]
    for bits in range(256):
        # Every midpoint and its neighbours, from both types.
        for widen in (float8_e4m3_value, float8_e5m2_value):
            low, high = widen(bits), widen((bits + 1) & 0xFF)
            if math.isfinite(low) and math.isfinite(high):
                middle = (low + high) / 2
                numbers += [middle, math.nextafter(middle, math.inf), math.nextafter(middle, -math.inf)]
    numbers += [464.0, 465.0, 61439.0, 61440.0, -1e6, 1e300, math.inf, -math.inf, 0.0, -0.0]
    array = numpy.array(numbers, dtype=numpy.float64)
    for element, narrow in (
        (ml_dtypes.float8_e4m3fn, float8_e4m3_bits),
        (ml_dtypes.float8_e5m2, float8_e5m2_bits),
    ):
        with numpy.errstate(over="ignore"):
            reference = array.astype(element).view(numpy.uint8)
        for value, expected in zip(numbers, reference, strict=True):
            assert narrow(value) == int(expected), (value, element)


def test_narrowing_rounds_once_from_binary64() -> None:
    assert float8_e4m3_bits(1.0625 + 2.0**-30) == 0x39
    assert float8_e4m3_bits(1.0625) == 0x38
    assert float8_e5m2_bits(1.125 + 2.0**-20) == 0x3D
    # A Python int is converted to binary64 first; one beyond binary64 overflows.
    assert float8_e4m3_bits(10**400) == 0x7F
    assert float8_e4m3_bits(-(10**400), saturate=True) == 0xFE
    assert float8_e5m2_bits(10**400) == 0x7C
    assert float8_e4m3_bits(3) == 0x44
    with pytest.raises(TypeError):
        float8_e4m3_bits("1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        float8_e5m2_value(256)


def test_nan_keeps_its_sign_and_loses_its_payload() -> None:
    for payload in (0x7FF8000000000000, 0x7FF0000000000001, 0x7FF4000000000000):
        for saturate in (False, True):
            assert float8_e4m3_bits(double(payload), saturate) == 0x7F
            assert float8_e4m3_bits(double(payload | 1 << 63), saturate) == 0xFF
            assert float8_e5m2_bits(double(payload), saturate) == 0x7E
            assert float8_e5m2_bits(double(payload | 1 << 63), saturate) == 0xFE
    # Python's float('nan') has no sign set.
    assert float8_e4m3_bits(float("nan")) == 0x7F


def test_float8_tensors_and_ndarrays() -> None:
    values = [1.0, 0.5, -2.0, 448.0, 2.0**-6, 0.34375]
    tensor = Tensor.from_values(t.f8e4m3, (2, 3), values)
    assert bytes(tensor.data).hex() == "3830c07e082b"
    assert tensor.values() == values
    array = tensor.to_numpy()
    assert array.dtype == ml_dtypes.float8_e4m3fn and array.shape == (2, 3)
    assert array.astype(numpy.float64).reshape(-1).tolist() == values
    back = Tensor.from_numpy(array)
    assert back == tensor
    e5m2 = numpy.array([1.0, 57344.0, -math.inf], dtype=ml_dtypes.float8_e5m2)
    assert Tensor.from_numpy(e5m2).element == TruIdentifier.FLOAT8_E5M2
    assert compose(e5m2).hex() == "880a491b01030000003c7bfc"

    # Under the NumPy mapping an FP8 tensor is an ndarray of the ml_dtypes type.
    set_numpy_mapping(True)
    read = parse(compose(tensor))
    assert isinstance(read, numpy.ndarray) and read.dtype == ml_dtypes.float8_e4m3fn


def test_without_ml_dtypes_a_float8_tensor_stays_a_tensor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tensor_module, "_ml_dtypes", lambda: None)
    set_numpy_mapping(True)
    tensor = Tensor.from_values(t.f8e5m2, (2,), [1.0, -2.0])
    read = parse(compose(tensor))
    # Never handed over as uint8, which would read back as integers and be sent as UInt8.
    assert isinstance(read, Tensor) and read.element == TruIdentifier.FLOAT8_E5M2
    with pytest.raises(ImportError, match="Float8E5M2 tensor needs ml_dtypes"):
        read.to_numpy()


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("float8_e4m3", "float8_e4m3 is not an element type; Float8E4M3 is float8_e4m3fn."),
        ("float8_e4m3fnuz", "float8_e4m3fnuz is not an element type."),
        ("float8_e5m2fnuz", "float8_e5m2fnuz is not an element type."),
        ("float8_e4m3b11fnuz", "float8_e4m3b11fnuz is not an element type."),
        ("float8_e3m4", "float8_e3m4 is not an element type."),
        ("float8_e8m0fnu", "float8_e8m0fnu is not an element type."),
        ("int4", "int4 is not an element type."),
        ("uint4", "uint4 is not an element type."),
        ("float4_e2m1fn", "float4_e2m1fn is not an element type."),
    ],
)
def test_other_ml_dtypes_types_are_refused_by_name(name: str, message: str) -> None:
    if not hasattr(ml_dtypes, name):
        pytest.skip(f"this ml_dtypes has no {name}")
    array = numpy.zeros(2, dtype=numpy.uint8).view(getattr(ml_dtypes, name))
    for refused_by in (Tensor.from_numpy, compose, tensor_module.tensor_descriptor):
        with pytest.raises(TypeError) as refused:
            refused_by(array)
        assert str(refused.value) == message


def test_the_kind_table_takes_no_one_byte_float() -> None:
    # ml_dtypes.float8_e5m2 has kind "f" and itemsize 1; it is mapped by name, never by kind.
    assert ("f", 1) not in tensor_module._NUMPY_KINDS
    assert numpy.dtype(ml_dtypes.float8_e5m2).kind == "f"


# ---- the well-known definition ---------------------------------------------------------------


def test_the_built_in_definition() -> None:
    definition = well_known_by_id(QUANTIZED_TENSOR_TYPEDEF_ID)
    assert definition is not None
    assert definition.name == QUANTIZED_TENSOR_NAME == "Esiur.QuantizedTensor"
    assert definition is well_known_by_name("Esiur.QuantizedTensor")
    assert definition is well_known_by_type(QuantizedTensor)
    assert definition.kind == TypeDefKind.RECORD
    assert is_well_known_id(0xFFFF_FFFF_FFFF_FF00) and is_well_known_id((1 << 64) - 1)
    assert not is_well_known_id(0xFFFF_FFFF_FFFF_FEFF)
    assert well_known_by_id(0xFFFF_FFFF_FFFF_FF00) is None
    assert well_known_by_id(1) is None
    assert str(t.quantized_tensor) == "Esiur.QuantizedTensor"
    assert str(t.nullable(t.quantized_tensor)) == "Esiur.QuantizedTensor?"


def test_registration_refuses_the_reserved_range_and_the_name() -> None:
    @dataclass
    class Mine:
        a: int = 0

    registry = TypeRegistry()
    with pytest.raises(ValueError) as by_id:
        registry.register_record(Mine, id=QUANTIZED_TENSOR_TYPEDEF_ID)
    assert str(by_id.value) == "TypeDef id 18446744073709551361 is reserved for well-known definitions."
    with pytest.raises(ValueError, match="TypeDef id 18446744073709551360 is reserved"):
        registry.register_record(Mine, id=0xFFFF_FFFF_FFFF_FF00)
    with pytest.raises(ValueError) as by_name:
        registry.register_record(Mine, name="Esiur.QuantizedTensor")
    assert str(by_name.value) == "TypeDef name Esiur.QuantizedTensor is reserved for a well-known definition."
    with pytest.raises(ValueError, match="reserved for well-known definitions"):
        registry.add(TypeDefinition(0xFFFF_FFFF_FFFF_FF05, TypeDefKind.RECORD, "Peer"))
    with pytest.raises(ValueError, match="reserved for a well-known definition"):
        refuse_well_known_registration(None, "Esiur.QuantizedTensor")
    # The counter starts at 1, as before.
    assert registry.register_record(Mine).id == 1
    assert len(registry) == 1


def test_a_hosted_resource_type_refuses_the_reserved_name() -> None:
    warehouse = Warehouse()
    reserved = type("Esiur.QuantizedTensor", (Resource,), {})
    with pytest.raises(ValueError) as refused:
        warehouse.hosted_type(reserved)
    assert str(refused.value) == (
        "TypeDef name Esiur.QuantizedTensor is reserved for a well-known definition."
    )

    # The counter did not move: the next type is given id 1.
    class Fine(Resource):
        pass

    assert warehouse.hosted_type(Fine).id == 1


def test_a_record_composes_and_decodes_with_no_registry_and_beside_one() -> None:
    record = record_of("per-channel-int8")
    wire = compose(record)
    assert wire.hex() == QUANTIZED["per-channel-int8"]["hex"]
    # A registry that knows other types changes nothing.
    registry = TypeRegistry()

    @dataclass
    class Other:
        x: int = 0

    registry.register_record(Other)
    assert compose(record, types=registry) == wire
    for types in (None, registry):
        back = parse(wire, types=types)
        assert isinstance(back, QuantizedTensor)
        assert described(back) == QUANTIZED["per-channel-int8"]["fields"]
    # As a field of another record and inside a list, too.
    assert parse(compose([record, record]))[1].Blocks == [1, 0]


def test_integer_fields_are_written_as_their_declared_unsigned_types() -> None:
    record = QuantizedTensor(
        Scale=Tensor.from_values(t.f32, (4, 1), [1, 1, 1, 1]),
        Values=Tensor(t.i8, (4, 300), bytes(1200)),
        Blocks=QuantizedTensor.blocked(2, 1, 300),
    )
    assert record.Blocks == [1, 300]
    record.validate()
    wire = compose(record)
    # Blocks [1, 300] as TypeOfTarget and the content of a TypedList<UInt32> (c9 04 01 81 2c 01),
    # never as a List of Int8 and Int16; Packing 0 as UInt8 (08 00).
    assert wire.startswith(bytes.fromhex("c90401812c01" "0800"), 12)
    back = parse(wire)
    assert back.Blocks == [1, 300] and all(type(block) is int for block in back.Blocks)
    assert (back.Packing, back.Width) == (0, 0)
    assert type(back.Packing) is int and type(back.Width) is int
    # A tuple, NumPy integers and integral floats are written the same way.
    record.Blocks = (numpy.int64(1), numpy.uint16(300))  # type: ignore[assignment]
    record.Packing = numpy.uint8(0)
    assert compose(record) == wire
    record.Blocks = [1.0, 300.0]  # type: ignore[list-item]
    record.Width = 0.0  # type: ignore[assignment]
    record.validate()
    assert compose(record) == wire
    # A width wrapper is an integer too, and is written as it says.
    record.Width = UInt16(0)  # type: ignore[assignment]
    record.validate()
    record.Blocks, record.Width = [1, 300], 0
    # A value the declared type cannot hold is written as received, in the narrowest integer
    # type, so a relay forwards it and the node that binds it refuses it by rule 0.
    record.Width = -1
    assert bytes.fromhex("09ff") in compose(record)
    assert parse(compose(record)).Width == -1
    record.Width = 1 << 33
    assert bytes.fromhex("200000000002000000") in compose(record)
    assert parse(compose(record)).Width == 1 << 33
    # A bool is not an integer field: it travels as a Boolean, and validate refuses it.
    record.Width = True
    with pytest.raises(QuantizedTensorError) as refused:
        record.validate()
    assert str(refused.value) == "QuantizedTensor `Width` must be an integer from 0 to 4294967295."
    with pytest.raises(QuantizedTensorError) as refused:
        parse(compose(record)).validate()
    assert str(refused.value) == "QuantizedTensor `Width` must be an integer from 0 to 4294967295."


def test_the_blocks_helpers() -> None:
    assert QuantizedTensor.per_axis(2, 0) == [1, 0]
    assert QuantizedTensor.per_axis(3, 2) == [0, 0, 1]
    assert QuantizedTensor.blocked(2, 1, 4) == [1, 4]
    assert QuantizedTensor.blocked(3, 0, 0xFFFF_FFFF) == [0xFFFF_FFFF, 1, 1]
    assert QuantizedTensor.blocked(1, 0, 1) == [1]
    for refused_by in (
        lambda: QuantizedTensor.per_axis(2, 3),
        lambda: QuantizedTensor.blocked(2, 3, 4),
    ):
        with pytest.raises(ValueError) as axis:
            refused_by()
        assert str(axis.value) == "Axis 3 is outside rank 2."
    with pytest.raises(ValueError, match="^Axis -1 is outside rank 2.$"):
        QuantizedTensor.per_axis(2, -1)
    with pytest.raises(ValueError, match="^Axis 0 is outside rank 0.$"):
        QuantizedTensor.per_axis(0, 0)
    with pytest.raises(ValueError) as block:
        QuantizedTensor.blocked(2, 1, 0)
    assert str(block.value) == "Block size 0 is not from 1 to 4294967295."
    with pytest.raises(ValueError, match="^Block size 4294967296 is not from 1 to 4294967295.$"):
        QuantizedTensor.blocked(2, 1, 1 << 32)
    with pytest.raises(ValueError, match="^Block size 2.5 is not from 1 to 4294967295.$"):
        QuantizedTensor.blocked(2, 1, 2.5)  # type: ignore[arg-type]


PACKING = "QuantizedTensor `Packing` must be an integer from 0 to 255"
WIDTH = "QuantizedTensor `Width` must be an integer from 0 to 4294967295"
BLOCKS = "QuantizedTensor `Blocks` must be null or a list of integers from 0 to 4294967295."


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # An integer out of range is named in decimal.
        ({"Width": 1 << 33}, f"{WIDTH}, not 8589934592."),
        ({"Width": -1}, f"{WIDTH}, not -1."),
        ({"Packing": 256}, f"{PACKING}, not 256."),
        ({"Packing": -3}, f"{PACKING}, not -3."),
        ({"Packing": 9, "Width": -3}, f"{WIDTH}, not -3."),
        # Anything else has the message with no tail.
        ({"Packing": None}, f"{PACKING}."),
        ({"Width": None}, f"{WIDTH}."),
        ({"Width": float("nan")}, f"{WIDTH}."),
        ({"Width": 2.5}, f"{WIDTH}."),
        ({"Width": "3"}, f"{WIDTH}."),
        ({"Packing": True}, f"{PACKING}."),
        ({"Width": False}, f"{WIDTH}."),
        ({"Packing": decimal.Decimal(1)}, f"{PACKING}."),
        ({"Packing": Float32(1.5)}, f"{PACKING}."),
        # The order of the rule: Packing, Width, Blocks, and all of it before rule 1.
        ({"Packing": 300, "Width": -1}, f"{PACKING}, not 300."),
        ({"Width": 2.5, "Blocks": [-1, 0]}, f"{WIDTH}."),
        ({"Values": None, "Blocks": 3}, BLOCKS),
        # Blocks has one message, and names no item.
        ({"Blocks": [1 << 32, 0]}, BLOCKS),
        ({"Blocks": [-1, 0]}, BLOCKS),
        ({"Blocks": [2.5, 1]}, BLOCKS),
        ({"Blocks": [True, 0]}, BLOCKS),
        ({"Blocks": [None, 0]}, BLOCKS),
        ({"Blocks": 3}, BLOCKS),
        ({"Blocks": "10"}, BLOCKS),
        ({"Blocks": {1: 0}}, BLOCKS),
        ({"Packing": 9, "Width": 4, "Blocks": [1 << 32]}, BLOCKS),
    ],
)
def test_an_integer_field_its_declared_type_cannot_hold_is_refused_by_validate(
    changes: dict[str, Any], message: str
) -> None:
    # A record that passes validate can be written: Packing is UInt8, Width UInt32 and Blocks a
    # list of UInt32, under the reduced rules of an unknown packing too.
    record = QuantizedTensor(
        Blocks=[1, 0],
        Scale=Tensor.from_values(t.f32, (1,), [1]),
        Values=Tensor(t.i8, (1, 4), bytes(4)),
    )
    if changes.get("Packing") == 9:
        record = QuantizedTensor(
            Scale=Tensor.from_values(t.f32, (), [1]), Values=Tensor(t.u8, (2,), bytes(2))
        )
    record.validate() if "Packing" not in changes else None
    for name, value in changes.items():
        setattr(record, name, value)
    with pytest.raises(QuantizedTensorError) as refused:
        record.validate()
    assert str(refused.value) == message


def test_a_float_from_the_wire_is_refused_and_one_set_in_code_is_judged_by_value() -> None:
    # Packing 4 is a code this library does not know: the reduced rules, which rule 0 precedes.
    def record(packing: Any) -> QuantizedTensor:
        return QuantizedTensor(
            Packing=packing,
            Scale=Tensor.from_values(t.f32, (), [1]),
            Values=Tensor(t.u8, (2, 3), bytes(6)),
            Width=5,
        )

    # Set in code, a float is judged by value, as a number is in esiur-ts: 4.0 is the integer 4,
    # and is written as the declared UInt8.
    in_code = record(4.0)
    in_code.validate()
    assert compose(in_code) == compose(record(4))
    assert parse(compose(in_code)).Packing == 4 and type(parse(compose(in_code)).Packing) is int
    with pytest.raises(QuantizedTensorError) as fraction:
        record(4.5).validate()
    assert str(fraction.value) == f"{PACKING}."

    # Sent as a Float32, 4.0 is refused whatever its value: the parser noted how it arrived.
    # (This composer writes an integral float as an integer, so the bytes are made by hand.)
    declared = compose(record(4))
    assert declared[:2] == bytes.fromhex("882b") and declared[11:14] == bytes.fromhex("000804")
    wire = bytes.fromhex("882e") + declared[2:12] + bytes.fromhex("1a00008040") + declared[14:]
    arrived = parse(wire)
    assert arrived.Packing == 4.0 and type(arrived.Packing) is float
    for refused_by in (arrived.validate, arrived.dequantize, arrived.onnx_parameters):
        with pytest.raises(QuantizedTensorError) as refused:
            refused_by()
        assert str(refused.value) == f"{PACKING}."
    # A relay writes the field again with the bytes it arrived in.
    assert compose(arrived) == wire
    # The note holds while the field holds the decoded value. Set in code since, the field is
    # judged by value, and so is every field of a record built in code from the decoded one.
    QuantizedTensor(**vars(arrived)).validate()
    arrived.Packing = 4
    arrived.validate()
    assert compose(arrived) == compose(record(4))


def test_blocks_from_the_wire_are_judged_by_the_type_they_were_sent_as() -> None:
    values = Tensor(t.i8, (2, 3), bytes(6))
    scale = Tensor.from_values(t.f32, (2,), [1, 1])

    def wire(blocks: Any) -> bytes:
        record = QuantizedTensor(Blocks=blocks, Scale=scale, Values=values)
        return compose(record)

    declared = wire([1, 0])
    # A typed list of another integer type is the record it would be with the declared type.
    for element in (t.u8, t.i32, t.u64):
        back = parse(wire(TypedList(element, [1, 0])))
        assert back.Blocks == [1, 0]
        back.validate()
        assert compose(back) == declared
    # A typed list of floats decodes to a Python list of integral floats, and is refused: the
    # parser noted that it did not arrive as a typed list of integers.
    floats = wire(TypedList(t.f32, [1.0, 0.0]))
    assert floats != declared
    back = parse(floats)
    assert back.Blocks == [1.0, 0.0]
    with pytest.raises(QuantizedTensorError) as refused:
        back.validate()
    assert str(refused.value) == BLOCKS
    # A relay writes the field again with the bytes it arrived in.
    assert compose(back) == floats
    # The same list, set in code, is judged by value.
    back = parse(floats)
    back.Blocks = list(back.Blocks)
    back.validate()
    assert compose(back) == declared
    # A list of zeros means what None means, and is kept as it is.
    zeros = QuantizedTensor(
        Blocks=[0, 0], Scale=Tensor.from_values(t.f32, (), [0.5]), Values=values
    )
    zeros.validate()
    assert parse(compose(zeros)).Blocks == [0, 0]
    assert zeros.dequantize().shape == (2, 3)
    # An empty list is valid only for values of rank 0.
    empty = QuantizedTensor(
        Blocks=[], Scale=Tensor.from_values(t.f32, (), [0.5]), Values=Tensor(t.i8, (), bytes(1))
    )
    empty.validate()
    assert parse(compose(empty)).Blocks == []


def test_the_largest_integer_fields_pass_and_compose() -> None:
    record = QuantizedTensor(
        Packing=255,
        Width=0xFFFF_FFFF,
        Blocks=[0xFFFF_FFFF],
        Scale=Tensor.from_values(t.f32, (1,), [1]),
        Values=Tensor(t.u8, (2,), bytes(2)),
    )
    record.validate()
    back = parse(compose(record))
    assert (back.Packing, back.Width, back.Blocks) == (255, 0xFFFF_FFFF, [0xFFFF_FFFF])
    back.validate()


def test_signatures_name_the_well_known_definition() -> None:
    with signature_mode(lambda type_id: "something else"):
        assert t.quantized_tensor.compose().hex() == "46" + name64(
            "Esiur.QuantizedTensor"
        ).to_bytes(8, "little").hex()
        assert t.nullable(t.quantized_tensor).compose()[0] == 0xC6


class Quantizer(Resource):
    """A resource with members of the well-known type."""

    weights = Property(t.nullable(t.quantized_tensor), default=None)

    @function(t.quantized_tensor, [t.quantized_tensor])
    def negate(self, record: QuantizedTensor) -> QuantizedTensor:
        return record


def test_a_hosted_type_declares_members_of_the_well_known_type() -> None:
    warehouse = Warehouse()
    hosted = warehouse.hosted_type(Quantizer)
    (weights,) = hosted.info.properties or []
    assert weights.value_type is not None
    assert weights.value_type.compose().hex() == "c601ffffffffffffff"
    function_info = (hosted.info.functions or [])[0]
    assert function_info.return_type is not None
    assert function_info.return_type.compose().hex() == "4601ffffffffffffff"
    assert hosted.info.signature
    # The well-known name is what the warehouse names the id by.
    assert warehouse._name_of_type(QUANTIZED_TENSOR_TYPEDEF_ID) == "Esiur.QuantizedTensor"


def test_references_in_the_reserved_range() -> None:
    assert TruTypeDef(QUANTIZED_TENSOR_TYPEDEF_ID, remote=True).compose().hex() == "4601ffffffffffffff"
    with pytest.raises(ParserError, match="is well-known and is referenced as LocalType64"):
        Tru.parse(bytes.fromhex("c701ffffffffffffff"))
    with pytest.raises(ParserError, match="TypeDef 18446744073709551615 is reserved"):
        Tru.parse(bytes.fromhex("46ffffffffffffffff"))
    with pytest.raises(ParserError, match="TypeDef 18446744073709551360 is reserved"):
        Tru.parse(bytes.fromhex("4600ffffffffffffff"))
    # A narrower reference cannot carry an id in the range, and means what it always meant.
    assert Tru.parse(bytes.fromhex("4401ffffff"))[0] == TruTypeDef(0xFFFFFF01)


# ---- validation ------------------------------------------------------------------------------


def test_fields_that_are_not_tensors_have_the_message_with_no_tail() -> None:
    record = record_of("per-channel-int8")
    record.Values = 3
    with pytest.raises(QuantizedTensorError) as values:
        record.validate()
    assert str(values.value) == (
        "QuantizedTensor `Values` must be a tensor of a quantized element type."
    )
    record = record_of("per-channel-int8")
    record.Scale = [0.5, 0.25]
    with pytest.raises(QuantizedTensorError) as scale:
        record.validate()
    assert str(scale.value) == (
        "QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64."
    )
    record = record_of("per-channel-int8")
    record.ZeroPoint = "0"
    with pytest.raises(QuantizedTensorError) as zero_point:
        record.validate()
    assert str(zero_point.value) == (
        "QuantizedTensor `ZeroPoint` must be null or a tensor of Int8 with shape [2]."
    )


def test_a_scale_keeps_its_element_and_one_of_another_element_is_refused() -> None:
    for element in (t.f16, t.bf16, t.f32, t.f64):
        record = record_of("per-channel-int8")
        record.Scale = Tensor.from_values(element, (2,), [0.5, 0.25])
        record.validate()
        back = parse(compose(record))
        assert back.Scale.element == element.identifier
        assert record.dequantize().tobytes() == record_of("per-channel-int8").dequantize().tobytes()
    record = record_of("per-channel-int8")
    record.Scale = Tensor.from_values(t.i8, (2,), [1, 2])
    with pytest.raises(QuantizedTensorError) as refused:
        record.validate()
    assert str(refused.value) == (
        "QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, "
        "not Tensor<Int8>[2]."
    )
    # Before the blocks are counted (rule 3 checks the scale first).
    record.Blocks = [1, 0, 0]
    with pytest.raises(QuantizedTensorError, match="`Scale` must be a tensor of Float16"):
        record.validate()
    record.Scale = Tensor.from_values(t.f64, (2,), [0.5, 0.25])
    with pytest.raises(QuantizedTensorError) as count:
        record.validate()
    assert str(count.value) == "QuantizedTensor `Blocks` has 3 items and the values have rank 2."


def test_a_float64_scale_dequantizes_with_all_of_its_bits() -> None:
    # 1/3 is not a Float32: the product is rounded once, from the binary64 scale.
    record = QuantizedTensor(
        Scale=Tensor.from_values(t.f64, (), [1 / 3]),
        Values=Tensor.from_values(t.i32, (2,), [3_000_001, 16_777_217]),
    )
    expected = numpy.array([3_000_001 * (1 / 3), 16_777_217 * (1 / 3)]).astype(numpy.float32)
    assert record.dequantize().tobytes() == expected.tobytes()
    narrowed = QuantizedTensor(
        Scale=Tensor.from_values(t.f32, (), [1 / 3]), Values=record.Values
    )
    assert narrowed.dequantize().tobytes() != expected.tobytes()


def test_blocks_in_several_dimensions() -> None:
    values = numpy.arange(35, dtype=numpy.int8).reshape(5, 7)
    scale = numpy.arange(1, 10, dtype=numpy.float32).reshape(3, 3)
    zero = numpy.arange(9, dtype=numpy.int8).reshape(3, 3)
    record = QuantizedTensor(Blocks=[2, 3], Scale=scale, Values=values, ZeroPoint=zero)
    record.validate()
    real = record.dequantize()
    for i in range(5):
        for j in range(7):
            assert real[i, j] == (values[i, j] - zero[i // 2, j // 3]) * scale[i // 2, j // 3]
    # A block larger than its dimension gives one scale along it, and a dimension whose block
    # is 0 is not one of the scale's.
    wide = QuantizedTensor(
        Blocks=[1, 8], Scale=numpy.ones((5, 1), dtype=numpy.float32), Values=values
    )
    wide.validate()
    mixed = QuantizedTensor(
        Blocks=[0, 3], Scale=numpy.array([1, 2, 4], dtype=numpy.float32), Values=values
    )
    assert mixed.dequantize()[4].tolist() == [28, 29, 30, 62, 64, 66, 136]
    record.Scale = numpy.ones((3, 2), dtype=numpy.float32)
    with pytest.raises(QuantizedTensorError) as refused:
        record.validate()
    assert str(refused.value) == (
        "QuantizedTensor `Scale` is Tensor<Float32>[3,2]; blocks [2,3] of [5,7] need [3,3]."
    )


def test_heads_and_leases_are_checked_by_their_descriptors() -> None:
    record = QuantizedTensor(
        Scale=TensorHead(t.f32, (4096,)),
        Values=TensorHead(t.i8, (4096, 4096)),
        Blocks=[1, 0],
    )
    record.validate()
    record.Scale = TensorHead(t.f32, (4095,))
    with pytest.raises(QuantizedTensorError) as refused:
        record.validate()
    assert str(refused.value) == (
        "QuantizedTensor `Scale` is Tensor<Float32>[4095]; blocks [1,0] of [4096,4096] need "
        "[4096]."
    )
    record.Scale = TensorHead(t.i8, (4096,))
    with pytest.raises(QuantizedTensorError, match=r"not Tensor<Int8>\[4096\]\.$"):
        record.validate()


def test_an_ndarray_field_is_validated_and_composed() -> None:
    record = QuantizedTensor(
        Scale=numpy.array(0.25, dtype=numpy.float32),
        Values=numpy.array([[1, -2], [0.5, 448]], dtype=ml_dtypes.float8_e4m3fn),
    )
    record.validate()
    assert compose(record).hex() == QUANTIZED["per-tensor-float8e4m3"]["hex"]


# ---- dequantization --------------------------------------------------------------------------


def test_int32_values_are_dequantized_in_binary64() -> None:
    # 16777217 - 0 times 3: 50331648 in Float32 throughout, 50331652 by the rule.
    record = QuantizedTensor(
        Scale=Tensor.from_values(t.f32, (), [3.0]),
        Values=Tensor.from_values(t.i32, (1,), [16777217]),
    )
    assert record.dequantize().tolist() == [50331652.0]


def test_nan_and_infinity_dequantize_to_nan() -> None:
    record = QuantizedTensor(
        Scale=Tensor.from_values(t.f32, (), [0.0]),
        Values=Tensor(t.f8e5m2, (3,), bytes([0x7C, 0x7E, 0x3C])),
    )
    real = record.dequantize()
    assert math.isnan(real[0]) and math.isnan(real[1]) and real[2] == 0.0


def test_unknown_packings_are_refused_by_the_helpers() -> None:
    entry = QUANTIZED["unknown-packing-9"]
    record = record_of("unknown-packing-9")
    record.validate()
    with pytest.raises(ValueError) as refused:
        record.dequantize()
    assert str(refused.value) == entry["refusal"] == "Packing 9 is not known here."
    with pytest.raises(ValueError, match="^Packing 9 is not known here.$"):
        record.onnx_parameters()


# ---- ONNX ------------------------------------------------------------------------------------


def onnx_round_trip(record: QuantizedTensor) -> QuantizedTensor:
    parameters = record.onnx_parameters()
    return QuantizedTensor.from_onnx(
        parameters["y"],
        parameters["y_scale"],
        parameters["y_zero_point"],
        axis=parameters["axis"],
        block_size=parameters["block_size"],
    )


#: The vectors ONNX cannot state: blocks in more than one dimension, or mixed with a dimension
#: one scale covers.
NOT_ONNX = {
    "blocks-2-by-3": "[2,3]",
    "blocks-2-by-3-short-last-block": "[2,3]",
    "blocks-rank-3-mixed": "[0,1,2]",
}


@pytest.mark.parametrize(
    "name",
    [n for n, e in QUANTIZED.items() if e["dequantized"] is not None and n not in NOT_ONNX],
)
def test_onnx_parameters_round_trip_through_from_onnx(name: str) -> None:
    record = record_of(name)
    fields = QUANTIZED[name]["fields"]
    parameters = record.onnx_parameters()
    assert parameters["y"].shape == tuple(QUANTIZED[name]["dequantized"]["shape"])
    # The scale keeps its type.
    assert str(parameters["y_scale"].dtype) == fields["Scale"]["dtype"]
    assert parameters["y_scale"].tobytes().hex() == fields["Scale"]["data"]
    assert parameters["y_zero_point"].shape == parameters["y_scale"].shape
    back = onnx_round_trip(record)
    if name == "blocks-all-zero":
        # A list of zeros is a per-tensor scale to ONNX, and comes back as None.
        assert described(back) == {**fields, "Blocks": None}
    else:
        assert compose(back).hex() == QUANTIZED[name]["hex"]
    # The ONNX reference DequantizeLinear on those arrays is the record's dequantize.
    real = (
        parameters["y"].astype(numpy.float64) - _broadcast(record, parameters["y_zero_point"])
    ) * _broadcast(record, parameters["y_scale"])
    assert real.astype(numpy.float32).tobytes() == record.dequantize().tobytes()


def test_the_vectors_cover_what_onnx_states_and_what_it_cannot() -> None:
    assert set(NOT_ONNX) <= set(QUANTIZED)
    stated = {
        name: record_of(name).onnx_parameters()
        for name in ("per-channel-int8", "blocked-axis-1", "per-tensor-float8e4m3")
    }
    assert (stated["per-channel-int8"]["axis"], stated["per-channel-int8"]["block_size"]) == (0, 0)
    assert (stated["blocked-axis-1"]["axis"], stated["blocked-axis-1"]["block_size"]) == (1, 4)
    assert stated["per-tensor-float8e4m3"]["block_size"] == 0


@pytest.mark.parametrize("name", sorted(NOT_ONNX))
def test_onnx_parameters_refuse_a_record_onnx_cannot_state(name: str) -> None:
    record = record_of(name)
    record.validate()
    with pytest.raises(ValueError) as refused:
        record.onnx_parameters()
    assert str(refused.value) == (
        "onnx_parameters: ONNX has one axis and one block size and cannot state blocks "
        f"{NOT_ONNX[name]}."
    )
    # PyTorch has no quantized tensor with blocks either.
    with pytest.raises(ValueError, match="^to_torch: PyTorch has no quantized tensor"):
        record.to_torch()


def test_blocks_onnx_states_in_one_way() -> None:
    values = numpy.zeros((2, 3), dtype=numpy.int8)

    def parameters(blocks: list[int] | None, scale_shape: tuple[int, ...]) -> tuple[int, int]:
        record = QuantizedTensor(
            Blocks=blocks, Scale=numpy.ones(scale_shape, dtype=numpy.float32), Values=values
        )
        stated = record.onnx_parameters()
        return stated["axis"], stated["block_size"]

    # Per tensor: None or all zeros, with ONNX's default axis.
    assert parameters(None, ()) == (1, 0)
    assert parameters([0, 0], ()) == (1, 0)
    assert parameters([0, 1], (3,)) == (1, 0)
    assert parameters([2, 1], (1, 3)) == (0, 2)
    # Every block 1: one scale per element, block size 1 on the default axis.
    assert parameters([1, 1], (2, 3)) == (1, 1)
    for blocks, shape in (([2, 2], (1, 2)), ([0, 2], (2,)), ([3, 0], (1,))):
        with pytest.raises(ValueError, match="^onnx_parameters: ONNX has one axis"):
            parameters(blocks, shape)
    # On rank 1, [1] is per axis and any other block is blocked.
    line = numpy.zeros(4, dtype=numpy.int8)
    per_axis = QuantizedTensor(Blocks=[1], Scale=numpy.ones(4, dtype=numpy.float32), Values=line)
    assert (per_axis.onnx_parameters()["axis"], per_axis.onnx_parameters()["block_size"]) == (0, 0)
    blocked = QuantizedTensor(Blocks=[3], Scale=numpy.ones(2, dtype=numpy.float32), Values=line)
    assert (blocked.onnx_parameters()["axis"], blocked.onnx_parameters()["block_size"]) == (0, 3)
    assert onnx_round_trip(blocked).Blocks == [3]


def _broadcast(record: QuantizedTensor, parameter: Any) -> Any:
    """A scale or zero point laid out against the logical shape, as ONNX does."""
    wide = parameter.astype(numpy.float64)
    logical = record.logical_shape
    blocks = record.Blocks
    if blocks is None or not any(blocks):
        return wide.reshape(())
    for d, block in enumerate(blocks):
        if block == 0:
            wide = numpy.expand_dims(wide, d)
        else:
            wide = numpy.repeat(wide, block, axis=d).take(numpy.arange(logical[d]), axis=d)
    return wide


def test_four_bit_values_as_ml_dtypes_arrays_and_as_codes() -> None:
    y = numpy.array([[1, -2, 3], [-8, 7, 0]], dtype=ml_dtypes.int4)
    record = QuantizedTensor.from_onnx(y, numpy.float32(0.125))
    assert compose(record).hex() == QUANTIZED["packed-int4"]["hex"]
    # Older onnx: an int8 array of the values with y_type INT4 (22).
    as_int8 = QuantizedTensor.from_onnx(y.astype(numpy.int8), numpy.float32(0.125), y_type=22)
    assert compose(as_int8) == compose(record)
    # Without y_type that array is Int8 values.
    plain = QuantizedTensor.from_onnx(y.astype(numpy.int8), numpy.float32(0.125))
    assert plain.Packing == 0 and plain.Values.element == TruIdentifier.INT8

    uint4 = numpy.array([[1, 15, 0, 9]], dtype=ml_dtypes.uint4)
    packed = QuantizedTensor.from_onnx(uint4, numpy.float32(1), numpy.array(3, dtype=ml_dtypes.uint4))
    assert packed.Packing == QuantizedPacking.UINT4 and packed.Width == 4
    assert bytes(packed.Values.data).hex() == "f190"
    assert packed.ZeroPoint.element == TruIdentifier.UINT8
    codes = QuantizedTensor.from_onnx(uint4.astype(numpy.uint8), numpy.float32(1), numpy.uint8(3), y_type=21)
    assert compose(codes) == compose(packed)

    fp4 = numpy.array([0.5, -6.0, 1.0], dtype=ml_dtypes.float4_e2m1fn)
    float4 = QuantizedTensor.from_onnx(fp4, numpy.float32(2))
    assert float4.Packing == QuantizedPacking.FLOAT4_E2M1 and float4.Width == 3
    assert bytes(float4.Values.data).hex() == "f102"
    assert float4.dequantize().tolist() == [1.0, -12.0, 2.0]
    as_codes = QuantizedTensor.from_onnx(fp4.view(numpy.uint8), numpy.float32(2), y_type=23)
    assert compose(as_codes) == compose(float4)

    with pytest.raises(ValueError, match="a value of y is outside int4"):
        QuantizedTensor.from_onnx(numpy.array([8], dtype=numpy.int8), numpy.float32(1), y_type=22)


def test_onnx_parameters_unpack_four_bit_values() -> None:
    parameters = record_of("packed-int4").onnx_parameters()
    assert parameters["y"].dtype == ml_dtypes.int4
    assert parameters["y"].astype(numpy.int8).tolist() == [[1, -2, 3], [-8, 7, 0]]
    assert parameters["y_zero_point"].dtype == ml_dtypes.int4 and parameters["y_zero_point"].shape == ()
    assert parameters["output_dtype"] == 22
    fp4 = record_of("packed-float4e2m1-even-width").onnx_parameters()
    assert fp4["y"].dtype == ml_dtypes.float4_e2m1fn and fp4["output_dtype"] == 23
    uint4 = record_of("packed-uint4-even-width").onnx_parameters()
    assert uint4["y"].dtype == ml_dtypes.uint4 and uint4["output_dtype"] == 21


def test_an_empty_four_bit_y() -> None:
    y = numpy.zeros((2, 0), dtype=ml_dtypes.int4)
    record = QuantizedTensor.from_onnx(y, numpy.float32(1))
    assert compose(record).hex() == QUANTIZED["empty-packed-int4"]["hex"]
    assert record.onnx_parameters()["y"].shape == (2, 0)


def test_per_tensor_or_not() -> None:
    y4 = numpy.array([1, 2, 3, 4], dtype=numpy.int8)
    # A scalar y_scale is per tensor whatever axis and block_size are.
    scalar = QuantizedTensor.from_onnx(y4, numpy.float32(0.5), block_size=4)
    assert (scalar.Blocks, scalar.Scale.shape) == (None, ())
    # A [1] y_scale on a rank-1 y with the default axis 1 (outside y): per tensor.
    one = QuantizedTensor.from_onnx(y4, numpy.array([0.5], dtype=numpy.float32))
    assert (one.Blocks, one.Scale.shape) == (None, ())
    # ... and it comes back as a scalar.
    assert one.onnx_parameters()["y_scale"].shape == ()
    # A [1] y_scale with block_size 4 on y of [4]: blocked on axis 0, and refused with axis 1.
    blocked = QuantizedTensor.from_onnx(
        y4, numpy.array([0.5], dtype=numpy.float32), axis=0, block_size=4
    )
    assert (blocked.Blocks, blocked.Scale.shape) == ([4], (1,))
    with pytest.raises(ValueError) as refused:
        QuantizedTensor.from_onnx(y4, numpy.array([0.5], dtype=numpy.float32), block_size=4)
    assert str(refused.value) == "from_onnx: axis 1 is outside y of rank 1."
    # A [1] y_scale with axis 0 on y of [1, 3]: per axis, the scale stays rank 1.
    row = QuantizedTensor.from_onnx(
        numpy.array([[1, 2, 3]], dtype=numpy.int8), numpy.array([0.5], dtype=numpy.float32), axis=0
    )
    assert (row.Blocks, row.Scale.shape) == ([1, 0], (1,))
    # A negative axis counts from the end and is normalized.
    last = QuantizedTensor.from_onnx(
        numpy.zeros((2, 3), dtype=numpy.int8), numpy.ones(3, dtype=numpy.float32), axis=-1
    )
    assert last.Blocks == [0, 1]
    # Blocked along the last axis of a rank-3 y: the block size there, 1 elsewhere.
    groups = QuantizedTensor.from_onnx(
        numpy.zeros((2, 3, 8), dtype=numpy.int8),
        numpy.ones((2, 3, 2), dtype=numpy.float32),
        axis=-1,
        block_size=4,
    )
    assert groups.Blocks == [1, 1, 4]
    stated = groups.onnx_parameters()
    assert (stated["axis"], stated["block_size"]) == (2, 4)


def test_a_scale_keeps_its_type_through_onnx() -> None:
    y = numpy.array([[1, 2], [3, 4]], dtype=numpy.int8)
    for dtype, element in (
        (numpy.float16, TruIdentifier.FLOAT16),
        (ml_dtypes.bfloat16, TruIdentifier.BFLOAT16),
        (numpy.float32, TruIdentifier.FLOAT32),
        (numpy.float64, TruIdentifier.FLOAT64),
    ):
        scale = numpy.array([0.5, 0.25], dtype=dtype)
        record = QuantizedTensor.from_onnx(y, scale, axis=0)
        assert record.Scale.element == element
        back = record.onnx_parameters()["y_scale"]
        assert back.dtype == scale.dtype and back.tobytes() == scale.tobytes()
        assert record.dequantize().tolist() == [[0.5, 1.0], [0.75, 1.0]]
        # And over the wire.
        assert parse(compose(record)).onnx_parameters()["y_scale"].dtype == scale.dtype
    # An E8M0 scale is not an element of the record: it widens to Float32, exactly.
    e8m0 = numpy.array([0.5, 4.0], dtype=ml_dtypes.float8_e8m0fnu)
    widened = QuantizedTensor.from_onnx(y, e8m0, axis=0)
    assert widened.Scale.element == TruIdentifier.FLOAT32
    assert widened.Scale.values() == [0.5, 4.0]
    with pytest.raises(TypeError, match="^from_onnx: a scale of complex128 is not a float scale.$"):
        QuantizedTensor.from_onnx(y, numpy.array([1j, 2j]), axis=0)
    with pytest.raises(TypeError):
        record.onnx_parameters(scale_dtype="float16")  # type: ignore[call-arg]


def test_a_float64_scale_round_trips_with_its_bits() -> None:
    # 0.001 and 1/3 are not Float32 values: narrowed, they would come back changed.
    y = numpy.array([[1, -2, 3], [-4, 5, -6]], dtype=numpy.int8)
    scale = numpy.array([0.001, 1 / 3], dtype=numpy.float64)
    assert scale.astype(numpy.float32).astype(numpy.float64).tolist() != scale.tolist()
    record = QuantizedTensor.from_onnx(y, scale, axis=0)
    assert str(record.Scale) == "Tensor<Float64>[2]"
    back = parse(compose(record))
    assert isinstance(back, QuantizedTensor)
    parameters = back.onnx_parameters()
    assert parameters["y_scale"].dtype == numpy.float64
    assert parameters["y_scale"].tobytes() == scale.tobytes()
    again = QuantizedTensor.from_onnx(
        parameters["y"], parameters["y_scale"], parameters["y_zero_point"], axis=parameters["axis"]
    )
    assert compose(again) == compose(record)
    # The fixture's vector, and a Python number, which is a binary64.
    assert compose(onnx_round_trip(record_of("scale-float64"))).hex() == QUANTIZED["scale-float64"]["hex"]
    number = quantize_linear(numpy.array([0.3, 0.6]), 0.1, element=t.i8)
    assert number.Scale.element == TruIdentifier.FLOAT64 and number.Scale.values() == [0.1]
    assert number.Values.values() == [3, 6]


def test_zero_points() -> None:
    y = numpy.array([1, 2], dtype=numpy.uint8)
    zeros = QuantizedTensor.from_onnx(y, numpy.float32(1), numpy.uint8(0))
    assert zeros.ZeroPoint is None
    parameters = zeros.onnx_parameters()
    assert parameters["y_zero_point"].dtype == numpy.uint8 and parameters["y_zero_point"].tolist() == 0
    kept = QuantizedTensor.from_onnx(y, numpy.float32(1), numpy.uint8(128))
    assert compose(kept).hex() == compose(
        QuantizedTensor(Scale=Tensor.from_values(t.f32, (), [1.0]), Values=Tensor.from_values(t.u8, (2,), [1, 2]), ZeroPoint=Tensor.from_values(t.u8, (), [128]))
    ).hex()
    # A zero point is taken by value into the element of y; one outside it is refused.
    converted = QuantizedTensor.from_onnx(y, numpy.float32(1), numpy.int8(3))
    assert converted.ZeroPoint.element == TruIdentifier.UINT8 and converted.ZeroPoint.values() == [3]
    with pytest.raises(ValueError) as outside:
        QuantizedTensor.from_onnx(y, numpy.float32(1), numpy.int8(-3))
    assert str(outside.value) == "from_onnx: a zero point is outside UInt8."


@pytest.mark.parametrize(
    ("y_type", "name"), [(18, "float8e4m3fnuz"), (20, "float8e5m2fnuz"), (25, "uint2"), (26, "int2")]
)
def test_onnx_types_refused_by_name(y_type: int, name: str) -> None:
    with pytest.raises(TypeError) as refused:
        QuantizedTensor.from_onnx(numpy.zeros(2, dtype=numpy.uint8), numpy.float32(1), y_type=y_type)
    assert str(refused.value) == f"from_onnx: {name} is not an element type."


@pytest.mark.parametrize("name", ["float8_e4m3fnuz", "float8_e5m2fnuz", "int2", "uint2", "float6_e2m3fn"])
def test_onnx_arrays_refused_by_name(name: str) -> None:
    if not hasattr(ml_dtypes, name):
        pytest.skip(f"this ml_dtypes has no {name}")
    y = numpy.zeros(2, dtype=numpy.uint8).view(getattr(ml_dtypes, name))
    with pytest.raises(TypeError) as refused:
        QuantizedTensor.from_onnx(y, numpy.float32(1))
    assert str(refused.value) == f"from_onnx: {name} is not an element type."


# ---- quantize_linear -------------------------------------------------------------------------


def test_quantize_linear_by_hand() -> None:
    x = numpy.array([[0.5, -1.0, 1.5], [-2.0, 2.5, -3.0]])
    record = quantize_linear(x, numpy.array([0.5, 0.25], dtype=numpy.float32), axis=0, element=t.i8)
    assert record.Values.values() == [1, -2, 3, -8, 10, -12]
    assert record.ZeroPoint is None and record.Blocks == [1, 0]
    assert record.Scale.element == TruIdentifier.FLOAT32
    # Round to nearest even, plus the zero point, clamped; saturate does not apply to integers.
    ints = quantize_linear(
        numpy.array([0.5, 1.5, 2.5, -0.5, 1000.0, -1000.0, math.inf]),
        numpy.float32(1),
        numpy.uint8(10),
    )
    assert ints.Values.element == TruIdentifier.UINT8
    assert ints.Values.values() == [10, 12, 12, 10, 255, 0, 255]
    assert ints.ZeroPoint.values() == [10]
    # A zero scale makes 0 / 0 a NaN, which is refused by its flat index.
    with pytest.raises(ValueError) as refused:
        quantize_linear(numpy.array([[1.0, 2.0], [0.0, 3.0]]), numpy.float32(0), element="int8")
    assert str(refused.value) == "quantize_linear: x / scale is NaN at index 2."


def test_quantize_linear_to_float8() -> None:
    # No rounding to an integer: 0.3 with scale 1 is E4M3 2A, 0.3125.
    record = quantize_linear(numpy.array([0.3, 1000.0, -1e9]), numpy.float32(1), element="float8_e4m3fn")
    assert bytes(record.Values.data).hex() == "2a7efe"
    unsaturated = quantize_linear(
        numpy.array([0.3, 1000.0]), numpy.float32(1), element=t.f8e4m3, saturate=False
    )
    assert bytes(unsaturated.Values.data).hex() == "2a7f"
    e5m2 = quantize_linear(numpy.array([1e6, 1.0]), numpy.float32(2), element=t.f8e5m2, saturate=False)
    assert bytes(e5m2.Values.data).hex() == "7c38"


def test_quantize_linear_blocked_and_its_refusals() -> None:
    x = numpy.arange(12, dtype=numpy.float64).reshape(2, 6)
    scale = numpy.array([[1, 2], [4, 8]], dtype=numpy.float32)
    record = quantize_linear(x, scale, axis=1, block_size=4, element=t.i16)
    assert record.Blocks == [1, 4]
    # 2.5, 1.5 and 2.25 round to even; 6 / 4 = 1.5 to 2.
    assert record.Values.values() == [0, 1, 2, 3, 2, 2, 2, 2, 2, 2, 1, 1]
    numpy.testing.assert_array_equal(record.dequantize(), [[0, 1, 2, 3, 4, 4], [8, 8, 8, 8, 8, 8]])
    with pytest.raises(ValueError) as no_axis:
        quantize_linear(x, numpy.ones(2, dtype=numpy.float32))
    assert str(no_axis.value) == "quantize_linear: a scale of rank 1 needs an axis."
    with pytest.raises(ValueError, match="quantize_linear: a scale of rank 0 needs an axis."):
        quantize_linear(x, numpy.float32(1), block_size=2)
    for name in ("int4", "uint4", "float4_e2m1fn"):
        with pytest.raises(ValueError, match=f"quantize_linear: {name} values are not produced"):
            quantize_linear(x, numpy.float32(1), element=name)
    with pytest.raises(ValueError, match="Float32 is not a quantized element type"):
        quantize_linear(x, numpy.float32(1), element=t.f32)
    with pytest.raises(ValueError, match="quantize_linear: axis 2 is outside x of rank 2."):
        quantize_linear(x, numpy.ones(2, dtype=numpy.float32), axis=2)


# ---- the FP8 pair and PyTorch ----------------------------------------------------------------


def test_from_float8_takes_ndarrays_and_its_axis_rule() -> None:
    values = numpy.array([[1, -2], [0.5, 448]], dtype=ml_dtypes.float8_e4m3fn)
    record = QuantizedTensor.from_float8(values, numpy.float32(0.25))
    assert compose(record).hex() == QUANTIZED["per-tensor-float8e4m3"]["hex"]
    # A Python number is a binary64, and stays one.
    assert QuantizedTensor.from_float8(values, 0.25).Scale.element == TruIdentifier.FLOAT64
    groups = QuantizedTensor.from_float8(values, numpy.ones((2, 1), dtype=numpy.float32), axis=1, block_size=2)
    assert groups.Blocks == [1, 2]
    with pytest.raises(ValueError, match="from_float8: a scale of rank 2 needs an axis."):
        QuantizedTensor.from_float8(values, numpy.ones((2, 1), dtype=numpy.float32))
    with pytest.raises(TypeError, match="not float8_e4m3fn or float8_e5m2"):
        QuantizedTensor.from_float8(numpy.zeros(2, dtype=numpy.int8), 1.0)


def test_from_float8_takes_blocks_in_two_dimensions() -> None:
    # Block-wise FP8 weights: one scale per block of 2 by 3.
    weights = numpy.arange(24, dtype=numpy.float32).reshape(4, 6)
    values = weights.astype(ml_dtypes.float8_e4m3fn)
    scale = numpy.array([[0.5, 0.25], [2.0, 0.125]], dtype=numpy.float16)
    record = QuantizedTensor.from_float8(values, scale, blocks=[2, 3])
    assert record.Blocks == [2, 3] and str(record.Scale) == "Tensor<Float16>[2,2]"
    back = parse(compose(record))
    assert isinstance(back, QuantizedTensor) and back.Blocks == [2, 3]
    # What E4M3 kept of the weights (17 is not one of its values), times the scale of its block.
    kept = values.astype(numpy.float64)
    assert kept[2, 5] == 16 and kept[0, 5] == 5
    expected = kept * numpy.repeat(numpy.repeat(scale.astype(numpy.float64), 2, axis=0), 3, axis=1)
    numpy.testing.assert_array_equal(back.dequantize(), expected.astype(numpy.float32))
    # Neither ONNX nor a PyTorch quantized tensor states it.
    with pytest.raises(ValueError) as onnx:
        back.onnx_parameters()
    assert str(onnx.value) == (
        "onnx_parameters: ONNX has one axis and one block size and cannot state blocks [2,3]."
    )
    with pytest.raises(ValueError, match="^to_torch: PyTorch has no quantized tensor"):
        back.to_torch()
    with pytest.raises(QuantizedTensorError) as shape:
        QuantizedTensor.from_float8(values, scale, blocks=[2, 2])
    assert str(shape.value) == (
        "QuantizedTensor `Scale` is Tensor<Float16>[2,2]; blocks [2,2] of [4,6] need [2,3]."
    )
    with pytest.raises(ValueError, match="^from_float8: blocks is given without axis"):
        QuantizedTensor.from_float8(values, scale, axis=0, blocks=[2, 3])


def test_to_torch_and_to_float8_refuse_before_importing_torch() -> None:
    with pytest.raises(ValueError) as blocked:
        record_of("blocked-axis-1").to_torch()
    assert str(blocked.value) == "to_torch: PyTorch has no quantized tensor for this record."
    for name in ("packed-int4", "per-tensor-int16", "per-tensor-float8e4m3"):
        with pytest.raises(ValueError, match="^to_torch: PyTorch has no quantized tensor"):
            record_of(name).to_torch()
    with pytest.raises(ValueError) as not_fp8:
        record_of("per-channel-int8").to_float8()
    assert str(not_fp8.value) == "to_float8: the record holds no FP8 values."


TORCH_NAMES = [
    name
    for name, entry in QUANTIZED.items()
    if entry["fields"]["Values"]["dtype"] in ("int8", "uint8", "int32")
    and entry["fields"]["Packing"] == 0
    and (
        entry["fields"]["Blocks"] is None
        or sorted(entry["fields"]["Blocks"]) == [0] * (len(entry["fields"]["Blocks"]) - 1) + [1]
    )
    and entry["fields"]["Scale"] is not None
    and entry["fields"]["Values"]["shape"]
]
FLOAT8_NAMES = [
    name
    for name, entry in QUANTIZED.items()
    if entry["fields"]["Values"]["dtype"].startswith("float8") and entry["fields"]["ZeroPoint"] is None
]


def test_the_vectors_cover_both_torch_conversions() -> None:
    assert {"per-channel-int8", "per-tensor-uint8-zero-point", "scale-float16"} <= set(TORCH_NAMES)
    assert "blocked-axis-1" not in TORCH_NAMES and "blocks-2-by-3" not in TORCH_NAMES
    assert {"per-tensor-float8e4m3", "per-channel-float8e5m2-rank-3"} <= set(FLOAT8_NAMES)


@pytest.mark.parametrize("name", TORCH_NAMES)
def test_to_torch_round_trips(name: str) -> None:
    torch = pytest.importorskip("torch")
    record = record_of(name)
    q = record.to_torch()
    assert isinstance(q, torch.Tensor) and q.is_quantized
    back = QuantizedTensor.from_torch(q)
    # PyTorch holds every scale as a binary64: the scale comes back as Float64, with the value
    # it had, and everything else as it was.
    assert back.Scale.element == TruIdentifier.FLOAT64
    assert back.Scale.values() == record.Scale.values()
    back.Scale = record.Scale
    assert compose(back).hex() == QUANTIZED[name]["hex"]
    numpy.testing.assert_array_equal(q.dequantize().numpy(), record.dequantize())


@pytest.mark.parametrize("name", FLOAT8_NAMES)
def test_to_float8_round_trips(name: str) -> None:
    torch = pytest.importorskip("torch")
    record = record_of(name)
    values, scale = record.to_float8()
    assert values.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    assert str(scale.dtype).removeprefix("torch.") == QUANTIZED[name]["fields"]["Scale"]["dtype"]
    back = QuantizedTensor.from_float8(values, scale, blocks=record.Blocks)
    assert compose(back).hex() == QUANTIZED[name]["hex"]


def test_from_torch_scales_and_refusals() -> None:
    torch = pytest.importorskip("torch")
    q = torch.quantize_per_tensor(torch.tensor([0.1, 0.2]), 0.1, 3, torch.quint8)
    record = QuantizedTensor.from_torch(q)
    assert record.Values.element == TruIdentifier.UINT8 and record.ZeroPoint.values() == [3]
    # 0.1 does not survive Float32, and does not have to: the scale is a Float64, and comes
    # back with the bits PyTorch had.
    assert record.Scale.element == TruIdentifier.FLOAT64 and record.Scale.values() == [0.1]
    assert parse(compose(record)).to_torch().q_scale() == q.q_scale() == 0.1
    with pytest.raises(TypeError):
        QuantizedTensor.from_torch(q, strict=True)  # type: ignore[call-arg]
    per_channel = torch.quantize_per_channel(
        torch.tensor([[1.0, -1.0], [2.0, -2.0]]),
        torch.tensor([0.1, 0.25], dtype=torch.float64),
        torch.tensor([0, 0]),
        0,
        torch.qint8,
    )
    channels = QuantizedTensor.from_torch(per_channel)
    assert channels.Blocks == [1, 0] and channels.ZeroPoint is None
    assert channels.Scale.element == TruIdentifier.FLOAT64 and channels.Scale.values() == [0.1, 0.25]
    assert channels.to_torch().q_per_channel_scales().tolist() == [0.1, 0.25]
    numpy.testing.assert_allclose(
        channels.dequantize(), per_channel.dequantize().numpy(), atol=0.5
    )
    with pytest.raises(TypeError, match="not quantized"):
        QuantizedTensor.from_torch(torch.tensor([1.0]))


# ---- TypeDefById -----------------------------------------------------------------------------


async def test_a_server_answers_typedef_by_id_with_the_pinned_answer() -> None:
    from esiur.core import AsyncException, ExceptionCode
    from esiur.data import UInt64
    from esiur.data.wellknown import well_known_info
    from esiur.net import EpConnection, EpServer
    from esiur.net.packets import EpPacketRequest
    from esiur.resource import MemoryStore
    from esiur.security import AllowAll

    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    await warehouse.open()
    server = await EpServer.listen(warehouse, port=0)
    info = well_known_info(QUANTIZED_TENSOR_TYPEDEF_ID)
    assert info is not None
    try:
        async with await EpConnection.connect(f"ws://127.0.0.1:{server.port}") as connection:
            answered = await connection.send_request(
                EpPacketRequest.TYPEDEF_BY_ID, UInt64(QUANTIZED_TENSOR_TYPEDEF_ID)
            )
            # The fixed bytes as raw data, not ones composed from the definition.
            assert isinstance(answered, bytes) and answered == info.answer
            # An id of the range with no built-in definition is not found.
            with pytest.raises(AsyncException) as missing:
                await connection.send_request(
                    EpPacketRequest.TYPEDEF_BY_ID, UInt64(0xFFFF_FFFF_FFFF_FF02)
                )
            assert missing.value.code == ExceptionCode.TYPEDEF_NOT_FOUND
            # The client never asks a peer for a well-known definition, and keeps none.
            with pytest.raises(AsyncException) as refused:
                await connection.fetch_typedef(QUANTIZED_TENSOR_TYPEDEF_ID)
            assert str(refused.value) == (
                "PARSE_ERROR: TypeDef 18446744073709551361 is well-known and is never taken from "
                "a peer."
            )
    finally:
        await server.close()
        await warehouse.close()


@pytest.mark.parametrize("request_kind", ["by-resource-id", "by-id"])
async def test_a_peers_answer_holding_a_well_known_typedef_is_refused_and_not_kept(
    request_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from esiur.core import AsyncException, ErrorType, ExceptionCode
    from esiur.data.wellknown import well_known_info
    from esiur.net import EpConnection

    info = well_known_info(QUANTIZED_TENSOR_TYPEDEF_ID)
    assert info is not None
    connection = EpConnection()

    async def answer(*args: Any) -> bytes:
        # A peer that answers with the well-known definition's bytes.
        return info.answer

    monkeypatch.setattr(connection, "send_request", answer)
    with pytest.raises(AsyncException) as refused:
        if request_kind == "by-resource-id":
            await connection.fetch_typedef_by_resource_id(5)
        else:
            await connection.fetch_typedef(7)
    assert (refused.value.type, refused.value.code) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.PARSE_ERROR,
    )
    assert str(refused.value) == (
        "PARSE_ERROR: TypeDef 18446744073709551361 is well-known and is never taken from a peer."
    )
    assert not any(is_well_known_id(type_id) for type_id in connection._typedefs)
    assert 7 not in connection._typedefs
