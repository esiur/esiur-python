"""The shared tensor vectors (``tests/fixtures/tensor-v1.json``), produced by esiur-ts with
``tools/gen-tensor-fixture.mjs`` and checked by esiur-dotnet as well: every library composes the
same bytes and reads them back.

Each test runs under both mappings: tensors decoded as :class:`~esiur.data.Tensor`, and as
``numpy.ndarray`` when NumPy is installed. Under NumPy a ``BFloat16`` or FP8 tensor is an
``ndarray`` only when ml_dtypes is installed, and stays a ``Tensor`` otherwise.

The quantized sections (docs/tensor-quantized.md, "Conformance") are checked here too: the FP8
narrowing through the helpers, since this library has no JSON form, the well-known definition and
the ``QuantizedTensor`` records.
"""

from __future__ import annotations

import array
import base64
import dataclasses
import datetime as dt
import importlib.util
import json
import math
import re
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from esiur.core import ExceptionCode
from esiur.data import (
    QUANTIZED_TENSOR_TYPEDEF_ID,
    ParserError,
    ParserLimitError,
    QuantizedTensor,
    QuantizedTensorError,
    RaggedHead,
    RaggedTensor,
    Tensor,
    TensorHead,
    TensorRegion,
    Tru,
    TruIdentifier,
    TruPrimitive,
    TruRagged,
    TruTensor,
    TruTypeDef,
    TypedList,
    TypedMap,
    TypedTuple,
    TypeRegistry,
    UInt64,
    as_tensor,
    compose,
    float8_e4m3_bits,
    float8_e4m3_value,
    float8_e5m2_bits,
    float8_e5m2_value,
    name64,
    parse,
    parse_notification,
    parse_state_with_length,
    parse_with_length,
    parse_with_state,
    set_numpy_mapping,
    signature_mode,
    signature_of,
    t,
)
from esiur.data.quantized import (
    validate_quantized_deep,
    validate_quantized_received,
    validate_quantized_value,
)
from esiur.data.tensor import dtype_name
from esiur.data.tru import TENSOR_ELEMENTS
from esiur.data.typedefinfo import TypeDefInfo, TypeDefKind
from esiur.data.wellknown import well_known_by_id, well_known_info, well_known_records_decoded
from esiur.net.hosting import notification_values, region_values
from esiur.net.packets import EpPacket, EpPacketMethod, EpPacketNotification
from esiur.resource import ResourceCursor

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "tensor-v1.json").read_text(encoding="utf-8")
)
ELEMENTS = {name: identifier for identifier, (name, _) in TENSOR_ELEMENTS.items()}
# The dtype of each element by this library's own table, which the JSON form uses: not always the
# lowercased element name (``float8_e4m3fn`` for ``Float8E4M3``).
DTYPES = {dtype_name(identifier): identifier for identifier in TENSOR_ELEMENTS}
#: How many element types the fixture covers: every count of element types below is this one.
ELEMENT_COUNT = len({entry["element"] for entry in FIXTURE["tensors"]})
HAS_ML_DTYPES = importlib.util.find_spec("ml_dtypes") is not None
#: The elements NumPy knows only through ml_dtypes.
ML_DTYPES_ELEMENTS = {
    TruIdentifier.BFLOAT16,
    TruIdentifier.FLOAT8_E4M3,
    TruIdentifier.FLOAT8_E5M2,
}


def named(section: str) -> list[Any]:
    return [pytest.param(entry, id=entry["name"]) for entry in FIXTURE[section]]


@pytest.fixture(params=["tensor", "numpy"], autouse=True)
def mapping(request: pytest.FixtureRequest) -> Iterator[str]:
    if request.param == "numpy":
        pytest.importorskip("numpy")
    set_numpy_mapping(request.param == "numpy")
    yield request.param
    set_numpy_mapping(None)


def as_ndarray(element: int, mapping: str) -> bool:
    """Whether a tensor of ``element`` is an ``ndarray`` under the mapping."""
    return mapping == "numpy" and (element not in ML_DTYPES_ELEMENTS or HAS_ML_DTYPES)


def decoded(value: Any, mapping: str) -> Tensor:
    """A decoded tensor as a ``Tensor``, after checking it has the type the mapping promises."""
    tensor = as_tensor(value)
    assert tensor is not None
    if as_ndarray(tensor.element, mapping):
        import numpy

        assert isinstance(value, numpy.ndarray)
    else:
        assert isinstance(value, Tensor)
    return tensor


def given(tensor: Tensor, mapping: str) -> Any:
    """A tensor as the application would hand it to the library under the mapping."""
    return tensor.to_numpy() if as_ndarray(tensor.element, mapping) else tensor


def is_ragged(entry: dict[str, Any]) -> bool:
    """Whether an entry of a section that holds tensors is a ragged value (docs/tensor-ragged.md):
    its shape marks a ragged dimension with ``"~"``, and it gives the offsets."""
    return "offsets" in entry


def ragged_of(entry: dict[str, Any], data: str, element: str | None = None) -> RaggedTensor:
    """The ragged value of an entry: its element (by name, or by ``dtype``), shape, offsets and
    elements."""
    identifier = ELEMENTS[element] if element is not None else DTYPES[entry["dtype"]]
    return RaggedTensor.from_bytes(
        identifier, entry["shape"], entry["offsets"], bytearray.fromhex(data)
    )


def ragged_head_of(entry: dict[str, Any]) -> TensorHead:
    """The head of the ragged value of an entry: the head of its values tensor, with its offsets."""
    descriptor = TruRagged(DTYPES[entry["dtype"]], tuple(entry["shape"]))
    offsets = [
        Tensor.from_values(TruIdentifier.UINT32, (len(listed),), listed)
        for listed in entry["offsets"]
    ]
    last = max(descriptor.ragged_dimensions)
    values_shape = (entry["offsets"][-1][-1], *entry["shape"][last + 1 :])
    return TensorHead(descriptor.element, values_shape, RaggedHead(descriptor, offsets))


def same_ragged(value: Any, expected: RaggedTensor, mapping: str) -> None:
    """A decoded ragged value, checked against the one expected and against what the mapping
    promises for its parts (docs/tensor-ragged.md, "Python")."""
    assert isinstance(value, RaggedTensor)
    assert value == expected
    assert value.descriptor == expected.descriptor
    if mapping == "numpy":
        import numpy

        assert all(isinstance(o, numpy.ndarray) for o in value.offsets)
        assert all(o.dtype == numpy.dtype("<u4") and not o.flags.writeable for o in value.offsets)
    else:
        assert all(isinstance(o, Tensor) for o in value.offsets)
    decoded(value.values, mapping)


def test_the_fixture_is_the_one_this_library_speaks() -> None:
    assert FIXTURE["fixtureVersion"] == 1
    assert FIXTURE["protocolVersion"] == 2
    assert sum(len(v) for v in FIXTURE.values() if isinstance(v, list)) == 1200
    # The element types of the fixture are those of this library.
    assert set(ELEMENTS) == {entry["element"] for entry in FIXTURE["tensors"]}
    assert len(ELEMENTS) == ELEMENT_COUNT
    assert len(DTYPES) == ELEMENT_COUNT
    assert len({entry["element"] for entry in FIXTURE["descriptors"]}) == ELEMENT_COUNT


@pytest.mark.parametrize("entry", named("descriptors"))
def test_descriptors(entry: dict[str, Any]) -> None:
    sizes = None if entry["rank"] is None else tuple(entry["sizes"])
    descriptor = TruTensor(ELEMENTS[entry["element"]], sizes, entry["nullable"])
    wire = bytes.fromhex(entry["hex"])
    assert descriptor.compose() == wire
    assert Tru.parse(wire) == (descriptor, len(wire))
    assert parse(compose(descriptor)) == descriptor


@pytest.mark.parametrize("entry", named("tensors"))
def test_tensors(entry: dict[str, Any], mapping: str) -> None:
    tensor = Tensor(ELEMENTS[entry["element"]], entry["shape"], bytes.fromhex(entry["dataHex"]))
    wire = bytes.fromhex(entry["hex"])
    assert compose(given(tensor, mapping)) == wire
    back = decoded(parse(wire), mapping)
    assert (back.element, back.shape) == (tensor.element, tensor.shape)
    assert bytes(back.to_bytes()) == bytes(tensor.to_bytes())
    # The stored form is the same bytes.
    assert tensor.compose() == wire
    assert bytes(Tensor.parse(wire).to_bytes()) == bytes(tensor.to_bytes())


def _floats(element: str, data: str) -> array.array[float]:
    values = array.array("f" if element == "Float32" else "d")
    values.frombytes(bytes.fromhex(data))
    return values


@pytest.mark.parametrize("entry", named("floatLists"))
def test_float_lists(entry: dict[str, Any]) -> None:
    values = _floats(entry["element"], entry["dataHex"])
    wire = bytes.fromhex(entry["hex"])
    element = TruPrimitive(ELEMENTS[entry["element"]])
    assert compose(TypedList(element, values)) == wire
    back = parse(wire)
    assert isinstance(back, list) and len(back) == len(values)
    assert all(a == b or (math.isnan(a) and math.isnan(b)) for a, b in zip(back, values, strict=True))
    with pytest.raises(ValueError, match="not a stored tensor"):
        Tensor.parse(wire)


@pytest.mark.parametrize("entry", named("floatMaps"))
def test_float_maps(entry: dict[str, Any]) -> None:
    values = _floats(entry["valueElement"], entry["valuesHex"])
    wire = bytes.fromhex(entry["hex"])
    value_type = TruPrimitive(ELEMENTS[entry["valueElement"]])
    assert compose(TypedMap(t.i32, value_type, list(zip(entry["keys"], values, strict=True)))) == wire
    back = parse(wire)
    assert list(back) == entry["keys"]


@pytest.mark.parametrize("entry", named("tensorLists"))
def test_lists_of_tensors(entry: dict[str, Any], mapping: str) -> None:
    if any(is_ragged(item) for item in entry["items"]):
        # Ragged values in a list declared Ragged<E>: written in full, the second one as a
        # continuation of the first when their descriptors are equal (docs/tensor-ragged.md,
        # "Inside other values").
        raggeds = [ragged_of(item, item["dataHex"], item["element"]) for item in entry["items"]]
        ragged_declared = t.ragged(TruPrimitive(ELEMENTS[entry["element"]]))
        wire = bytes.fromhex(entry["hex"])
        assert compose(TypedList(ragged_declared, raggeds)) == wire
        read = parse(wire)
        assert len(read) == len(raggeds)
        for value, expected in zip(read, raggeds, strict=True):
            same_ragged(value, expected, mapping)
        return
    items = [
        Tensor(ELEMENTS[item["element"]], item["shape"], bytes.fromhex(item["dataHex"]))
        for item in entry["items"]
    ]
    declared = t.list(t.tensor(TruPrimitive(ELEMENTS[entry["element"]])))
    wire = bytes.fromhex(entry["hex"])
    assert compose(TypedList(declared.sub_types[0], [given(i, mapping) for i in items])) == wire
    back = [decoded(item, mapping) for item in parse(wire)]
    assert [(b.element, b.shape, bytes(b.to_bytes())) for b in back] == [
        (i.element, i.shape, bytes(i.to_bytes())) for i in items
    ]
    with pytest.raises(ValueError, match="not a stored tensor"):
        Tensor.parse(wire)


@pytest.mark.parametrize("entry", named("json"))
def test_dtype_names(entry: dict[str, Any]) -> None:
    # This library has no JSON form; its element names and bytes are those of the object form.
    form = json.loads(entry["json"])
    assert form["dtype"] == dtype_name(ELEMENTS[entry["element"]])
    assert base64.b64decode(form["data"]) == bytes.fromhex(entry["dataHex"])


def _numbers(value: Any) -> Iterator[Any]:
    if isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    else:
        yield value


@pytest.mark.parametrize(
    "entry", [e for e in named("jsonNested") if e.values[0]["element"] == "BFloat16"]
)
def test_bfloat16_numbers_round_once(entry: dict[str, Any]) -> None:
    # The numbers of the nested-array form are binary64; Tensor.from_values rounds each once to
    # the nearest bfloat16, as a reader of that form does.
    numbers = list(_numbers(json.loads(entry["json"])))
    tensor = Tensor.from_values(t.bf16, entry["shape"], numbers)
    assert bytes(tensor.data) == bytes.fromhex(entry["dataHex"])


FLOAT8_HELPERS = {
    "Float8E4M3": (float8_e4m3_bits, float8_e4m3_value),
    "Float8E5M2": (float8_e5m2_bits, float8_e5m2_value),
}


@pytest.mark.parametrize(
    "entry", [e for e in named("jsonNested") if e.values[0]["element"] in FLOAT8_HELPERS]
)
def test_float8_numbers_narrow_once(entry: dict[str, Any]) -> None:
    # A number of the nested-array form is binary64 (so "-0" is negative zero), narrowed by the
    # default rule of docs/tensor-quantized.md, as Tensor.from_values narrows it.
    numbers = list(_numbers(json.loads(entry["json"], parse_int=float)))
    element = ELEMENTS[entry["element"]]
    tensor = Tensor.from_values(element, entry["shape"], numbers)
    assert bytes(tensor.data) == bytes.fromhex(entry["dataHex"])
    narrow = FLOAT8_HELPERS[entry["element"]][0]
    assert bytes(narrow(number) for number in numbers) == bytes.fromhex(entry["dataHex"])


@pytest.mark.parametrize(
    "entry", [e for e in named("jsonRejects") if '"float8_' in e.values[0]["json"]]
)
def test_float8_dtypes_that_are_not_element_types(entry: dict[str, Any]) -> None:
    # This library has no JSON form; it refuses the same types by name as NumPy dtypes.
    numpy = pytest.importorskip("numpy")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    name = json.loads(entry["json"])["dtype"]
    array = numpy.zeros(1, dtype=numpy.uint8).view(getattr(ml_dtypes, name))
    expected = (
        "float8_e4m3 is not an element type; Float8E4M3 is float8_e4m3fn."
        if name == "float8_e4m3"
        else f"{name} is not an element type."
    )
    with pytest.raises(TypeError) as refused:
        Tensor.from_numpy(array)
    assert str(refused.value) == expected
    with pytest.raises(TypeError):
        compose(array)


@pytest.mark.parametrize("entry", named("rejects"))
def test_rejects(entry: dict[str, Any]) -> None:
    wire = bytes.fromhex(entry["hex"])
    with pytest.raises(ParserError):
        parse(wire)
    with pytest.raises(ValueError, match="not a stored tensor"):
        Tensor.parse(wire)


@pytest.mark.parametrize("entry", named("regions"))
def test_regions(entry: dict[str, Any]) -> None:
    element = DTYPES[entry["dtype"]]
    if is_ragged(entry):
        # A region of a ragged value is a region of its values tensor; the offsets never
        # change (docs/tensor-ragged.md, "Region updates and region writes").
        ragged = ragged_of(entry, entry["whole"])
        region = ragged.copy_region(entry["offset"], entry["size"])
        assert bytes(region.data) == bytes.fromhex(entry["region"])
        patch = Tensor(element, entry["size"], bytes.fromhex(entry["patch"]))
        before = [list(ragged.offset_values(i)) for i in range(len(entry["offsets"]))]
        ragged.assign_region(TensorRegion(tuple(entry["offset"]), patch))
        assert bytes(ragged.values_tensor.data) == bytes.fromhex(entry["after"])
        assert before == entry["offsets"]
        assert [list(ragged.offset_values(i)) for i in range(len(before))] == before
        return
    whole = Tensor(element, entry["shape"], bytearray.fromhex(entry["whole"]))
    region = whole.copy_region(entry["offset"], entry["size"])
    assert region.shape == tuple(entry["size"])
    assert bytes(region.data) == bytes.fromhex(entry["region"])
    patch = Tensor(element, entry["size"], bytes.fromhex(entry["patch"]))
    whole.assign_region(TensorRegion(tuple(entry["offset"]), patch))
    assert bytes(whole.data) == bytes.fromhex(entry["after"])


@pytest.mark.parametrize("entry", named("regionRejects"))
def test_regions_a_tensor_does_not_have(entry: dict[str, Any]) -> None:
    element = DTYPES[entry["dtype"]]
    if is_ragged(entry):
        last = entry["offsets"][-1][-1]
        tail = [size for size in entry["shape"][entry["shape"].index("~") + 1 :]]
        values = TruTensor(element, (last, *tail)).content_length
        ragged = RaggedTensor.from_bytes(
            element, entry["shape"], entry["offsets"], bytearray(values)
        )
        with pytest.raises(ValueError) as refused:
            ragged.copy_region(entry["offset"], entry["size"])
        assert str(refused.value) == entry["message"]
        return
    length = TruTensor(element, tuple(entry["shape"])).content_length
    whole = Tensor(element, entry["shape"], bytearray(length))
    with pytest.raises(ValueError) as refused:
        whole.copy_region(entry["offset"], entry["size"])
    assert str(refused.value) == entry["message"]


@pytest.mark.parametrize("entry", [e for e in named("notifications") if is_ragged(e.values[0])])
def test_ragged_notifications(entry: dict[str, Any], mapping: str) -> None:
    """A whole ragged value as the value of a PropertyModified (docs/tensor-ragged.md,
    "Properties, heads and loading"), all rows empty included."""
    assert entry["action"] == EpPacketNotification.PROPERTY_MODIFIED
    value = ragged_of(entry, entry["data"])
    cursor = ResourceCursor.from_wire(bytes.fromhex(entry["generation"]), int(entry["revision"]))
    recorded_at = dt.datetime.fromisoformat(entry["recordedAt"].replace("Z", "+00:00"))
    values = notification_values(entry["resourceId"], cursor, recorded_at, entry["index"], value)
    wire = bytes.fromhex(entry["packet"])
    assert EpPacket.compose_notification(entry["action"], compose(values)) == wire
    packet = EpPacket()
    assert packet.parse(wire, 0, len(wire)) == len(wire)
    assert packet.tdu is not None
    for back in (
        parse(packet.tdu.tdu_bytes),
        parse_with_state(packet.tdu.tdu_bytes, state_index=5),
        parse_notification(packet.tdu.tdu_bytes, value_index=5, allow_head=True, allow_ragged=True),
    ):
        assert back[4] == entry["index"]
        same_ragged(back[5], value, mapping)


@pytest.mark.parametrize(
    "entry", [e for e in named("notifications") if not is_ragged(e.values[0])]
)
def test_notifications(entry: dict[str, Any], mapping: str) -> None:
    tensor = Tensor(DTYPES[entry["dtype"]], entry["shape"], bytes.fromhex(entry["data"]))
    cursor = ResourceCursor.from_wire(bytes.fromhex(entry["generation"]), int(entry["revision"]))
    recorded_at = dt.datetime.fromisoformat(entry["recordedAt"].replace("Z", "+00:00"))
    region = entry["action"] == 2
    carried = (
        region_values(int(entry["base"]), TensorRegion(tuple(entry["offset"]), tensor))
        if region
        else [given(tensor, mapping)]
    )
    values = notification_values(entry["resourceId"], cursor, recorded_at, entry["index"], *carried)
    wire = bytes.fromhex(entry["packet"])
    assert EpPacket.compose_notification(entry["action"], compose(values)) == wire

    packet = EpPacket()
    assert packet.parse(wire, 0, len(wire)) == len(wire)
    assert (packet.method, packet.action) == (EpPacketMethod.NOTIFICATION, entry["action"])
    assert packet.tdu is not None
    back = parse(packet.tdu.tdu_bytes)
    assert back[0] == entry["resourceId"]
    assert ResourceCursor.from_wire(back[1], back[2]) == cursor
    assert back[3] == recorded_at
    assert back[4] == entry["index"]
    if region:
        assert back[5] == int(entry["base"])
        assert back[6] == entry["offset"]
    received = decoded(back[-1], mapping)
    assert (received.element, received.shape) == (tensor.element, tensor.shape)
    assert bytes(received.to_bytes()) == bytes(tensor.to_bytes())


# ---- heads (workstream I, with the K change to headRejects) -----------------------------------


def test_the_fixture_covers_every_case_of_heads_and_regions() -> None:
    for section in (
        "heads",
        "headRejects",
        "regionLogs",
        "regionReads",
        "regionWrites",
        "reattach",
    ):
        assert FIXTURE[section], section
        names = [entry["name"] for entry in FIXTURE[section]]
        assert len(set(names)) == len(names), section

    heads = FIXTURE["heads"]
    assert {entry["position"] for entry in heads} == {
        "attach",
        "propertyModified",
        "propertyRegionModified",
        "reattach",
        "value",
    }
    alone = [entry for entry in heads if entry["position"] == "value"]
    assert len({entry["dtype"] for entry in alone}) == ELEMENT_COUNT
    assert any(not entry["shape"] for entry in alone)
    assert any(entry["byteLength"] > 0xFFFF_FFFF for entry in alone)

    rejects = FIXTURE["headRejects"]
    assert {entry["stateIndex"] for entry in rejects} == {None, 5, 7}
    # K moved the head that is an argument of a call to leaseRejects.
    assert not any("argument" in entry["name"] for entry in rejects)
    assert any(entry["name"] == "head-with-leases-null" for entry in FIXTURE["leaseRejects"])


def _head_of(entry: dict[str, Any]) -> TensorHead:
    if is_ragged(entry):
        return ragged_head_of(entry)
    return TensorHead(DTYPES[entry["dtype"]], entry["shape"])


def _expect_head(value: Any, dtype: str, shape: list[Any], offsets: Any = None) -> None:
    assert isinstance(value, TensorHead)
    if offsets is None:
        assert value.ragged is None
        assert (dtype_name(value.element), list(value.shape)) == (dtype, shape)
        return
    # The head of a ragged value: its values tensor, with the ragged descriptor and offsets.
    assert value.ragged is not None
    assert (dtype_name(value.element), list(value.ragged.descriptor.sizes or ())) == (dtype, shape)
    assert [list(value.ragged.offset_values(i)) for i in range(len(offsets))] == offsets
    assert value.shape[0] == offsets[-1][-1]


@pytest.mark.parametrize(
    "entry", [p for p in named("heads") if p.values[0]["position"] == "value"]
)
def test_heads_as_the_state_of_a_property(entry: dict[str, Any]) -> None:
    head = _head_of(entry)
    assert compose(head).hex() == entry["hex"]
    assert head.byte_length == entry["byteLength"]

    # Where a head may be, the bytes are that head.
    data = bytes.fromhex(entry["hex"])
    read, used = parse_state_with_length(data)
    assert used == len(data)
    _expect_head(read, entry["dtype"], entry["shape"], entry.get("offsets"))
    assert read == head

    # Anywhere else they are a tensor whose content is missing: a parse error, never a limit.
    with pytest.raises(ParserError) as refused:
        parse(data)
    assert not isinstance(refused.value, ParserLimitError)


@pytest.mark.parametrize(
    "entry",
    [
        p
        for p in named("heads")
        if p.values[0]["position"] in ("propertyModified", "propertyRegionModified")
    ],
)
def test_heads_in_notifications(entry: dict[str, Any]) -> None:
    region = entry["position"] == "propertyRegionModified"
    assert entry["action"] == (
        EpPacketNotification.PROPERTY_REGION_MODIFIED
        if region
        else EpPacketNotification.PROPERTY_MODIFIED
    )
    cursor = ResourceCursor.from_wire(bytes.fromhex(entry["generation"]), int(entry["revision"]))
    recorded_at = dt.datetime.fromisoformat(entry["recordedAt"].replace("Z", "+00:00"))
    carried: list[Any] = (
        [UInt64(int(entry["base"])), TypedList(t.u32, list(entry["offset"])), _head_of(entry)]
        if region
        else [_head_of(entry)]
    )
    values = notification_values(entry["resourceId"], cursor, recorded_at, entry["index"], *carried)
    wire = bytes.fromhex(entry["packet"])
    assert EpPacket.compose_notification(entry["action"], compose(values)) == wire

    # The reader of the notification takes a head as its state, and a value parser does not.
    packet = EpPacket()
    assert packet.parse(wire, 0, len(wire)) == len(wire)
    assert packet.tdu is not None
    state_index = 7 if region else 5
    # A ragged head is the state of a PropertyModified, never the value of a region.
    back = parse_with_state(packet.tdu.tdu_bytes, state_index=state_index, allow_ragged=not region)
    assert len(back) == state_index + 1
    assert back[0] == entry["resourceId"]
    assert ResourceCursor.from_wire(back[1], back[2]) == cursor
    assert back[3] == recorded_at
    assert back[4] == entry["index"]
    if region:
        assert back[5] == int(entry["base"])
        assert back[6] == entry["offset"]
    _expect_head(back[state_index], entry["dtype"], entry["shape"], entry.get("offsets"))
    with pytest.raises(ParserError) as refused:
        parse(packet.tdu.tdu_bytes)
    assert not isinstance(refused.value, ParserLimitError)


def _describe_state(value: Any) -> dict[str, Any]:
    if isinstance(value, TensorHead):
        return {"head": {"dtype": dtype_name(value.element), "shape": list(value.shape)}}
    tensor = as_tensor(value)
    if tensor is not None:
        return {
            "tensor": {
                "dtype": dtype_name(tensor.element),
                "shape": list(tensor.shape),
                "data": bytes(tensor.to_bytes()).hex(),
            }
        }
    assert isinstance(value, str)
    return {"text": value}


@pytest.mark.parametrize(
    "entry", [p for p in named("heads") if p.values[0]["position"] in ("attach", "reattach")]
)
def test_heads_in_attach_and_reattach_replies(entry: dict[str, Any]) -> None:
    """The states of an attach reply (age, date, value) and of a reattach reply (index, age, date,
    value) as the proxy reads them: a head is read only where a state is."""
    reattach = entry["position"] == "reattach"
    parsed = parse(bytes.fromhex(entry["payload"]))
    assert len(parsed) == (8 if reattach else 6)
    if reattach:
        assert parsed[0] == entry["resourceId"]
        parsed = parsed[1:]
    typedef_id, generation, revision, link, hops = parsed[:5]
    assert typedef_id == int(entry["typeDefId"])
    assert generation.hex() == entry["generation"]
    assert revision == int(entry["revision"])
    assert (link, hops) == (entry["link"], entry["hops"])
    if reattach:
        assert parsed[5] == entry["reset"]

    raw = parsed[-1]
    offset, read = 0, []
    while offset < len(raw):
        state: dict[str, Any] = {}
        if reattach:
            state["index"], used = parse_with_length(raw, offset)
            offset += used
        age, used = parse_with_length(raw, offset)
        offset += used
        recorded_at, used = parse_with_length(raw, offset)
        offset += used
        value, used = parse_state_with_length(raw, offset)
        offset += used
        state.update(
            age=str(age),
            recordedAt=recorded_at.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            value=_describe_state(value),
        )
        read.append(state)
    assert read == entry["properties"]
    assert not entry["properties"] or any(isinstance(s["value"].get("head"), dict) for s in read)


@pytest.mark.parametrize("entry", named("headRejects"))
def test_heads_where_a_value_is_expected(entry: dict[str, Any]) -> None:
    data = bytes.fromhex(entry["hex"])
    with pytest.raises(ParserError) as refused:
        parse(data)
    assert not isinstance(refused.value, ParserLimitError)
    if entry["stateIndex"] is None:
        # Not where a head may be either, unless the bytes are a head and nothing else.
        try:
            alone: Any = parse_state_with_length(data)[0]
        except ParserError as error:
            assert not isinstance(error, ParserLimitError)
            alone = None
        assert alone is None or isinstance(alone, TensorHead)
        assert isinstance(alone, TensorHead) == (entry["name"] == "as-a-value")
    else:
        # Index 7 is the value of a PropertyRegionModified, where a ragged head is not read.
        with pytest.raises(ParserError) as notified:
            parse_with_state(
                data, state_index=entry["stateIndex"], allow_ragged=entry["stateIndex"] != 7
            )
        assert not isinstance(notified.value, ParserLimitError)
    if entry["name"].startswith("ragged-"):
        with pytest.raises(ParserError) as refused_ragged:
            parse(data)
        assert str(refused_ragged.value) == entry["reason"]


# ---- quantized tensors (docs/tensor-quantized.md) ---------------------------------------------

QUANTIZED_FIELDS = ("Blocks", "Packing", "Scale", "Values", "Width", "ZeroPoint")
QUANTIZED_TENSOR_FIELDS = ("Scale", "Values", "ZeroPoint")


def quantized_record(fields: dict[str, Any], mapping: str = "tensor") -> QuantizedTensor:
    """A record with the fields the quantized sections give, its tensors as the application
    would hand them over under the mapping."""

    def tensor(value: dict[str, Any] | None) -> Any:
        if value is None:
            return None
        if is_ragged(value):
            # A ragged value, which rules 1 and 3 refuse (docs/tensor-ragged.md, "Quantized
            # tensors").
            return ragged_of(value, value["data"])
        whole = Tensor(DTYPES[value["dtype"]], value["shape"], bytes.fromhex(value["data"]))
        return given(whole, mapping)

    return QuantizedTensor(
        Blocks=fields["Blocks"],
        Packing=fields["Packing"],
        Scale=tensor(fields["Scale"]),
        Values=tensor(fields["Values"]),
        Width=fields["Width"],
        ZeroPoint=tensor(fields["ZeroPoint"]),
    )


def describe_quantized(value: Any, mapping: str) -> dict[str, Any]:
    """A record read back, in the form of the quantized sections."""
    assert isinstance(value, QuantizedTensor)
    described: dict[str, Any] = {}
    for name in QUANTIZED_FIELDS:
        field = getattr(value, name)
        if isinstance(field, RaggedTensor):
            field = {
                "dtype": dtype_name(field.element),
                "shape": list(field.shape),
                "offsets": [
                    list(field.offset_values(i)) for i in range(len(field.offset_lists))
                ],
                "data": bytes(field.values_tensor.to_bytes()).hex(),
            }
        elif name in QUANTIZED_TENSOR_FIELDS and field is not None:
            received = decoded(field, mapping)
            field = {
                "dtype": dtype_name(received.element),
                "shape": list(received.shape),
                "data": bytes(received.to_bytes()).hex(),
            }
        elif name in QUANTIZED_TENSOR_FIELDS:
            assert field is None, (name, field)
        elif name == "Blocks":
            assert field is None or (
                type(field) is list and all(type(item) is int for item in field)
            ), field
        else:
            assert type(field) is int, (name, field)
        described[name] = field
    return described


def _binary64(hex_bits: str) -> float:
    value: float = struct.unpack(">d", bytes.fromhex(hex_bits))[0]
    return value


def test_the_fixture_covers_the_quantized_sections() -> None:
    def names(section: str) -> set[str]:
        return {entry["name"] for entry in FIXTURE[section]}

    assert {"float8e4m3-special-values", "float8e5m2-special-values"} <= names("tensors")
    assert {"float8e4m3-special-values", "float8e5m2-special-values"} <= names("json")
    assert {
        "float8e4m3-ties-to-even",
        "float8e4m3-rounds-once",
        "float8e4m3-464-is-max",
        "float8e4m3-overflow-is-nan",
        "float8e4m3-subnormals",
        "float8e5m2-rounds-once",
        "float8e5m2-overflow-is-infinity",
        "float8e5m2-subnormals",
        "float8-negative-zero",
    } <= names("jsonNested")
    for lower in ("float8e4m3", "float8e5m2"):
        assert {
            f"{lower}-descriptor-outside-tensor",
            f"{lower}-list-descriptor",
            f"{lower}-list-value",
        } <= names("rejects")
    assert "float8e4m3-equal-shapes" in names("tensorLists")
    assert "float8e5m2-one-past-the-edge" in names("regionRejects")
    assert "region-float8e4m3" in names("notifications")

    narrowings = FIXTURE["float8Narrowing"]
    assert len(names("float8Narrowing")) == len(narrowings)
    for element in ("Float8E4M3", "Float8E5M2"):
        of = [d for d in narrowings if d["kind"] == "narrow" and d["element"] == element]
        assert any(d["bits"] != d["saturateBits"] for d in of)
        assert any(d["signVisible"] for d in of)
        inputs = {d["input"] for d in of}
        for nan_or_infinity in (
            "7ff8000000000000",
            "7ff0000000000001",
            "fff8000000000000",
            "7ff0000000000000",
            "fff0000000000000",
        ):
            assert nan_or_infinity in inputs
    # Casting rule 2 is .NET and TypeScript only: this library refuses a list for a declared
    # tensor, so the one entry of that kind is not checked here.
    assert [d for d in narrowings if d["kind"] == "cast"] == [
        {
            "name": "float8e4m3-casting-rule-2",
            "kind": "cast",
            "element": "Float8E4M3",
            "declared": "491a01ffffffff",
            "list": [1, 465],
            "dataHex": "387f",
        }
    ]

    messages = [d["message"] for d in FIXTURE["quantizedRejects"] if d["kind"] == "record"]
    for pattern in (
        r"^QuantizedTensor `Values` must be a tensor of a quantized element type, not Float32\.$",
        r"^QuantizedTensor `Values` must be a tensor of a quantized element type, not Null\.$",
        r"^QuantizedTensor `Values` with packing Int4 must be a tensor of UInt8 of rank 1 or more, not ",
        r"^QuantizedTensor `Values` with packing Int4 and width \d+ must have \d+ in its last dimension, not \d+\.$",
        r"^QuantizedTensor `Width` must be 0 without a packing, not \d+\.$",
        r"^QuantizedTensor `Scale` must not be null\.$",
        r"^QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Tensor<Int8>\[2\]\.$",
        r"^QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, not Ragged<Float32>\[2,~\]\.$",
        r"^QuantizedTensor `Blocks` has 3 items and the values have rank 2\.$",
        r"^QuantizedTensor `Blocks` has 0 items and the values have rank 2\.$",
        r"^QuantizedTensor `Scale` is Tensor<Float32>\[4,1\]; blocks \[1,4\] of \[4,6\] need \[4,2\]\.$",
        r"^QuantizedTensor `Scale` is Tensor<Float64>\[4,2\]; blocks \[2,3\] of \[4,6\] need \[2,2\]\.$",
        r"^QuantizedTensor `Scale` is Tensor<Float32>\[3\]; blocks null of \[3\] need \[\]\.$",
        r"^QuantizedTensor `Scale` is Tensor<Float32>\[2\]; blocks \[0,0\] of \[2,3\] need \[\]\.$",
        r"^QuantizedTensor `ZeroPoint` must be null or a tensor of \w+ with shape \[[\d,]*\]\.$",
        r"^QuantizedTensor `ZeroPoint` must be null with packing Float4E2M1\.$",
        r"^QuantizedTensor `Values` with packing 9 must be a tensor of UInt8 of rank 1 or more, not ",
        r"^QuantizedTensor `Width` 0 with packing 9 needs 0 in the last dimension of `Values`, not \d+\.$",
    ):
        assert any(re.search(pattern, message) for message in messages), pattern
    kinds = {d["kind"] for d in FIXTURE["quantizedRejects"]}
    assert kinds == {"record", "nested", "reference"}
    assert len(FIXTURE["quantizedRejects"]) == 32
    assert [d["container"] for d in FIXTURE["quantizedRejects"] if d["kind"] == "nested"] == [
        "list",
        "map",
        "tuple",
        "record",
    ]
    assert any(d["hex"] == "4602ffffffffffffff" for d in FIXTURE["quantizedRejects"])
    assert {d["kind"] for d in FIXTURE["wellKnown"]} == {
        "definition",
        "reference",
        "signatureReference",
        "reject",
    }


@pytest.mark.parametrize(
    "entry", [p for p in named("float8Narrowing") if p.values[0]["kind"] == "narrow"]
)
def test_float8_narrowing(entry: dict[str, Any]) -> None:
    # Every input is built from its bits, never from a platform NaN constant. Python sees the
    # sign of a NaN, so the entries marked signVisible are checked too.
    narrow, widen = FLOAT8_HELPERS[entry["element"]]
    value = _binary64(entry["input"])
    bits, saturated = int(entry["bits"], 16), int(entry["saturateBits"], 16)
    assert narrow(value) == bits
    assert narrow(value, saturate=False) == bits
    assert narrow(value, saturate=True) == saturated
    assert entry["signVisible"] == (entry["input"] == "fff8000000000000")
    # The result widens to a value that narrows to itself, saturated or not (an E5M2 infinity
    # saturates to the largest finite value); a NaN keeps its sign both ways.
    for result in (bits, saturated):
        widened = widen(result)
        if math.isnan(widened):
            assert math.copysign(1.0, widened) == (-1.0 if result & 0x80 else 1.0)
        assert narrow(widened) == result
        if not math.isinf(widened):
            assert narrow(widened, saturate=True) == result


@pytest.mark.parametrize("entry", named("wellKnown"))
def test_well_known_definitions(entry: dict[str, Any]) -> None:
    built_in = well_known_by_id(QUANTIZED_TENSOR_TYPEDEF_ID)
    assert built_in is not None
    kind = entry["kind"]
    if kind == "definition":
        type_id = int(entry["typeDefId"])
        definition = well_known_by_id(type_id)
        info = well_known_info(type_id)
        assert definition is built_in and info is not None
        assert definition.name == entry["typeName"]
        assert definition.kind == TypeDefKind.RECORD
        assert definition.python_type is QuantizedTensor
        assert [
            {"name": p.name, "type": p.value_type.compose().hex() if p.value_type else None}
            for p in definition.properties
        ] == entry["fields"]
        assert [p.name for p in definition.properties] == list(QUANTIZED_FIELDS)
        assert info.canonical.hex() == entry["canonical"]
        assert info.answer.hex() == entry["answer"]
        assert str(info.signature) == entry["signature"]
        assert str(signature_of(info.canonical)) == entry["signature"]
        # The answer decodes to the definition, under its id and with its signature; the
        # canonical form has id 0 and no signature.
        answer = parse(info.answer)
        assert isinstance(answer, TypeDefInfo)
        assert (str(answer.id), answer.name, str(answer.signature)) == (
            entry["typeDefId"],
            entry["typeName"],
            entry["signature"],
        )
        assert answer.kind == TypeDefKind.RECORD
        assert [p.name for p in answer.properties or []] == list(QUANTIZED_FIELDS)
        canonical = parse(info.canonical)
        assert isinstance(canonical, TypeDefInfo)
        assert (canonical.id, canonical.name, canonical.signature) == (0, entry["typeName"], None)
        assert t.quantized_tensor.type_id == type_id
    elif kind == "reference":
        declared = t.nullable(t.quantized_tensor) if entry["nullable"] else t.quantized_tensor
        assert declared.compose().hex() == entry["hex"]
        # Never RemoteType: the id means the same definition to the receiver.
        remote = TruTypeDef(int(entry["typeDefId"]), entry["nullable"], remote=True)
        assert remote.compose().hex() == entry["hex"]
        read, size = Tru.parse(bytes.fromhex(entry["hex"]))
        assert size == 9
        assert isinstance(read, TruTypeDef) and not read.remote
        assert str(read.type_id) == entry["typeDefId"]
        assert read.nullable == entry["nullable"]
        assert read.match(t.quantized_tensor)
    elif kind == "signatureReference":

        def unknown(type_id: int) -> str:
            raise AssertionError(f"TypeDef {type_id} was looked up outside the built-in table.")

        with signature_mode(unknown):
            assert t.quantized_tensor.compose().hex() == entry["hex"]
        assert entry["hex"] == "46" + name64("Esiur.QuantizedTensor").to_bytes(8, "little").hex()
    else:
        assert kind == "reject"
        with pytest.raises(ParserError) as refused:
            Tru.parse(bytes.fromhex(entry["hex"]))
        assert str(refused.value) == entry["message"]
        # And as the type of a value.
        record = bytes.fromhex(entry["hex"])
        with pytest.raises(ParserError) as as_value:
            parse(bytes([0x88, len(record)]) + record)
        assert str(as_value.value) == entry["message"]


@pytest.mark.parametrize("entry", named("quantized"))
def test_quantized_records(entry: dict[str, Any], mapping: str) -> None:
    # Composed with no registry: the definition is built in.
    assert compose(quantized_record(entry["fields"], mapping)).hex() == entry["hex"]
    read = parse(bytes.fromhex(entry["hex"]))
    assert describe_quantized(read, mapping) == entry["fields"]
    read.validate()
    # Read back, the record composes to the same bytes.
    assert compose(read).hex() == entry["hex"]
    pytest.importorskip("numpy")
    if entry["dequantized"] is None:
        with pytest.raises(ValueError) as refused:
            read.dequantize()
        assert str(refused.value) == entry["refusal"]
        return
    real = read.dequantize()
    assert str(real.dtype) == "float32"
    assert list(real.shape) == entry["dequantized"]["shape"]
    assert real.astype("<f4").tobytes().hex() == entry["dequantized"]["data"]


@pytest.mark.parametrize("entry", named("quantizedAccepts"))
def test_quantized_accepts(entry: dict[str, Any]) -> None:
    declared, _ = Tru.parse(bytes.fromhex(entry["declared"]))
    assert isinstance(declared, TruTypeDef)
    assert declared.type_id == QUANTIZED_TENSOR_TYPEDEF_ID
    assert declared.match(t.quantized_tensor)
    value = parse(bytes.fromhex(entry["value"]))
    if value is None:
        assert declared.nullable
    else:
        assert isinstance(value, QuantizedTensor)
        value.validate()


def nested_record_types(records: list[dict[str, Any]]) -> tuple[TypeRegistry, Any]:
    """The registry of the record types a ``nested`` entry needs besides the built-in one, in
    the form of the lease sections, and the class of the last of them."""
    types = TypeRegistry()
    cls: Any = None
    for record in records:
        names = [field["name"] for field in record["fields"]]
        cls = dataclasses.make_dataclass(record["name"], [(name, Any, None) for name in names])
        types.register_record(
            cls,
            [
                (field["name"], Tru.parse(bytes.fromhex(field["type"]))[0])
                for field in record["fields"]
            ],
            name=record["name"],
            id=int(record["typeDefId"]),
        )
    return types, cls


@pytest.mark.parametrize("entry", named("quantizedRejects"))
def test_quantized_rejects(entry: dict[str, Any], mapping: str) -> None:
    kind = entry["kind"]
    if kind == "reference":
        with pytest.raises(ParserError) as refused:
            Tru.parse(bytes.fromhex(entry["hex"]))
        assert str(refused.value) == entry["message"]
        return

    record = quantized_record(entry["fields"], mapping)
    if kind == "nested":
        # The record inside another value: this library composes the bytes, and reads them back.
        container = entry["container"]
        types, outer_class = nested_record_types(entry["records"])
        assert [r["name"] for r in entry["records"]] == (
            ["LeasedOuter"] if container == "record" else []
        )
        value: Any = {
            "list": lambda: [record],
            "map": lambda: {"k": record},
            "tuple": lambda: TypedTuple((t.string, t.quantized_tensor), ("a", record)),
            "record": lambda: outer_class(record, "x"),
        }[container]()
        assert compose(value, types=types).hex() == entry["hex"]

        decoded_before = well_known_records_decoded()
        read = parse(bytes.fromhex(entry["hex"]), types=types)
        # The parser's note, which is what makes a receiver walk the value.
        assert well_known_records_decoded() == decoded_before + 1
        inner = {
            "list": lambda: read[0],
            "map": lambda: read["k"],
            "tuple": lambda: read[1],
            "record": lambda: read.inner,
        }[container]()
        assert describe_quantized(inner, mapping) == entry["fields"]

        # A sender checks the top level only; a receiver every record in the value.
        outcomes = entry["outcomes"]
        assert (outcomes["send"], outcomes["returnValue"]) == ("notChecked", "notChecked")
        validate_quantized_value(value)
        validate_quantized_value(read)
        for refused_by in (
            lambda: validate_quantized_deep(read),
            lambda: validate_quantized_received(read, True),
        ):
            with pytest.raises(QuantizedTensorError) as refused:
                refused_by()
            assert str(refused.value) == entry["message"]
        validate_quantized_received(read, False)
        for boundary in ("argument", "writtenProperty", "reply", "streamItem"):
            assert outcomes[boundary]["errorType"] == "Exception"
            assert outcomes[boundary]["code"] == ExceptionCode.RUNTIME_EXCEPTION
        assert outcomes["reply"]["local"] is True
        assert (outcomes["attachReply"], outcomes["notification"]) == ("attachFails", "dropped")
        return

    assert kind == "record"
    # The composer and the parser never validate: the record travels and decodes.
    assert compose(record).hex() == entry["hex"]
    read = parse(bytes.fromhex(entry["hex"]))
    assert describe_quantized(read, mapping) == entry["fields"]
    for refused_by in (record.validate, read.validate, read.dequantize):
        with pytest.raises(QuantizedTensorError) as refused:
            refused_by()
        assert str(refused.value) == entry["message"]
    outcomes = entry["outcomes"]
    assert outcomes["send"] == "refused"
    for boundary in ("argument", "writtenProperty", "returnValue", "reply"):
        assert outcomes[boundary]["errorType"] == "Exception"
        assert outcomes[boundary]["code"] == ExceptionCode.RUNTIME_EXCEPTION
    assert outcomes["reply"]["local"] is True
    assert (outcomes["attachReply"], outcomes["notification"]) == ("attachFails", "dropped")


#: The entries of ``quantizedFields`` this library does not forward byte for byte, as esiur-ts
#: does not: a typed list of integers with an item out of range is a plain ``list`` of ``int``
#: once decoded, and a number in a ``Dynamic`` field keeps no width. What is forwarded is
#: refused with the same message (docs/tensor-quantized.md, rule 0, on relays).
NOT_FORWARDED_AS_RECEIVED = (
    "blocks-int32-list-negative",
    "blocks-uint64-list-2pow32",
    "values-uint8",
)


@pytest.mark.parametrize("entry", named("quantizedFields"))
def test_quantized_fields(entry: dict[str, Any]) -> None:
    # Rule 0: the parser never validates and keeps each integer field as the wire gave it.
    read = parse(bytes.fromhex(entry["hex"]))
    assert isinstance(read, QuantizedTensor)
    if entry["message"] is not None:
        assert entry["dequantized"] is None
        for refused_by in (read.validate, read.dequantize):
            with pytest.raises(QuantizedTensorError) as refused:
                refused_by()
            assert str(refused.value) == entry["message"]
        # Composed again, as a relay forwards it, the record is written as it was received.
        forwarded = compose(read)
        assert (forwarded.hex() != entry["hex"]) == (entry["name"] in NOT_FORWARDED_AS_RECEIVED)
        again = parse(forwarded)
        assert isinstance(again, QuantizedTensor)
        with pytest.raises(QuantizedTensorError) as refused_again:
            again.validate()
        assert str(refused_again.value) == entry["message"]
        return
    read.validate()
    # The same record with the declared types: one of the quantized entries.
    twins = [d for d in FIXTURE["quantized"] if d["hex"] == compose(read).hex()]
    assert len(twins) == 1
    assert twins[0]["dequantized"] == entry["dequantized"]
    pytest.importorskip("numpy")
    real = read.dequantize()
    assert str(real.dtype) == "float32"
    assert list(real.shape) == entry["dequantized"]["shape"]
    assert real.astype("<f4").tobytes().hex() == entry["dequantized"]["data"]


def test_quantized_fields_has_the_entries_of_the_document() -> None:
    assert [d["name"] for d in FIXTURE["quantizedFields"]] == [
        "packing-uint16-300",
        "width-uint64-2pow32",
        "width-int8-minus-1",
        "packing-null",
        "width-null",
        "packing-float32",
        "packing-float32-300",
        "packing-float64-fraction",
        "width-float64",
        "packing-decimal",
        "packing-bool",
        "width-bool",
        "width-string",
        "packing-and-width",
        "width-and-blocks",
        "blocks-float32-list",
        "blocks-list",
        "blocks-uint8",
        "blocks-string",
        "blocks-int32-list-negative",
        "blocks-uint64-list-2pow32",
        "values-uint8",
        "scale-string",
        "width-uint16",
        "packing-int64-width-uint64",
        "blocks-typed",
        "blocks-uint8-list",
        "blocks-int32-list",
        "blocks-uint64-list",
    ]
    for entry in FIXTURE["quantizedFields"]:
        assert list(entry) == ["name", "hex", "message", "dequantized"]
    # The messages of rule 0, and the ones with no tail of rules 1 and 3: the same in every
    # library.
    assert {d["message"] for d in FIXTURE["quantizedFields"] if d["message"] is not None} == {
        "QuantizedTensor `Packing` must be an integer from 0 to 255, not 300.",
        "QuantizedTensor `Packing` must be an integer from 0 to 255.",
        "QuantizedTensor `Width` must be an integer from 0 to 4294967295, not 4294967296.",
        "QuantizedTensor `Width` must be an integer from 0 to 4294967295, not -1.",
        "QuantizedTensor `Width` must be an integer from 0 to 4294967295.",
        "QuantizedTensor `Blocks` must be null or a list of integers from 0 to 4294967295.",
        "QuantizedTensor `Values` must be a tensor of a quantized element type.",
        "QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64.",
    }
    # A float is never named, whatever its value.
    by_name = {d["name"]: d for d in FIXTURE["quantizedFields"]}
    assert by_name["packing-float32-300"]["message"] == (
        "QuantizedTensor `Packing` must be an integer from 0 to 255."
    )


# ---- ragged tensors (docs/tensor-ragged.md) ----------------------------------------------------
#
# Python checks raggedDescriptors, ragged, raggedRejects and raggedAccepts, and the ragged entries
# of the existing sections; raggedJson and raggedCasting are .NET and TypeScript only (this
# library has no JSON form and ports no casting).


def test_the_ragged_sections_are_those_of_the_document() -> None:
    sizes = {
        section: len(FIXTURE[section])
        for section in (
            "raggedDescriptors",
            "ragged",
            "raggedRejects",
            "raggedAccepts",
            "raggedJson",
            "raggedCasting",
        )
    }
    assert sizes == {
        "raggedDescriptors": 10,
        "ragged": 26,
        "raggedRejects": 24,
        "raggedAccepts": 11,
        "raggedJson": 20,
        "raggedCasting": 10,
    }
    # Every element type has a ragged vector.
    assert {entry["element"] for entry in FIXTURE["ragged"]} == set(ELEMENTS)


def _ragged_sizes(shape: list[Any] | None) -> tuple[int | str | None, ...] | None:
    return None if shape is None else tuple(shape)


@pytest.mark.parametrize("entry", named("raggedDescriptors"))
def test_ragged_descriptors(entry: dict[str, Any]) -> None:
    element = ELEMENTS[entry["element"]]
    descriptor = TruRagged(element, _ragged_sizes(entry["shape"]), entry["nullable"])
    wire = bytes.fromhex(entry["hex"])
    assert descriptor.compose() == wire
    assert str(descriptor) == entry["text"]
    assert Tru.parse(wire) == (descriptor, len(wire))
    assert parse(compose(descriptor)) == descriptor
    if not entry["nullable"]:
        declared = t.ragged(TruPrimitive(ELEMENTS[entry["element"]]), _ragged_sizes(entry["shape"]))
        assert declared == descriptor


@pytest.mark.parametrize("entry", named("ragged"))
def test_ragged_values(entry: dict[str, Any], mapping: str) -> None:
    value = ragged_of(entry, entry["dataHex"], entry["element"])
    wire = bytes.fromhex(entry["hex"])
    assert compose(value) == wire
    same_ragged(parse(wire), value, mapping)
    # The stored form is the same bytes, and only those.
    assert value.compose() == wire
    assert RaggedTensor.parse(wire) == value
    with pytest.raises(ValueError, match="not a stored tensor"):
        Tensor.parse(wire)
    # A tensor declaration takes no ragged value.
    assert value.descriptor.is_fixed
    assert [list(value.offset_values(i)) for i in range(len(entry["offsets"]))] == entry["offsets"]


def _python_rows(value: RaggedTensor) -> Any:
    """The rows of a value as nested lists of bytes, to compare row structure."""

    def plain(node: Any) -> Any:
        if isinstance(node, list):
            return [plain(item) for item in node]
        tensor = as_tensor(node)
        assert tensor is not None
        return (tensor.shape, bytes(tensor.to_bytes()))

    return plain(value.rows())


@pytest.mark.parametrize("entry", named("ragged"))
def test_ragged_rows_and_from_rows(entry: dict[str, Any], mapping: str) -> None:
    """The list conversions against the vectors (docs/tensor-ragged.md, "Python"): rows() gives
    views of the values, and from_rows builds the same value from them."""
    value = ragged_of(entry, entry["dataHex"], entry["element"])
    element = ELEMENTS[entry["element"]]
    rows = value.rows()
    assert len(rows) == entry["shape"][0]
    declared_shape = (None, *entry["shape"][1:])
    again = RaggedTensor.from_rows(rows, element, declared_shape)
    assert again == value
    if entry["shape"].count("~") == 1 and entry["shape"][1] == "~":
        # One ragged dimension: the shape is found from the rows.
        assert RaggedTensor.from_rows(rows, element) == value
        if rows:
            assert RaggedTensor.from_rows(rows) == value
    assert _python_rows(again) == _python_rows(value)


@pytest.mark.parametrize("entry", named("ragged"))
def test_ragged_padded_both_ways(entry: dict[str, Any]) -> None:
    numpy = pytest.importorskip("numpy")
    value = ragged_of(entry, entry["dataHex"], entry["element"])
    element = ELEMENTS[entry["element"]]
    if entry["shape"].count("~") != 1 or entry["shape"][1] != "~":
        with pytest.raises(ValueError) as refused:
            value.to_padded()
        count = entry["shape"].count("~")
        assert str(refused.value) == (
            f"{value} has {count} ragged dimension{'' if count == 1 else 's'}; to_padded holds "
            "one, at dimension 1."
        )
        return
    if element in ML_DTYPES_ELEMENTS and not HAS_ML_DTYPES:
        with pytest.raises(ImportError) as missing:
            value.to_padded()
        name = TENSOR_ELEMENTS[element][0]
        assert str(missing.value) == (
            f"RaggedTensor.to_padded of {name} needs ml_dtypes (pip install esiur[ml])."
        )
        return
    lengths = numpy.diff(numpy.asarray(entry["offsets"][0], dtype=numpy.int64))
    for side in ("right", "left"):
        array, mask = value.to_padded(side=side)
        assert array.shape[:2] == (entry["shape"][0], int(lengths.max()) if len(lengths) else 0)
        assert mask.dtype == numpy.bool_
        assert (mask.sum(axis=1) == lengths).all()
        assert RaggedTensor.from_padded(array, mask=mask, side=side) == value
        assert RaggedTensor.from_padded(array, lengths=lengths, side=side) == value
        assert RaggedTensor.from_padded(array, mask=mask.astype(numpy.int64), side=side) == value


@pytest.mark.parametrize("entry", named("raggedRejects"))
def test_ragged_rejects(entry: dict[str, Any]) -> None:
    wire = bytes.fromhex(entry["hex"])
    with pytest.raises(ParserError) as refused:
        if entry["kind"] == "descriptor":
            Tru.parse(wire)
        else:
            parse(wire)
    assert str(refused.value) == entry["message"]
    # A refusal of the bytes, never a parser limit.
    assert not isinstance(refused.value, ParserLimitError)
    if entry["kind"] == "value":
        with pytest.raises(ValueError, match="not a stored ragged tensor"):
            RaggedTensor.parse(wire)


@pytest.mark.parametrize("entry", named("raggedAccepts"))
def test_ragged_accepts(entry: dict[str, Any]) -> None:
    from esiur.data.tensor import describe_tensor_mismatch

    declared, _ = Tru.parse(bytes.fromhex(entry["declared"]))
    value = parse(bytes.fromhex(entry["value"]))
    assert describe_tensor_mismatch(declared, value) == entry["message"]
    assert (entry["message"] is None) == entry["accepted"]
    if isinstance(declared, TruRagged | TruTensor) and isinstance(value, RaggedTensor):
        assert declared.accepts(value.descriptor) == entry["accepted"]


def test_the_ragged_entries_of_the_existing_sections() -> None:
    def ragged_names(section: str) -> set[str]:
        return {entry["name"] for entry in FIXTURE[section] if entry["name"].startswith("ragged-")}

    assert ragged_names("tensorLists") == {"ragged-continuation", "ragged-different-shapes"}
    assert ragged_names("regions") == {"ragged-values-region"}
    assert ragged_names("regionRejects") == {"ragged-one-past-the-edge"}
    assert ragged_names("heads") == {"ragged-float32-head", "ragged-head-property-modified"}
    assert ragged_names("regionReads") == {
        "ragged-rows-read",
        "ragged-value-as-a-region-that-was-read",
    }
    assert ragged_names("regionWrites") == {
        "ragged-rows-write",
        "ragged-wrong-element-write",
        "ragged-value-as-a-written-region",
    }
    assert {e["name"] for e in FIXTURE["notifications"] if is_ragged(e)} == {
        "whole-ragged-int32",
        "whole-ragged-all-rows-empty",
    }
    assert sum("offsetBytes" in entry for entry in FIXTURE["leaseChoices"]) == 4
    assert any(entry["name"] == "values-ragged" for entry in FIXTURE["quantizedRejects"])


@pytest.mark.parametrize(
    "entry", [e for e in named("regionReads") if e.values[0]["name"].startswith("ragged-")]
)
def test_ragged_region_reads(entry: dict[str, Any], mapping: str) -> None:
    """GetRows turns rows into one region of the values tensor; a ragged value as the Value of
    a region reply is refused (docs/tensor-ragged.md, "Heads", "Region updates and region
    writes")."""
    from esiur.data import CallValueError, UInt16, UInt32
    from esiur.data.leases import read_region_reply, region_request_tail
    from esiur.data.ragged import ragged_rows_region

    element = DTYPES[entry["dtype"]]
    request = compose(
        [
            UInt32(entry["resourceId"]),
            UInt16(entry["index"]),
            *region_request_tail(entry["offset"], entry["size"]),
        ]
    )
    assert request.hex() == entry["request"]
    reply = parse(bytes.fromhex(entry["reply"]))
    if "message" in entry:
        with pytest.raises(CallValueError) as refused:
            read_region_reply(reply)
        assert str(refused.value) == entry["message"]
        return
    rows = entry["rows"]
    offset, size, rebased = ragged_rows_region(
        entry["shape"], entry["offsets"], rows["first"], rows["count"]
    )
    assert (list(offset), list(size)) == (entry["offset"], entry["size"])
    answered = read_region_reply(reply)
    assert answered.age == int(entry["age"])
    assert bytes(answered.value.to_bytes()).hex() == entry["region"]
    batch = RaggedTensor(element, (rows["count"], *entry["shape"][1:]), rebased, answered.value)
    whole = ragged_of(entry, entry["whole"])
    assert batch == whole.slice_rows(rows["first"], rows["count"])


@pytest.mark.parametrize(
    "entry", [e for e in named("regionWrites") if e.values[0]["name"].startswith("ragged-")]
)
def test_ragged_region_writes(entry: dict[str, Any]) -> None:
    from esiur.data import TypedList, UInt16, UInt32
    from esiur.data.ragged import ragged_rows_region

    request = parse(bytes.fromhex(entry["request"]))
    assert request[:2] == [entry["resourceId"], entry["index"]]
    whole = ragged_of(entry, entry["whole"])
    if "rows" not in entry:
        if "patchDtype" in entry:
            # A region of another element type: the message names the values tensor.
            patch = as_tensor(request[4])
            assert patch is not None and patch.element == DTYPES[entry["patchDtype"]]
            assert bytes(patch.to_bytes()).hex() == entry["patch"]
            assert patch.element != whole.element
            with pytest.raises(TypeError):
                whole.assign_region(TensorRegion(tuple(entry["offset"]), patch))
            message = (
                f"Property `Tokens` is {whole.describe_with_values()} and cannot take a region "
                f"of Tensor<{TENSOR_ELEMENTS[patch.element][0]}>."
            )
            assert message == entry["message"]
        else:
            # A ragged value as the written region: refused before the region is looked at.
            assert isinstance(request[4], RaggedTensor)
            from esiur.data.ragged import ragged_region_value_message

            assert ragged_region_value_message(request[4]) == entry["message"]
        return
    rows = entry["rows"]
    offset, size, _ = ragged_rows_region(
        entry["shape"], entry["offsets"], rows["first"], rows["count"]
    )
    assert (list(offset), list(size)) == (entry["offset"], entry["size"])
    patch = Tensor(DTYPES[entry["dtype"]], entry["size"], bytes.fromhex(entry["patch"]))
    composed = compose(
        [
            UInt32(entry["resourceId"]),
            UInt16(entry["index"]),
            UInt64(int(entry["base"])),
            TypedList(t.u32, list(offset)),
            patch,
        ]
    )
    assert composed.hex() == entry["request"]
    whole.assign_region(TensorRegion(tuple(offset), patch))
    assert bytes(whole.values_tensor.data).hex() == entry["after"]
    # The notification of the write: the region of the values tensor and the age it builds on.
    cursor = ResourceCursor.from_wire(bytes.fromhex(entry["generation"]), int(entry["revision"]))
    recorded_at = dt.datetime.fromisoformat(entry["recordedAt"].replace("Z", "+00:00"))
    values = notification_values(
        entry["resourceId"],
        cursor,
        recorded_at,
        entry["index"],
        *region_values(int(entry["age"]), TensorRegion(tuple(offset), patch)),
    )
    assert EpPacket.compose_notification(
        EpPacketNotification.PROPERTY_REGION_MODIFIED, compose(values)
    ).hex() == entry["notification"]
