"""The shared tensor vectors (``tests/fixtures/tensor-v1.json``), produced by esiur-ts with
``tools/gen-tensor-fixture.mjs`` and checked by esiur-dotnet as well: every library composes the
same bytes and reads them back.

Each test runs under both mappings: tensors decoded as :class:`~esiur.data.Tensor`, and as
``numpy.ndarray`` when NumPy is installed. Under NumPy a ``BFloat16`` tensor is an ``ndarray`` only
when ml_dtypes is installed, and stays a ``Tensor`` otherwise.
"""

from __future__ import annotations

import array
import base64
import datetime as dt
import importlib.util
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from esiur.data import (
    ParserError,
    ParserLimitError,
    Tensor,
    TensorHead,
    TensorRegion,
    Tru,
    TruIdentifier,
    TruPrimitive,
    TruTensor,
    TypedList,
    TypedMap,
    UInt64,
    as_tensor,
    compose,
    parse,
    parse_state_with_length,
    parse_with_length,
    parse_with_state,
    set_numpy_mapping,
    t,
)
from esiur.data.tensor import dtype_name
from esiur.data.tru import TENSOR_ELEMENTS
from esiur.net.hosting import notification_values, region_values
from esiur.net.packets import EpPacket, EpPacketMethod, EpPacketNotification
from esiur.resource import ResourceCursor

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "tensor-v1.json").read_text(encoding="utf-8")
)
ELEMENTS = {name: identifier for identifier, (name, _) in TENSOR_ELEMENTS.items()}
DTYPES = {name.lower(): identifier for name, identifier in ELEMENTS.items()}
HAS_ML_DTYPES = importlib.util.find_spec("ml_dtypes") is not None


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
    return mapping == "numpy" and (element != TruIdentifier.BFLOAT16 or HAS_ML_DTYPES)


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


def test_the_fixture_is_the_one_this_library_speaks() -> None:
    assert FIXTURE["fixtureVersion"] == 1
    assert FIXTURE["protocolVersion"] == 2
    assert sum(len(v) for v in FIXTURE.values() if isinstance(v, list)) == 832
    assert set(ELEMENTS) == {entry["element"] for entry in FIXTURE["tensors"]}
    assert len(ELEMENTS) == 13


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
    length = TruTensor(element, tuple(entry["shape"])).content_length
    whole = Tensor(element, entry["shape"], bytearray(length))
    with pytest.raises(ValueError) as refused:
        whole.copy_region(entry["offset"], entry["size"])
    assert str(refused.value) == entry["message"]


@pytest.mark.parametrize("entry", named("notifications"))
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
    assert len({entry["dtype"] for entry in alone}) == 13
    assert any(not entry["shape"] for entry in alone)
    assert any(entry["byteLength"] > 0xFFFF_FFFF for entry in alone)

    rejects = FIXTURE["headRejects"]
    assert {entry["stateIndex"] for entry in rejects} == {None, 5, 7}
    # K moved the head that is an argument of a call to leaseRejects.
    assert not any("argument" in entry["name"] for entry in rejects)
    assert any(entry["name"] == "head-with-leases-null" for entry in FIXTURE["leaseRejects"])


def _head_of(entry: dict[str, Any]) -> TensorHead:
    return TensorHead(DTYPES[entry["dtype"]], entry["shape"])


def _expect_head(value: Any, dtype: str, shape: list[int]) -> None:
    assert isinstance(value, TensorHead)
    assert (dtype_name(value.element), list(value.shape)) == (dtype, shape)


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
    _expect_head(read, entry["dtype"], entry["shape"])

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
    back = parse_with_state(packet.tdu.tdu_bytes, state_index=state_index)
    assert len(back) == state_index + 1
    assert back[0] == entry["resourceId"]
    assert ResourceCursor.from_wire(back[1], back[2]) == cursor
    assert back[3] == recorded_at
    assert back[4] == entry["index"]
    if region:
        assert back[5] == int(entry["base"])
        assert back[6] == entry["offset"]
    _expect_head(back[state_index], entry["dtype"], entry["shape"])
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
        with pytest.raises(ParserError) as notified:
            parse_with_state(data, state_index=entry["stateIndex"])
        assert not isinstance(notified.value, ParserLimitError)
