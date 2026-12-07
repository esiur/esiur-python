"""The shared tensor vectors (``tests/fixtures/tensor-v1.json``), produced by esiur-ts with
``tools/gen-tensor-fixture.mjs`` and checked by esiur-dotnet as well: every library composes the
same bytes and reads them back.

Each test runs under both mappings: tensors decoded as :class:`~esiur.data.Tensor`, and as
``numpy.ndarray`` when NumPy is installed.
"""

from __future__ import annotations

import array
import datetime as dt
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from esiur.data import (
    ParserError,
    Tensor,
    TensorRegion,
    Tru,
    TruPrimitive,
    TruTensor,
    TypedList,
    TypedMap,
    as_tensor,
    compose,
    parse,
    set_numpy_mapping,
    t,
)
from esiur.data.tru import TENSOR_ELEMENTS
from esiur.net.hosting import notification_values, region_values
from esiur.net.packets import EpPacket, EpPacketMethod
from esiur.resource import ResourceCursor

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "tensor-v1.json").read_text(encoding="utf-8")
)
ELEMENTS = {name: identifier for identifier, (name, _) in TENSOR_ELEMENTS.items()}
DTYPES = {name.lower(): identifier for name, identifier in ELEMENTS.items()}


def named(section: str) -> list[Any]:
    return [pytest.param(entry, id=entry["name"]) for entry in FIXTURE[section]]


@pytest.fixture(params=["tensor", "numpy"], autouse=True)
def mapping(request: pytest.FixtureRequest) -> Iterator[str]:
    if request.param == "numpy":
        pytest.importorskip("numpy")
    set_numpy_mapping(request.param == "numpy")
    yield request.param
    set_numpy_mapping(None)


def decoded(value: Any, mapping: str) -> Tensor:
    """A decoded tensor as a ``Tensor``, after checking it has the type the mapping promises."""
    if mapping == "numpy":
        import numpy

        assert isinstance(value, numpy.ndarray)
    else:
        assert isinstance(value, Tensor)
    tensor = as_tensor(value)
    assert tensor is not None
    return tensor


def given(tensor: Tensor, mapping: str) -> Any:
    """A tensor as the application would hand it to the library under the mapping."""
    return tensor.to_numpy() if mapping == "numpy" else tensor


def test_the_fixture_is_the_one_this_library_speaks() -> None:
    assert FIXTURE["fixtureVersion"] == 1
    assert FIXTURE["protocolVersion"] == 2
    assert sum(len(v) for v in FIXTURE.values() if isinstance(v, list)) == 500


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
