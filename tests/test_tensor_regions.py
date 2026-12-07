"""Tensors over a connection: a Python client against a Python server, with real sockets.

Whole values, region updates and the recovery when a region does not fit the copy; the checks of
a declared shape on both sides; member indexes past 255; and the protocol version check.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from hosted_types import Model
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    PropertyDefInfo,
    Tensor,
    TensorDeclarationError,
    TensorRegion,
    TypeDefInfo,
    TypedMap,
    as_tensor,
    compose,
    parse,
    t,
)
from esiur.data.typedefinfo import ConstantDefInfo
from esiur.net import EpConnection, EpResource, EpServer
from esiur.net.packets import EpAuthPacket, EpAuthPacketHeader, EpAuthPacketMethod
from esiur.resource import (
    Event,
    MemoryStore,
    Property,
    PropertyModified,
    Resource,
    TypeDef,
    Warehouse,
    function,
)
from esiur.security import AllowAll


async def eventually(condition: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never became true"
        await asyncio.sleep(0.01)


@pytest_asyncio.fixture
async def served() -> AsyncIterator[SimpleNamespace]:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    model = await warehouse.put("sys/model", Model())
    await warehouse.open()
    server = await EpServer.listen(warehouse, port=0)
    try:
        yield SimpleNamespace(
            warehouse=warehouse, model=model, url=f"ws://127.0.0.1:{server.port}"
        )
    finally:
        await server.close()
        await warehouse.close()


def values_of(value: Any) -> list[Any]:
    tensor = as_tensor(value)
    assert tensor is not None
    return tensor.values()


# ---- whole values ----------------------------------------------------------------------------


async def test_a_tensor_property_is_attached_declared_and_replaced(served: SimpleNamespace) -> None:
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        declared = model.typedef.find_property("weights")
        assert declared is not None and declared.value_type == t.tensor(t.f32, (2, 3))
        assert as_tensor(model.weights).shape == (2, 3)  # type: ignore[union-attr]
        assert values_of(model.weights) == [0.5, 0.25, 1, 2, 3, 4]
        assert model.batch is None

        await model.replace()
        await eventually(lambda: values_of(model.weights) == [9, 8, 7, 6, 5, 4])
        await model.set("batch", Tensor.from_values(t.f32, (1, 4), [1, 2, 3, 4]))
        assert values_of(served.model.batch) == [1, 2, 3, 4]


async def test_tensors_as_arguments_results_and_events(served: SimpleNamespace) -> None:
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        doubled = await model.scale(Tensor.from_values(t.f32, (2, 4), range(8)))
        assert as_tensor(doubled).shape == (2, 4)  # type: ignore[union-attr]
        assert values_of(doubled) == [float(v * 2) for v in range(8)]

        seen: list[Any] = []
        await model.on_event("sample", seen.append)
        await model.emit_sample(3)
        await eventually(lambda: len(seen) == 1)
        assert values_of(seen[0]) == [0, 1, 2]


# ---- regions ---------------------------------------------------------------------------------


async def test_a_region_update_changes_only_its_part(served: SimpleNamespace) -> None:
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        before = model.weights
        age = model.age("weights")
        seen: list[Any] = []
        model.on_property("weights", seen.append)

        await model.fill_row(1, 7.5)
        await eventually(lambda: len(seen) == 1)
        assert values_of(model.weights) == [0.5, 0.25, 1, 7.5, 7.5, 7.5]
        assert seen[0] is model.weights
        # A new object, so code that compares references sees the change.
        assert model.weights is not before
        assert model.age("weights") == served.model.instance.age_of(0) > age

        # Later regions are written into the elements the proxy now holds.
        await model.fill_row(0, -1)
        await model.fill_row(1, 2)
        await eventually(lambda: len(seen) == 3)
        assert values_of(model.weights) == [-1, -1, -1, 2, 2, 2]
        assert values_of(served.model.weights) == [-1, -1, -1, 2, 2, 2]
        assert not model._unsynchronized


async def test_the_node_publishes_the_region_and_the_age_it_builds_on(
    served: SimpleNamespace,
) -> None:
    changes: list[PropertyModified] = []
    instance = served.model.instance
    instance.add_property_listener(changes.append)
    live = served.model.weights
    served.model.fill_row(0, 3)
    served.model.fill_row(1, 4)
    served.model.replace()
    first, second, whole = changes
    assert first.region is not None and first.base_age == 0
    assert (first.region.offset, first.region.size) == ((0, 0), (1, 3))
    assert first.region.value.values() == [3, 3, 3]
    assert first.value is live  # the whole value travels with it, as the property holds it
    assert second.base_age == first.age and second.age == instance.age_of(0) - 1
    assert whole.region is None and whole.base_age == 0
    # The region is a copy: a later change of the tensor does not reach it.
    assert values_of(live)[3:] == [4, 4, 4] and second.region is not None
    as_tensor(live).assign_region(TensorRegion((0, 0), second.region.value))  # type: ignore[union-attr]
    assert first.region.value.values() == [3, 3, 3] and values_of(live)[:3] == [4, 4, 4]


async def test_a_region_of_an_empty_extent_takes_a_revision(served: SimpleNamespace) -> None:
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        age = model.age("weights")
        served.model.instance.modified_region("weights", (0, 0), (0, 3))
        await eventually(lambda: model.age("weights") > age)
        assert values_of(model.weights) == [0.5, 0.25, 1, 2, 3, 4]


async def test_regions_a_property_does_not_have(served: SimpleNamespace) -> None:
    instance = served.model.instance
    with pytest.raises(ValueError) as refused:
        instance.modified_region("weights", (1, 0), (1, 4))
    assert str(refused.value) == (
        "Property `weights` is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0]."
    )
    with pytest.raises(ValueError) as refused:
        instance.modified_region("weights", (0,), (1,))
    assert str(refused.value) == (
        "Property `weights` is Tensor<Float32>[2,3] and has no region of size [1] at offset [0]."
    )
    with pytest.raises(ValueError) as refused:
        instance.modified_region("label", (0,), (1,))
    assert str(refused.value) == "Property `label` holds no tensor to take a region of."
    with pytest.raises(AttributeError):
        instance.modified_region("missing", (0,), (1,))
    assert instance.age == 0  # nothing was published


async def test_a_region_that_does_not_fit_the_copy_fetches_the_whole_state(
    served: SimpleNamespace,
) -> None:
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        ticks: list[Any] = []
        await model.on_event("sample", ticks.append)
        await model.fill_row(0, 1)
        await eventually(lambda: values_of(model.weights)[:3] == [1, 1, 1])

        # The copy is at another age than the one the next region builds on, as it would be
        # after a missed update, and holds elements the node never had.
        index = model.typedef.find_property("weights").index
        model._ages[index] -= 1
        model._values[index] = Tensor.from_values(t.f32, (2, 3), [0] * 6)
        stale = model.weights

        await model.fill_row(1, 5)
        await eventually(lambda: values_of(model.weights) == [1, 1, 1, 5, 5, 5])
        assert model.weights is not stale
        assert not model._unsynchronized and not model._resynchronizing
        assert model.age("weights") == served.model.instance.age_of(0)

        # The new attachment has the subscriptions of the old one, and regions apply again.
        await model.emit_sample(2)
        await eventually(lambda: len(ticks) == 1)
        await model.fill_row(0, 6)
        await eventually(lambda: values_of(model.weights) == [6, 6, 6, 5, 5, 5])


async def test_a_whole_value_makes_a_marked_property_trustworthy_again(
    served: SimpleNamespace,
) -> None:
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        index = model.typedef.find_property("weights").index
        requests: list[EpResource] = []
        connection._start_resynchronization = requests.append  # type: ignore[method-assign]

        model._ages[index] = 999
        await model.fill_row(0, 1)
        await eventually(lambda: len(requests) == 1)
        assert index in model._unsynchronized
        assert values_of(model.weights) == [0.5, 0.25, 1, 2, 3, 4]  # the region was not applied

        # One request, however many regions fail while it is in flight.
        await model.fill_row(1, 1)
        await asyncio.sleep(0.05)
        assert len(requests) == 1

        await model.replace()
        await eventually(lambda: values_of(model.weights) == [9, 8, 7, 6, 5, 4])
        assert index not in model._unsynchronized


async def test_numpy_arrays_as_tensor_properties(served: SimpleNamespace) -> None:
    numpy = pytest.importorskip("numpy")
    served.model.weights = numpy.arange(6, dtype=numpy.float32).reshape(2, 3)
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        assert isinstance(model.weights, numpy.ndarray)
        assert model.weights.tolist() == [[0, 1, 2], [3, 4, 5]]

        served.model.weights[1, 1:] = 9
        served.model.instance.modified_region("weights", (1, 1), (1, 2))
        await eventually(lambda: model.weights.tolist() == [[0, 1, 2], [3, 9, 9]])
        first = model.weights
        served.model.weights[0, 0] = -1
        served.model.instance.modified_region("weights", (0, 0), (1, 1))
        await eventually(lambda: model.weights[0, 0] == -1)
        assert model.weights is not first and numpy.shares_memory(model.weights, first)


# ---- declared shapes -------------------------------------------------------------------------


async def test_a_value_the_declaration_does_not_accept_is_refused_where_it_is_given(
    served: SimpleNamespace,
) -> None:
    wrong = Tensor.from_values(t.f32, (2, 3), [0] * 6)
    with pytest.raises(TensorDeclarationError) as refused:
        served.model.batch = wrong
    assert str(refused.value) == (
        "Property `batch` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]."
    )
    with pytest.raises(TensorDeclarationError) as refused:
        served.model.weights = Tensor.from_values(t.f64, (2, 3), [0] * 6)
    assert "cannot hold Tensor<Float64>[2,3]." in str(refused.value)
    with pytest.raises(TensorDeclarationError) as refused:
        served.model.sample.emit(wrong)
    assert str(refused.value) == (
        "Event `sample` is declared Tensor<Int16> and cannot hold Tensor<Float32>[2,3]."
    )

    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        with pytest.raises(TensorDeclarationError) as refused:
            model.scale(wrong)
        assert str(refused.value) == (
            "Argument `input` of `scale` is declared Tensor<Float32>[*,4] "
            "and cannot hold Tensor<Float32>[2,3]."
        )
        with pytest.raises(TensorDeclarationError) as refused:
            await model.set("batch", wrong)
        assert str(refused.value).startswith("Property `batch` is declared")


async def test_the_node_checks_what_a_peer_sends_and_what_it_returns(
    served: SimpleNamespace,
) -> None:
    wrong = Tensor.from_values(t.f32, (2, 3), [0] * 6)
    async with await EpConnection.connect(served.url) as connection:
        model = await connection.get("sys/model")
        scale = model.typedef.find_function("scale").index
        batch = model.typedef.find_property("batch").index

        with pytest.raises(AsyncException) as failed:
            await connection.invoke(model.instance_id, scale, wrong)
        assert failed.value.type == ErrorType.EXCEPTION
        assert failed.value.message == (
            "Argument `input` of `scale` is declared Tensor<Float32>[*,4] "
            "and cannot hold Tensor<Float32>[2,3]."
        )
        with pytest.raises(AsyncException) as failed:
            await connection.set_property(model.instance_id, batch, wrong)
        assert failed.value.message.startswith("Property `batch` is declared")
        assert served.model.batch is None
        with pytest.raises(AsyncException) as failed:
            await model.broken()
        assert failed.value.message == (
            "Return value of `broken` is declared Tensor<Float32>[*,4] "
            "and cannot hold Tensor<Float32>[2,3]."
        )


# ---- member indexes past 255 -----------------------------------------------------------------


def wide_class() -> type[Resource]:
    """A resource type with 300 members of each kind, so the last ones have index 299."""
    members: dict[str, Any] = {}
    for i in range(300):
        members[f"p{i:03}"] = Property(t.i32, default=i)
        members[f"e{i:03}"] = Event(t.i32, auto_delivered=i % 2 == 0)

        def call(self: Any, value: int, _i: int = i) -> int:
            return value + _i

        call.__name__ = f"f{i:03}"
        members[f"f{i:03}"] = function(t.i32, [t.i32])(_strip_default(call, i))
    return type("Wide", (Resource,), members)


def _strip_default(call: Callable[..., int], i: int) -> Callable[..., int]:
    def exported(self: Any, value: int) -> int:
        return call(self, value, i)

    exported.__name__ = call.__name__
    return exported


async def test_members_past_index_255_are_reached_by_their_own_index() -> None:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    wide = await warehouse.put("sys/wide", wide_class()())
    await warehouse.open()
    server = await EpServer.listen(warehouse, port=0)
    try:
        async with await EpConnection.connect(f"ws://127.0.0.1:{server.port}") as connection:
            proxy = await connection.get("sys/wide")
            assert [p.index for p in proxy.typedef.properties] == list(range(300))
            assert [f.index for f in proxy.typedef.functions][-1] == 299
            assert (proxy.p043, proxy.p299) == (43, 299)  # 299 truncated to a byte is 43

            wide.p299 = -7
            await eventually(lambda: proxy.p299 == -7)
            assert proxy.p043 == 43
            await proxy.set("p298", 1234)
            assert (wide.p298, wide.p042) == (1234, 42)

            assert await proxy.f299(1) == 300
            assert await proxy.f043(1) == 44

            subscribed: list[int] = []
            pushed: list[int] = []
            await proxy.on_event("e299", subscribed.append)
            proxy._event_listeners.setdefault(298, []).append(pushed.append)
            wide.e043.emit(1)  # subscribable, and not subscribed to
            wide.e299.emit(2)
            wide.e298.emit(3)  # auto-delivered
            await eventually(lambda: subscribed == [2] and pushed == [3])
    finally:
        await server.close()
        await warehouse.close()


def test_an_index_past_255_takes_one_more_byte() -> None:
    low = PropertyDefInfo(index=255, name="p")
    high = PropertyDefInfo(index=256, name="p")
    assert len(compose(high)) == len(compose(low)) + 1
    assert bytes.fromhex("08ff") in compose(low) and bytes.fromhex("100001") in compose(high)
    assert parse(compose(TypeDefInfo(name="T", properties=[high]))).properties[0].index == 256


def test_a_type_has_at_most_65536_members_of_a_kind_and_256_constants() -> None:
    def info(**members: Any) -> TypeDefInfo:
        return TypeDefInfo(name="Overfull", namespace="Tests", **members)

    properties = [PropertyDefInfo(index=i & 0xFFFF, name=f"p{i}") for i in range(65537)]
    assert len(TypeDef(info(properties=properties[:65536])).properties) == 65536
    with pytest.raises(ValueError) as refused:
        TypeDef(info(properties=properties))
    assert str(refused.value) == "Tests.Overfull has more than 65536 properties."

    constants = [ConstantDefInfo(index=i & 0xFF, name=f"c{i}") for i in range(257)]
    assert len(TypeDef(info(constants=constants[:256])).constants) == 256
    with pytest.raises(ValueError) as refused:
        TypeDef(info(constants=constants))
    assert str(refused.value) == "Tests.Overfull has more than 256 constants."


# ---- the protocol version --------------------------------------------------------------------


def _headers(**values: Any) -> bytes:
    return compose(TypedMap(t.u8, t.dynamic, dict(values.get("headers", {}))))


@pytest.mark.parametrize(
    ("headers", "stated"),
    [({}, 1), ({EpAuthPacketHeader.VERSION: 1}, 1), ({EpAuthPacketHeader.VERSION: 3}, 3)],
)
async def test_a_responder_refuses_a_peer_of_another_version(
    headers: dict[int, Any], stated: int
) -> None:
    left, right = MemorySocket.pair()
    server = EpConnection()
    server.start_responder_handshake()
    server.assign(right)
    received: list[bytes] = []
    left.receiver = SimpleNamespace(  # type: ignore[assignment]
        network_connect=lambda s: None,
        network_receive=lambda s, d: received.append(d),
        network_close=lambda s: None,
    )
    left.send(EpAuthPacket.compose_initialize(0, 0, _headers(headers=headers)))
    await asyncio.wait_for(server.wait_closed(), 2)
    packet = EpAuthPacket()
    assert packet.parse(received[0], 0, len(received[0])) > 0
    assert packet.method == EpAuthPacketMethod.ERROR_TERMINATE
    assert parse(packet.tdu.tdu_bytes) == (  # type: ignore[union-attr]
        "Protocol version mismatch: this peer speaks version 2 "
        f"and the remote peer speaks version {stated}."
    )


async def test_an_initiator_refuses_a_peer_that_states_no_version() -> None:
    left, right = MemorySocket.pair()
    client = EpConnection()
    client.start_initiator_handshake("x")
    client.assign(left)
    sent: list[bytes] = []
    right.receiver = SimpleNamespace(  # type: ignore[assignment]
        network_connect=lambda s: None,
        network_receive=lambda s, d: sent.append(d),
        network_close=lambda s: None,
    )
    await eventually(lambda: bool(sent))
    # What this peer states in its own Initialize.
    first = EpAuthPacket()
    assert first.parse(sent[0], 0, len(sent[0])) > 0
    assert parse(first.tdu.tdu_bytes)[EpAuthPacketHeader.VERSION] == 2  # type: ignore[union-attr]

    right.send(EpAuthPacket.compose_method(EpAuthPacketMethod.SESSION_ESTABLISHED))
    with pytest.raises(AsyncException) as failed:
        await asyncio.wait_for(client.when_ready(), 2)
    assert failed.value.code == ExceptionCode.NOT_SUPPORTED
    assert failed.value.message == (
        "Protocol version mismatch: this peer speaks version 2 "
        "and the remote peer speaks version 1."
    )
