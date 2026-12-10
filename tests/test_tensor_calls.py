"""Tensors above the limits as arguments and return values (esiur-dotnet
``docs/tensor-arguments.md``), layer 3: the call flow between two Python peers in memory.

The client opened the connection and leases its arguments under even ids; the node accepted it
and leases its results under odd ids. The first tests use the default limits (an 8 MiB argument,
a 16 MiB result); the rest keep the tensors small by lowering the limits. The ``leaseScripts``
and ``leaseChoices`` sections of the shared fixture are replayed against live connections at the
end.
"""

from __future__ import annotations

import asyncio
import json
import typing
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    RAGGED,
    LeaseErrors,
    LeasePosition,
    LeaseRef,
    RaggedTensor,
    Tensor,
    TensorHead,
    TypedMap,
    TypedTuple,
    TypeRegistry,
    UInt8,
    UInt16,
    UInt32,
    as_tensor,
    t,
)
from esiur.data.leases import (
    compose_call_request,
    compose_lease_ended,
    compose_leased_reply,
    read_call_request,
    read_leased_reply,
)
from esiur.net import EpConnection, EpResource, LeaseCopies, ParserConfiguration, TensorLease
from esiur.net.connection import _Pending
from esiur.net.packets import (
    EpAuthPacketHeader,
    EpPacket,
    EpPacketMethod,
    EpPacketNotification,
    EpPacketReply,
    EpPacketRequest,
)
from esiur.resource import Event, MemoryStore, Property, Resource, Warehouse, function
from esiur.security import AllowAll

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "tensor-v1.json").read_text(encoding="utf-8")
)

MIB = 1024 * 1024

# ---- helpers ------------------------------------------------------------------------------------


def counting(shape: tuple[int, ...]) -> Tensor:
    """A float tensor of ``shape`` whose element ``i`` is ``i``."""
    length = 1
    for size in shape:
        length *= size
    return Tensor(t.f32, shape, array("f", range(length)).tobytes())


def triangle(n: int) -> float:
    """The sum of ``0 .. n-1``."""
    return n * (n - 1) / 2


def floats(value: Any) -> list[float]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return list(array("f", bytes(tensor.to_bytes())))


def total(value: Any) -> float:
    return float(sum(floats(value)))


async def eventually(condition: Callable[[], bool], what: str = "the condition") -> None:
    deadline = asyncio.get_running_loop().time() + 10
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.005)


async def failure(awaitable: Any) -> AsyncException:
    with pytest.raises(AsyncException) as error:
        await awaitable
    return error.value


def sent_packets(socket: MemorySocket, start: int, method: EpPacketMethod) -> list[bytes]:
    """The whole packets of ``method`` a side sent since ``start``."""
    packets = []
    for data in socket.sent[start:]:
        packet = EpPacket()
        if packet.parse(data) == len(data) and packet.method == method:
            packets.append(data)
    return packets


def action_of(data: bytes) -> int:
    packet = EpPacket()
    packet.parse(data)
    return packet.action


def calls_sent(socket: MemorySocket, start: int) -> list[bytes]:
    return [
        data
        for data in sent_packets(socket, start, EpPacketMethod.REQUEST)
        if action_of(data) == EpPacketRequest.INVOKE_FUNCTION
    ]


def actions_sent(socket: MemorySocket, start: int, method: EpPacketMethod) -> list[int]:
    return [action_of(data) for data in sent_packets(socket, start, method)]


def reads_sent(socket: MemorySocket, start: int) -> int:
    return actions_sent(socket, start, EpPacketMethod.REQUEST).count(
        EpPacketRequest.GET_LEASE_REGION
    )


class Unsent:
    """Replaces what a connection's socket reports as unsent."""

    def __init__(self, connection: EpConnection) -> None:
        self.unsent = 0
        connection._socket.unsent_bytes = lambda: self.unsent  # type: ignore[union-attr]


@pytest.fixture(autouse=True)
def quick_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(EpConnection, "GUARD_POLL_INTERVAL", 0.01)


# ---- the model ----------------------------------------------------------------------------------


@dataclass
class Layer:
    weights: Any = None
    label: Any = None


REGISTRY = TypeRegistry()
REGISTRY.register_record(Layer, [("weights", t.tensor(t.f32)), ("label", t.string)])


class Model(Resource):
    ticks = Event(t.tensor(t.f32))
    #: The weights the model serves and keeps training.
    weights = Property(t.tensor(t.f32), default=None)

    def __init__(self) -> None:
        self.calls = 0
        self.received: list[Any] = []
        self.region_reads: list[Any] = []
        #: Calls wait for it while set.
        self.gate: asyncio.Event | None = None
        #: The node's end of the connection, for a function that sends on it.
        self.server: EpConnection | None = None
        #: What ``end_own_lease`` waits for before it sends ``LeaseEnded``.
        self.before_end: Callable[[], bool] = lambda: True

    async def _wait(self) -> None:
        if self.gate is not None:
            await self.gate.wait()

    @function(t.f64, [t.tensor(t.f32)])
    async def sum(self, x: Tensor) -> float:
        self.calls += 1
        self.received.append(x)
        await self._wait()
        return total(x)

    @function(t.tensor(t.f32), [t.i32, t.i32])
    async def make(self, rows: int, columns: int) -> Tensor:
        self.calls += 1
        await self._wait()
        return counting((rows, columns))

    @function(t.tensor(t.f32), [t.tensor(t.f32)])
    def echo(self, x: Tensor) -> Tensor:
        self.calls += 1
        return x

    @function(t.f64, [t.tensor(t.f32), t.tensor(t.f32), t.tensor(t.f32)])
    def three(self, a: Tensor, b: Tensor, c: Tensor) -> float:
        self.calls += 1
        self.received += [a, b, c]
        return total(a) + 1000 * total(b) + 1_000_000 * total(c)

    @function(t.f64, [t.tensor(t.f32)])
    async def corner(self, x: TensorLease) -> float:
        self.calls += 1
        self.received.append(x)
        region = await x.get_region((1, 1), (1, 2))
        self.region_reads.append(region)
        first, second = floats(region)
        return first + second

    @function(t.f64, [t.tensor(t.f32)])
    async def end_own_lease(self, x: TensorLease) -> float:
        """Sends ``LeaseEnded`` for its own argument lease while a read of it waits at the
        caller, then reads it again; what the two reads met is in ``received``, and the call
        goes on to its result."""
        self.calls += 1
        assert self.server is not None
        reading = asyncio.ensure_future(x.get_region((0, 0), (1, 1)))
        while not self.before_end():
            await asyncio.sleep(0.005)
        self.server.send(
            EpPacket.compose_notification(
                EpPacketNotification.LEASE_ENDED, compose_lease_ended([x.lease_id], None)
            )
        )
        met: list[Any] = []
        for read in (reading, asyncio.ensure_future(x.get_region((0, 0), (1, 1)))):
            try:
                met.append(await read)
            except AsyncException as error:
                met.append((error.code, error.message))
        self.received.append(met)
        return 42.0

    @function(t.tensor(t.f32), [t.tensor(t.f32)])
    def pass_back(self, x: TensorLease) -> TensorLease:
        self.calls += 1
        self.received.append(x)
        return x

    @function(t.f64, [t.tensor(t.f32, (None, 4))])
    def shaped(self, x: Tensor) -> float:
        self.calls += 1
        return total(x)

    @function(t.f64, [t.tensor(t.f32)], maximum_bytes={"x": 1024})
    def bounded(self, x: Tensor) -> float:
        self.calls += 1
        return total(x)

    @function(t.f64, [t.dynamic])
    def layer(self, layer: Layer) -> float:
        self.calls += 1
        return total(layer.weights) + len(layer.label)

    @function(t.dynamic, [t.i32])
    def make_layer(self, rows: int) -> Layer:
        self.calls += 1
        return Layer(counting((rows, 16)), "made")

    @function(t.tuple(t.tensor(t.f32), t.string), [t.i32])
    def pair(self, rows: int) -> TypedTuple:
        self.calls += 1
        return TypedTuple([t.tensor(t.f32), t.string], [counting((rows, 16)), "pair"])

    @function(t.tensor(t.f32, (2, 2)))
    def square(self) -> Tensor:
        self.calls += 1
        return counting((3, 3))

    @function(t.f64, [t.tensor(t.f32)])
    def fail(self, x: Tensor) -> float:
        raise RuntimeError("The model refuses.")

    @function(t.void, [t.tensor(t.f32)])
    def tick(self, x: Tensor) -> None:
        self.ticks.emit(x)

    @function(t.tensor(t.f32), [t.i32, t.i32])
    def make_array(self, rows: int, columns: int) -> Any:
        """:meth:`make` as an ``ndarray`` (the tests that call it need NumPy)."""
        self.calls += 1
        return counting((rows, columns)).to_numpy()

    @function(t.tensor(t.f32))
    def current(self) -> Any:
        """The property's own tensor, not a copy of it."""
        self.calls += 1
        return self.weights

    @function(t.f64, [t.tensor(t.f32)], static=True)
    def static_sum(x: Tensor) -> float:  # type: ignore[misc]
        return total(x)

    @function(t.tensor(t.f32), [t.i32, t.i32], static=True)
    def static_make(rows: int, columns: int) -> Tensor:  # type: ignore[misc]
        return counting((rows, columns))


class Node:
    """A node serving one :class:`Model`, and a client connected to it in memory. With
    ``model_on_client`` the client serves a model too, which the node can call."""

    def __init__(self) -> None:
        self.warehouse = Warehouse()
        self.model = Model()
        self.client_warehouse: Warehouse | None = None
        self.client_model: Model | None = None
        self.client: EpConnection = None  # type: ignore[assignment]
        self.server: EpConnection = None  # type: ignore[assignment]
        self.client_socket: MemorySocket = None  # type: ignore[assignment]
        self.server_socket: MemorySocket = None  # type: ignore[assignment]
        self.remote: EpResource = None  # type: ignore[assignment]
        self._others: list[EpConnection] = []

    @classmethod
    async def start(
        cls,
        *,
        client: dict[str, Any] | None = None,
        server: dict[str, Any] | None = None,
        client_parser: ParserConfiguration | None = None,
        server_parser: ParserConfiguration | None = None,
        model_on_client: bool = False,
    ) -> Node:
        self = cls()
        self.warehouse.register_permissions(AllowAll())
        await self.warehouse.put("sys", MemoryStore())
        await self.warehouse.put("sys/model", self.model)
        await self.warehouse.open()
        client_settings = dict(client or {})
        if model_on_client:
            self.client_warehouse = Warehouse()
            self.client_warehouse.register_permissions(AllowAll())
            self.client_model = Model()
            await self.client_warehouse.put("sys", MemoryStore())
            await self.client_warehouse.put("sys/model", self.client_model)
            await self.client_warehouse.open()
            client_settings["warehouse"] = self.client_warehouse
        self.client = EpConnection(registry=REGISTRY, parser=client_parser, **client_settings)
        self.server = await self.serve(server, server_parser)
        self.client_socket = self.client._socket  # type: ignore[assignment]
        self.remote = await self.client.get("sys/model")
        return self

    async def serve(
        self,
        settings: dict[str, Any] | None = None,
        parser: ParserConfiguration | None = None,
        client: EpConnection | None = None,
    ) -> EpConnection:
        """Connect ``client`` (the node's own client by default) to the node; the node's end."""
        client = client or self.client
        server = EpConnection(
            warehouse=self.warehouse, registry=REGISTRY, parser=parser, **(settings or {})
        )
        a, b = MemorySocket.pair()
        server.start_responder_handshake()
        server.assign(b)
        client.start_initiator_handshake("example.test")
        client.assign(a)
        await client.when_ready()
        if client is self.client:
            self.server_socket = b
        else:
            self._others.append(client)
        return server

    def index(self, name: str) -> int:
        function = self.remote.typedef.find_function(name)
        assert function is not None
        return function.index

    @property
    def instance_id(self) -> int:
        assert self.model.instance is not None
        return self.model.instance.id

    async def close(self) -> None:
        for connection in [self.client, *self._others]:
            connection.close()
        for connection in [self.client, *self._others]:
            if connection._socket is not None:
                await asyncio.wait_for(connection.wait_closed(), 2)
        await self.warehouse.close()
        if self.client_warehouse is not None:
            await self.client_warehouse.close()


def gate(model: Model) -> Callable[[], None]:
    """Holds the model's calls until the returned function is called."""
    model.gate = asyncio.Event()
    event = model.gate

    def release() -> None:
        model.gate = None
        event.set()

    return release


# ---- calls at the default limits ----------------------------------------------------------------


async def test_an_8_mib_argument_is_leased_and_read_at_the_node_in_the_list_and_the_map_form() -> (
    None
):
    node = await Node.start()
    try:
        big = counting((2048, 1024))  # 8 MiB, above the 4 MiB allocation limit
        start = len(node.client_socket.sent)
        assert await node.remote.sum(big) == triangle(2048 * 1024)
        (call,) = calls_sent(node.client_socket, start)
        read = read_call_request(call, 5, 2, sender_parity=0)
        assert read.form == "list"
        assert [(lease.lease_id % 2, lease.position) for lease in read.leases] == [
            (0, LeasePosition(0, None))
        ]
        assert read.leases[0].head == TensorHead(t.f32, (2048, 1024))
        assert len(call) < 100  # the head, not the elements
        assert node.client.leases.owned_count == 0  # ended with the reply

        # The map form, a head at index 1 between two inline arguments.
        start = len(node.client_socket.sent)
        small = counting((2, 2))
        result = await node.remote.call_with("three", {0: small, 1: big, 2: small})
        assert result == 6 + 1000 * triangle(2048 * 1024) + 6_000_000
        (call,) = calls_sent(node.client_socket, start)
        read = read_call_request(call, 5, 2, sender_parity=0)
        assert read.form == "map"
        assert [lease.position for lease in read.leases] == [LeasePosition(1, None)]
        assert node.client.leases.owned_count == 0
        assert node.server.leases.held_count == 0
        assert node.server.leases.admitted_argument_load == 0
    finally:
        await node.close()


async def test_a_16_mib_result_is_leased_loaded_at_the_caller_and_released() -> None:
    node = await Node.start()
    try:
        start = len(node.server_socket.sent)
        made = await node.remote.make(4096, 1024)  # 16 MiB
        assert as_tensor(made).shape == (4096, 1024)  # type: ignore[union-attr]
        assert total(made) == triangle(4096 * 1024)
        replies = actions_sent(node.server_socket, start, EpPacketMethod.REPLY)
        assert replies.count(EpPacketReply.LEASED) == 1
        # Loaded, the caller releases the lease; the node's table empties.
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
        assert node.client.leases.held_count == 0
    finally:
        await node.close()


async def test_an_8_mib_argument_comes_back_as_a_leased_result() -> None:
    node = await Node.start()
    try:
        big = counting((2048, 1024))
        echoed = await node.remote.echo(big)
        assert as_tensor(echoed) is not big  # a copy loaded from the node's lease
        assert floats(echoed) == floats(big)
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
        assert node.client.leases.owned_count == 0
    finally:
        await node.close()


async def test_the_side_that_accepted_the_connection_leases_under_odd_ids() -> None:
    node = await Node.start(model_on_client=True)
    try:
        assert node.client_model is not None
        remote = await node.server.get("sys/model")
        start = len(node.server_socket.sent)
        big = counting((2048, 1024))
        assert await remote.sum(big) == triangle(2048 * 1024)
        (call,) = calls_sent(node.server_socket, start)
        read = read_call_request(call, 5, 2, sender_parity=1)
        assert [lease.lease_id % 2 for lease in read.leases] == [1]

        start = len(node.client_socket.sent)
        made = await remote.make(4096, 1024)
        assert total(made) == triangle(4096 * 1024)
        (reply,) = [
            data
            for data in sent_packets(node.client_socket, start, EpPacketMethod.REPLY)
            if action_of(data) == EpPacketReply.LEASED
        ]
        leased = read_leased_reply(reply, 5, sender_parity=0)
        assert [lease.lease_id % 2 for lease in leased.leases] == [0]
        await eventually(lambda: node.client.leases.owned_count == 0, "the release")
        assert node.server.leases.owned_count == 0
    finally:
        await node.close()


# ---- positions 5 to 8 ---------------------------------------------------------------------------


async def test_two_heads_with_an_inline_tensor_between_them_are_leased_in_byte_order() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        a, b, c = counting((32, 64)), counting((4,)), counting((16, 64))
        start = len(node.client_socket.sent)
        assert await node.remote.three(a, b, c) == total(a) + 1000 * total(b) + 1_000_000 * total(c)
        (call,) = calls_sent(node.client_socket, start)
        read = read_call_request(call, 5, 2, sender_parity=0)
        assert [(lease.lease_id, lease.position.argument) for lease in read.leases] == [
            (2, 0),
            (4, 2),
        ]
        assert isinstance(read.arguments, list) and as_tensor(read.arguments[1]) is not None
        assert floats(node.model.received[1]) == [0, 1, 2, 3]
    finally:
        await node.close()


async def test_a_record_field_of_an_argument_and_of_a_result_and_a_tuple_element_are_leased(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = await Node.start(
        client={"inline_tensor_limit": 1024}, server={"inline_tensor_limit": 1024}
    )
    try:
        registered: dict[str, list[list[Any]]] = {"client": [], "server": []}
        for side, connection in (("client", node.client), ("server", node.server)):
            original = connection.leases.register_owned_leases

            def spy(
                sources: Any,
                *,
                call: Any = None,
                tensors: Any = None,
                _o: Any = original,
                _s: str = side,
            ) -> Any:
                registered[_s].append(list(sources))
                return _o(sources, call=call, tensors=tensors)

            monkeypatch.setattr(connection.leases, "register_owned_leases", spy)

        layer = Layer(counting((64, 16)), "abc")
        weights = layer.weights
        start = len(node.client_socket.sent)
        assert await node.remote.layer(layer) == triangle(64 * 16) + 3
        # The record the code gave is not changed.
        assert layer.weights is weights
        assert registered["client"] == [[weights]]
        (call,) = calls_sent(node.client_socket, start)
        read = read_call_request(call, 5, 2, sender_parity=0, types=REGISTRY)
        assert [
            (lease.lease_id, lease.position.argument, lease.position.member)
            for lease in read.leases
        ] == [(2, 0, 0)]

        made = await node.remote.make_layer(64)
        assert isinstance(made, Layer)
        assert total(made.weights) == triangle(64 * 16)
        assert made.label == "made"

        paired = await node.remote.pair(64)
        assert total(paired[0]) == triangle(64 * 16)
        assert paired[1] == "pair"
        # Both results were leased, the record's field and the tuple's element, one each.
        assert [len(sources) for sources in registered["server"]] == [1, 1]
        for (source,) in registered["server"]:
            assert as_tensor(source).shape == (64, 16)  # type: ignore[union-attr]
        await eventually(lambda: node.server.leases.owned_count == 0, "the results' release")
    finally:
        await node.close()


async def test_an_inline_argument_above_the_nodes_allocation_limit_is_parser_limit_exceeded() -> (
    None
):
    node = await Node.start()
    try:
        # The client composed against the limit the node advertised at the handshake.
        node.server.parser.maximum_allocation_size = 16 * 1024
        error = await failure(
            node.client.invoke(node.instance_id, node.index("sum"), counting((64, 128)))
        )
        assert (error.type, error.code) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
        assert node.model.calls == 0
    finally:
        await node.close()


# ---- handles ------------------------------------------------------------------------------------


async def test_a_tensor_lease_parameter_gets_the_handle_which_reads_one_region() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        start = len(node.server_socket.sent)
        assert await node.remote.corner(counting((64, 64))) == 65 + 66
        assert reads_sent(node.server_socket, start) == 1
        (handle,) = node.model.received
        assert isinstance(handle, TensorLease)
        assert floats(node.model.region_reads[0]) == [65, 66]
        # The handle ended with the call's reply.
        assert handle.is_released or handle.is_ended
        error = await failure(handle.get_region((0, 0), (1, 1)))
        assert error.code == ExceptionCode.TRANSFER_FAILED
    finally:
        await node.close()


async def test_the_handle_api_gives_the_caller_handles_read_in_parts_and_released() -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        handle = await node.remote.call_leased("make", 64, 64)
        assert isinstance(handle, TensorLease)
        assert handle.lease_id == 1
        assert str(handle.head) == "Tensor<Float32>[64,64]"
        assert node.server.leases.owned_count == 1

        with handle:
            assert floats(await handle.get_region((0, 0), (1, 4))) == [0, 1, 2, 3]
            assert floats(await handle.get_region((63, 60), (1, 4))) == [4092, 4093, 4094, 4095]
        assert handle.is_released
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


async def test_a_handle_goes_back_to_its_owner_with_no_lease_read_on_the_wire() -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        handle = await node.remote.call_leased("make", 64, 64)
        made = node.server.leases.owned_count
        start = len(node.client_socket.sent)
        assert await node.remote.sum(handle) == triangle(64 * 64)
        assert await node.remote.sum(handle) == triangle(64 * 64)
        assert reads_sent(node.client_socket, start) == 0
        # The node used its own tensor, and the lease is still the caller's to release.
        assert node.server.leases.owned_count == made
        assert not handle.is_ended
        handle.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


async def test_a_returned_argument_lease_resolves_to_the_callers_own_tensor() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        argument = counting((64, 64))
        start = len(node.server_socket.sent)
        assert await node.remote.pass_back(argument) is argument
        assert reads_sent(node.server_socket, start) == 0
        assert node.client.leases.owned_count == 0
    finally:
        await node.close()


async def test_with_lease_copies_a_returned_argument_keeps_the_type_the_caller_gave() -> None:
    numpy = pytest.importorskip("numpy")
    node = await Node.start(client={"inline_tensor_limit": 1024, "lease_copies": True})
    try:
        argument = counting((64, 64)).to_numpy()
        back = await node.remote.pass_back(argument)
        # A copy, made when the lease was created, as an ndarray: the type the code gave.
        assert isinstance(back, numpy.ndarray)
        assert back is not argument
        assert numpy.array_equal(back, argument)
        assert node.client.leases.owned_count == 0

        tensor = counting((64, 64))
        back = await node.remote.pass_back(tensor)
        assert isinstance(back, Tensor)
        assert back is not tensor
        assert bytes(back.data) == bytes(tensor.data)
    finally:
        await node.close()


async def test_with_lease_copies_a_result_lease_passed_back_keeps_the_type_the_function_gave() -> (
    None
):
    numpy = pytest.importorskip("numpy")
    node = await Node.start(server={"inline_tensor_limit": 1024, "lease_copies": True})
    try:
        handle = await node.remote.call_leased("make_array", 64, 64)
        assert await node.remote.sum(handle) == triangle(64 * 64)
        # The node's function gets its own result back as it gave it: an ndarray, the copy.
        assert isinstance(node.model.received[-1], numpy.ndarray)
        handle.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


# ---- lease_copies -------------------------------------------------------------------------------


def served(connection: EpConnection) -> list[Tensor]:
    """The tensors a side serves its leases from."""
    return [lease.tensor for lease in connection.leases._owned.values()]


def fill(tensor: Tensor, value: float) -> None:
    """Write every element of a tensor in place, as a region write does."""
    tensor.data.cast("B")[:] = array("f", [value] * (tensor.data.nbytes // 4)).tobytes()


async def test_the_caller_reads_the_old_bytes_of_a_propertys_own_tensor_written_while_it_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        assert node.server.lease_copies is LeaseCopies.RESULTS
        weights = Tensor(t.f32, (64, 64), bytearray(counting((64, 64)).data))
        node.model.weights = weights
        handle = await node.remote.call_leased("current")
        assert isinstance(handle, TensorLease)
        (snapshot,) = served(node.server)
        assert snapshot is not weights

        # The caller has read the first rows; the model trains on, in place, and then replaces
        # the property.
        assert floats(await handle.get_region((0, 0), (1, 4))) == [0, 1, 2, 3]
        fill(weights, -1.0)
        node.model.weights = counting((2, 2))
        assert floats(await handle.get_region((63, 60), (1, 4))) == [4092, 4093, 4094, 4095]
        assert total(await handle.load()) == triangle(64 * 64)
        handle.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")

        # The same through a plain call: the write lands as soon as the lease is registered,
        # before the reply is sent and so before any read of the caller's load.
        following = Tensor(t.f32, (64, 64), bytearray(counting((64, 64)).data))
        node.model.weights = following
        leases = node.server.leases
        register = leases.register_owned_leases
        written = 0

        def registering(*args: Any, **kwargs: Any) -> list[int]:
            nonlocal written
            ids = register(*args, **kwargs)
            fill(following, -1.0)
            written += 1
            return ids

        monkeypatch.setattr(leases, "register_owned_leases", registering)
        assert total(await node.remote.current()) == triangle(64 * 64)
        assert written == 1
        assert floats(following)[:2] == [-1, -1]
    finally:
        await node.close()


async def test_with_none_a_result_is_served_by_reference() -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024, "lease_copies": "none"})
    try:
        assert node.server.lease_copies is LeaseCopies.NONE
        weights = Tensor(t.f32, (64, 64), bytearray(counting((64, 64)).data))
        node.model.weights = weights
        handle = await node.remote.call_leased("current")
        (lease,) = served(node.server)
        assert lease is weights
        fill(weights, -1.0)
        # The operator's statement was false here, and the caller reads what was written.
        assert floats(await handle.get_region((0, 0), (1, 4))) == [-1, -1, -1, -1]
        handle.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


async def test_an_argument_lease_is_not_copied_by_default_and_is_copied_with_all() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        assert node.client.lease_copies is LeaseCopies.RESULTS
        argument = counting((64, 64))
        release = gate(node.model)
        first = asyncio.ensure_future(node.remote.sum(argument))
        await eventually(lambda: node.model.calls == 1, "the function to run")
        (lease,) = served(node.client)
        assert lease is argument
        release()
        assert await first == triangle(64 * 64)

        node.client.lease_copies = LeaseCopies.ALL
        hold = gate(node.model)
        second = asyncio.ensure_future(node.remote.sum(argument))
        await eventually(lambda: node.model.calls == 2, "the function to run again")
        (lease,) = served(node.client)
        assert lease is not argument
        hold()
        assert await second == triangle(64 * 64)
        assert node.client.leases.owned_count == 0
    finally:
        await node.close()


async def test_an_array_the_library_converted_to_send_is_not_copied_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    numpy = pytest.importorskip("numpy")
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        whole = numpy.array(counting((64, 64)).to_numpy())
        strided = whole.T  # not contiguous: its conversion is a copy
        copies: list[Tensor] = []
        copy = Tensor.copy

        def counted(self: Tensor) -> Tensor:
            copies.append(self)
            return copy(self)

        monkeypatch.setattr(Tensor, "copy", counted)
        node.model.weights = strided
        handle = await node.remote.call_leased("current")
        (lease,) = served(node.server)
        assert copies == []
        assert not numpy.may_share_memory(strided, numpy.asarray(lease.data))
        whole[:] = -1.0
        assert floats(await handle.get_region((0, 0), (1, 3))) == [0, 64, 128]
        handle.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")

        # A contiguous array is not copied by its conversion, so it is copied once, here.
        contiguous = numpy.array(counting((64, 64)).to_numpy())
        node.model.weights = contiguous
        handle = await node.remote.call_leased("current")
        (lease,) = served(node.server)
        assert len(copies) == 1
        assert not numpy.may_share_memory(contiguous, numpy.asarray(lease.data))
        handle.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


def test_lease_copies_takes_the_three_values_and_the_boolean_of_the_first_previews() -> None:
    assert EpConnection().lease_copies is LeaseCopies.RESULTS
    assert EpConnection(lease_copies=True).lease_copies is LeaseCopies.ALL
    assert EpConnection(lease_copies=False).lease_copies is LeaseCopies.NONE
    assert EpConnection(lease_copies="results").lease_copies is LeaseCopies.RESULTS
    assert EpConnection(lease_copies=LeaseCopies.NONE).lease_copies == "none"
    connection = EpConnection()
    connection.lease_copies = "all"
    assert connection.lease_copies is LeaseCopies.ALL
    with pytest.raises(ValueError, match='lease_copies is "none", "results" or "all", not some.'):
        EpConnection(lease_copies="some")
    with pytest.raises(ValueError, match='lease_copies is "none", "results" or "all", not 1.'):
        connection.lease_copies = 1  # type: ignore[assignment]


async def test_an_array_that_is_not_contiguous_is_converted_once_leased_or_inline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    numpy = pytest.importorskip("numpy")
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        conversions: list[Any] = []
        original = Tensor.from_numpy.__func__  # type: ignore[attr-defined]

        def counted(cls: type[Tensor], array: Any) -> Tensor:
            conversions.append(array)
            return original(cls, array)  # type: ignore[no-any-return]

        monkeypatch.setattr(Tensor, "from_numpy", classmethod(counted))
        whole = counting((64, 64)).to_numpy()
        transposed = whole.T  # not contiguous: each conversion is a copy
        assert not transposed.flags["C_CONTIGUOUS"]
        assert await node.remote.sum(transposed) == triangle(64 * 64)
        assert sum(array is transposed for array in conversions) == 1

        small = numpy.ascontiguousarray(whole[:8, :8]).T  # 256 bytes: inline
        conversions.clear()
        assert await node.remote.sum(small) == float(small.sum())
        assert sum(array is small for array in conversions) == 1
    finally:
        await node.close()


async def test_a_static_call_leases_its_argument_and_its_result() -> None:
    node = await Node.start(
        client={"inline_tensor_limit": 1024}, server={"inline_tensor_limit": 1024}
    )
    try:
        type_id = node.warehouse.hosted_type(Model).id
        static_sum = node.remote.typedef.find_function("static_sum")
        static_make = node.remote.typedef.find_function("static_make")
        assert static_sum is not None and static_make is not None

        # A leased argument: the node reads it before the function runs.
        start = len(node.client_socket.sent)
        server_start = len(node.server_socket.sent)
        argument = counting((64, 64))
        assert await asyncio.wait_for(
            node.client.static_call(type_id, static_sum.index, argument), 5
        ) == triangle(64 * 64)
        (call,) = [
            data
            for data in sent_packets(node.client_socket, start, EpPacketMethod.REQUEST)
            if action_of(data) == EpPacketRequest.STATIC_CALL
        ]
        read = read_call_request(call, 5, 2, sender_parity=0)
        assert [(lease.lease_id, lease.position.argument) for lease in read.leases] == [(2, 0)]
        assert reads_sent(node.server_socket, server_start) > 0
        assert node.client.leases.owned_count == 0

        # A leased result, loaded by the caller.
        start = len(node.server_socket.sent)
        made = await asyncio.wait_for(
            node.client.static_call(type_id, static_make.index, 64, 64), 5
        )
        assert total(made) == triangle(64 * 64)
        replies = sent_packets(node.server_socket, start, EpPacketMethod.REPLY)
        assert EpPacketReply.LEASED in [action_of(reply) for reply in replies]

        # And with the handle API: the caller reads it, then releases it.
        handle = await asyncio.wait_for(
            node.client.static_call_leased(type_id, static_make.index, 64, 64), 5
        )
        assert isinstance(handle, TensorLease)
        assert handle.head == TensorHead(t.f32, (64, 64))
        assert total(await asyncio.wait_for(handle.load(), 5)) == triangle(64 * 64)
        handle.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
        assert node.client.leases.owned_count == 0
        assert node.client.leases.held_count == 0
    finally:
        await node.close()


class Annotations(Resource):
    """Parameters annotated in each way a handle parameter may be, with postponed annotations
    (this module imports ``annotations`` from ``__future__``)."""

    @function(t.f64, [t.tensor(t.f32)])
    def optional(self, x: typing.Optional[TensorLease]) -> float:  # noqa: UP045
        return 0.0 if x is None else float(x.lease_id)

    @function(t.f64, [t.tensor(t.f32)])
    def union(self, x: typing.Union[TensorLease, None]) -> float:  # noqa: UP007
        return 0.0 if x is None else float(x.lease_id)

    @function(t.f64, [t.tensor(t.f32)])
    def annotated(
        self,
        x: typing.Annotated[typing.Optional[TensorLease], "a handle"],  # noqa: UP045
    ) -> float:
        return 0.0 if x is None else float(x.lease_id)

    @function(t.f64, [t.tensor(t.f32)])
    def piped(self, x: TensorLease | None) -> float:
        return 0.0 if x is None else float(x.lease_id)

    @function(t.f64, [t.tensor(t.f32)])
    def plain(self, x: Tensor) -> float:
        return total(x)

    @function(t.f64, [t.tensor(t.f32)])
    def listed(self, x: list[TensorLease]) -> float:
        return 0.0

    @function(t.f64, [t.tensor(t.f32)])
    def unresolvable(
        self,
        x: Undefined | TensorLease,  # type: ignore[name-defined]  # noqa: F821
    ) -> float:
        return 0.0


def test_a_handle_parameter_is_found_in_every_form_of_postponed_annotation() -> None:
    leased = {
        name: getattr(Annotations, name).lease_parameters
        for name in ("optional", "union", "annotated", "piped", "plain", "listed", "unresolvable")
    }
    assert leased == {
        "optional": (True,),
        "union": (True,),
        "annotated": (True,),
        "piped": (True,),
        "plain": (False,),
        # Only the handle, or a union holding it, is a handle parameter.
        "listed": (False,),
        # A name the module does not define: the annotation is read as text.
        "unresolvable": (True,),
    }


async def test_a_parameter_annotated_optional_tensor_lease_gets_the_handle() -> None:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/annotations", Annotations())
    await warehouse.open()
    client = EpConnection(inline_tensor_limit=1024)
    server = EpConnection(warehouse=warehouse)
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    try:
        remote = await client.get("sys/annotations")
        # The handle's lease id (2, the caller's first even id) comes back; a loaded tensor
        # would have no lease_id and fail the call.
        assert await remote.optional(counting((64, 64))) == 2.0
        assert await remote.union(counting((64, 64))) == 4.0
        assert await remote.annotated(counting((64, 64))) == 6.0
        assert await remote.plain(counting((64, 64))) == triangle(64 * 64)
    finally:
        client.close()
        await asyncio.wait_for(client.wait_closed(), 2)
        await warehouse.close()


# ---- refusals before any read -------------------------------------------------------------------


async def test_a_head_the_declared_shape_refuses_or_above_the_declared_maximum_is_refused() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        start = len(node.server_socket.sent)
        # Sent without the proxy's own check of the declaration.
        shaped = node.client.invoke(node.instance_id, node.index("shaped"), counting((64, 64)))
        error = await failure(shaped)
        assert (error.type, error.code, error.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            (
                "Argument `x` of `shaped` is declared Tensor<Float32>[*,4] and cannot hold "
                "Tensor<Float32>[64,64]."
            ),
        )
        bounded = node.client.invoke(node.instance_id, node.index("bounded"), counting((32, 32)))
        error = await failure(bounded)
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
            (
                "Argument `x` of `bounded` is declared at most 1024 bytes and cannot hold "
                "Tensor<Float32>[32,32] (4096 bytes)."
            ),
        )
        # An inline tensor is not bounded by it.
        assert await node.remote.bounded(counting((16,))) == triangle(16)
        assert reads_sent(node.server_socket, start) == 0
        assert node.model.calls == 1
        assert node.client.leases.owned_count == 0
    finally:
        await node.close()


async def test_arguments_above_the_argument_load_and_a_result_above_the_result_load_are_refused() -> (
    None
):
    node = await Node.start(
        client={"inline_tensor_limit": 1024}, server={"inline_tensor_limit": 1024}
    )
    try:
        server_start = len(node.server_socket.sent)
        client_start = len(node.client_socket.sent)
        node.server.maximum_argument_load = 8 * 1024
        error = await failure(node.remote.sum(counting((64, 64))))
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
            "The leased arguments of the call are 16384 bytes, above maximumArgumentLoad (8192).",
        )
        assert reads_sent(node.server_socket, server_start) == 0

        node.client.maximum_result_load = 8 * 1024
        error = await failure(node.remote.make(64, 64))
        assert (error.type, error.code) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
        assert reads_sent(node.client_socket, client_start) == 0
        # The result leases were released.
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
        assert node.model.calls == 1
    finally:
        await node.close()


async def test_a_result_head_the_declared_return_type_refuses_is_refused() -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        # The caller declares the result a rank-1 tensor.
        reply = node.client.invoke_with(
            node.instance_id,
            node.index("make"),
            [64, 64],
            return_type=t.tensor(t.f32, (None,)),
            function_name="make",
        )
        error = await failure(reply)
        assert (error.type, error.code, error.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            (
                "Return value of `make` is declared Tensor<Float32>[*] and cannot hold "
                "Tensor<Float32>[64,64]."
            ),
        )
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
        # Through the proxy the declaration of the node's type decides; here a leased head.
        node.server.inline_tensor_limit = 1
        error = await failure(node.remote.square())
        assert (error.type, error.code, error.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            (
                "Return value of `square` is declared Tensor<Float32>[2,2] and cannot hold "
                "Tensor<Float32>[3,3]."
            ),
        )
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


async def test_a_leased_argument_whose_chunks_the_callers_limits_multiply_is_read_lazily() -> None:
    node = await Node.start()
    try:
        # A hostile caller advertised 4 bytes as its allocation limit: every chunk the node may
        # ask for is one element. A 256 MiB head (exactly the default argument load) takes
        # 67108864 reads; the node cuts them as its window lets them go instead of planning them
        # up front, so what it holds for them stays the size of the window.
        node.server._remote_headers[EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE] = 4
        assert node.server.chunk_bytes == 4
        window = node.server.lease_read_window
        # The caller never answers a read: the transfer stays in flight.
        node.client.leases.serve_read = lambda callback_id, tdu: None  # type: ignore[method-assign]
        head = TensorHead(t.f32, (8192, 8192))
        composed = compose_call_request(
            [UInt32(node.instance_id), UInt16(node.index("sum"))], [LeaseRef(2, head)]
        )
        start = len(node.server_socket.sent)
        began = asyncio.get_running_loop().time()
        _, reply = node.client._send_composed_request(
            EpPacketRequest.INVOKE_FUNCTION, composed.value
        )
        await eventually(lambda: reads_sent(node.server_socket, start) == window, "the window")
        assert asyncio.get_running_loop().time() - began < 1
        for _ in range(10):
            await asyncio.sleep(0)
        assert reads_sent(node.server_socket, start) == window
        assert node.server.leases.admitted_argument_load == head.byte_length
        assert node.model.calls == 0
        assert not reply.done()
    finally:
        await node.close()


# ---- argument admission -------------------------------------------------------------------------


async def test_a_call_waits_while_the_others_loads_fill_the_argument_load_first_come_first_served() -> (
    None
):
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.server.maximum_argument_load = 24 * 1024
        release = gate(node.model)
        first = node.remote.sum(counting((64, 64)))  # 16 KiB, admitted, held by the gate
        await eventually(lambda: node.model.calls == 1, "the first call to run")
        second = node.remote.sum(counting((32, 64)))  # 8 KiB fits beside it
        await eventually(lambda: node.model.calls == 2, "the second call to run")
        third = node.remote.sum(counting((48, 64)))  # 12 KiB waits
        await asyncio.sleep(0.1)
        assert node.model.calls == 2

        release()
        assert await first == triangle(64 * 64)
        assert await second == triangle(32 * 64)
        assert await third == triangle(48 * 64)
        assert node.server.leases.admitted_argument_load == 0
    finally:
        await node.close()


async def test_a_call_that_waits_longer_than_the_stall_timeout_is_answered_timeout() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.server.maximum_argument_load = 24 * 1024
        node.server.lease_stall_timeout = 0.1
        release = gate(node.model)
        first = node.remote.sum(counting((64, 64)))
        await eventually(lambda: node.model.calls == 1, "the first call to run")
        error = await failure(node.remote.sum(counting((48, 64))))
        assert (error.type, error.code) == (ErrorType.MANAGEMENT, ExceptionCode.TIMEOUT)
        assert node.model.calls == 1
        release()
        assert await first == triangle(64 * 64)
        assert node.client.leases.owned_count == 0
    finally:
        await node.close()


async def test_the_process_bound_on_argument_loads_refuses_one_call_and_queues_across_connections() -> (
    None
):
    # WarehouseConfiguration.MaximumArgumentLoad (docs/tensor-arguments.md, "The process
    # bounds"): the warehouse's maximum_argument_load, over every connection of the warehouse.
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.warehouse.maximum_argument_load = 8 * 1024
        start = len(node.server_socket.sent)
        error = await failure(node.remote.sum(counting((64, 64))))
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
            (
                "The leased arguments of the call are 16384 bytes, above maximumArgumentLoad "
                "of this process (8192)."
            ),
        )
        assert reads_sent(node.server_socket, start) == 0

        # A call on a second connection waits for the first one's load, then runs.
        node.warehouse.maximum_argument_load = 24 * 1024
        other = EpConnection(registry=REGISTRY, inline_tensor_limit=1024)
        other_server = await node.serve(client=other)
        release = gate(node.model)
        first = node.remote.sum(counting((64, 64)))  # 16 KiB, admitted, held by the gate
        await eventually(lambda: node.model.calls == 1, "the first call to run")
        second = other.invoke(node.instance_id, node.index("sum"), counting((48, 64)))  # 12 KiB
        await eventually(
            lambda: other_server.leases.admitted_argument_load == 12 * 1024, "the second to wait"
        )
        await asyncio.sleep(0.05)
        assert node.model.calls == 1
        assert other_server.leases.process_argument_load == 16 * 1024
        release()
        assert await first == triangle(64 * 64)
        assert await second == triangle(48 * 64)
        await eventually(lambda: node.warehouse.argument_load == 0, "the process count")

        # One that waits longer than its connection's stall timeout is answered Timeout.
        other_server.lease_stall_timeout = 0.1
        release = gate(node.model)
        first = node.remote.sum(counting((64, 64)))
        await eventually(lambda: node.model.calls == 3, "the third call to run")
        error = await failure(other.invoke(node.instance_id, node.index("sum"), counting((48, 64))))
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.TIMEOUT,
            "The call waited 100 ms for 12288 bytes of argument load.",
        )
        assert other_server.leases.admitted_argument_load == 0
        release()
        assert await first == triangle(64 * 64)
    finally:
        await node.close()


async def test_lease_ended_from_the_node_for_an_argument_lease_answers_its_reads_and_the_call_goes_on() -> (
    None
):
    # docs/tensor-arguments.md, "Notification: LeaseEnded" (review-follow-ups.md, item 7): the
    # caller ends the lease; the read that waited behind its guard and a later one are answered
    # LeaseNotFound, which fails each read at the node with TransferFailed; the call completes.
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.model.server = node.server
        node.client.send_bound = 1024
        fake = Unsent(node.client)
        fake.unsent = 1000
        node.model.before_end = lambda: node.client.leases.waiting_reads == 1
        start = len(node.server_socket.sent)
        call = node.remote.end_own_lease(counting((64, 64)))
        await eventually(lambda: node.client.leases.owned_count == 0, "the caller to end the lease")
        fake.unsent = 0
        assert await call == 42.0
        ((first_code, first), (second_code, second)) = node.model.received[0]
        assert (first_code, second_code) == (ExceptionCode.TRANSFER_FAILED,) * 2
        # Each read was answered LeaseNotFound at the caller.
        assert first == second == "Lease 2 could not be read: Lease 2 is not held on this connection."
        # Both reads went to the caller, which answered them.
        assert reads_sent(node.server_socket, start) == 2
    finally:
        await node.close()


# ---- result leases at the node ------------------------------------------------------------------


async def test_a_result_past_the_leased_bytes_or_the_lease_count_is_execution_parser_limit() -> (
    None
):
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        node.server.maximum_leased_bytes = 20 * 1024
        kept = await node.remote.call_leased("make", 64, 64)  # 16 KiB
        error = await failure(node.remote.call_leased("make", 32, 64))
        assert (error.type, error.code) == (
            ErrorType.EXCEPTION,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
        assert node.model.calls == 2
        kept.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")

        node.server.maximum_leased_bytes = 0
        node.server.maximum_leases = 1
        one = await node.remote.call_leased("make", 64, 64)
        error = await failure(node.remote.call_leased("make", 64, 64))
        assert (error.type, error.code) == (
            ErrorType.EXCEPTION,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
        one.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
        assert isinstance(await node.remote.call_leased("make", 64, 64), TensorLease)
    finally:
        await node.close()


async def test_a_result_lease_nobody_reads_ends_at_the_idle_timeout_one_passed_back_lives() -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        node.server.lease_idle_timeout = 0.15
        client_start = len(node.client_socket.sent)
        forgotten = await node.remote.call_leased("make", 64, 64)
        passed = await node.remote.call_leased("make", 64, 64)
        server_start = len(node.server_socket.sent)
        for _ in range(8):
            await asyncio.sleep(0.06)
            assert await node.remote.sum(passed) == triangle(64 * 64)
        assert forgotten.is_ended
        assert forgotten.end_code == ExceptionCode.TIMEOUT
        assert actions_sent(node.server_socket, server_start, EpPacketMethod.NOTIFICATION) == [
            EpPacketNotification.LEASE_ENDED
        ]
        assert not passed.is_ended
        assert reads_sent(node.client_socket, client_start) == 0
        passed.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


# ---- stalls, give-ups and closes ----------------------------------------------------------------


async def test_a_caller_that_stops_answering_reads_is_answered_timeout_and_later_calls_proceed() -> (
    None
):
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.server.lease_stall_timeout = 0.15
        node.client.send_bound = 1024
        unsent = Unsent(node.client)
        unsent.unsent = 10_000  # the caller's guard holds every read reply
        error = await failure(node.remote.sum(counting((64, 64))))
        assert (error.type, error.code) == (ErrorType.MANAGEMENT, ExceptionCode.TIMEOUT)
        assert node.model.calls == 0
        unsent.unsent = 0
        assert await node.remote.sum(counting((64, 64))) == triangle(64 * 64)
        assert node.server.leases.outstanding_reads == 0
    finally:
        await node.close()


async def test_a_call_completes_over_a_slow_holder_socket_without_dropping_a_read_reply() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.client.send_bound = 4096  # half: 2 KiB
        node.server.tensor_chunk_size = 1024
        unsent = Unsent(node.client)
        unsent.unsent = 1500
        reply = node.remote.sum(counting((64, 64)))
        await eventually(lambda: node.client.leases.waiting_reads > 0, "a read to wait")
        unsent.unsent = 0
        assert await reply == triangle(64 * 64)
    finally:
        await node.close()


async def test_two_loads_in_opposite_directions_complete_over_slow_sockets_on_both_sides() -> None:
    node = await Node.start(
        client={"inline_tensor_limit": 1024}, server={"inline_tensor_limit": 1024}
    )
    try:
        for connection in (node.client, node.server):
            connection.send_bound = 4096
            connection.tensor_chunk_size = 1024
        client_socket, server_socket = Unsent(node.client), Unsent(node.server)
        # Both sockets report a backlog from the start: every read reply waits behind its guard.
        client_socket.unsent = server_socket.unsent = 1500
        loads = asyncio.gather(
            node.remote.sum(counting((64, 64))),  # the node loads from the client
            node.remote.make(64, 64),  # the client loads from the node
        )
        # Each side holds a read of the other's while it reads from the other.
        await eventually(
            lambda: node.client.leases.waiting_reads > 0 and node.server.leases.waiting_reads > 0,
            "both sides to hold a read at once",
        )

        async def flap() -> None:
            tick = 0
            while True:
                tick += 1
                client_socket.unsent = 1500 if tick % 2 == 0 else 0
                server_socket.unsent = 1500 if tick % 2 == 1 else 0
                await asyncio.sleep(0.015)

        flapping = asyncio.ensure_future(flap())
        try:
            argument_sum, result = await asyncio.wait_for(loads, 10)
        finally:
            flapping.cancel()
        assert argument_sum == triangle(64 * 64)
        assert total(result) == triangle(64 * 64)
        await eventually(lambda: node.server.leases.owned_count == 0, "the result's release")
        assert node.client.leases.owned_count == 0
    finally:
        await node.close()


async def test_the_function_does_not_run_when_the_caller_gives_up_while_the_node_loads() -> None:
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.client.send_bound = 1024
        unsent = Unsent(node.client)
        unsent.unsent = 10_000
        start = len(node.client_socket.sent)
        reply = node.remote.sum(counting((64, 64)))
        await eventually(lambda: node.client.leases.waiting_reads > 0, "the node to read")
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(reply, 0.01)  # gives up: the request future is cancelled
        assert EpPacketNotification.LEASE_ENDED in actions_sent(
            node.client_socket, start, EpPacketMethod.NOTIFICATION
        )
        assert node.client.leases.owned_count == 0
        unsent.unsent = 0
        await eventually(lambda: node.server.leases.held_count == 0, "the node to drop its handles")
        await asyncio.sleep(0.05)
        assert node.model.calls == 0
        assert node.server.leases.admitted_argument_load == 0
    finally:
        await node.close()


async def test_the_leases_of_a_leased_reply_to_a_call_the_caller_gave_up_are_released() -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        release = gate(node.model)
        start = len(node.server_socket.sent)
        reply = node.remote.make(64, 64)
        await eventually(lambda: node.model.calls == 1, "the call to run")
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(reply, 0.01)
        release()
        await eventually(
            lambda: (
                EpPacketReply.LEASED
                in actions_sent(node.server_socket, start, EpPacketMethod.REPLY)
            ),
            "the node to lease its result",
        )
        await eventually(lambda: node.server.leases.owned_count == 0, "the caller to release it")
        assert node.client.leases.held_count == 0
    finally:
        await node.close()


async def test_a_close_while_the_node_loads_an_argument_fails_the_call_and_empties_the_tables() -> (
    None
):
    node = await Node.start(client={"inline_tensor_limit": 1024})
    try:
        node.client.send_bound = 1024
        Unsent(node.client).unsent = 10_000
        reply = node.remote.sum(counting((64, 64)))
        await eventually(lambda: node.client.leases.waiting_reads > 0, "the node to read")
        node.client.close()
        error = await failure(reply)
        assert error.code == ExceptionCode.HOST_NOT_REACHABLE
        await eventually(
            lambda: node.server.leases.held_count == 0 and not node.server.is_connected,
            "the node's close",
        )
        assert node.client.leases.owned_count == 0
        assert node.server.leases.admitted_argument_load == 0
        assert node.model.calls == 0
    finally:
        await node.close()


async def test_a_close_while_the_caller_loads_a_result_fails_the_call_and_empties_the_tables() -> (
    None
):
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        node.server.send_bound = 1024
        Unsent(node.server).unsent = 10_000
        reply = node.remote.make(64, 64)
        await eventually(lambda: node.server.leases.waiting_reads > 0, "the caller to read")
        node.server.close()
        error = await failure(reply)
        assert error.code == ExceptionCode.TRANSFER_FAILED
        await eventually(lambda: not node.client.is_connected, "the caller's close")
        assert node.client.leases.held_count == 0
        await eventually(lambda: node.server.leases.owned_count == 0, "the node's table to empty")
    finally:
        await node.close()


async def test_a_handle_of_a_closed_session_fails_locally_and_its_release_sends_nothing() -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        handle = await node.remote.call_leased("make", 64, 64)
        assert handle.lease_id == 1
        node.server.close()
        await eventually(lambda: not node.client.is_connected, "the close")
        assert handle.is_dead

        # The same connection object connects again: the handle is of the session that closed,
        # and the node's new session leases its first result under the same id.
        node.server = await node.serve({"inline_tensor_limit": 1024})
        make = node.index("make")
        fresh = await node.client.invoke_leased(node.instance_id, make, 64, 64)
        assert isinstance(fresh, TensorLease)
        assert fresh.lease_id == handle.lease_id
        assert node.server.leases.owns_lease(1)

        start = len(node.client._socket.sent)  # type: ignore[union-attr]
        error = await failure(node.client.invoke(node.instance_id, node.index("sum"), handle))
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.TRANSFER_FAILED,
            "Lease 1 belongs to a session that has closed.",
        )
        handle.release()
        await asyncio.sleep(0.05)
        # Nothing reached the new session: lease 1 there is the new one, and still live.
        assert node.client._socket.sent[start:] == []  # type: ignore[union-attr]
        assert node.server.leases.owns_lease(1)
        assert not fresh.is_ended
        assert total(await asyncio.wait_for(fresh.load(), 5)) == triangle(64 * 64)
        fresh.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


async def test_a_result_that_resolves_after_the_caller_has_gone_leases_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        node.server.lease_idle_timeout = 0  # a lease left behind would never end
        registered: list[Any] = []
        original = node.server.leases.register_owned_leases

        def spy(sources: Any, *, call: Any = None, tensors: Any = None) -> Any:
            registered.append(sources)
            return original(sources, call=call, tensors=tensors)

        monkeypatch.setattr(node.server.leases, "register_owned_leases", spy)
        release = gate(node.model)
        reply = node.remote.make(64, 64)
        await eventually(lambda: node.model.calls == 1, "the call to run")
        node.client.close()
        error = await failure(reply)
        assert error.code == ExceptionCode.HOST_NOT_REACHABLE
        await eventually(lambda: not node.server.is_connected, "the node to see the close")

        release()
        await asyncio.sleep(0.05)
        assert registered == []
        assert node.server.leases.owned_count == 0
        assert node.server.leases.owned_result_bytes == 0
        # Nothing is registered on a table whose connection closed.
        with pytest.raises(AsyncException) as refused:
            original([counting((64, 64))])
        assert refused.value.code == ExceptionCode.TRANSFER_FAILED
    finally:
        await node.close()


async def test_every_load_in_flight_at_a_close_fails_and_no_queued_read_starts() -> None:
    node = await Node.start(
        client={"lease_read_window": 1, "tensor_chunk_size": 16},
        server={"inline_tensor_limit": 64},
    )
    try:
        node.server.send_bound = 1024
        a = await node.remote.call_leased("make", 8, 8)
        b = await node.remote.call_leased("make", 8, 8)
        Unsent(node.server).unsent = 10_000  # the node's guard holds every read
        start = len(node.client_socket.sent)
        load_a, load_b = a.load(), b.load()
        await eventually(lambda: node.server.leases.waiting_reads > 0, "the first read to wait")
        assert reads_sent(node.client_socket, start) == 1
        node.client.close()
        for load in (load_a, load_b):
            error = await failure(load)
            assert (error.code, error.message) == (
                ExceptionCode.TRANSFER_FAILED,
                "Connection closed.",
            )
        assert reads_sent(node.client_socket, start) == 1
        assert node.client.leases.outstanding_reads == 0
    finally:
        await node.close()


async def test_a_handle_of_this_session_sent_with_one_of_another_connection_lives_until_the_call_ends() -> (
    None
):
    node = await Node.start(server={"inline_tensor_limit": 1024})
    try:
        other = EpConnection(registry=REGISTRY)
        await node.serve({"inline_tensor_limit": 1024}, client=other)
        foreign = await other.invoke_leased(node.instance_id, node.index("make"), 32, 64)
        own = await node.remote.call_leased("make", 16, 64)
        owned = node.server.leases.owned_count

        # The foreign handle is loaded before the call is composed; the release waits for it.
        reply = node.client.invoke(
            node.instance_id, node.index("three"), foreign, own, counting((4,))
        )
        own.release()
        assert not own.is_released
        expected = triangle(32 * 64) + 1000 * triangle(16 * 64) + 1_000_000 * 6
        assert await reply == expected
        assert own.is_released
        await eventually(
            lambda: node.server.leases.owned_count == owned - 1, "the release after the call"
        )
        foreign.release()
    finally:
        await node.close()


# ---- argument payloads --------------------------------------------------------------------------


async def test_width_wrapped_keys_and_a_typed_map_are_the_indexed_form() -> None:
    node = await Node.start()
    try:
        small = counting((4,))
        expected = 6 + 1000 * 6 + 1_000_000 * 6
        three = node.index("three")
        wrapped = {UInt8(0): small, UInt8(1): small, UInt8(2): small}
        assert await node.client.invoke_with(node.instance_id, three, wrapped) == expected
        typed = TypedMap(t.u8, t.dynamic, {0: small, 1: small, 2: small})
        assert await node.client.invoke_with(node.instance_id, three, typed) == expected
    finally:
        await node.close()


async def test_an_argument_index_that_is_not_0_to_255_fails_locally_as_an_argument_error() -> None:
    node = await Node.start()
    try:
        start = len(node.client_socket.sent)
        error = await failure(
            node.client.invoke_with(node.instance_id, node.index("sum"), {256: counting((4,))})
        )
        assert (error.type, error.code, error.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            "An argument index is 0 to 255; 256 is not one.",
        )
        assert node.client_socket.sent[start:] == []
        assert node.model.calls == 0
    finally:
        await node.close()


# ---- events -------------------------------------------------------------------------------------


async def test_a_connection_whose_limits_refuse_an_events_argument_is_skipped_the_others_get_it() -> (
    None
):
    node = await Node.start()
    try:
        other = EpConnection(parser=ParserConfiguration(maximum_allocation_size=1024))
        refused_end = await node.serve(client=other)
        refused_remote = await other.get("sys/model")
        received: list[Any] = []
        refused_received: list[Any] = []
        await node.remote.on_event("ticks", received.append)
        await refused_remote.on_event("ticks", refused_received.append)
        refusals: list[tuple[int, int, BaseException]] = []
        refused_end.on_event_refused = lambda *refusal: refusals.append(refusal)

        node.model.ticks.emit(counting((32, 32)))  # 4 KiB, above the 1 KiB of one subscriber
        await eventually(lambda: len(received) == 1, "the event")
        await asyncio.sleep(0.05)
        assert refused_received == []
        assert len(refusals) == 1
        assert refusals[0][:2] == (node.instance_id, node.remote.typedef.find_event("ticks").index)  # type: ignore[union-attr]
        assert (refused_end.refused_events, refused_end.sent_events) == (1, 0)
        assert other.is_connected

        # A small one reaches both.
        node.model.ticks.emit(counting((4,)))
        await eventually(lambda: len(received) == 2 and len(refused_received) == 1, "the small one")
        assert (refused_end.refused_events, refused_end.sent_events) == (1, 1)
    finally:
        await node.close()


# ---- a reply that names leases wrongly ----------------------------------------------------------


async def test_a_leased_reply_to_a_request_that_is_not_a_call_is_a_parse_error_and_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = await Node.start()
    try:
        monkeypatch.setattr(node.server, "_process_request", lambda *args: None)
        start = len(node.client_socket.sent)
        request = node.client.send_request(
            EpPacketRequest.GET_LEASE_REGION, UInt32(9), resolve_resources=False
        )
        await eventually(lambda: len(node.client_socket.sent) > start, "the request")
        callback_id = callback_of(node.client_socket.sent[start])
        leased = compose_leased_reply(LeaseRef(1, TensorHead(t.f32, (2, 3))), sender_parity=1)
        node.server_socket.send(
            EpPacket.compose_reply(EpPacketReply.LEASED, callback_id, leased.value)
        )
        error = await failure(asyncio.wait_for(request, 5))
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSE_ERROR,
            "A Leased reply answers a call of a function that does not stream.",
        )
        # Its lease is released: a LeaseEnded naming it, and nothing held.
        await eventually(
            lambda: (
                EpPacketNotification.LEASE_ENDED
                in actions_sent(node.client_socket, start, EpPacketMethod.NOTIFICATION)
            ),
            "the release",
        )
        assert node.client.leases.held_count == 0
        assert node.client.is_connected
    finally:
        await node.close()


async def test_a_return_to_owner_of_an_id_the_node_does_not_hold_is_transfer_failed() -> None:
    node = await Node.start()
    try:
        # An id of the node's parity: a lease of its own, coming back.
        reply = node.client.invoke(
            node.instance_id, node.index("sum"), LeaseRef(3, TensorHead(t.f32, (2,)))
        )
        error = await failure(reply)
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.TRANSFER_FAILED,
            LeaseErrors.lease_not_found(3),
        )
        assert node.model.calls == 0
    finally:
        await node.close()


# ---- the fixture's leaseScripts, replayed against live connections ------------------------------


class Probe(Resource):
    def __init__(self) -> None:
        self.calls = 0

    @function(t.f64, [t.tensor(t.f32)])
    def take(self, x: Tensor) -> float:
        self.calls += 1
        tensor = as_tensor(x)
        assert tensor is not None
        return float(tensor.shape[0])


def owner_tensor(shape: list[int]) -> Tensor:
    """A float tensor of ``shape`` whose element ``i`` is ``i + 0.5``, as the owner's leases of the
    scripts."""
    length = 1
    for size in shape:
        length *= size
    return Tensor(t.f32, tuple(shape), array("f", (i + 0.5 for i in range(length))).tobytes())


def owner_value(lease: dict[str, Any]) -> Tensor | RaggedTensor:
    """What the owner leases in a script: a float tensor of the lease's shape, or for a lease
    with offsets the ragged value of that shape whose values tensor is such a tensor
    (docs/tensor-ragged.md, "Leases")."""
    if "offsets" not in lease:
        return owner_tensor(lease["shape"])
    shape = lease["shape"]
    last = max(i for i, size in enumerate(shape) if size == RAGGED)
    values = owner_tensor([lease["offsets"][-1][-1], *shape[last + 1 :]])
    return RaggedTensor(t.f32, shape, lease["offsets"], values)


def callback_of(data: bytes) -> int:
    packet = EpPacket()
    packet.parse(data)
    return packet.callback_id


def expect_reply(connection: EpConnection, callback_id: int) -> asyncio.Future[Any]:
    """A reply ``connection`` waits for under ``callback_id``, as if it had sent the request."""
    future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    connection._requests[callback_id] = _Pending(future, resolve=False)
    return future


@pytest.mark.parametrize(
    "script", [pytest.param(entry, id=entry["name"]) for entry in FIXTURE["leaseScripts"]]
)
async def test_lease_scripts_live(script: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Each script's packets from the peer, written to the socket as they are, with the peer
    inert to requests so that only the script answers. An owner and a node are the side that
    accepted the connection (odd ids), a caller the side that opened it (even ids). A node
    script calls function 0 of resource 7 with callback 5; a caller script makes that call
    itself, with its tensor leased."""
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    probe = Probe()
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/probe", probe)
    await warehouse.open()
    by_id = warehouse.get_by_id
    monkeypatch.setattr(
        warehouse,
        "get_by_id",
        lambda instance_id: probe if instance_id == 7 else by_id(instance_id),
    )
    client = EpConnection(parser=ParserConfiguration())
    server = EpConnection(warehouse=warehouse, parser=ParserConfiguration())
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    try:
        own, peer = (client, server) if script["opened"] else (server, client)
        own_socket, peer_socket = (a, b) if script["opened"] else (b, a)
        monkeypatch.setattr(peer, "_process_request", lambda *args: None)

        limits = script["limits"]
        if limits["maximumAllocationSize"] > 0:
            own.parser.maximum_allocation_size = limits["maximumAllocationSize"]
        if limits["maximumPacketSize"] > 0:
            own.parser.maximum_packet_size = limits["maximumPacketSize"]
        for lease in script["leases"]:
            assert lease["dtype"] == "float32"
            own.leases._next_id = lease["leaseId"]
            assert own.leases.register_owned_lease(owner_value(lease)) == lease["leaseId"]

        sent = len(own_socket.sent)
        expected = script["expect"]
        peer_requests = [
            step
            for step in script["steps"]
            if step["from"] == "peer"
            and bytes.fromhex(step["packet"])[0] >> 6 == EpPacketMethod.REQUEST
        ]
        reply = None
        if expected["kind"] == "error" and expected["on"] == "reply":
            reply = expect_reply(peer, callback_of(bytes.fromhex(peer_requests[-1]["packet"])))
        call: asyncio.Future[Any] | None = None
        argument: Tensor | None = None
        if script["side"] == "node":
            # The call is answered under callback 5; the node's first read uses callback 1.
            call = expect_reply(peer, 5)
            own._callback_counter = 0

        compared = 0
        for i, step in enumerate(script["steps"]):
            if step["from"] == "self":
                if script["side"] == "caller" and i == 0:
                    own._callback_counter = 4
                    own.inline_tensor_limit = 1
                    argument = Tensor(t.f32, (2, 3), bytes(24))
                    call = own.invoke(7, 0, argument)
                index = sent + compared
                await eventually(lambda: len(own_socket.sent) > index, f"step {i}")  # noqa: B023
                assert own_socket.sent[sent + compared].hex() == step["packet"]
                compared += 1
            else:
                peer_socket.send(bytes.fromhex(step["packet"]))
                await asyncio.sleep(0.02)

        kind = expected["kind"]
        if kind == "error":
            pending = reply if expected["on"] == "reply" else call
            assert pending is not None
            error = await failure(asyncio.wait_for(pending, 5))
            assert error.type == (
                ErrorType.MANAGEMENT
                if expected["errorType"] == "Management"
                else ErrorType.EXCEPTION
            )
            assert error.code == expected["code"]
            if expected["message"] is not None:
                assert error.message == expected["message"]
            if script["side"] == "node":
                assert probe.calls == 0
        elif kind == "reply":
            await eventually(lambda: len(own_socket.sent) > sent + compared, "the reply")
            assert own_socket.sent[sent + compared].hex() == expected["packet"]
        elif kind == "ownTensor":
            assert call is not None
            assert await asyncio.wait_for(call, 5) is argument
            assert own.leases.owned_count == 0
        else:
            assert kind == "ignored"
            await asyncio.sleep(0.05)
            assert len(own_socket.sent) == sent + compared
            assert own.is_connected
            assert own.leases.owned_count == len(script["leases"])
    finally:
        client.close()
        await asyncio.wait_for(client.wait_closed(), 2)
        await warehouse.close()


# ---- the fixture's leaseChoices, replayed against live connections ------------------------------


def live_choices() -> list[Any]:
    """The entries a live call can replay: a call's arguments are the only tensors of its
    message, so an entry with tensors already inline elsewhere is the composer's alone (as in
    esiur-ts, whose live path counts none); and one of gigabytes is the composer's too."""
    return [
        pytest.param(entry, id=entry["name"])
        for entry in FIXTURE["leaseChoices"]
        if entry["limits"]["alreadyInline"] == 0 and sum(entry["byteLengths"]) <= 64 * MIB
    ]


def ragged_of_sizes(element_bytes: int, offset_bytes: int) -> RaggedTensor:
    """A ``Ragged<UInt8>[rows,~]`` value of ``element_bytes`` elements whose offsets take
    ``offset_bytes``: the elements in the last row."""
    rows = offset_bytes // 4 - 1
    offsets = [0] * rows + [element_bytes]
    return RaggedTensor(t.u8, (rows, RAGGED), [offsets], Tensor(t.u8, (element_bytes,), bytes(element_bytes)))


@pytest.mark.parametrize("entry", live_choices())
async def test_lease_choices_live(entry: dict[str, Any]) -> None:
    limits = entry["limits"]
    lengths: list[int] = entry["byteLengths"]
    # The peer's limits are the node's, advertised at the handshake.
    parser = ParserConfiguration()
    parser.maximum_allocation_size = limits["maximumAllocationSize"]  # 0: no bound
    parser.maximum_packet_size = limits["maximumPacketSize"]
    client = EpConnection(inline_tensor_limit=limits["inlineTensorLimit"])
    server = EpConnection(parser=parser)
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    try:
        # No node behind the call: what is sent is what is compared.
        server._process_request = lambda *args: None  # type: ignore[method-assign]
        offsets: list[int] = entry.get("offsetBytes") or [0] * len(lengths)
        tensors = [
            ragged_of_sizes(length, offset_bytes)
            if offset_bytes
            else Tensor(t.u8, (length,), bytes(length))
            for length, offset_bytes in zip(lengths, offsets, strict=True)
        ]
        start = len(a.sent)
        if entry.get("refused"):
            # Sender rule 6 (docs/tensor-ragged.md, "Leases"): nothing is sent, and the caller
            # fails locally with Management ParserLimitExceeded.
            with pytest.raises(AsyncException) as refused:
                await asyncio.wait_for(client.invoke(7, 0, *tensors), 2)
            assert refused.value.type == ErrorType.MANAGEMENT
            assert refused.value.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
            assert not calls_sent(a, start)
            return
        answer = client.invoke(7, 0, *tensors)
        await eventually(lambda: bool(calls_sent(a, start)), "the call")
        (call,) = calls_sent(a, start)
        read = read_call_request(call, 5, 2, sender_parity=0)
        leased = {lease.position.argument for lease in read.leases}
        assert [index in leased for index in range(len(lengths))] == entry["leased"]
    finally:
        client.close()
        await asyncio.wait_for(client.wait_closed(), 2)
    # Nobody answers the call: the close fails it, and its failure is retrieved here.
    with pytest.raises(AsyncException) as closed:
        await asyncio.wait_for(answer, 2)
    assert closed.value.code == ExceptionCode.HOST_NOT_REACHABLE
