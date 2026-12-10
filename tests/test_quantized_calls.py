"""Quantized tensors between two Python peers in memory (esiur-dotnet
``docs/tensor-quantized.md``), layer 2: FP8 tensors and the well-known ``Esiur.QuantizedTensor``
as properties, arguments, results and events, the record with its ``Values`` leased in both lease
positions (docs/tensor-arguments.md), and its validation at the member boundary on send and on
receipt, with every outcome the fixture's ``quantizedRejects`` names.

The client has no registry and no warehouse of its own: the record is a well-known definition,
which needs neither.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    QuantizedTensor,
    QuantizedTensorError,
    Tensor,
    TensorDeclarationError,
    as_tensor,
    compose,
    float8_e4m3_value,
    parse,
    t,
)
from esiur.net import EpConnection, EpResource, TensorLease
from esiur.net.packets import EpPacket, EpPacketMethod, EpPacketRequest
from esiur.resource import Event, MemoryStore, Property, Resource, Warehouse, function
from esiur.security import AllowAll

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "tensor-v1.json").read_text(encoding="utf-8")
)

# ---- values -------------------------------------------------------------------------------------


def f32(shape: tuple[int, ...], values: list[float]) -> Tensor:
    return Tensor.from_values(t.f32, shape, values)


def bits(element: Any, shape: tuple[int, ...], data: list[int]) -> Tensor:
    """A tensor of 1-byte elements given as their bit patterns."""
    return Tensor(element, shape, bytes(byte & 0xFF for byte in data))


def bytes_of(value: Any) -> list[int]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return list(tensor.to_bytes())


def floats_of(value: Any) -> list[float]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return [float(item) for item in tensor.values()]


#: 1, NaN, -0, the largest finite value and the smallest subnormal.
E4M3_VALUES = [0x38, 0x7F, 0x80, 0x7E, 0x01]
E5M2_VALUES = [0x3C, 0x7E, 0x80, 0x7B, 0x01]


def negated(values: list[int]) -> list[int]:
    """The same with the sign changed: what ``negate`` gives back."""
    return [byte ^ 0x80 for byte in values]


def fp8_record(element: Any, values: list[int]) -> QuantizedTensor:
    return QuantizedTensor(Scale=f32((), [0.5]), Values=bits(element, (len(values),), values))


def per_channel(rows: int, columns: int) -> QuantizedTensor:
    """Per-channel ``Int8`` values of shape ``[rows, columns]`` on axis 0, scale 1/(row+1)."""
    values = [(i % 251) - 125 for i in range(rows * columns)]
    return QuantizedTensor(
        Blocks=[1, 0],
        Scale=f32((rows,), [1 / (row + 1) for row in range(rows)]),
        Values=bits(t.i8, (rows, columns), values),
    )


#: A record that breaks rule 2: a width without a packing.
BROKEN = "QuantizedTensor `Width` must be 0 without a packing, not 3."


def broken(values: Tensor | None = None) -> QuantizedTensor:
    return QuantizedTensor(
        Scale=f32((), [1]), Values=values if values is not None else bits(t.i8, (3,), [1, 2, 3]),
        Width=3,
    )


def unchecked(record: QuantizedTensor) -> QuantizedTensor:
    """A record changed in place after it passed, as a record kept by reference can be: its own
    side no longer checks it, and it is sent as it is (docs/tensor-quantized.md,
    "Validation")."""
    record.validate = lambda: None  # type: ignore[method-assign]
    return record


# ---- the node -----------------------------------------------------------------------------------


class Quantizer(Resource):
    activations = Property(
        t.tensor(t.f8e4m3), default_factory=lambda: bits(t.f8e4m3, (2, 2), [0x38, 0xC0, 0x30, 0x7E])
    )
    gradients = Property(
        t.tensor(t.f8e5m2), default_factory=lambda: bits(t.f8e5m2, (3,), [0x3C, 0x7C, 0x7E])
    )
    weights = Property(
        t.nullable(t.quantized_tensor),
        default_factory=lambda: fp8_record(t.f8e4m3, E4M3_VALUES),
    )
    updates = Event(t.nullable(t.quantized_tensor), auto_delivered=True)

    def __init__(self) -> None:
        self.received: list[Any] = []
        #: What ``make`` and ``nested`` give, set by a test.
        self.result: Any = None
        #: ``make`` waits for it while set.
        self.gate: asyncio.Event | None = None

    @function(t.quantized_tensor, [t.quantized_tensor])
    def negate(self, record: QuantizedTensor) -> QuantizedTensor:
        """Every FP8 value with its sign changed, which is exact, and the scale doubled."""
        self.received.append(record)
        values = as_tensor(record.Values)
        scale = as_tensor(record.Scale)
        assert values is not None and scale is not None
        fp8 = values.element in (t.f8e4m3.identifier, t.f8e5m2.identifier)
        return QuantizedTensor(
            Blocks=record.Blocks,
            Packing=record.Packing,
            Scale=Tensor.from_values(t.f32, scale.shape, [2 * v for v in scale.values()]),
            Values=(
                Tensor(values.element, values.shape, bytes(b ^ 0x80 for b in values.to_bytes()))
                if fp8
                else values
            ),
            Width=record.Width,
            ZeroPoint=record.ZeroPoint,
        )

    @function(t.quantized_tensor)
    async def make(self) -> Any:
        if self.gate is not None:
            await self.gate.wait()
        return self.result

    @function(t.dynamic)
    def nested(self) -> Any:
        return [self.result]


class Node:
    """A node serving one :class:`Quantizer`, and a client with no registry and no warehouse
    connected to it in memory."""

    warehouse: Warehouse
    quantizer: Quantizer
    client: EpConnection
    server: EpConnection
    client_socket: MemorySocket
    server_socket: MemorySocket
    remote: EpResource

    @classmethod
    async def start(
        cls,
        *,
        server_inline: int = 0,
        client_inline: int = 0,
        client: dict[str, Any] | None = None,
        weights: QuantizedTensor | None = None,
        attach: bool = True,
    ) -> Node:
        self = cls()
        self.warehouse = Warehouse()
        self.warehouse.register_permissions(AllowAll())
        await self.warehouse.put("sys", MemoryStore())
        self.quantizer = Quantizer()
        if weights is not None:
            # Set before it is checked: a record kept by reference and changed in place.
            self.quantizer.__dict__["weights"] = weights
        await self.warehouse.put("sys/quantizer", self.quantizer)
        await self.warehouse.open()
        self.client = EpConnection(inline_tensor_limit=client_inline, **(client or {}))
        self.server = EpConnection(warehouse=self.warehouse, inline_tensor_limit=server_inline)
        a, b = MemorySocket.pair()
        self.server.start_responder_handshake()
        self.server.assign(b)
        self.client.start_initiator_handshake("example.test")
        self.client.assign(a)
        await self.client.when_ready()
        self.client_socket, self.server_socket = a, b
        if attach:
            self.remote = await self.client.attach(self.id)
        return self

    @property
    def id(self) -> int:
        assert self.quantizer.instance is not None
        return self.quantizer.instance.id

    def fn(self, name: str) -> int:
        assert self.quantizer.instance is not None
        functions = self.quantizer.instance.type.functions
        return next(i for i, function in enumerate(functions) if function.name == name)

    def prop(self, name: str) -> int:
        assert self.quantizer.instance is not None
        properties = self.quantizer.instance.type.properties
        return next(i for i, property_ in enumerate(properties) if property_.name == name)

    async def close(self) -> None:
        self.client.close()
        if self.client._socket is not None:
            await asyncio.wait_for(self.client.wait_closed(), 2)
        await self.warehouse.close()


async def eventually(condition: Callable[[], bool], what: str = "the condition") -> None:
    deadline = asyncio.get_running_loop().time() + 10
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.005)


async def failure(awaitable: Any) -> AsyncException:
    with pytest.raises(AsyncException) as error:
        await awaitable
    return error.value


def refusal(error: AsyncException) -> tuple[ErrorType, int, str]:
    return error.type, error.code, error.message


def refused(message: str) -> tuple[ErrorType, int, str]:
    return ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION, message


def answered_by_the_node(error: AsyncException) -> bool:
    """Whether the error is the node's answer, not the caller's own refusal of a reply it
    received: a reply the caller refuses fails with the ``QuantizedTensorError`` as its cause."""
    return error.__cause__ is None


def requests_sent(socket: MemorySocket, start: int = 0) -> list[int]:
    """The request codes a side sent since ``start``."""
    actions = []
    for data in socket.sent[start:]:
        packet = EpPacket()
        if packet.parse(data) == len(data) and packet.method == EpPacketMethod.REQUEST:
            actions.append(packet.action)
    return actions


def reads_sent(socket: MemorySocket, start: int = 0) -> int:
    return requests_sent(socket, start).count(EpPacketRequest.GET_LEASE_REGION)


# ---- properties ---------------------------------------------------------------------------------


async def test_an_fp8_tensor_property_and_a_quantized_tensor_property_are_read_by_the_client() -> (
    None
):
    node = await Node.start()
    try:
        assert node.client.registry is None and node.client.warehouse is None
        activations = as_tensor(node.remote.activations)
        assert activations is not None
        assert (activations.element, activations.shape) == (t.f8e4m3.identifier, (2, 2))
        assert bytes_of(activations) == [0x38, 0xC0, 0x30, 0x7E]
        gradients = as_tensor(node.remote.gradients)
        assert gradients is not None and gradients.element == t.f8e5m2.identifier
        assert bytes_of(gradients) == [0x3C, 0x7C, 0x7E]

        weights = node.remote.weights
        assert isinstance(weights, QuantizedTensor)
        assert weights.Blocks is None
        assert as_tensor(weights.Values).element == t.f8e4m3.identifier  # type: ignore[union-attr]
        assert bytes_of(weights.Values) == E4M3_VALUES
        assert floats_of(weights.Scale) == [0.5]
        # The resource's own type is the one definition asked for: the record is built in.
        assert requests_sent(node.client_socket).count(EpPacketRequest.TYPEDEF_BY_ID) == 1

        # A modification of each travels whole.
        changes: list[Any] = []
        node.remote.on_property("weights", changes.append)
        node.quantizer.weights = per_channel(2, 3)
        node.quantizer.activations = bits(t.f8e4m3, (1,), [0xFF])
        await eventually(
            lambda: len(changes) == 1 and len(bytes_of(node.remote.activations)) == 1,
            "the modifications",
        )
        assert isinstance(node.remote.weights, QuantizedTensor)
        assert [b - 256 if b > 127 else b for b in bytes_of(node.remote.weights.Values)] == [
            -125, -124, -123, -122, -121, -120,
        ]
        assert bytes_of(node.remote.activations) == [0xFF]
    finally:
        await node.close()


async def test_a_quantized_tensor_property_holds_no_tensor_to_take_a_region_of() -> None:
    node = await Node.start()
    try:
        instance = node.quantizer.instance
        assert instance is not None
        with pytest.raises(ValueError, match=r"^Property `weights` holds no tensor to take a region of\.$"):
            instance.modified_region("weights", (0,), (1,))
    finally:
        await node.close()


async def test_a_quantized_tensor_property_the_peers_limits_refuse_is_never_a_head(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Its tensors are not head candidates: the record travels as any large non-tensor value does,
    # and a modification the client's allocation limit refuses is not sent to it.
    node = await Node.start(client={"parser": _allocation(64 * 1024)})
    try:
        before = node.remote.weights
        start = len(node.server_socket.sent)
        with caplog.at_level(logging.ERROR, logger="esiur.net"):
            node.quantizer.weights = per_channel(512, 512)  # 256 KiB of values
            node.quantizer.activations = bits(t.f8e4m3, (1,), [0x01])
            await eventually(
                lambda: len(bytes_of(node.remote.activations)) == 1, "the next modification"
            )
        assert node.remote.weights is before
        assert node.remote.get_tensor_head("weights") is None
        assert sum(len(data) for data in node.server_socket.sent[start:]) < 4096
        assert "could not send a notification" in caplog.text
    finally:
        await node.close()


def _allocation(limit: int) -> Any:
    from esiur.net import ParserConfiguration

    configuration = ParserConfiguration()
    configuration.maximum_allocation_size = limit
    return configuration


# ---- a function that takes and returns a QuantizedTensor ----------------------------------------


@pytest.mark.parametrize(
    ("element", "values"),
    [(t.f8e4m3, E4M3_VALUES), (t.f8e5m2, E5M2_VALUES)],
    ids=["Float8E4M3", "Float8E5M2"],
)
async def test_negates_fp8_values_and_doubles_the_scale_nan_and_minus_0_included(
    element: Any, values: list[int]
) -> None:
    node = await Node.start()
    try:
        result = await node.remote.negate(fp8_record(element, values))
        assert isinstance(result, QuantizedTensor)
        assert as_tensor(result.Values).element == element.identifier  # type: ignore[union-attr]
        assert bytes_of(result.Values) == negated(values)
        assert floats_of(result.Scale) == [1.0]
        assert result.Blocks is None and result.ZeroPoint is None
        # The node received the bits as they were sent.
        assert bytes_of(node.quantizer.received[0].Values) == values
        if element is t.f8e4m3:
            real = [float(v) for v in result.dequantize()]
            assert real[0] == -1
            assert math.isnan(real[1])
            assert real[2] == 0 and math.copysign(1, real[2]) == 1
            assert real[3] == -448
            assert real[4] == -float8_e4m3_value(0x01)
    finally:
        await node.close()


async def test_per_channel_int8_values_above_the_inline_limit_are_leased_both_ways() -> None:
    node = await Node.start(server_inline=1024, client_inline=1024)
    try:
        record = per_channel(64, 64)  # 4 KiB of values
        result = await node.remote.negate(record)
        # Position 6, read by the node; position 8, read by the caller.
        assert reads_sent(node.server_socket) > 0
        assert reads_sent(node.client_socket) > 0
        assert result.Blocks == [1, 0]
        assert as_tensor(result.Values).element == t.i8.identifier  # type: ignore[union-attr]
        assert bytes_of(result.Values) == bytes_of(record.Values)
        assert floats_of(result.Scale) == [
            float(Tensor.from_values(t.f32, (), [2 * v]).values()[0])
            for v in floats_of(record.Scale)
        ]
        await eventually(
            lambda: node.server.leases.owned_count == 0 and node.client.leases.owned_count == 0,
            "the releases",
        )
    finally:
        await node.close()


async def test_the_handle_api_gives_a_tensor_lease_in_a_leased_field_which_from_leased_loads() -> (
    None
):
    node = await Node.start(server_inline=1024)
    try:
        record = per_channel(64, 64)
        leased = await node.client.invoke_leased(node.id, node.fn("negate"), record)
        assert isinstance(leased, QuantizedTensor)
        assert isinstance(leased.Values, TensorLease)
        assert as_tensor(leased.Scale) is not None
        assert reads_sent(node.client_socket) == 0

        whole = await QuantizedTensor.from_leased(leased)
        assert bytes_of(whole.Values) == bytes_of(record.Values)
        assert whole.Scale is leased.Scale
        assert reads_sent(node.client_socket) > 0
        leased.Values.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


async def test_a_record_holding_a_handle_is_checked_from_its_head_and_returned_to_its_owner() -> (
    None
):
    # K's sender rule 4: a handle of this session goes back to its owner, unread; the record is
    # checked on send from the handle's head (docs/tensor-quantized.md, "Validation").
    node = await Node.start(server_inline=1024)
    try:
        record = per_channel(64, 64)
        leased = await node.client.invoke_leased(node.id, node.fn("negate"), record)
        assert isinstance(leased.Values, TensorLease)

        leased.Width = 3
        with pytest.raises(QuantizedTensorError, match=f"^{_escaped(BROKEN)}$"):
            node.remote.negate(leased)
        leased.Width = 0
        start = len(node.server_socket.sent)
        result = await node.remote.negate(leased)
        assert bytes_of(result.Values) == bytes_of(record.Values)
        # Returned to its owner: the node read none of it.
        assert reads_sent(node.server_socket, start) == 0
        leased.Values.release()
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
    finally:
        await node.close()


async def test_a_record_is_composed_and_leased_by_a_client_with_no_registry() -> None:
    node = await Node.start(server_inline=1024, client_inline=1024, attach=False)
    try:
        assert node.client.registry is None
        record = per_channel(64, 64)
        result = await node.client.invoke(node.id, node.fn("negate"), record)
        assert reads_sent(node.server_socket) > 0
        assert isinstance(result, QuantizedTensor)
        assert bytes_of(result.Values) == bytes_of(record.Values)

        leased = await node.client.invoke_leased(node.id, node.fn("negate"), record)
        assert isinstance(leased.Values, TensorLease)
        whole = await QuantizedTensor.from_leased(leased)
        assert as_tensor(whole.Values).shape == (64, 64)  # type: ignore[union-attr]
        leased.Values.release()
        assert EpPacketRequest.TYPEDEF_BY_ID not in requests_sent(node.client_socket)
    finally:
        await node.close()


# ---- validation on send -------------------------------------------------------------------------


async def test_an_argument_is_refused_before_anything_is_sent() -> None:
    node = await Node.start()
    try:
        start = len(node.client_socket.sent)
        with pytest.raises(QuantizedTensorError, match=f"^{_escaped(BROKEN)}$"):
            node.remote.negate(broken())
        # A call through the connection fails locally.
        error = await failure(node.client.invoke(node.id, node.fn("negate"), broken()))
        assert refusal(error) == refused(BROKEN)
        assert isinstance(error.__cause__, QuantizedTensorError)
        await asyncio.sleep(0.02)
        assert requests_sent(node.client_socket, start) == []
        assert node.quantizer.received == []
    finally:
        await node.close()


async def test_a_property_value_and_a_proxys_write_are_refused_before_they_are_stored_or_sent() -> (
    None
):
    node = await Node.start()
    try:
        before = node.quantizer.weights
        changes: list[Any] = []
        assert node.quantizer.instance is not None
        node.quantizer.instance.add_property_listener(changes.append)
        with pytest.raises(QuantizedTensorError, match=f"^{_escaped(BROKEN)}$"):
            node.quantizer.weights = broken()
        assert node.quantizer.weights is before
        # Nor through the instance, as .NET's Instance.EmitModification.
        with pytest.raises(QuantizedTensorError, match=f"^{_escaped(BROKEN)}$"):
            node.quantizer.instance.modified(Quantizer.weights, broken())
        assert changes == []

        start = len(node.client_socket.sent)
        with pytest.raises(QuantizedTensorError, match=f"^{_escaped(BROKEN)}$"):
            await node.remote.set("weights", broken())
        assert EpPacketRequest.SET_PROPERTY not in requests_sent(node.client_socket, start)
        assert node.quantizer.weights is before
    finally:
        await node.close()


async def test_an_event_is_refused_before_it_is_sent() -> None:
    node = await Node.start()
    try:
        occurrences: list[Any] = []
        await node.remote.on_event("updates", occurrences.append)
        with pytest.raises(QuantizedTensorError, match=f"^{_escaped(BROKEN)}$"):
            node.quantizer.updates.emit(broken())
        # Nor through the instance, as .NET's Instance.EmitEventByIndex.
        assert node.quantizer.instance is not None
        start = len(node.server_socket.sent)
        with pytest.raises(QuantizedTensorError, match=f"^{_escaped(BROKEN)}$"):
            node.quantizer.instance.event_occurred(Quantizer.updates, broken())
        await asyncio.sleep(0.02)
        assert node.server_socket.sent[start:] == []
        assert occurrences == []
        node.quantizer.updates.emit(per_channel(2, 3))
        await eventually(lambda: len(occurrences) == 1, "the event")
        assert isinstance(occurrences[0], QuantizedTensor)
    finally:
        await node.close()


async def test_a_return_value_that_breaks_the_rules_is_answered_execution_runtime_exception() -> (
    None
):
    node = await Node.start()
    try:
        node.quantizer.result = broken()
        start = len(node.server_socket.sent)
        error = await failure(node.remote.make())
        assert refusal(error) == refused(BROKEN)
        # The node refused it and answered an error: nothing it sent holds the record.
        assert answered_by_the_node(error)
        reference = bytes.fromhex("4601ffffffffffffff")
        assert not any(reference in data for data in node.server_socket.sent[start:])
    finally:
        await node.close()


async def test_only_a_top_level_record_is_checked_one_in_a_list_travels() -> None:
    node = await Node.start()
    try:
        node.quantizer.result = broken()
        nested = await node.remote.nested()
        assert len(nested) == 1
        assert isinstance(nested[0], QuantizedTensor)
        assert nested[0].Width == 3
    finally:
        await node.close()


# ---- validation on receipt ----------------------------------------------------------------------


async def test_each_record_of_quantized_rejects_is_refused_with_its_message_at_every_boundary() -> (
    None
):
    records = [entry for entry in FIXTURE["quantizedRejects"] if entry["kind"] == "record"]
    assert len(records) > 10
    node = await Node.start()
    try:
        weights = node.quantizer.weights
        changes: list[Any] = []
        node.remote.on_property("weights", changes.append)
        for index, entry in enumerate(records):
            outcomes = entry["outcomes"]
            message = entry["message"]

            def read(hex_: str = entry["hex"]) -> QuantizedTensor:
                # The parser never validates: each decode is a fresh record, as the wire gives it.
                value = parse(bytes.fromhex(hex_))
                assert isinstance(value, QuantizedTensor)
                return value

            def expected(outcome: dict[str, Any], message: str = message) -> Any:
                assert outcome["errorType"] == "Exception"
                return ErrorType.EXCEPTION, outcome["code"], message

            label = entry["name"]
            # On send: refused before anything is sent.
            assert outcomes["send"] == "refused"
            with pytest.raises(QuantizedTensorError) as raised:
                node.remote.negate(read())
            assert str(raised.value) == message, label
            # An argument the node receives.
            error = await failure(node.remote.negate(unchecked(read())))
            assert (label, refusal(error)) == (label, expected(outcomes["argument"]))
            # A value written by SetProperty: the connection itself checks nothing.
            error = await failure(node.client.set_property(node.id, node.prop("weights"), read()))
            assert (label, refusal(error)) == (label, expected(outcomes["writtenProperty"]))
            # A return value the node checks before it answers: the node's error, not the
            # caller's refusal of a Completed.
            node.quantizer.result = read()
            error = await failure(node.remote.make())
            assert (label, refusal(error)) == (label, expected(outcomes["returnValue"]))
            assert answered_by_the_node(error), label
            # A reply the caller checks on receipt, failing locally.
            assert outcomes["reply"]["local"] is True
            node.quantizer.result = unchecked(read())
            error = await failure(node.remote.make())
            assert (label, refusal(error)) == (label, expected(outcomes["reply"]))
            assert isinstance(error.__cause__, QuantizedTensorError), label
            assert str(error.__cause__) == message, label
            # A PropertyModified the client drops; the next change is applied.
            assert outcomes["notification"] == "dropped"
            node.quantizer.weights = unchecked(read())
            node.quantizer.activations = bits(t.f8e4m3, (1,), [index])
            await eventually(
                lambda index=index: bytes_of(node.remote.activations) == [index], label
            )
            assert (label, changes) == (label, [])
            node.quantizer.__dict__["weights"] = weights
        assert node.quantizer.received == []
    finally:
        await node.close()

    # The attach of a resource whose property holds the record fails with its message.
    for entry in records:
        assert entry["outcomes"]["attachReply"] == "attachFails"
        value = parse(bytes.fromhex(entry["hex"]))
        assert isinstance(value, QuantizedTensor)
        node = await Node.start(weights=value, attach=False)
        try:
            error = await failure(node.client.attach(node.id))
            assert (entry["name"], refusal(error)) == (entry["name"], refused(entry["message"]))
            assert isinstance(error.__cause__, QuantizedTensorError)
            assert node.id not in node.client._attached
        finally:
            await node.close()


async def test_each_record_of_quantized_fields_breaking_rule_0_is_refused_the_others_taken() -> (
    None
):
    # Rule 0: integer fields sent as other types. A record sent unchecked is written as it was
    # decoded, never narrowed to the declared types, so the node sees the value that was sent.
    entries = FIXTURE["quantizedFields"]
    assert len([entry for entry in entries if entry["message"] is not None]) >= 7
    node = await Node.start()
    try:
        weights = node.quantizer.weights
        for entry in entries:
            label, message = entry["name"], entry["message"]

            def read(hex_: str = entry["hex"]) -> QuantizedTensor:
                value = parse(bytes.fromhex(hex_))
                assert isinstance(value, QuantizedTensor)
                return value

            if message is None:
                # In range: an argument and a return value go through, with the declared types.
                declared = compose(read())
                node.quantizer.received.clear()
                await node.remote.negate(read())
                assert (label, compose(node.quantizer.received[0])) == (label, declared)
                node.quantizer.result = read()
                assert (label, compose(await node.remote.make())) == (label, declared)
                continue
            with pytest.raises(QuantizedTensorError) as raised:
                node.remote.negate(read())
            assert (label, str(raised.value)) == (label, message)
            node.quantizer.received.clear()
            error = await failure(node.remote.negate(unchecked(read())))
            assert (label, refusal(error)) == (label, refused(message))
            assert answered_by_the_node(error), label
            assert node.quantizer.received == [], label
            error = await failure(node.client.set_property(node.id, node.prop("weights"), read()))
            assert (label, refusal(error)) == (label, refused(message))
            node.quantizer.result = read()
            error = await failure(node.remote.make())
            assert (label, refusal(error)) == (label, refused(message))
            assert answered_by_the_node(error), label
            node.quantizer.result = unchecked(read())
            error = await failure(node.remote.make())
            assert (label, refusal(error)) == (label, refused(message))
            assert str(error.__cause__) == message, label
        assert node.quantizer.weights is weights
    finally:
        await node.close()


async def test_an_argument_that_breaks_the_rules_is_answered_and_the_next_call_is_served() -> None:
    node = await Node.start()
    try:
        error = await failure(node.remote.negate(unchecked(broken())))
        assert refusal(error) == refused(BROKEN)
        assert node.quantizer.received == []
        assert (await node.remote.negate(per_channel(2, 3))).Blocks == [1, 0]
    finally:
        await node.close()


async def test_a_leased_argument_is_refused_from_its_heads_before_any_of_it_is_loaded() -> None:
    node = await Node.start(client_inline=1024)
    try:
        record = unchecked(broken(bits(t.i8, (4096,), [0] * 4096)))
        error = await failure(node.remote.negate(record))
        assert refusal(error) == refused(BROKEN)
        assert reads_sent(node.server_socket) == 0
        assert node.quantizer.received == []
        await eventually(lambda: node.client.leases.owned_count == 0, "the call's leases to end")
        assert node.server.leases.held_count == 0
    finally:
        await node.close()


async def test_a_written_property_value_that_breaks_the_rules_is_answered_runtime_exception() -> (
    None
):
    node = await Node.start()
    try:
        before = node.quantizer.weights
        error = await failure(node.client.set_property(node.id, node.prop("weights"), broken()))
        assert refusal(error) == refused(BROKEN)
        assert node.quantizer.weights is before
    finally:
        await node.close()


async def test_a_reply_that_breaks_the_rules_fails_locally() -> None:
    node = await Node.start()
    try:
        node.quantizer.result = unchecked(broken())
        error = await failure(node.remote.make())
        assert refusal(error) == refused(BROKEN)
        assert isinstance(error.__cause__, QuantizedTensorError)
    finally:
        await node.close()


async def test_a_leased_reply_fails_from_its_heads_and_releases_its_leases_so_does_the_handle_api() -> (
    None
):
    node = await Node.start(server_inline=1024)
    try:
        node.quantizer.result = unchecked(broken(bits(t.i8, (4096,), [0] * 4096)))
        assert refusal(await failure(node.remote.make())) == refused(BROKEN)
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")

        error = await failure(node.client.invoke_leased(node.id, node.fn("make")))
        assert refusal(error) == refused(BROKEN)
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")
        assert reads_sent(node.client_socket) == 0
        assert node.client.leases.held_count == 0
    finally:
        await node.close()


async def test_a_replys_record_is_checked_from_its_heads_before_any_read_then_the_result_load() -> (
    None
):
    node = await Node.start(server_inline=1024)
    try:
        big = bits(t.i8, (4096,), [0] * 4096)
        make = node.fn("make")

        def call() -> Any:
            return node.client.invoke_with(
                node.id, make, (), return_type=t.quantized_tensor, function_name="make"
            )

        # `Scale` is declared `Dynamic`, so no declaration refuses its head: the record's own
        # rule 3 does, from the head alone and before any read.
        start = len(node.client_socket.sent)
        node.quantizer.result = unchecked(
            QuantizedTensor(Scale=big, Values=bits(t.i8, (3,), [1, 2, 3]))
        )
        assert refusal(await failure(call())) == refused(
            "QuantizedTensor `Scale` must be a tensor of Float16, BFloat16, Float32 or Float64, "
            "not Tensor<Int8>[4096]."
        )
        assert reads_sent(node.client_socket, start) == 0
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")

        # A record that breaks a rule, with a head above maximum_result_load.
        node.client.maximum_result_load = 1024
        node.quantizer.result = unchecked(broken(big))
        assert refusal(await failure(call())) == refused(BROKEN)
        await eventually(lambda: node.server.leases.owned_count == 0, "the release")

        # A record that passes, above maximum_result_load.
        node.quantizer.result = QuantizedTensor(Scale=f32((), [1]), Values=big)
        error = await failure(call())
        assert (error.type, error.code) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
    finally:
        await node.close()


async def test_the_attach_of_a_resource_whose_property_breaks_the_rules_fails() -> None:
    node = await Node.start(weights=broken(), attach=False)
    try:
        start = len(node.client_socket.sent)
        error = await failure(node.client.attach(node.id))
        assert refusal(error) == refused(BROKEN)
        assert isinstance(error.__cause__, QuantizedTensorError)
        await asyncio.sleep(0.05)
        # Nothing is asked again, and the resource is not attached.
        assert requests_sent(node.client_socket, start).count(EpPacketRequest.ATTACH_RESOURCE) == 1
        assert node.id not in node.client._attached
    finally:
        await node.close()


async def test_a_property_modified_that_breaks_the_rules_is_dropped_and_nothing_reattaches() -> (
    None
):
    node = await Node.start()
    try:
        before = node.remote.weights
        changes: list[Any] = []
        node.remote.on_property("weights", changes.append)
        start = len(node.client_socket.sent)

        node.quantizer.weights = unchecked(broken())
        node.quantizer.activations = bits(t.f8e4m3, (1,), [0x01])
        await eventually(lambda: len(bytes_of(node.remote.activations)) == 1, "the next change")
        await asyncio.sleep(0.02)
        assert changes == []
        assert node.remote.weights is before
        sent = requests_sent(node.client_socket, start)
        assert EpPacketRequest.ATTACH_RESOURCE not in sent
        assert EpPacketRequest.REATTACH_RESOURCE not in sent

        # The next record that passes is applied.
        node.quantizer.weights = per_channel(2, 3)
        await eventually(lambda: len(changes) == 1, "the next record")
        assert node.remote.weights.Blocks == [1, 0]
    finally:
        await node.close()


async def test_an_event_that_breaks_the_rules_is_dropped() -> None:
    node = await Node.start()
    try:
        occurrences: list[Any] = []
        await node.remote.on_event("updates", occurrences.append)
        node.quantizer.updates.emit(unchecked(broken()))
        node.quantizer.updates.emit(per_channel(2, 3))
        await eventually(lambda: len(occurrences) == 1, "the event")
        await asyncio.sleep(0.02)
        assert len(occurrences) == 1
        assert occurrences[0].Blocks == [1, 0]
    finally:
        await node.close()


async def test_a_record_nested_in_a_reply_is_not_checked_on_receipt() -> None:
    node = await Node.start()
    try:
        node.quantizer.result = unchecked(broken())
        (record,) = await node.remote.nested()
        assert isinstance(record, QuantizedTensor) and record.Width == 3
    finally:
        await node.close()


# ---- the K fixture's packets, live ----------------------------------------------------------------


def _named(section: str, name: str) -> dict[str, Any]:
    return next(entry for entry in FIXTURE[section] if entry["name"] == name)


def _breaking_width(entry: dict[str, Any]) -> bytes:
    """The entry's packet with the record's ``Width`` set to 3, which breaks rule 2. The record
    is the last value before the ``Leases`` list, and ``Width`` and ``ZeroPoint`` are its last
    two fields, ``08 00`` and ``00``."""
    packet = bytes.fromhex(entry["packet"])
    leases = 4 + len(entry["leases"])
    head, tail = packet[:-leases], packet[-leases:]
    assert head.endswith(bytes.fromhex("080000"))
    return head[:-2] + bytes.fromhex("0300") + tail


def _sent_errors(socket: MemorySocket, start: int, callback_id: int) -> list[Any]:
    errors = []
    for data in socket.sent[start:]:
        packet = EpPacket()
        if (
            packet.parse(data) == len(data)
            and packet.method == EpPacketMethod.REPLY
            and packet.callback_id == callback_id
        ):
            errors.append((packet.action, parse(packet.tdu.tdu_bytes) if packet.tdu else None))
    return errors


@pytest.mark.parametrize("name", ["quantized-values-leased", "quantized-scale-and-values-leased"])
async def test_the_fixtures_leased_calls_are_checked_from_their_heads_by_a_node(name: str) -> None:
    entry = _named("leasedCalls", name)
    node = await Node.start(attach=False)
    try:
        # The packet calls function 0 of resource 7; here they are the node's negate and id.
        assert node.fn("negate") == 0 and node.id < 0x100
        packet = bytearray(bytes.fromhex(entry["packet"]))
        assert packet[7:9] == bytes.fromhex("0807")
        packet[8] = node.id
        broken_packet = bytearray(_breaking_width(entry))
        broken_packet[8] = node.id

        # A record that breaks a rule is refused from its heads, and nothing is read.
        start = len(node.server_socket.sent)
        node.client.send(bytes(broken_packet))
        await eventually(lambda: _sent_errors(node.server_socket, start, 5) != [], "the answer")
        ((_action, value),) = _sent_errors(node.server_socket, start, 5)
        assert value == [ExceptionCode.RUNTIME_EXCEPTION, BROKEN]
        assert reads_sent(node.server_socket, start) == 0

        # The record as the fixture gives it passes, and the node goes on to read its leases
        # from the caller, the definition built in and no registry on either side.
        start = len(node.server_socket.sent)
        node.client.send(bytes(packet))
        await eventually(lambda: reads_sent(node.server_socket, start) > 0, "a lease read")
        assert node.quantizer.received == []
    finally:
        await node.close()


@pytest.mark.parametrize("name", ["quantized-values-leased", "quantized-scale-and-values-leased"])
async def test_the_fixtures_leased_replies_are_handed_over_under_the_handle_api(name: str) -> None:
    entry = _named("leasedReplies", name)
    node = await Node.start(attach=False)
    try:
        # The node's own answer never comes before the fixture's.
        node.quantizer.gate = asyncio.Event()
        try:
            for packet_bytes, passes in (
                (bytes.fromhex(entry["packet"]), True),
                (_breaking_width(entry), False),
            ):
                start = len(node.client_socket.sent)
                future = node.client.invoke_leased(node.id, node.fn("make"))
                await eventually(
                    lambda start=start: EpPacketRequest.INVOKE_FUNCTION
                    in requests_sent(node.client_socket, start),
                    "the call",
                )
                call = EpPacket()
                call.parse(node.client_socket.sent[-1])
                # The fixture's reply, to this call.
                reply = bytearray(packet_bytes)
                reply[1:5] = call.callback_id.to_bytes(4, "little")
                node.server.send(bytes(reply))
                if passes:
                    record = await future
                    assert isinstance(record, QuantizedTensor)
                    leased = {head["member"]: head for head in entry["heads"]}
                    for member, field in enumerate(("Scale", "Values"), start=2):
                        value = getattr(record, field)
                        if member in leased:
                            assert isinstance(value, TensorLease)
                            assert value.lease_id == leased[member]["leaseId"]
                            assert list(value.head.shape) == leased[member]["shape"]
                        else:
                            assert as_tensor(value) is not None
                    # Checked from the heads' descriptors, nothing loaded.
                    record.validate()
                    assert reads_sent(node.client_socket, start) == 0
                    for field in ("Scale", "Values"):
                        handle = getattr(record, field)
                        if isinstance(handle, TensorLease):
                            handle.release()
                else:
                    error = await failure(future)
                    assert refusal(error) == refused(BROKEN)
                    assert reads_sent(node.client_socket, start) == 0
                await eventually(lambda: node.client.leases.held_count == 0, "the releases")
        finally:
            node.quantizer.gate.set()
    finally:
        await node.close()


def test_a_quantized_tensor_error_is_a_tensor_declaration_error() -> None:
    # So every path that passes a declaration refusal on as it is sends the rule's message.
    assert issubclass(QuantizedTensorError, TensorDeclarationError)


def _escaped(message: str) -> str:
    import re

    return re.escape(message)
