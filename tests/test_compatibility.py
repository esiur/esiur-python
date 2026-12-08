"""The protocol compatibility contract (esiur-dotnet ``docs/protocol-compatibility.md``): what a
peer does with what it does not know, and how it says what it can do."""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Callable
from typing import Any

import pytest
from hosted_types import Greeter
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    ParsedTdu,
    ParserLimitError,
    TensorHead,
    TypedList,
    TypedMap,
    UInt16,
    UInt32,
    UInt64,
    UndecodableValue,
    compose,
    compose_tdu,
    parse,
    parse_notification,
    t,
)
from esiur.data.tdu import TduIdentifier
from esiur.net import EpConnection, EpFeature, EpServer, ParserConfiguration
from esiur.net.packets import (
    EpAuthPacket,
    EpAuthPacketHeader,
    EpAuthPacketMethod,
    EpPacket,
    EpPacketNotification,
    EpPacketReply,
    EpPacketRequest,
)
from esiur.resource import MemoryStore, Warehouse
from esiur.security import ActionType, AllowAll, CallbackPermissions, Ruling

#: A fixed TDU without payload that version 2 does not assign: framed, and not understood.
UNKNOWN_TDU = b"\x05"


async def eventually(condition: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never became true"
        await asyncio.sleep(0.01)


async def handshake(
    client: EpConnection | None = None, server: EpConnection | None = None
) -> tuple[EpConnection, EpConnection]:
    client = client or EpConnection()
    server = server or EpConnection()
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    return client, server


class _Wire:
    """A peer that is a test script rather than a connection."""

    def __init__(self) -> None:
        self.received = bytearray()
        self.socket, self.far = MemorySocket.pair()
        self.far.receiver = self

    def network_connect(self, sender: Any) -> None: ...

    def network_receive(self, sender: Any, data: bytes) -> None:
        self.received += data

    def network_close(self, sender: Any) -> None: ...

    def send(self, data: bytes) -> None:
        self.far.send(data)


# ------------------------------------------------------------------------ features header --


def test_the_features_value_is_a_typed_list_of_uint16() -> None:
    assert compose(TypedList(t.u16, [1, 2, 3, 4])).hex() == FEATURES_1234
    assert compose(TypedList(t.u16, [4])).hex() == FEATURES_4
    assert parse(bytes.fromhex(FEATURES_1234)) == [1, 2, 3, 4]
    assert EpAuthPacketHeader.FEATURES == 23
    assert [int(feature) for feature in EpFeature] == [1, 2, 3, 4]


#: Typed (length 6), TypedList<UInt16>, then the numbers as group varints.
FEATURES_1234 = "8806" + "4806" + "01020304"
FEATURES_4 = "8803" + "4806" + "04"


async def test_both_sides_state_their_features_in_the_handshake() -> None:
    client, server = await handshake()
    for connection in (client, server):
        assert connection.remote_features == frozenset({EpFeature.KEEP_ALIVE})
        assert connection.supports(EpFeature.KEEP_ALIVE) and connection.supports(4)
        assert not connection.supports(EpFeature.REATTACH)
        assert not connection.supports(EpFeature.JOURNAL)
        assert connection.remote_headers[EpAuthPacketHeader.FEATURES] == [4]


async def _features_read_from(headers: dict[int, Any]) -> tuple[EpConnection, _Wire]:
    """A client whose peer answers its Initialize with ``headers``."""
    client = EpConnection()
    wire = _Wire()
    client.start_initiator_handshake("example.test")
    client.assign(wire.socket)
    wire.send(
        EpAuthPacket.compose_method(
            EpAuthPacketMethod.SESSION_ESTABLISHED,
            compose(TypedMap(t.u8, t.dynamic, {EpAuthPacketHeader.VERSION: 2} | headers)),
        )
    )
    await asyncio.wait_for(client.when_ready(), 2)
    return client, wire


async def test_the_initialize_packet_carries_the_features_next_to_the_version() -> None:
    _, wire = await _features_read_from({})
    packet = EpAuthPacket()
    assert packet.parse(bytes(wire.received)) > 0 and packet.tdu is not None
    headers = parse(packet.tdu.tdu_bytes)
    assert headers[EpAuthPacketHeader.VERSION] == 2
    assert headers[EpAuthPacketHeader.FEATURES] == [4]
    assert bytes.fromhex(FEATURES_4) in packet.tdu.tdu_bytes


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (TypedList(t.u16, [1, 2, 3, 4]), {1, 2, 3, 4}),
        ([1, 3], {1, 3}),  # a plain list
        (TypedList(t.u64, [4, 70_000, 4]), {4, 70_000}),  # any width, unknown numbers kept
        (TypedList(t.u8, []), set()),
        ("keep-alive", set()),
        (4, set()),
        ([4, "reattach"], set()),
        ([4, -1], set()),
        ([4, True], set()),
        ([4, 1.5], set()),
        ({4: 1}, set()),
    ],
)
async def test_the_features_of_a_peer_are_read_tolerantly(value: Any, expected: set[int]) -> None:
    client, _ = await _features_read_from({EpAuthPacketHeader.FEATURES: value})
    assert client.is_authenticated and client.is_connected
    assert client.remote_features == frozenset(expected)
    assert client.supports(EpFeature.KEEP_ALIVE) == (4 in expected)


async def test_a_peer_without_a_features_header_has_none() -> None:
    client, _ = await _features_read_from({})
    assert client.is_authenticated
    assert client.remote_features == frozenset()
    assert not client.supports(EpFeature.KEEP_ALIVE)


async def test_an_unknown_header_key_is_ignored() -> None:
    client, _ = await _features_read_from({200: ["later"], 201: 5})
    assert client.is_authenticated and client.remote_headers[200] == ["later"]


# --------------------------------------------------------------------- unknown reply code --


async def test_an_unknown_reply_code_fails_the_request_it_answers() -> None:
    client, server = await handshake()

    def handle(conn: EpConnection, action: int, cb: int, tdu: ParsedTdu | None) -> None:
        conn.send(EpPacket.compose_reply(0x06, cb, compose("later")))

    server.on_request = handle
    with pytest.raises(AsyncException) as unknown:
        await asyncio.wait_for(client.send_request(EpPacketRequest.QUERY, "x"), 2)
    assert unknown.value.type == ErrorType.MANAGEMENT
    assert unknown.value.code == ExceptionCode.NOT_SUPPORTED
    assert unknown.value.message == "Reply 0x06 is not supported."
    assert client._requests == {}
    assert client.is_connected


async def test_an_unknown_reply_code_without_a_value_fails_the_request_too() -> None:
    client, server = await handshake()
    server.on_request = lambda conn, action, cb, tdu: conn.send(EpPacket.compose_reply(0x1F, cb))
    with pytest.raises(AsyncException, match="Reply 0x1F is not supported"):
        await asyncio.wait_for(client.send_request(EpPacketRequest.QUERY), 2)
    assert client._requests == {}


async def test_a_stream_reply_does_not_end_the_request() -> None:
    client, server = await handshake()

    def handle(conn: EpConnection, action: int, cb: int, tdu: ParsedTdu | None) -> None:
        conn.send_reply(EpPacketReply.STREAM, cb)
        conn.send_reply(EpPacketReply.COMPLETED, cb, "done")

    server.on_request = handle
    assert await client.send_request(EpPacketRequest.QUERY) == "done"


# ---------------------------------------------------------------- every request is answered --


async def test_a_request_handler_that_raises_still_answers() -> None:
    client, server = await handshake()

    def broken(conn: EpConnection, action: int, cb: int, tdu: ParsedTdu | None) -> None:
        raise RuntimeError("handler bug")

    server.on_request = broken
    with pytest.raises(AsyncException) as failed:
        await asyncio.wait_for(client.send_request(EpPacketRequest.QUERY), 2)
    assert failed.value.type == ErrorType.EXCEPTION
    assert failed.value.code == ExceptionCode.RUNTIME_EXCEPTION

    async def broken_later(conn: EpConnection, action: int, cb: int, tdu: ParsedTdu | None) -> None:
        await asyncio.sleep(0)
        raise RuntimeError("handler bug")

    server.on_request = broken_later
    with pytest.raises(AsyncException) as failed:
        await asyncio.wait_for(client.send_request(EpPacketRequest.QUERY), 2)
    assert failed.value.code == ExceptionCode.RUNTIME_EXCEPTION


async def test_an_unknown_request_is_answered_with_or_without_a_value() -> None:
    client, _ = await handshake()
    for arguments in ((), (1,), (1, "two")):
        with pytest.raises(AsyncException) as unknown:
            await asyncio.wait_for(client.send_request(0x16, *arguments), 2)
        assert unknown.value.type == ErrorType.MANAGEMENT
        assert unknown.value.code == ExceptionCode.NOT_SUPPORTED


# ------------------------------------------------------------------------------ keep-alive --


async def test_a_keep_alive_is_answered_with_the_time_and_the_jitter() -> None:
    client, server = await handshake()
    now = dt.datetime.now(dt.timezone.utc)
    before = now - dt.timedelta(seconds=1)

    first = await client.send_request(EpPacketRequest.KEEP_ALIVE, now, UInt32(0))
    assert isinstance(first, list) and len(first) == 2
    assert isinstance(first[0], dt.datetime) and before <= first[0] <= now + dt.timedelta(seconds=5)
    assert first[1] == 0  # nothing to compare the first one with

    # The second says 5 seconds passed; almost none did, so the jitter is almost all of it.
    second = await client.send_request(EpPacketRequest.KEEP_ALIVE, now, UInt32(5000))
    assert 4000 <= second[1] <= 5000

    # One that arrives when it said it would has (almost) none.
    await asyncio.sleep(0.2)
    third = await client.send_request(EpPacketRequest.KEEP_ALIVE, now, UInt32(200))
    assert 0 <= third[1] <= 150

    # The two directions are counted apart: this is the first the client receives.
    reverse = await server.send_request(EpPacketRequest.KEEP_ALIVE, now, UInt32(9000))
    assert reverse[1] == 0


async def test_the_keep_alive_reply_is_a_datetime_and_a_uint32_on_the_wire() -> None:
    wire = _Wire()
    server = EpConnection()
    server.assign(wire.socket)  # no handshake: the connection is established
    request = compose([dt.datetime.now(dt.timezone.utc), UInt32(0)])
    wire.send(EpPacket.compose_request(EpPacketRequest.KEEP_ALIVE, 7, request))
    wire.send(EpPacket.compose_request(EpPacketRequest.KEEP_ALIVE, 8, compose(
        [dt.datetime.now(dt.timezone.utc), UInt32(100_000)]
    )))
    await eventually(lambda: len(wire.received) > 0)
    await asyncio.sleep(0.05)
    data, offset, replies = bytes(wire.received), 0, []
    while offset < len(data):
        packet = EpPacket()
        offset += packet.parse(data, offset)
        replies.append(packet)
    assert [(p.action, p.callback_id) for p in replies] == [
        (EpPacketReply.COMPLETED, 7),
        (EpPacketReply.COMPLETED, 8),
    ]
    for reply in replies:
        assert reply.tdu is not None
        items = ParsedTdu.parse(reply.tdu.tdu_bytes)
        assert items.identifier == TduIdentifier.LIST
        time = ParsedTdu.parse(items.data, items.payload_offset)
        assert time.identifier == TduIdentifier.DATETIME
        jitter = ParsedTdu.parse(items.data, items.payload_offset + time.total_length)
        # Unsigned, in the narrowest width that holds it.
        assert jitter.identifier in (
            TduIdentifier.UINT8,
            TduIdentifier.UINT16,
            TduIdentifier.UINT32,
        )
    assert parse(replies[0].tdu.tdu_bytes)[1] == 0  # type: ignore[union-attr]
    assert 99_000 <= parse(replies[1].tdu.tdu_bytes)[1] <= 100_000  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "arguments",
    [(), (5,), ("soon", 5), (dt.datetime(2026, 1, 1), "soon"), (dt.datetime(2026, 1, 1), -1)],
)
async def test_a_keep_alive_that_cannot_be_read_is_answered_with_a_parse_error(
    arguments: tuple[Any, ...],
) -> None:
    client, _ = await handshake()
    with pytest.raises(AsyncException) as malformed:
        await asyncio.wait_for(client.send_request(EpPacketRequest.KEEP_ALIVE, *arguments), 2)
    assert malformed.value.type == ErrorType.MANAGEMENT
    assert malformed.value.code == ExceptionCode.PARSE_ERROR


async def test_a_keep_alive_ignores_what_a_later_version_adds() -> None:
    client, _ = await handshake()
    reply = await client.send_request(
        EpPacketRequest.KEEP_ALIVE, dt.datetime.now(dt.timezone.utc), 0, "later", 5
    )
    assert reply[1] == 0


async def test_a_node_with_resources_answers_keep_alives() -> None:
    warehouse = await _warehouse(AllowAll())
    async with (
        await EpServer.listen(warehouse, port=0) as server,
        await EpConnection.connect(f"ws://127.0.0.1:{server.port}") as connection,
    ):
        assert connection.supports(EpFeature.KEEP_ALIVE)
        reply = await connection.send_request(
            EpPacketRequest.KEEP_ALIVE, dt.datetime.now(dt.timezone.utc), UInt32(0)
        )
        assert isinstance(reply[0], dt.datetime) and reply[1] == 0
    await warehouse.close()


# ------------------------------------------------------- notifications that cannot be read --


def _notification(values: list[Any], value: bytes, *later: Any) -> bytes:
    """The list of a notification whose value is the raw TDU ``value``, followed by what a
    later version might add."""
    parts = [compose(item) for item in values] + [value] + [compose(item) for item in later]
    return compose_tdu(TduIdentifier.LIST, b"".join(parts))


def test_the_value_of_a_notification_is_decoded_apart_from_the_rest() -> None:
    heading = [UInt32(7), b"\x00" * 16, UInt64(3), dt.datetime(2026, 1, 1), UInt16(1)]
    decoded = parse_notification(_notification(heading, UNKNOWN_TDU, "later"), value_index=5)
    assert decoded[:5] == [7, b"\x00" * 16, 3, dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc), 1]
    assert isinstance(decoded[5], UndecodableValue) and len(decoded) == 6

    # What follows the value is not read, so it may be anything that can be framed.
    later = _notification(heading, compose("fine"), 1)
    assert parse_notification(later, value_index=5)[5] == "fine"
    unknown_later = compose_tdu(
        TduIdentifier.LIST, b"".join(compose(item) for item in [*heading, "fine"]) + UNKNOWN_TDU
    )
    assert parse_notification(unknown_later, value_index=5) == [*decoded[:5], "fine"]

    # An unknown type descriptor (a reserved TRU identifier) is a value that cannot be decoded.
    reserved = compose_tdu(TduIdentifier.TYPED, bytes([0x4A, 0x08]) + b"\x01\x02")
    assert isinstance(
        parse_notification(_notification(heading, reserved), value_index=5)[5], UndecodableValue
    )
    # A tensor of a rank no library reads today.
    rank_nine = compose_tdu(TduIdentifier.TYPED, bytes([0x49, 0x0A, 9]) + b"\x01\x00\x00\x00" * 9)
    assert isinstance(
        parse_notification(_notification(heading, rank_nine), value_index=5)[5], UndecodableValue
    )

    # A head is read only where it is allowed, and is otherwise a value that cannot be decoded.
    head = TensorHead(t.i16, (4,)).compose()
    assert parse_notification(
        _notification(heading, head), value_index=5, allow_head=True
    )[5] == TensorHead(t.i16, (4,))
    assert isinstance(
        parse_notification(_notification(heading, head), value_index=5)[5], UndecodableValue
    )

    # An item before the value is frozen: one that cannot be decoded fails the notification.
    with pytest.raises(ValueError, match="Unsupported fixed TDU"):
        parse_notification(_notification(heading[:2], UNKNOWN_TDU, 1, 2, 3), value_index=5)
    # A parser limit is not a value of a later version.
    numbers = compose(TypedList(t.u32, list(range(100))))
    with pytest.raises(ParserLimitError):
        parse_notification(
            _notification(heading, numbers), value_index=5, maximum_allocation_size=16
        )


async def _warehouse(*managers: Any) -> Warehouse:
    warehouse = Warehouse()
    for manager in managers:
        warehouse.register_permissions(manager)
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/greeter", Greeter())
    await warehouse.open()
    return warehouse


def _replace_values(connection: EpConnection, action: int, count: int = 1) -> list[int]:
    """Replace the value of the next ``count`` notifications ``action`` the connection receives
    with one it cannot decode, and add an item after it. Returns the list the replaced
    revisions are added to."""
    replaced: list[int] = []
    receive = connection.network_receive

    def tampered(sender: Any, data: bytes) -> None:
        if len(replaced) < count and data and data[0] >> 6 == 0 and data[0] & 0x1F == action:
            packet = EpPacket()
            assert packet.parse(data) == len(data) and packet.tdu is not None
            values = parse(packet.tdu.tdu_bytes)
            replaced.append(values[2])
            heading = [
                UInt32(values[0]),
                values[1],
                UInt64(values[2]),
                values[3],
                UInt16(values[4]),
            ]
            data = EpPacket.compose_notification(
                action, _notification(heading, UNKNOWN_TDU, "added by a later version")
            )
        receive(sender, data)

    connection.network_receive = tampered  # type: ignore[method-assign]
    return replaced


async def test_a_property_value_that_cannot_be_decoded_is_dropped_and_resynchronized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    warehouse = await _warehouse(AllowAll())
    hosted = await warehouse.query("sys/greeter")
    assert isinstance(hosted, Greeter)
    async with (
        await EpServer.listen(warehouse, port=0) as server,
        await EpConnection.connect(f"ws://127.0.0.1:{server.port}") as connection,
    ):
        greeter = await connection.get("sys/greeter")
        requests: list[int] = []
        send_request = connection.send_request

        def recorded(action: Any, *args: Any, **kwargs: Any) -> Any:
            requests.append(int(action))
            return send_request(action, *args, **kwargs)

        connection.send_request = recorded  # type: ignore[method-assign]
        changes: list[Any] = []
        greeter.on_property("label", changes.append)
        replaced = _replace_values(connection, EpPacketNotification.PROPERTY_MODIFIED)

        hosted.label = "one"  # changed by the node's own code
        await eventually(lambda: len(replaced) == 1)
        # Dropped: the connection is open and the whole state was asked for, which brought
        # the value the notification could not.
        await eventually(lambda: greeter.label == "one")
        assert connection.is_connected
        assert requests.count(EpPacketRequest.DETACH_RESOURCE) == 1
        assert requests.count(EpPacketRequest.ATTACH_RESOURCE) == 1
        assert "cannot be decoded" in caplog.text
        assert changes == ["one"]
        assert await connection.get("sys/greeter") is greeter

        # The copy follows the node again.
        hosted.label = "two"
        await eventually(lambda: greeter.label == "two")
        assert changes == ["one", "two"]
        assert requests.count(EpPacketRequest.ATTACH_RESOURCE) == 1
        assert await greeter.greet("x") == "Hi x"
    await warehouse.close()


async def test_an_event_value_that_cannot_be_decoded_is_dropped() -> None:
    warehouse = await _warehouse(AllowAll())
    async with (
        await EpServer.listen(warehouse, port=0) as server,
        await EpConnection.connect(f"ws://127.0.0.1:{server.port}") as connection,
    ):
        greeter = await connection.get("sys/greeter")
        heard: list[Any] = []
        await greeter.on_event("tick", heard.append)
        replaced = _replace_values(connection, EpPacketNotification.EVENT_OCCURRED)
        await greeter.fire_tick("lost")
        await greeter.fire_tick("heard")
        await eventually(lambda: heard == ["heard"])
        assert len(replaced) == 1 and connection.is_connected
    await warehouse.close()


async def test_a_notification_value_that_passes_a_parser_limit_still_closes() -> None:
    client, _ = await handshake(client=EpConnection(parser=ParserConfiguration(
        maximum_allocation_size=16
    )))
    heading = [UInt32(1), b"\x00" * 16, UInt64(1), dt.datetime(2026, 1, 1), UInt16(0)]
    numbers = compose(TypedList(t.u32, list(range(100))))
    assert client._socket is not None
    client.network_receive(
        client._socket,
        EpPacket.compose_notification(
            EpPacketNotification.PROPERTY_MODIFIED, _notification(heading, numbers)
        ),
    )
    await asyncio.wait_for(client.wait_closed(), 2)


async def test_a_notification_for_an_unknown_resource_or_member_is_dropped() -> None:
    warehouse = await _warehouse(AllowAll())
    async with (
        await EpServer.listen(warehouse, port=0) as server,
        await EpConnection.connect(f"ws://127.0.0.1:{server.port}") as connection,
    ):
        greeter = await connection.get("sys/greeter")
        assert connection._socket is not None
        for instance_id, index in ((greeter.instance_id, 900), (4242, 0)):
            heading = [
                UInt32(instance_id),
                greeter.cursor.generation_bytes,
                UInt64(greeter.cursor.revision + 1),
                dt.datetime.now(dt.timezone.utc),
                UInt16(index),
            ]
            for action in (
                EpPacketNotification.PROPERTY_MODIFIED,
                EpPacketNotification.EVENT_OCCURRED,
            ):
                connection.network_receive(
                    connection._socket,
                    EpPacket.compose_notification(
                        action, _notification(heading, compose("x"), "later")
                    ),
                )
        # A notification code of a later version, with and without a value.
        connection.network_receive(connection._socket, EpPacket.compose_notification(0x1E))
        connection.network_receive(
            connection._socket, EpPacket.compose_notification(0x1E, UNKNOWN_TDU)
        )
        assert await greeter.greet("still here") == "Hi still here"
        assert greeter.label == "hello"
    await warehouse.close()


# -------------------------------------------------------------------- permission denials --


async def test_denials_use_the_error_type_and_code_of_the_contract() -> None:
    def rule(resource: Any, session: Any, action: ActionType, member: Any, inquirer: Any) -> Ruling:
        if action in (ActionType.EXECUTE, ActionType.SET_PROPERTY):
            return Ruling.DENIED
        if action == ActionType.ATTACH and resource.instance.link == "sys/denied":
            return Ruling.DENIED
        return Ruling.ALLOWED

    warehouse = await _warehouse(CallbackPermissions(rule))
    await warehouse.put("sys/denied", Greeter())
    async with (
        await EpServer.listen(warehouse, port=0) as server,
        await EpConnection.connect(f"ws://127.0.0.1:{server.port}") as connection,
    ):
        greeter = await connection.get("sys/greeter")
        with pytest.raises(AsyncException) as write:
            await greeter.set("label", "no")
        assert (write.value.type, write.value.code) == (
            ErrorType.EXCEPTION,
            ExceptionCode.SET_PROPERTY_DENIED,
        )
        with pytest.raises(AsyncException) as call:
            await greeter.greet("no")
        assert (call.value.type, call.value.code) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.INVOKE_DENIED,
        )
        with pytest.raises(AsyncException) as attach:
            await connection.get("sys/denied")
        assert (attach.value.type, attach.value.code) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.ATTACH_DENIED,
        )
    await warehouse.close()
