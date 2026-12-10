"""Tensors above the limits as arguments and return values (esiur-dotnet
``docs/tensor-arguments.md``), layer 2: the lease tables of a connection.

Between two connections in memory (and, for the sender guard, over TCP): the client opened the
connection and allocates even ids, the server accepted it and allocates odd ids. Leases are
registered and handles made through the tables directly; the call flow that does it for
arguments and results is built on them.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from typing import Any

import pytest
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    LeaseRef,
    RemoteParserLimitError,
    Tensor,
    TensorHead,
    TensorRegion,
    as_tensor,
    t,
)
from esiur.data.leases import compose_lease_ended, region_request_tail
from esiur.data.widths import UInt32, UInt64
from esiur.net import EpConnection, EpServer, LeaseCopies, ParserConfiguration, TensorLease
from esiur.net.leases import LeaseAdmission
from esiur.net.packets import EpPacket, EpPacketNotification, EpPacketReply, EpPacketRequest
from esiur.net.sockets import TcpSocket
from esiur.resource import MemoryStore, Warehouse

# ---- helpers ----------------------------------------------------------------------------------


async def pair(
    client: EpConnection | None = None, server: EpConnection | None = None
) -> tuple[EpConnection, EpConnection]:
    """A client and the server's end of its connection, in memory, with the handshake done."""
    client = client or EpConnection()
    server = server or EpConnection()
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    return client, server


async def eventually(condition: Callable[[], bool], what: str = "the condition") -> None:
    deadline = asyncio.get_running_loop().time() + 5
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, f"timed out waiting for {what}"
        await asyncio.sleep(0.005)


async def failure(awaitable: Any) -> AsyncException:
    with pytest.raises(AsyncException) as error:
        await awaitable
    return error.value


def counting(shape: tuple[int, ...]) -> Tensor:
    """A float tensor of ``shape`` whose element ``i`` is ``i``."""
    length = 1
    for size in shape:
        length *= size
    return Tensor.from_values(t.f32, shape, range(length))


def floats(value: Any) -> list[float]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return [float(item) for item in tensor.values()]


def hold(
    connection: EpConnection, lease_id: int, tensor: Tensor, kind: Any = "result"
) -> TensorLease:
    """A handle on ``connection`` for a lease its peer owns."""
    return connection.leases.create_handle(LeaseRef(lease_id, TensorHead.of(tensor)), kind)


def read_raw(
    client: EpConnection, lease_id: int, offset: tuple[int, ...], size: tuple[int, ...]
) -> Any:
    """A raw ``GetLeaseRegion`` from ``client``."""
    return client.send_request(
        EpPacketRequest.GET_LEASE_REGION,
        UInt32(lease_id),
        *region_request_tail(offset, size),
        resolve_resources=False,
    )


class Unsent:
    """Replaces what a connection's socket reports as unsent."""

    def __init__(self, connection: EpConnection) -> None:
        self.unsent = 0
        connection._socket.unsent_bytes = lambda: self.unsent  # type: ignore[union-attr]


@pytest.fixture(autouse=True)
def quick_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(EpConnection, "GUARD_POLL_INTERVAL", 0.01)


async def closed(*connections: EpConnection) -> None:
    for connection in connections:
        connection.close()
    for connection in connections:
        if connection._socket is not None:
            await asyncio.wait_for(connection.wait_closed(), 2)


# ---- lease ids ----------------------------------------------------------------------------------


async def test_ids_are_allocated_by_the_role_on_the_connection() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    assert server.leases.register_owned_leases([tensor, tensor]) == [1, 3]
    assert client.leases.register_owned_leases([tensor, tensor], call=object()) == [2, 4]
    await closed(client)


async def test_ids_count_up_by_2_wrap_within_their_parity_skip_live_ids_and_never_give_0() -> None:
    client, server = await pair()
    tensor = counting((1,))
    assert server.leases.register_owned_lease(tensor) == 1
    server.leases._next_id = 0xFFFF_FFFF
    # 0xFFFFFFFF, then the start of the parity again, where 1 is live.
    assert server.leases.register_owned_leases([tensor, tensor]) == [0xFFFF_FFFF, 3]
    client.leases._next_id = 0xFFFF_FFFE
    assert client.leases.register_owned_leases([tensor, tensor]) == [0xFFFF_FFFE, 2]
    await closed(client)


async def test_the_tables_are_empty_after_a_close() -> None:
    client, server = await pair()
    tensor = counting((4,))
    server.leases.register_owned_lease(tensor)
    hold(client, 1, tensor)
    assert (server.leases.owned_count, client.leases.held_count) == (1, 1)
    assert server.leases.owned_result_bytes == 16

    client.close()
    await eventually(lambda: server.leases.owned_count == 0, "the server to clear its table")
    assert client.leases.held_count == 0
    assert server.leases.owned_result_bytes == 0


# ---- GetLeaseRegion -----------------------------------------------------------------------------


async def test_a_handle_reads_a_region_the_whole_tensor_in_chunks_and_reports_progress() -> None:
    client, server = await pair(EpConnection(tensor_chunk_size=32))
    tensor = counting((8, 4))  # 128 bytes: four chunks of two rows
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)

    assert isinstance(handle, TensorLease)
    assert handle.lease_id == 1
    assert str(handle.head) == "Tensor<Float32>[8,4]"
    assert str(handle) == "Lease 1: Tensor<Float32>[8,4]"
    assert handle.connection is client

    assert floats(await handle.get_region((1, 1), (2, 2))) == [5, 6, 9, 10]
    # A box that spans several chunks is read in pieces into one tensor.
    assert floats(await handle.get_region((1, 0), (5, 4))) == floats(tensor)[4:24]

    progress: list[tuple[int, int]] = []
    loaded = await handle.load(on_progress=lambda done, total: progress.append((done, total)))
    assert floats(loaded) == floats(tensor)
    assert progress == [(32, 128), (64, 128), (96, 128), (128, 128)]
    assert handle.is_loaded
    assert floats(await handle.load()) == floats(tensor)
    # Answered from the copy: no read leaves.
    sent = len(client._socket.sent)  # type: ignore[union-attr]
    assert floats(await handle.get_region((7, 3), (1, 1))) == [31]
    assert len(client._socket.sent) == sent  # type: ignore[union-attr]
    assert client.leases.outstanding_reads == 0
    await closed(client)


async def test_a_read_of_an_id_that_is_no_live_lease_is_lease_not_found() -> None:
    client, server = await pair()
    lease_id = server.leases.register_owned_lease(counting((2, 3)))
    # Never held, of the other parity, 0.
    for unknown in (5, 2, 0):
        error = await failure(read_raw(client, unknown, (0, 0), (1, 1)))
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.LEASE_NOT_FOUND,
            f"Lease {unknown} is not held on this connection.",
        )
    server.leases.end_owned_leases([lease_id])
    error = await failure(read_raw(client, lease_id, (0, 0), (1, 1)))
    assert error.code == ExceptionCode.LEASE_NOT_FOUND
    await closed(client)


async def test_a_region_outside_the_shape_is_refused_with_the_message_of_the_document() -> None:
    client, server = await pair()
    lease_id = server.leases.register_owned_lease(counting((2, 3)))
    error = await failure(read_raw(client, lease_id, (1, 0), (1, 4)))
    assert (error.type, error.code, error.message) == (
        ErrorType.EXCEPTION,
        ExceptionCode.RUNTIME_EXCEPTION,
        "Lease 1 is Tensor<Float32>[2,3] and has no region of size [1,4] at offset [1,0].",
    )
    await closed(client)


async def test_a_region_above_the_owners_own_bound_is_refused_before_any_copy() -> None:
    client, server = await pair()
    lease_id = server.leases.register_owned_lease(counting((8, 8)))  # 256 bytes
    server.parser.maximum_allocation_size = 128
    error = await failure(read_raw(client, lease_id, (0, 0), (8, 8)))
    assert (error.type, error.code, error.message) == (
        ErrorType.EXCEPTION,
        ExceptionCode.PARSER_LIMIT_EXCEEDED,
        "A region of 256 bytes is above the 128 bytes this side sends in one read.",
    )
    # Half of the packet limit bounds it too.
    server.parser.maximum_allocation_size = 0
    server.parser.maximum_packet_size = 200
    error = await failure(read_raw(client, lease_id, (0, 0), (8, 8)))
    assert error.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
    reply = await read_raw(client, lease_id, (0, 0), (3, 8))
    assert len(floats(reply[1])) == 24
    await closed(client)


async def test_a_region_the_holders_limits_refuse_is_refused() -> None:
    client, server = await pair(EpConnection(parser=ParserConfiguration(maximum_allocation_size=16 * 1024)))
    lease_id = server.leases.register_owned_lease(counting((64, 128)))  # 32 KiB
    error = await failure(read_raw(client, lease_id, (0, 0), (64, 128)))
    assert (error.type, error.code, error.message) == (
        ErrorType.EXCEPTION,
        ExceptionCode.PARSER_LIMIT_EXCEEDED,
        "A region of 32768 bytes is above the peer's allocation limit of 16384 bytes.",
    )
    await closed(client)


async def test_a_read_that_cannot_be_read_is_a_parse_error() -> None:
    client, _server = await pair()
    for request in (
        client.send_request(EpPacketRequest.GET_LEASE_REGION, "lease"),
        client.send_request(EpPacketRequest.GET_LEASE_REGION),
    ):
        error = await failure(request)
        assert (error.type, error.code) == (ErrorType.MANAGEMENT, ExceptionCode.PARSE_ERROR)
    assert client.is_connected
    await closed(client)


async def test_a_reply_the_socket_refuses_is_answered_with_general_failure_never_dropped() -> None:
    client, server = await pair()
    lease_id = server.leases.register_owned_lease(counting((2, 3)))
    send_reply = server.send_reply
    refuse = [True]

    def refusing(action: Any, callback_id: int, *args: Any) -> None:
        if action == EpPacketReply.COMPLETED and refuse[0]:
            refuse[0] = False
            raise RuntimeError("The socket refused the packet.")
        send_reply(action, callback_id, *args)

    server.send_reply = refusing  # type: ignore[method-assign]
    error = await failure(read_raw(client, lease_id, (0, 0), (2, 3)))
    assert (error.type, error.code, error.message) == (
        ErrorType.EXCEPTION,
        ExceptionCode.GENERAL_FAILURE,
        "The socket refused the packet.",
    )
    assert floats((await read_raw(client, lease_id, (0, 0), (1, 1)))[1]) == [0]
    await closed(client)


async def test_reads_are_keyed_by_the_wire_callback_id_past_2_to_the_32() -> None:
    client, server = await pair()
    lease_id = server.leases.register_owned_lease(counting((2, 3)))
    client._callback_counter = 0xFFFF_FFFE
    last = await read_raw(client, lease_id, (0, 0), (1, 1))
    wrapped = await read_raw(client, lease_id, (1, 2), (1, 1))
    assert (floats(last[1]), floats(wrapped[1])) == ([0], [5])
    assert client._callback_counter == 1
    await closed(client)


async def test_a_side_without_a_warehouse_serves_its_leases_at_the_connection_level() -> None:
    warehouse = Warehouse()
    await warehouse.put("sys", MemoryStore())
    await warehouse.open()
    client, server = await pair(server=EpConnection(warehouse=warehouse))
    assert client.warehouse is None
    tensor = counting((3, 2))
    lease_id = client.leases.register_owned_lease(tensor, call=object())
    assert lease_id == 2
    handle = hold(server, lease_id, tensor, "argument")
    assert floats(await handle.load()) == floats(tensor)
    await closed(client)
    await warehouse.close()


# ---- the sender guard ---------------------------------------------------------------------------


async def test_the_guard_holds_a_reply_while_the_unsent_bytes_and_the_reply_pass_half_the_bound() -> None:
    client, server = await pair()
    server.send_bound = 1024  # half of it: 512 bytes
    fake = Unsent(server)
    tensor = counting((8, 8))
    lease_id = server.leases.register_owned_lease(tensor)

    fake.unsent = 400  # 400 + 256 > 512
    waiting = read_raw(client, lease_id, (0, 0), (8, 8))
    await eventually(lambda: server.leases.waiting_reads == 1, "the read to wait")
    # The packet reader is not blocked: a read that needs no copy is answered meanwhile.
    error = await failure(read_raw(client, 9, (0, 0), (1, 1)))
    assert error.code == ExceptionCode.LEASE_NOT_FOUND
    await asyncio.sleep(0.05)
    assert not waiting.done()

    fake.unsent = 100  # 100 + 256 <= 512
    assert floats((await waiting)[1]) == floats(tensor)
    assert server.leases.waiting_reads == 0
    await closed(client)


async def test_the_guard_queues_one_reply_alone_on_a_socket_with_nothing_unsent() -> None:
    client, server = await pair()
    server.send_bound = 64  # half of it is below the reply
    Unsent(server)
    lease_id = server.leases.register_owned_lease(counting((8, 8)))
    reply = await read_raw(client, lease_id, (0, 0), (8, 8))
    assert as_tensor(reply[1]).shape == (8, 8)  # type: ignore[union-attr]
    await closed(client)


async def test_the_guard_answers_rate_limit_exceeded_past_the_waiting_reads_and_keeps_order() -> None:
    client, server = await pair()
    server.maximum_pending_lease_reads = 2
    server.send_bound = 1024
    fake = Unsent(server)
    lease_id = server.leases.register_owned_lease(counting((8, 8)))

    fake.unsent = 1000
    first = read_raw(client, lease_id, (0, 0), (1, 8))
    second = read_raw(client, lease_id, (1, 0), (1, 8))
    await eventually(lambda: server.leases.waiting_reads == 2, "two reads to wait")
    error = await failure(read_raw(client, lease_id, (2, 0), (1, 8)))
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.RATE_LIMIT_EXCEEDED,
        "2 lease reads of this connection are waiting already.",
    )

    order: list[int] = []
    first.add_done_callback(lambda _: order.append(1))
    second.add_done_callback(lambda _: order.append(2))
    fake.unsent = 0
    await asyncio.gather(first, second)
    assert order == [1, 2]
    await closed(client)


async def test_a_waiting_read_whose_lease_ended_meanwhile_is_lease_not_found() -> None:
    client, server = await pair()
    server.send_bound = 1024
    fake = Unsent(server)
    lease_id = server.leases.register_owned_lease(counting((8, 8)))
    fake.unsent = 1000
    waiting = read_raw(client, lease_id, (0, 0), (8, 8))
    await eventually(lambda: server.leases.waiting_reads == 1, "the read to wait")
    server.leases.end_owned_leases([lease_id])
    fake.unsent = 0
    assert (await failure(waiting)).code == ExceptionCode.LEASE_NOT_FOUND
    await closed(client)


async def test_a_tcp_socket_reports_its_unsent_bytes_and_drains() -> None:
    release = asyncio.Event()

    async def slow(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await release.wait()
        while await reader.read(1 << 20):
            pass
        writer.close()

    listener = await asyncio.start_server(slow, "127.0.0.1", 0)
    port = listener.sockets[0].getsockname()[1]
    socket = TcpSocket()
    await socket.connect(f"tcp://127.0.0.1:{port}")
    try:
        # Written in pieces until the peer's kernel buffers are full: a single large write can
        # be taken by the kernel at once (Windows' proactor does), and then nothing is unsent.
        for _ in range(256):
            socket.send(b"\x00" * (1 << 20))
            await asyncio.sleep(0.001)
            if socket.unsent_bytes() > 0:
                await asyncio.sleep(0.05)
                if socket.unsent_bytes() > 0:
                    break
        assert socket.unsent_bytes() > 0
        drained = asyncio.ensure_future(socket.drain())
        await asyncio.sleep(0.05)
        assert not drained.done()
        release.set()
        await asyncio.wait_for(drained, 10)
        await eventually(lambda: socket.unsent_bytes() == 0, "the socket to drain")
    finally:
        release.set()  # the handler must end, or the listener never closes
        socket.close()
        listener.close()
        await listener.wait_closed()


async def tcp_pair(warehouse: Warehouse, **settings: Any) -> tuple[EpServer, EpConnection, EpConnection]:
    listener = await EpServer.listen(warehouse, port=0, transport="tcp")
    client = await EpConnection.connect(f"tcp://127.0.0.1:{listener.port}", **settings)
    await eventually(lambda: len(listener.connections) == 1, "the server's end")
    (server,) = listener.connections
    await eventually(lambda: server.is_authenticated, "the server's handshake")
    return listener, client, server


async def test_a_slow_holder_over_tcp_drops_no_read_reply_and_two_peers_load_from_each_other() -> None:
    warehouse = Warehouse()
    await warehouse.put("sys", MemoryStore())
    await warehouse.open()
    listener, client, server = await tcp_pair(
        warehouse, lease_read_window=16, tensor_chunk_size=256 * 1024
    )
    try:
        # A small bound, so the replies the holder does not read wait behind the guard.
        for side in (client, server):
            side.send_bound = 512 * 1024
            side.lease_read_window = 16
            side.tensor_chunk_size = 256 * 1024
        big = counting((2048, 1024))  # 8 MiB
        other = counting((1024, 1024))  # 4 MiB
        held_by_client = hold(client, server.leases.register_owned_lease(big), big)
        held_by_server = hold(server, client.leases.register_owned_lease(other), other)

        # The holder stops reading for a while.
        reader = client._socket._writer.transport  # type: ignore[union-attr]
        reader.pause_reading()
        loading = held_by_client.load()
        await asyncio.sleep(0.2)
        assert not loading.done()
        reader.resume_reading()
        assert floats(await asyncio.wait_for(loading, 20)) == floats(big)

        # Two peers loading from each other at once.
        a, b = await asyncio.wait_for(
            asyncio.gather(
                hold(client, server.leases.register_owned_lease(big), big).load(),
                held_by_server.load(),
            ),
            20,
        )
        assert floats(a) == floats(big) and floats(b) == floats(other)
        assert server.leases.waiting_reads == 0 and client.leases.waiting_reads == 0
    finally:
        client.close()
        await client.wait_closed()
        await listener.close()
        await warehouse.close()


# ---- loads --------------------------------------------------------------------------------------


async def test_loads_share_one_read_window_per_connection() -> None:
    client, server = await pair(EpConnection(lease_read_window=2, tensor_chunk_size=64))
    a, b = counting((16, 16)), counting((12, 16))
    id_a, id_b = server.leases.register_owned_leases([a, b])
    handle_a, handle_b = hold(client, id_a, a), hold(client, id_b, b)

    send = client._send_composed_request
    most, reads = [0], [0]

    def counted(action: Any, value: Any) -> Any:
        reads[0] += 1
        most[0] = max(most[0], client.leases.outstanding_reads + 1)
        return send(action, value)

    client._send_composed_request = counted  # type: ignore[method-assign]
    loaded_a, loaded_b, region = await asyncio.gather(
        handle_a.load(), handle_b.load(), handle_b.get_region((2, 0), (4, 16))
    )
    assert floats(loaded_a) == floats(a)
    assert floats(loaded_b) == floats(b)
    assert floats(region) == floats(b)[32:96]
    assert reads[0] == 16 + 12 + 4
    assert most[0] == 2
    await closed(client)


async def test_a_stalled_read_fails_the_load_with_timeout_and_frees_the_window() -> None:
    client, server = await pair(EpConnection(lease_stall_timeout=0.1, tensor_chunk_size=64))
    tensor = counting((8, 16))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)

    # The server answers late: after the holder gave up.
    serve = server.leases.serve_read
    loop = asyncio.get_running_loop()
    server.leases.serve_read = lambda callback_id, tdu: loop.call_later(  # type: ignore[method-assign]
        0.25, serve, callback_id, copy.copy(tdu)
    )
    error = await failure(handle.load())
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.TIMEOUT,
        "A read of lease 1 had no reply for 100 ms.",
    )
    assert client.leases.outstanding_reads == 0
    assert client._requests == {}

    await asyncio.sleep(0.3)  # the late replies arrive and are ignored
    server.leases.serve_read = serve  # type: ignore[method-assign]
    assert floats(await handle.load()) == floats(tensor)
    await closed(client)


async def test_a_reply_with_an_age_other_than_0_fails_the_load() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    lease_id = server.leases.register_owned_lease(tensor)
    send_reply = server.send_reply

    def aged(action: Any, callback_id: int, *args: Any) -> None:
        if action == EpPacketReply.COMPLETED:
            args = (UInt64(5), *args[1:])
        send_reply(action, callback_id, *args)

    server.send_reply = aged  # type: ignore[method-assign]
    error = await failure(hold(client, lease_id, tensor).load())
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.TRANSFER_FAILED,
        "Lease 1 was answered with age 5; a lease has one revision, 0.",
    )
    await closed(client)


async def test_a_read_that_fails_fails_the_load_with_transfer_failed() -> None:
    client, _server = await pair()
    handle = hold(client, 7, counting((2, 3)))  # the server owns no lease 7
    error = await failure(handle.load())
    assert (error.code, error.message) == (
        ExceptionCode.TRANSFER_FAILED,
        "Lease 7 could not be read: Lease 7 is not held on this connection.",
    )
    await closed(client)


async def test_a_region_outside_the_head_is_refused_locally() -> None:
    client, _server = await pair()
    handle = hold(client, 1, counting((2, 3)))
    error = await failure(handle.get_region((0, 0), (3, 3)))
    assert error.message == (
        "Lease 1 is Tensor<Float32>[2,3] and has no region of size [3,3] at offset [0,0]."
    )
    # A region without elements needs no read.
    assert as_tensor(await handle.get_region((0, 0), (0, 3))).shape == (0, 3)  # type: ignore[union-attr]
    await closed(client)


async def test_a_strided_array_is_leased_as_a_contiguous_copy() -> None:
    numpy = pytest.importorskip("numpy")
    client, server = await pair()
    array = numpy.arange(32, dtype=numpy.float32).reshape(4, 8)[:, ::2]
    lease_id = server.leases.register_owned_lease(array)
    handle = hold(client, lease_id, Tensor.from_numpy(numpy.ascontiguousarray(array)))
    assert floats(await handle.load()) == [float(v) for v in array.flatten()]
    await closed(client)


# ---- LeaseEnded ---------------------------------------------------------------------------------


async def test_lease_ended_from_the_owner_fails_a_load_in_progress() -> None:
    client, server = await pair()
    server.send_bound = 1024
    fake = Unsent(server)
    tensor = counting((8, 8))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)

    fake.unsent = 1000
    load = handle.load()
    await eventually(lambda: server.leases.waiting_reads > 0, "the reads to wait")
    server.leases.end_owned_leases([lease_id], notify=True)

    error = await failure(load)
    assert (error.code, error.message) == (ExceptionCode.TRANSFER_FAILED, "Lease 1 ended (released).")
    assert handle.is_ended and handle.end_code is None
    assert client.leases.outstanding_reads == 0
    fake.unsent = 0
    await asyncio.sleep(0.05)
    assert client._requests == {}
    await closed(client)


async def test_lease_ended_from_the_holder_releases_the_owners_lease() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    lease_id = server.leases.register_owned_lease(tensor)
    assert server.leases.owned_result_bytes == 24
    handle = hold(client, lease_id, tensor)

    handle.release()
    assert handle.is_released
    await eventually(lambda: server.leases.owned_count == 0, "the release")
    assert server.leases.owned_result_bytes == 0
    sent = len(client._socket.sent)  # type: ignore[union-attr]
    handle.release()  # once
    assert len(client._socket.sent) == sent  # type: ignore[union-attr]
    error = await failure(handle.load())
    assert (error.code, error.message) == (ExceptionCode.TRANSFER_FAILED, "Lease 1 was released.")
    await closed(client)


async def test_lease_ended_from_the_holder_ends_an_argument_lease_with_a_read_waiting() -> None:
    # docs/tensor-arguments.md, "Notification: LeaseEnded" (review-follow-ups.md, item 7): the
    # owner ends the lease whatever it is; reads of it that wait at the owner and reads that
    # arrive later are answered LeaseNotFound; the call it belongs to goes on.
    client, server = await pair()
    client.send_bound = 1024
    fake = Unsent(client)
    tensor = counting((8, 8))
    call = object()
    lease_id = client.leases.register_owned_lease(tensor, call=call)
    other_id = client.leases.register_owned_lease(counting((2,)), call=call)

    fake.unsent = 1000
    waiting = read_raw(server, lease_id, (0, 0), (8, 8))
    await eventually(lambda: client.leases.waiting_reads == 1, "the read to wait")
    server.send(
        EpPacket.compose_notification(
            EpPacketNotification.LEASE_ENDED, compose_lease_ended([lease_id], None)
        )
    )
    await eventually(lambda: not client.leases.owns_lease(lease_id), "the end")
    fake.unsent = 0
    error = await failure(waiting)
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.LEASE_NOT_FOUND,
        f"Lease {lease_id} is not held on this connection.",
    )
    later = await failure(read_raw(server, lease_id, (0, 0), (1, 1)))
    assert later.code == ExceptionCode.LEASE_NOT_FOUND
    # The call goes on: its other lease is served, and it ends at its reply.
    _, value = await read_raw(server, other_id, (0,), (2,))
    assert floats(value) == [0, 1]
    assert client.leases.end_call_leases(call) == [other_id]
    assert client.leases.owned_count == 0
    await closed(client)


async def test_lease_ended_from_the_holder_while_it_reads_ends_the_lease() -> None:
    client, server = await pair()
    server.send_bound = 1024
    fake = Unsent(server)
    tensor = counting((8, 8))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)

    fake.unsent = 1000
    load = handle.load()
    await eventually(lambda: server.leases.waiting_reads > 0, "the reads to wait")
    handle.release()  # sends LeaseEnded while its reads wait at the owner
    await eventually(lambda: server.leases.owned_count == 0, "the end at the owner")
    fake.unsent = 0
    error = await failure(load)
    assert error.code == ExceptionCode.TRANSFER_FAILED
    later = await failure(read_raw(client, lease_id, (0, 0), (1, 1)))
    assert later.code == ExceptionCode.LEASE_NOT_FOUND
    # The reads that waited at the owner are answered LeaseNotFound, which the holder, having
    # given up, drops.
    await eventually(lambda: server.leases.waiting_reads == 0, "the waiting reads answered")
    await closed(client)


async def test_an_empty_region_of_a_lease_is_read_as_a_tensor_of_no_elements() -> None:
    client, server = await pair()
    lease_id = server.leases.register_owned_lease(counting((2, 3)))
    for offset, size in (((0, 0), (0, 3)), ((2, 0), (0, 3)), ((1, 3), (1, 0))):
        age, value = await read_raw(client, lease_id, offset, size)
        tensor = as_tensor(value)
        assert age == 0 and tensor is not None and tensor.shape == size
        assert tensor.to_bytes() == b""
    error = await failure(read_raw(client, lease_id, (3, 0), (0, 3)))
    assert error.message == (
        "Lease 1 is Tensor<Float32>[2,3] and has no region of size [0,3] at offset [3,0]."
    )
    await closed(client)


async def test_a_handle_is_released_by_its_context() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    with hold(client, server.leases.register_owned_lease(tensor), tensor) as handle:
        assert floats(await handle.get_region((1, 0), (1, 3))) == [3, 4, 5]
    assert handle.is_released
    async with hold(client, server.leases.register_owned_lease(tensor), tensor) as other:
        assert not other.is_released
    assert other.is_released
    await eventually(lambda: server.leases.owned_count == 0, "the releases")
    await closed(client)


async def test_lease_ended_is_not_sent_for_an_argument_handle() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    call = object()
    lease_id = client.leases.register_owned_lease(tensor, call=call)
    handle = hold(server, lease_id, tensor, "argument")

    handle.release()
    await asyncio.sleep(0.05)
    assert client.leases.owns_lease(lease_id)
    assert client.leases.end_call_leases(call) == [lease_id]
    assert not client.leases.owns_lease(lease_id)
    await closed(client)


async def test_lease_ended_is_sent_when_the_caller_gives_up() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    call = object()
    lease_id = client.leases.register_owned_lease(tensor, call=call)
    handle = hold(server, lease_id, tensor, "argument")

    client.leases.end_call_leases(call, give_up=True)
    await eventually(lambda: handle.is_ended, "the server to see the end")
    assert handle.end_code is None
    error = await failure(handle.get_region((0, 0), (1, 1)))
    assert error.code == ExceptionCode.TRANSFER_FAILED
    await closed(client)


async def test_lease_ended_ignores_unknown_ids_and_a_notification_it_cannot_read() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)

    def send(value: bytes) -> None:
        client.send(EpPacket.compose_notification(EpPacketNotification.LEASE_ENDED, value))

    send(compose_lease_ended([99, 100], None))  # 99: the server's parity, not live; 100: the client's
    send(compose_lease_ended([5], 1234))  # an unknown code
    send(bytes([0x4A, 0x01, 0x00]))  # not [Leases, Code]
    await asyncio.sleep(0.05)
    assert client.is_connected and server.is_connected
    assert server.leases.owned_count == 1
    assert floats(await handle.load()) == floats(tensor)
    await closed(client)


async def test_an_unknown_end_code_is_kept_as_its_number() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)
    server.leases.end_owned_leases([lease_id], code=1234)
    await eventually(lambda: handle.is_ended, "the end")
    assert handle.end_code == 1234
    assert (await failure(handle.load())).message == "Lease 1 ended (1234)."
    await closed(client)


# ---- idle deadlines -----------------------------------------------------------------------------


async def test_a_result_lease_nobody_reads_ends_with_lease_ended_timeout() -> None:
    client, server = await pair(server=EpConnection(lease_idle_timeout=0.1))
    tensor = counting((2, 3))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)

    await eventually(lambda: handle.is_ended, "the idle timeout")
    assert handle.end_code == ExceptionCode.TIMEOUT
    assert server.leases.owned_count == 0
    error = await failure(handle.load())
    assert (error.code, error.message) == (ExceptionCode.TRANSFER_FAILED, "Lease 1 ended (Timeout).")
    await closed(client)


async def test_idle_deadlines_start_again_with_reads_and_stop_while_a_read_waits_or_a_call_names_the_lease() -> None:
    # By reference, so that the tensor a return to owner resolves to can be told by identity.
    client, server = await pair(
        server=EpConnection(lease_idle_timeout=0.15, lease_copies=LeaseCopies.NONE)
    )
    server.send_bound = 1024
    fake = Unsent(server)
    tensor = counting((8, 8))
    lease_id = server.leases.register_owned_lease(tensor)

    for row in range(4):
        await asyncio.sleep(0.075)
        await read_raw(client, lease_id, (row, 0), (1, 8))
    assert server.leases.owns_lease(lease_id)

    # A read waiting behind the guard keeps it.
    fake.unsent = 1000
    waiting = read_raw(client, lease_id, (0, 0), (8, 8))
    await asyncio.sleep(0.25)
    assert server.leases.owns_lease(lease_id)
    fake.unsent = 0
    await waiting

    # So does a call in progress that names it as a return to owner.
    done = server.leases.name_in_call([lease_id])
    assert server.leases.resolve_returned(lease_id) is tensor
    await asyncio.sleep(0.25)
    assert server.leases.owns_lease(lease_id)
    done()
    done()  # once
    await eventually(lambda: not server.leases.owns_lease(lease_id), "the deadline after the call")
    assert server.leases.resolve_returned(lease_id) is None
    await closed(client)


async def test_idle_deadlines_do_not_apply_to_argument_leases_or_when_they_are_off() -> None:
    client, _server = await pair(EpConnection(lease_idle_timeout=0.05))
    argument = client.leases.register_owned_lease(counting((2,)), call=object())
    client.lease_idle_timeout = 0
    result = client.leases.register_owned_lease(counting((2,)))
    await asyncio.sleep(0.15)
    assert client.leases.owns_lease(argument) and client.leases.owns_lease(result)
    await closed(client)


# ---- owner bounds -------------------------------------------------------------------------------


async def test_result_leases_are_refused_past_the_bytes_the_count_and_the_process_bound() -> None:
    warehouse = Warehouse()
    client, server = await pair(server=EpConnection(warehouse=warehouse))
    leases = server.leases
    server.maximum_leased_bytes = 100
    leases.register_owned_lease(counting((16,)))  # 64 bytes
    with pytest.raises(RemoteParserLimitError, match=r"connection past maximumLeasedBytes \(100\)"):
        leases.register_owned_leases([counting((4,)), counting((8,))])
    assert leases.owned_count == 1  # none of the two

    server.maximum_leased_bytes = 0
    server.maximum_leases = 2
    leases.register_owned_lease(counting((1,)))
    with pytest.raises(RemoteParserLimitError, match=r"1 more lease would take the connection past maximumLeases \(2\)"):
        leases.register_owned_lease(counting((1,)))
    # An argument lease counts against neither.
    leases.register_owned_lease(counting((1000,)), call=object())

    server.maximum_leases = 0
    warehouse.maximum_leased_bytes = 80
    assert warehouse.leased_bytes == 68
    with pytest.raises(RemoteParserLimitError, match=r"process past maximumLeasedBytes \(80\)"):
        leases.register_owned_lease(counting((4,)))
    await closed(client)
    await eventually(lambda: warehouse.leased_bytes == 0, "the server's end to close")


async def test_a_tensor_is_copied_when_it_is_leased_with_lease_copies() -> None:
    client, server = await pair(server=EpConnection(lease_copies=True))
    tensor = counting((2, 3))
    lease_id = server.leases.register_owned_lease(tensor)
    tensor.assign_region(TensorRegion((0, 0), Tensor.from_values(t.f32, (2, 3), [-1.0] * 6)))
    assert floats((await read_raw(client, lease_id, (0, 0), (2, 3)))[1]) == [0, 1, 2, 3, 4, 5]
    await closed(client)


async def test_a_message_registers_all_of_its_leases_or_none() -> None:
    warehouse = Warehouse()
    client, server = await pair(server=EpConnection(warehouse=warehouse, lease_copies=True))
    leases = server.leases

    class Failing(Tensor):
        __slots__ = ()

        def copy(self) -> Tensor:
            raise MemoryError("Array buffer allocation failed")

    a = counting((4, 4))
    b = Failing(t.f32, (8, 8), bytearray(256))
    with pytest.raises(MemoryError, match="Array buffer allocation failed"):
        leases.register_owned_leases([a, b])
    assert (leases.owned_count, leases.owned_result_bytes) == (0, 0)

    # An id that cannot be given after the first was: the first is taken back.
    server.lease_copies = False
    warehouse.maximum_leased_bytes = 1024
    allocate = leases._allocate_id
    given = [0]

    def failing_id() -> int:
        given[0] += 1
        if given[0] == 2:
            raise OverflowError("Every lease id of this side is live.")
        return allocate()

    leases._allocate_id = failing_id  # type: ignore[method-assign]
    with pytest.raises(OverflowError, match="Every lease id"):
        leases.register_owned_leases([a, counting((8, 8))])
    assert (leases.owned_count, leases.owned_result_bytes, warehouse.leased_bytes) == (0, 0, 0)
    # Its bytes left the process bound too: 1024 bytes fit again.
    leases._allocate_id = allocate  # type: ignore[method-assign]
    assert len(leases.register_owned_leases([counting((16, 16))])) == 1
    await closed(client)


async def test_registration_is_refused_on_a_connection_that_has_closed() -> None:
    client, server = await pair()
    client.close()
    await eventually(lambda: not server.is_connected, "the server's close")
    with pytest.raises(AsyncException) as refused:
        server.leases.register_owned_lease(counting((2, 3)))
    error = refused.value
    assert (error.code, error.message) == (ExceptionCode.TRANSFER_FAILED, "The connection has closed.")
    assert server.leases.owned_count == 0


# ---- loading the leased values of a call --------------------------------------------------------


async def test_a_result_is_loaded_releasing_each_lease_or_refused_above_maximum_result_load() -> None:
    client, server = await pair()
    a, b = counting((4, 4)), counting((2, 2))
    ids = server.leases.register_owned_leases([a, b])
    handles = [hold(client, ids[0], a), hold(client, ids[1], b)]
    tensors = await client.leases.load_result(handles)
    assert [floats(tensor) for tensor in tensors] == [floats(a), floats(b)]
    await eventually(lambda: server.leases.owned_count == 0, "the releases")

    client.maximum_result_load = 64
    ids = server.leases.register_owned_leases([a, b])
    handles = [hold(client, ids[0], a), hold(client, ids[1], b)]
    error = await failure(client.leases.load_result(handles))
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.PARSER_LIMIT_EXCEEDED,
        "The leased result is 80 bytes, above maximumResultLoad (64).",
    )
    await eventually(lambda: server.leases.owned_count == 0, "the releases")
    await closed(client)


async def test_a_failed_load_of_a_result_releases_the_other_leases() -> None:
    client, server = await pair()
    a = counting((4, 4))
    (lease_id,) = server.leases.register_owned_leases([a])
    handles = [hold(client, lease_id, a), hold(client, 9, a)]  # no lease 9
    error = await failure(client.leases.load_result(handles))
    assert error.code == ExceptionCode.TRANSFER_FAILED
    await eventually(lambda: server.leases.owned_count == 0, "the release")
    await closed(client)


async def test_arguments_are_loaded_after_they_are_admitted() -> None:
    client, server = await pair()
    tensor = counting((4, 4))  # 64 bytes
    lease_id = client.leases.register_owned_lease(tensor, call=object())
    handle = hold(server, lease_id, tensor, "argument")

    tensors, admission = await server.leases.load_arguments([handle])
    assert floats(tensors[0]) == floats(tensor)
    assert isinstance(admission, LeaseAdmission) and admission.bytes == 64
    assert server.leases.admitted_argument_load == 64
    admission.release()
    server.leases.end_handles([handle])
    assert server.leases.admitted_argument_load == 0
    assert handle.is_released
    await asyncio.sleep(0.05)
    assert client.leases.owns_lease(lease_id)  # nothing was sent
    await closed(client)


async def test_argument_load_is_admitted_first_come_first_served() -> None:
    client, server = await pair(server=EpConnection(maximum_argument_load=150, lease_stall_timeout=0.1))
    leases = server.leases

    error = await failure(leases.admit_arguments(151))
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.PARSER_LIMIT_EXCEEDED,
        "The leased arguments of the call are 151 bytes, above maximumArgumentLoad (150).",
    )

    first = await leases.admit_arguments(100)
    error = await failure(leases.admit_arguments(100))
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.TIMEOUT,
        "The call waited 100 ms for 100 bytes of argument load.",
    )

    waiting = leases.admit_arguments(100)
    later = leases.admit_arguments(10)  # behind the one waiting, though it would fit
    await asyncio.sleep(0.02)
    assert not later.done()
    first.release()
    first.release()  # once
    assert (await waiting).bytes == 100
    assert (await later).bytes == 10
    assert leases.admitted_argument_load == 110
    await closed(client)


async def test_a_call_that_gives_up_waiting_for_admission_leaves_its_place() -> None:
    client, server = await pair(server=EpConnection(maximum_argument_load=100, lease_stall_timeout=0))
    leases = server.leases
    first = await leases.admit_arguments(100)
    tensor = counting((4,))
    handle = hold(server, client.leases.register_owned_lease(tensor, call=object()), tensor, "argument")
    gave_up = asyncio.ensure_future(leases.load_arguments([handle]))
    await asyncio.sleep(0.02)
    gave_up.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gave_up
    later = leases.admit_arguments(50)
    first.release()
    assert (await later).bytes == 50
    assert leases.admitted_argument_load == 50
    await closed(client)


# ---- sessions -----------------------------------------------------------------------------------


async def test_every_handle_is_dead_at_the_close_even_after_the_same_object_has_a_new_session() -> None:
    client, server = await pair()
    tensor = counting((2, 3))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)
    await handle.load()
    assert client.leases.is_session_handle(handle)
    token = client.leases.session_token
    assert client.leases.is_session(token)

    server.close()
    await eventually(lambda: not client.is_connected, "the client to see the close")
    assert handle.is_dead and handle.is_ended
    assert not client.leases.is_session_handle(handle)
    assert not client.leases.is_session(token)
    for read in (handle.load(), handle.get_region((0, 0), (1, 1))):
        error = await failure(read)
        assert (error.code, error.message) == (
            ExceptionCode.TRANSFER_FAILED,
            "Lease 1 belongs to a session that has closed.",
        )

    # The same connection object, a new session: ids are allocated from the start again, and
    # the old handle must not end lease 1 of the new one.
    _, server = await pair(client=client)
    assert server.leases.register_owned_lease(tensor) == 1
    sent = len(client._socket.sent)  # type: ignore[union-attr]
    handle.release()
    await asyncio.sleep(0.05)
    assert len(client._socket.sent) == sent  # type: ignore[union-attr]
    assert server.leases.owns_lease(1)
    with pytest.raises(LookupError):
        client.leases.owned_lease_ref(1)
    assert not client.leases.is_session(token)
    await closed(client)


async def test_a_load_in_flight_fails_with_transfer_failed_at_the_close() -> None:
    client, server = await pair()
    server.send_bound = 1024
    fake = Unsent(server)
    tensor = counting((8, 8))
    lease_id = server.leases.register_owned_lease(tensor)
    handle = hold(client, lease_id, tensor)
    fake.unsent = 1000
    load = handle.load()
    await eventually(lambda: server.leases.waiting_reads > 0, "the reads to wait")
    client.close()
    error = await failure(load)
    assert (error.code, error.message) == (ExceptionCode.TRANSFER_FAILED, "Connection closed.")
    assert client.leases.outstanding_reads == 0
    await eventually(
        lambda: server.leases.owned_count == 0 and server.leases.waiting_reads == 0, "the server"
    )


async def test_waiting_admissions_fail_at_the_close() -> None:
    client, server = await pair(server=EpConnection(maximum_argument_load=10))
    await server.leases.admit_arguments(10)
    waiting = server.leases.admit_arguments(5)
    client.close()
    error = await failure(waiting)
    assert (error.code, error.message) == (ExceptionCode.TRANSFER_FAILED, "Connection closed.")
    await eventually(lambda: server.leases.admitted_argument_load == 0, "the server")


# ---- the process bound on argument loads ----------------------------------------------------------


async def process_pair(
    warehouse: Warehouse, **settings: Any
) -> tuple[EpConnection, EpConnection]:
    """A client and the server's end of its connection, the server bound to ``warehouse``."""
    return await pair(server=EpConnection(warehouse=warehouse, **settings))


async def test_a_call_above_the_process_bound_alone_is_refused_before_any_read() -> None:
    warehouse = Warehouse()
    warehouse.maximum_argument_load = 8192
    client, server = await process_pair(warehouse, maximum_argument_load=32768)
    error = await failure(server.leases.admit_arguments(16384))
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.PARSER_LIMIT_EXCEEDED,
        (
            "The leased arguments of the call are 16384 bytes, above maximumArgumentLoad of "
            "this process (8192)."
        ),
    )
    # Above both alone: the connection's message.
    server.maximum_argument_load = 8192
    error = await failure(server.leases.admit_arguments(16384))
    assert error.message == (
        "The leased arguments of the call are 16384 bytes, above maximumArgumentLoad (8192)."
    )
    assert (server.leases.admitted_argument_load, warehouse.argument_load) == (0, 0)
    await closed(client)


async def test_a_call_on_a_second_connection_waits_for_the_first_and_is_admitted_in_order() -> None:
    warehouse = Warehouse()
    warehouse.maximum_argument_load = 150
    client_a, server_a = await process_pair(warehouse, lease_stall_timeout=0)
    client_b, server_b = await process_pair(warehouse, lease_stall_timeout=0)

    first = await server_a.leases.admit_arguments(100)
    assert server_a.leases.process_argument_load == 100
    assert server_b.leases.process_argument_load == 100
    waiting = server_b.leases.admit_arguments(100)
    later = server_a.leases.admit_arguments(10)  # behind the one waiting, though it would fit
    await asyncio.sleep(0.02)
    assert not waiting.done() and not later.done()
    # While it waits for the process, a call counts against its connection.
    assert server_b.leases.admitted_argument_load == 100
    assert server_a.leases.admitted_argument_load == 110

    first.release()
    first.release()  # once
    assert (await waiting).bytes == 100
    assert (await later).bytes == 10
    assert warehouse.argument_load == 110
    (await waiting).release()
    (await later).release()
    assert warehouse.argument_load == 0
    assert server_a.leases.admitted_argument_load == server_b.leases.admitted_argument_load == 0
    await closed(client_a)
    await closed(client_b)


async def test_a_call_waiting_for_the_process_times_out_after_the_stall_timeout() -> None:
    warehouse = Warehouse()
    warehouse.maximum_argument_load = 16384
    client_a, server_a = await process_pair(warehouse)
    client_b, server_b = await process_pair(warehouse, lease_stall_timeout=0.1)
    held = await server_a.leases.admit_arguments(8192)
    error = await failure(server_b.leases.admit_arguments(12288))
    assert (error.type, error.code, error.message) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.TIMEOUT,
        "The call waited 100 ms for 12288 bytes of argument load.",
    )
    # It left both counts, and the next call fits.
    assert server_b.leases.admitted_argument_load == 0
    assert warehouse.argument_load == 8192
    assert (await server_b.leases.admit_arguments(8192)).bytes == 8192
    held.release()
    await closed(client_a)
    await closed(client_b)


async def test_a_call_that_gives_up_waiting_for_the_process_leaves_both_counts() -> None:
    warehouse = Warehouse()
    warehouse.maximum_argument_load = 100
    client_a, server_a = await process_pair(warehouse, lease_stall_timeout=0)
    client_b, server_b = await process_pair(warehouse, lease_stall_timeout=0)
    first = await server_a.leases.admit_arguments(100)
    tensor = counting((4,))
    handle = hold(
        server_b, client_b.leases.register_owned_lease(tensor, call=object()), tensor, "argument"
    )
    gave_up = asyncio.ensure_future(server_b.leases.load_arguments([handle]))
    await eventually(lambda: server_b.leases.admitted_argument_load == 16, "the wait")
    gave_up.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gave_up
    assert server_b.leases.admitted_argument_load == 0
    later = server_b.leases.admit_arguments(50)
    first.release()
    assert (await later).bytes == 50
    assert warehouse.argument_load == 50
    await closed(client_a)
    await closed(client_b)


async def test_a_connection_that_closes_gives_back_what_the_process_counted_for_it() -> None:
    warehouse = Warehouse()
    warehouse.maximum_argument_load = 100
    client_a, server_a = await process_pair(warehouse, lease_stall_timeout=0)
    client_b, server_b = await process_pair(warehouse, lease_stall_timeout=0)
    client_c, server_c = await process_pair(warehouse, lease_stall_timeout=0)
    held = await server_a.leases.admit_arguments(60)
    waiting_a = server_a.leases.admit_arguments(60)  # waits for the process
    waiting_b = server_b.leases.admit_arguments(80)  # behind it
    await asyncio.sleep(0.02)
    assert not waiting_a.done() and not waiting_b.done()

    client_a.close()
    error = await failure(waiting_a)
    assert (error.code, error.message) == (ExceptionCode.TRANSFER_FAILED, "Connection closed.")
    # The calls of the closed connection left both counts: the one behind them is admitted.
    assert (await waiting_b).bytes == 80
    assert warehouse.argument_load == 80
    held.release()  # of the closed session: given back already
    assert warehouse.argument_load == 80
    waiting_c = server_c.leases.admit_arguments(40)
    await asyncio.sleep(0.02)
    assert not waiting_c.done()
    (await waiting_b).release()
    assert (await waiting_c).bytes == 40
    assert warehouse.argument_load == 40
    await closed(client_b)
    await closed(client_c)


async def test_a_process_bound_of_0_is_no_bound_and_no_warehouse_is_no_process_bound() -> None:
    warehouse = Warehouse()
    warehouse.maximum_argument_load = 0
    client, server = await process_pair(warehouse, maximum_argument_load=0)
    big = await server.leases.admit_arguments(4 * 1024 * 1024 * 1024)
    assert warehouse.argument_load == 4 * 1024 * 1024 * 1024
    big.release()
    assert warehouse.argument_load == 0
    await closed(client)

    client, server = await pair(server=EpConnection(maximum_argument_load=0))
    assert server.warehouse is None
    assert (await server.leases.admit_arguments(4 * 1024 * 1024 * 1024)).bytes > 0
    assert server.leases.process_argument_load == 0
    await closed(client)


# ---- settings -----------------------------------------------------------------------------------


def test_the_settings_have_the_defaults_of_the_document() -> None:
    connection = EpConnection()
    assert connection.maximum_argument_load == 256 * 1024 * 1024
    assert connection.maximum_result_load == 256 * 1024 * 1024
    assert connection.maximum_leased_bytes == 256 * 1024 * 1024
    assert connection.maximum_leases == 1024
    assert connection.lease_idle_timeout == 60.0
    assert connection.maximum_pending_lease_reads == 64
    assert connection.lease_copies is LeaseCopies.RESULTS
    assert connection.lease_read_window == 4
    assert connection.lease_stall_timeout == 30.0
    assert connection.inline_tensor_limit == 0
    assert connection.send_bound == 16 * 1024 * 1024
    # The process bounds: 1 GiB each (docs/review-follow-ups.md, item 3); the bound on result
    # leases was 0, unset, until then.
    assert Warehouse().maximum_leased_bytes == 1024 * 1024 * 1024
    assert Warehouse().maximum_argument_load == 1024 * 1024 * 1024

    configured = EpConnection(
        inline_tensor_limit=1000, maximum_leases=3, lease_idle_timeout=5, lease_stall_timeout=7
    )
    assert (
        configured.inline_tensor_limit,
        configured.maximum_leases,
        configured.lease_idle_timeout,
        configured.lease_stall_timeout,
    ) == (1000, 3, 5, 7)


async def test_a_client_connects_with_the_lease_settings() -> None:
    warehouse = Warehouse()
    await warehouse.put("sys", MemoryStore())
    await warehouse.open()
    listener, client, server = await tcp_pair(
        warehouse, inline_tensor_limit=1000, maximum_leases=3, lease_read_window=2
    )
    try:
        assert (client.inline_tensor_limit, client.maximum_leases, client.lease_read_window) == (
            1000,
            3,
            2,
        )
        assert (client.lease_parity, server.lease_parity) == (0, 1)
    finally:
        client.close()
        await client.wait_closed()
        await listener.close()
        await warehouse.close()
