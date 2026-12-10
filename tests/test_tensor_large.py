"""Tensors beyond one packet and region writes from a client (docs/tensor-large.md and
docs/tensor-region-writes.md of esiur-dotnet): heads, chunk plans, the three states of a tensor
property on a proxy, loading while the node writes, and ``SetPropertyRegion``.

The byte vectors were composed by esiur-dotnet. The connection tests run a Python client against
a Python node, in memory and over a real socket.
"""

from __future__ import annotations

import asyncio
import logging
import random
import sys
from collections.abc import Callable
from typing import Any

import pytest
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    ParsedTdu,
    ParserError,
    Tensor,
    TensorHead,
    TensorRegion,
    TruIdentifier,
    TypedList,
    UInt16,
    UInt32,
    UInt64,
    as_tensor,
    compose,
    parse,
    parse_state_with_length,
    parse_with_state,
    plan_box_chunks,
    plan_chunks,
    t,
)
from esiur.data.tensor_chunks import Chunk
from esiur.data.tensor_head import try_read_head
from esiur.net import (
    EpConnection,
    EpResource,
    EpServer,
    ParserConfiguration,
    PropertyModification,
    TensorState,
)
from esiur.net.packets import EpPacket, EpPacketMethod, EpPacketReply, EpPacketRequest
from esiur.resource import MemoryStore, Property, Resource, Warehouse
from esiur.security import AllowAll

# ---- vectors composed by esiur-dotnet ----------------------------------------------------------

TENSOR_2X3 = "8823490a0202000000030000000000803f0000004000004040000080400000a0400000c040"
HEADS: list[tuple[int, tuple[int, ...], str]] = [
    (TruIdentifier.FLOAT32, (2, 3), "880b490a020200000003000000"),
    (TruIdentifier.INT16, (4,), "880749070104000000"),
    (TruIdentifier.FLOAT64, (1000, 768), "880b490d02e803000000030000"),
    (TruIdentifier.UINT8, (70000, 3, 2), "880f490303701101000300000002000000"),
]
# [age=12u64, row tensor Float32[1,3] 7,8,9]
GET_REGION_REPLY = "4a1b080c8817490a0201000000030000000000e0400000004100001041"
# revision 13u64
SET_REGION_REPLY = "080d"
# [rid=7u32, index=2u16, offset=[1,0], size=[1,3]]
GET_REGION_ARGS = "4a0e08070802880448080100c8020103"
# [rid=7u32, index=2u16, null, offset=[1,0], row]
SET_REGION_ARGS = (
    "4a2408070802008804480801008817490a0201000000030000000000e0400000004100001041"
)
# [rid=7u32, index=2u16, 9u64, offset=[1,0], row]
SET_REGION_ARGS_BASE_9 = (
    "4a250807080208098804480801008817490a0201000000030000000000e0400000004100001041"
)


def row_789() -> Tensor:
    return Tensor.from_values(t.f32, (1, 3), [7, 8, 9])


def same_elements(first: Any, second: Any) -> bool:
    """Whether two tensors are the same memory. Under the NumPy mapping a tensor is an
    ``ndarray`` and every ``as_tensor`` of it makes a new view object, so the objects that own
    the buffers are compared by the memory they share."""
    a, b = as_tensor(first), as_tensor(second)
    assert a is not None and b is not None
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(a.data.obj, numpy.ndarray):
        return isinstance(b.data.obj, numpy.ndarray) and bool(
            numpy.shares_memory(a.data.obj, b.data.obj)
        )
    return a.data.obj is b.data.obj


def values_of(value: Any) -> list[Any]:
    tensor = as_tensor(value)
    assert tensor is not None
    return tensor.values()


# ---- heads -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("element", "shape", "vector"), HEADS)
def test_a_head_is_read_and_composed_as_esiur_dotnet_does(
    element: int, shape: tuple[int, ...], vector: str
) -> None:
    data = bytes.fromhex(vector)
    head, used = parse_state_with_length(data)
    assert used == len(data)
    assert isinstance(head, TensorHead)
    assert (head.element, head.shape) == (element, shape)
    assert compose(TensorHead(element, shape)).hex() == vector
    assert TensorHead(element, shape).compose().hex() == vector


def test_a_head_is_the_descriptor_of_its_tensor_and_no_content() -> None:
    tensor = Tensor.from_values(t.f32, (2, 3), [1, 2, 3, 4, 5, 6])
    whole = compose(tensor)
    assert whole.hex() == TENSOR_2X3
    head = compose(TensorHead.of(tensor))
    # The same descriptor, 24 bytes of elements fewer, and a shorter length.
    assert len(head) == len(whole) - 24
    assert head[2:] == whole[2 : len(head)]

    read = try_read_head(ParsedTdu.parse(head))
    assert read is not None
    assert read.element == TruIdentifier.FLOAT32
    assert read.shape == (2, 3)
    assert read.length == 6
    assert read.byte_length == 24
    assert str(read) == "Tensor<Float32>[2,3]"
    assert read == TensorHead.of(tensor)

    large = TensorHead(t.u8, (70000, 3, 2))
    assert large.byte_length == 420000


def test_a_head_is_a_parse_error_where_a_value_is_expected() -> None:
    head = compose(TensorHead(t.i16, (4,)))
    with pytest.raises(ParserError):
        parse(head)
    # In a list, too: only the state of a property may be a head.
    with pytest.raises(ParserError):
        parse(compose([1, TensorHead(t.i16, (4,))]))
    with pytest.raises(ParserError):
        parse(compose({"weights": TensorHead(t.i16, (4,))}))
    # The state of a property is one item of a notification, and no other.
    values = compose([1, TensorHead(t.i16, (4,))])
    assert parse_with_state(values, state_index=1) == [1, TensorHead(t.i16, (4,))]
    with pytest.raises(ParserError):
        parse_with_state(values, state_index=0)
    # And never inside the state.
    with pytest.raises(ParserError):
        parse_state_with_length(compose([TensorHead(t.i16, (4,))]))
    with pytest.raises(ParserError):
        parse_with_state(compose([1, [TensorHead(t.i16, (4,))]]), state_index=1)
    # A head above the allocation limit is still a head: it allocates nothing.
    big = compose(TensorHead(t.f64, (1000, 768)))
    assert parse_state_with_length(big, maximum_allocation_size=1024)[0].byte_length == 6144000


def test_a_tensor_without_elements_is_never_a_head() -> None:
    with pytest.raises(ValueError, match="A tensor without elements has no head."):
        TensorHead(t.f32, (0, 3))
    empty = compose(Tensor(t.f32, (0, 3), b""))
    assert try_read_head(ParsedTdu.parse(empty)) is None
    value, _ = parse_state_with_length(empty)
    assert as_tensor(value).shape == (0, 3)  # type: ignore[union-attr]
    assert as_tensor(parse(empty)).shape == (0, 3)  # type: ignore[union-attr]


# ---- request and reply vectors -----------------------------------------------------------------


def test_the_vectors_of_esiur_dotnet_are_read() -> None:
    assert values_of(parse(bytes.fromhex(TENSOR_2X3))) == [1, 2, 3, 4, 5, 6]

    age, region = parse(bytes.fromhex(GET_REGION_REPLY))
    assert age == 12
    assert as_tensor(region).shape == (1, 3)  # type: ignore[union-attr]
    assert values_of(region) == [7, 8, 9]

    assert parse(bytes.fromhex(SET_REGION_REPLY)) == 13

    # The size follows the offset as a type continuation.
    assert "c8020103" in GET_REGION_ARGS
    assert parse(bytes.fromhex(GET_REGION_ARGS)) == [7, 2, [1, 0], [1, 3]]

    rid, index, base, offset, row = parse(bytes.fromhex(SET_REGION_ARGS))
    assert (rid, index, base, offset) == (7, 2, None, [1, 0])
    assert values_of(row) == [7, 8, 9]
    rid, index, base, offset, row = parse(bytes.fromhex(SET_REGION_ARGS_BASE_9))
    assert (rid, index, base, offset) == (7, 2, 9, [1, 0])
    assert values_of(row) == [7, 8, 9]


def test_the_values_are_composed_to_the_bytes_of_esiur_dotnet() -> None:
    assert compose([UInt64(12), row_789()]).hex() == GET_REGION_REPLY
    assert compose(UInt64(13)).hex() == SET_REGION_REPLY
    assert (
        compose(
            [UInt32(7), UInt16(2), TypedList(t.u32, [1, 0]), TypedList(t.u32, [1, 3])]
        ).hex()
        == GET_REGION_ARGS
    )
    assert (
        compose([UInt32(7), UInt16(2), None, TypedList(t.u32, [1, 0]), row_789()]).hex()
        == SET_REGION_ARGS
    )
    assert (
        compose([UInt32(7), UInt16(2), UInt64(9), TypedList(t.u32, [1, 0]), row_789()]).hex()
        == SET_REGION_ARGS_BASE_9
    )


async def test_the_proxy_sends_the_request_bytes_of_esiur_dotnet() -> None:
    connection = EpConnection()
    socket, _ = MemorySocket.pair()
    connection.assign(socket)

    def request(action: EpPacketRequest) -> str:
        packet = EpPacket()
        sent = socket.sent[-1]
        assert packet.parse(sent) == len(sent)
        assert packet.method == EpPacketMethod.REQUEST
        assert packet.action == action
        assert packet.tdu is not None
        return packet.tdu.tdu_bytes.hex()

    connection.get_property_region(7, 2, (1, 0), (1, 3), lambda age, region: None, lambda error: None)
    assert request(EpPacketRequest.GET_PROPERTY_REGION) == GET_REGION_ARGS

    writes = [
        asyncio.ensure_future(connection.set_property_region(7, 2, None, (1, 0), row_789())),
        asyncio.ensure_future(connection.set_property_region(7, 2, 9, (1, 0), row_789())),
    ]
    await asyncio.sleep(0)
    assert request(EpPacketRequest.SET_PROPERTY_REGION) == SET_REGION_ARGS_BASE_9
    sent = socket.sent[-2]
    packet = EpPacket()
    packet.parse(sent)
    assert packet.tdu is not None and packet.tdu.tdu_bytes.hex() == SET_REGION_ARGS
    connection.close()
    await connection.wait_closed()
    for write in writes:
        with pytest.raises(AsyncException):
            await write


# ---- chunks ------------------------------------------------------------------------------------


def text(chunks: list[Chunk]) -> str:
    return " ".join(
        ",".join(map(str, offset)) + "+" + ",".join(map(str, size)) for offset, size in chunks
    )


def test_chunks_are_slabs_of_whole_rows() -> None:
    assert (
        text(plan_chunks((64, 256), 4, 16 * 1024))
        == "0,0+16,256 16,0+16,256 32,0+16,256 48,0+16,256"
    )
    # The last slab takes what is left.
    assert text(plan_chunks((7, 4), 2, 24)) == "0,0+3,4 3,0+3,4 6,0+1,4"
    # Everything in one chunk when it fits.
    assert text(plan_chunks((7, 4), 2, 56)) == "0,0+7,4"


def test_a_row_that_is_too_large_is_cut_along_the_next_dimension() -> None:
    # Rows of 10 elements and chunks of 4.
    assert (
        text(plan_chunks((2, 10), 4, 16))
        == "0,0+1,4 0,4+1,4 0,8+1,2 1,0+1,4 1,4+1,4 1,8+1,2"
    )
    # Three dimensions: a plane of 6 does not fit 4, a row of 3 does.
    assert (
        text(plan_chunks((2, 2, 3), 1, 4))
        == "0,0,0+1,1,3 0,1,0+1,1,3 1,0,0+1,1,3 1,1,0+1,1,3"
    )
    # An element larger than the bound is a chunk of its own.
    assert text(plan_chunks((2,), 8, 4)) == "0+1 1+1"


def test_chunks_of_a_box_keep_its_offset() -> None:
    assert text(plan_box_chunks((8, 2), (5, 3), 4, 24)) == "8,2+2,3 10,2+2,3 12,2+1,3"
    assert plan_box_chunks((0, 0), (0, 3), 4, 24) == []
    with pytest.raises(ValueError, match="rank"):
        plan_box_chunks((0,), (1, 1), 4, 24)


def test_chunks_cover_the_box_once() -> None:
    generator = random.Random(7)
    for _ in range(200):
        rank = generator.randint(1, 4)
        shape = [generator.randint(1, 6) for _ in range(rank)]
        offset = [generator.randint(0, 3) for _ in range(rank)]
        element = generator.choice([1, 2, 4, 8])
        bound = generator.randint(1, 64)
        seen: set[tuple[int, ...]] = set()
        for start, size in plan_box_chunks(offset, shape, element, bound):
            count = 1
            for extent in size:
                count *= extent
            assert count == 1 or count * element <= bound
            cells = [()]  # type: list[tuple[int, ...]]
            for first, extent in zip(start, size, strict=True):
                cells = [cell + (first + i,) for cell in cells for i in range(extent)]
            assert not seen.intersection(cells)
            seen.update(cells)
        total = 1
        for extent in shape:
            total *= extent
        assert len(seen) == total
        assert all(
            low <= cell[d] < low + shape[d] for cell in seen for d, low in enumerate(offset)
        )


# ---- the exception code and the marker ---------------------------------------------------------


def test_revision_conflict_follows_cursor_expired() -> None:
    assert ExceptionCode.CURSOR_EXPIRED == 46
    assert ExceptionCode.REVISION_CONFLICT == 47
    assert EpPacketRequest.SET_PROPERTY_REGION == 0x5
    assert EpPacketRequest.GET_PROPERTY_REGION == 0x6


def test_a_read_only_property_cannot_be_region_writable() -> None:
    with pytest.raises(Exception, match="is read-only and cannot be region writable") as refused:

        class Broken(Resource):
            weights = Property(t.tensor(t.f32, (2, 3)), read_only=True, region_writable=True)

    assert "`Broken.weights`" in str(refused.value.__cause__ or refused.value)


# ---- a node and a client -----------------------------------------------------------------------

ROWS = 64
COLUMNS = 256
#: Below the 65536 bytes of ``weights``.
CLIENT_ALLOCATION_LIMIT = 16 * 1024


def zeros(*shape: int) -> Tensor:
    count = 1
    for extent in shape:
        count *= extent
    return Tensor(t.f32, shape, bytearray(count * 4))


def filled(value: float, *shape: int) -> Tensor:
    count = 1
    for extent in shape:
        count *= extent
    return Tensor.from_values(t.f32, shape, [value] * count)


class LargeNode(Resource):
    # 65536 bytes: above the allocation limit the tests give the client.
    weights = Property(
        t.tensor(t.f32, (ROWS, COLUMNS)),
        default_factory=lambda: zeros(ROWS, COLUMNS),
        region_writable=True,
    )
    # Writable as a whole, and not by regions.
    plain = Property(t.tensor(t.f32, (2, 3)), default_factory=lambda: zeros(2, 3))
    counter = Property(t.i32, default=0)

    #: When set, the resource refuses region writes with this message.
    refusal: str | None = None
    region_writes = 0
    last_write: tuple[str, TensorRegion, Any] | None = None

    def on_region_writing(self, name: str, region: TensorRegion, sender: Any) -> None:
        if self.refusal is not None:
            raise RuntimeError(self.refusal)
        self.region_writes += 1
        self.last_write = (name, region, sender)

    def fill_rows(self, row: int, count: int, value: float) -> None:
        tensor = as_tensor(self.weights)
        assert tensor is not None and self.instance is not None
        tensor.assign_region(TensorRegion((row, 0), filled(value, count, COLUMNS)))
        self.instance.modified_region("weights", (row, 0), (count, COLUMNS))

    def snapshot(self) -> list[float]:
        return values_of(self.weights)

    def cell(self, row: int, column: int) -> float:
        return self.snapshot()[row * COLUMNS + column]


async def eventually(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never became true"
        await asyncio.sleep(0.002)


class Cluster:
    """A node with one :class:`LargeNode` and a client connected to it, in memory or over a
    WebSocket."""

    def __init__(self) -> None:
        self.warehouse = Warehouse()
        self.node = LargeNode()
        self.client: EpConnection = None  # type: ignore[assignment]
        self.server: EpConnection | None = None
        self._listener: EpServer | None = None

    @classmethod
    async def start(
        cls,
        *,
        allocation: int = CLIENT_ALLOCATION_LIMIT,
        packet: int | None = None,
        inline_tensor_limit: int = 0,
        transport: str = "memory",
        **client_settings: int,
    ) -> Cluster:
        self = cls()
        self.warehouse.register_permissions(AllowAll())
        await self.warehouse.put("sys", MemoryStore())
        await self.warehouse.put("sys/node", self.node)
        await self.warehouse.open()
        parser = ParserConfiguration(maximum_allocation_size=allocation)
        if packet is not None:
            parser.maximum_packet_size = packet
        if transport == "memory":
            self.client = EpConnection(parser=parser, **client_settings)
            self.server = EpConnection(
                warehouse=self.warehouse, inline_tensor_limit=inline_tensor_limit
            )
            a, b = MemorySocket.pair()
            self.server.start_responder_handshake()
            self.server.assign(b)
            self.client.start_initiator_handshake("example.test")
            self.client.assign(a)
            await self.client.when_ready()
        else:
            self._listener = await EpServer.listen(
                self.warehouse, port=0, inline_tensor_limit=inline_tensor_limit
            )
            self.client = await EpConnection.connect(
                f"ws://127.0.0.1:{self._listener.port}", parser=parser, **client_settings
            )
        return self

    async def attach(self) -> EpResource:
        return await self.client.get("sys/node")

    def in_step(self, remote: EpResource, name: str = "weights") -> bool:
        assert self.node.instance is not None
        index = remote.typedef.find_property(name).index  # type: ignore[union-attr]
        return remote.age(name) == self.node.instance.age_of(index)

    async def close(self) -> None:
        self.client.close()
        await self.client.wait_closed()
        if self._listener is not None:
            await self._listener.close()
        await self.warehouse.close()


async def started(**settings: Any) -> tuple[Cluster, LargeNode, EpResource]:
    cluster = await Cluster.start(**settings)
    return cluster, cluster.node, await cluster.attach()


# ---- heads over a connection -------------------------------------------------------------------


async def test_a_tensor_above_the_peers_limit_attaches_as_a_head_and_the_rest_is_there() -> None:
    cluster, node, remote = await started()
    try:
        assert remote.weights is None
        assert remote.tensor_state("weights") is TensorState.UNLOADED
        head = remote.get_tensor_head("weights")
        assert head is not None
        assert head.element == TruIdentifier.FLOAT32
        assert head.shape == (ROWS, COLUMNS)
        assert head.byte_length == ROWS * COLUMNS * 4

        # The small tensor and the counter came with their values.
        assert as_tensor(remote.plain).shape == (2, 3)  # type: ignore[union-attr]
        assert remote.get_tensor_head("plain") is None
        assert remote.tensor_state("plain") is TensorState.LOADED
        assert remote.tensor_state("counter") is None

        node.counter = 3
        await eventually(lambda: remote.counter == 3)
    finally:
        await cluster.close()


async def test_tensors_become_heads_largest_first_until_the_reply_is_half_a_packet() -> None:
    # No allocation limit: only the packet limit of the client decides.
    cluster, _node, remote = await started(allocation=0, packet=100_000)
    try:
        assert remote.get_tensor_head("weights") == TensorHead(t.f32, (ROWS, COLUMNS))
        assert remote.get_tensor_head("plain") is None
        assert values_of(remote.plain) == [0.0] * 6
    finally:
        await cluster.close()


async def test_a_region_of_an_unloaded_tensor_is_read_without_the_rest() -> None:
    cluster, node, remote = await started()
    try:
        seen: list[PropertyModification] = []
        remote.on_modification("weights", seen.append)
        node.fill_rows(5, 2, 4.5)
        await eventually(lambda: cluster.in_step(remote))

        # Unloaded: the age advanced and the property still reads as None.
        assert remote.weights is None
        assert remote.tensor_state("weights") is TensorState.UNLOADED
        assert len(seen) == 1
        assert seen[0].value is None and seen[0].head is None
        assert seen[0].region_offset == (5, 0)
        assert seen[0].region is not None and seen[0].region.size == (2, COLUMNS)
        assert seen[0].age == remote.age("weights")

        rows = as_tensor(await remote.get_region("weights", (4, 0), (4, COLUMNS)))
        assert rows is not None and rows.shape == (4, COLUMNS)
        values = rows.values()
        assert values[0] == 0
        assert values[1 * COLUMNS + 10] == 4.5
        assert values[2 * COLUMNS + 255] == 4.5
        assert values[3 * COLUMNS] == 0

        with pytest.raises(ValueError, match=r"has no region of size \[2,4\] at offset \[63,0\]"):
            await remote.get_region("weights", (63, 0), (2, 4))
        with pytest.raises(ValueError, match="holds no tensor to take a region of"):
            await remote.get_region("counter", (0,), (1,))

        # The node says the same when it is asked.
        assert node.instance is not None
        answers: list[Any] = []
        cluster.client.get_property_region(
            node.instance.id, 0, (63, 0), (2, 4), lambda *read: answers.append(read), answers.append
        )
        cluster.client.get_property_region(
            node.instance.id, 2, (0,), (1,), lambda *read: answers.append(read), answers.append
        )
        cluster.client.get_property_region(
            node.instance.id, 9, (0,), (1,), lambda *read: answers.append(read), answers.append
        )
        await eventually(lambda: len(answers) == 3)
        assert isinstance(answers[0], AsyncException)
        assert answers[0].type == ErrorType.EXCEPTION
        assert answers[0].code == ExceptionCode.RUNTIME_EXCEPTION
        assert answers[0].message == (
            "Property `weights` is Tensor<Float32>[64,256] and has no region of size [2,4] "
            "at offset [63,0]."
        )
        assert answers[1].message == "Property `counter` holds no tensor to take a region of."
        assert answers[2].code == ExceptionCode.PROPERTY_NOT_FOUND
    finally:
        await cluster.close()


async def test_a_region_too_large_for_the_reply_is_refused_and_a_smaller_one_is_not() -> None:
    cluster, _node, remote = await started()
    try:
        # 32 rows are 32 KiB, twice what the client accepts in one value.
        with pytest.raises(AsyncException) as refused:
            await remote.get_region("weights", (0, 0), (32, COLUMNS))
        assert refused.value.type == ErrorType.EXCEPTION
        assert refused.value.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
        assert (
            "Composed tensor would allocate 32768 bytes at the peer, exceeding its advertised "
            "16384-byte limit." in str(refused.value)
        )

        rows = as_tensor(await remote.get_region("weights", (0, 0), (16, COLUMNS)))
        assert rows is not None and len(rows.values()) == 16 * COLUMNS
    finally:
        await cluster.close()


async def test_a_region_read_needs_the_resource_to_be_attached() -> None:
    cluster = await Cluster.start()
    try:
        assert cluster.node.instance is not None
        answers: list[Any] = []
        cluster.client.get_property_region(
            cluster.node.instance.id, 0, (0, 0), (1, 1), lambda *read: answers.append(read),
            answers.append,
        )
        cluster.client.get_property_region(
            4242, 0, (0, 0), (1, 1), lambda *read: answers.append(read), answers.append
        )
        await eventually(lambda: len(answers) == 2)
        assert answers[0].code == ExceptionCode.NOT_ATTACHED
        assert answers[1].code == ExceptionCode.RESOURCE_NOT_FOUND
    finally:
        await cluster.close()


async def test_load_tensor_fetches_the_chunks_and_keeps_the_copy_live() -> None:
    cluster, node, remote = await started()
    try:
        node.fill_rows(0, 64, 1)
        node.fill_rows(10, 3, 2)

        progress: list[tuple[int, int]] = []
        states: list[TensorState | None] = []
        remote.on_property("weights", lambda value: states.append(remote.tensor_state("weights")))
        loading = asyncio.ensure_future(
            remote.load_tensor("weights", lambda done, total: progress.append((done, total)))
        )
        await asyncio.sleep(0)
        assert remote.tensor_state("weights") is TensorState.LOADING
        assert remote.weights is None
        loaded = await loading
        await eventually(lambda: cluster.in_step(remote))

        assert values_of(loaded) == node.snapshot()
        assert remote.weights is loaded
        assert remote.get_tensor_head("weights") is None
        assert remote.tensor_state("weights") is TensorState.LOADED

        # 64 KiB in chunks of 16 KiB.
        assert [done for done, _ in progress] == [16384, 32768, 49152, 65536]
        assert {total for _, total in progress} == {65536}
        # The listeners are told once the tensor is whole.
        assert states[-1] is TensorState.LOADED

        # From here a region is applied to the copy like to any loaded tensor.
        node.fill_rows(20, 1, 9)
        await eventually(lambda: cluster.in_step(remote))
        current = remote.weights
        assert current is not loaded
        assert values_of(current) == node.snapshot()
        assert same_elements(current, loaded)

        # A loaded property answers a region from the copy, without a request.
        requests = len(cluster.client._requests)
        sent = len(cluster.client._socket.sent)  # type: ignore[union-attr]
        row = await remote.get_region("weights", (20, 0), (1, 2))
        assert values_of(row) == [9, 9]
        assert len(cluster.client._socket.sent) == sent  # type: ignore[union-attr]
        assert len(cluster.client._requests) == requests

        # Asking again gives the tensor that is there.
        assert await remote.load_tensor("weights") is remote.weights
        with pytest.raises(RuntimeError, match="Property `counter` holds no tensor to load."):
            await remote.load_tensor("counter")
    finally:
        await cluster.close()


@pytest.mark.parametrize(
    ("seed", "transport", "chunk"),
    [
        (1, "memory", 16384),
        (2, "memory", 16384),
        (3, "memory", 2048),
        (4, "memory", 2048),
        (5, "memory", 1024),
        (6, "memory", 1024),
        (7, "ws", 16384),
        (8, "ws", 2048),
    ],
)
async def test_a_load_while_the_node_writes_ends_with_the_nodes_tensor(
    seed: int, transport: str, chunk: int
) -> None:
    cluster, node, remote = await started(transport=transport, tensor_chunk_size=chunk)
    try:
        generator = random.Random(seed)
        stop = False
        writes = 0

        async def writer() -> None:
            nonlocal writes
            value = 1.0
            while not stop:
                row = generator.randrange(ROWS)
                count = 1 + generator.randrange(min(4, ROWS - row))
                node.fill_rows(row, count, value)
                value += 1
                writes += 1
                # Sometimes several writes in one turn, sometimes a pause.
                if generator.randrange(3):
                    await asyncio.sleep(generator.choice([0, 0, 0.001]))

        writing = asyncio.ensure_future(writer())
        try:
            await asyncio.sleep(0.005)
            loaded = await asyncio.wait_for(remote.load_tensor("weights"), 20)
            during = writes
            await asyncio.sleep(0.01)
        finally:
            stop = True
            await writing

        assert during > 0 and writes > during
        await eventually(lambda: cluster.in_step(remote))
        assert remote.tensor_state("weights") is TensorState.LOADED
        assert values_of(remote.weights) == node.snapshot()
        # The same elements all along: the regions after the load went into the loaded buffer.
        assert same_elements(remote.weights, loaded)
        assert not remote._unsynchronized
    finally:
        await cluster.close()


async def test_a_tensor_within_the_bound_is_loaded_before_the_attach_completes() -> None:
    cluster = await Cluster.start(maximum_tensor_size=1024 * 1024)
    try:
        cluster.node.fill_rows(3, 1, 6)
        remote = await cluster.attach()
        assert values_of(remote.weights) == cluster.node.snapshot()
        assert remote.get_tensor_head("weights") is None
        assert remote.tensor_state("weights") is TensorState.LOADED
    finally:
        await cluster.close()


async def test_a_head_above_the_bound_stays_unloaded() -> None:
    cluster = await Cluster.start(maximum_tensor_size=1024)
    try:
        remote = await cluster.attach()
        assert remote.weights is None
        assert remote.tensor_state("weights") is TensorState.UNLOADED
    finally:
        await cluster.close()


async def test_a_new_tensor_for_a_loaded_property_is_loaded_again() -> None:
    cluster, node, remote = await started()
    try:
        first = await remote.load_tensor("weights")
        heads: list[PropertyModification] = []
        remote.on_modification("weights", heads.append)

        node.weights = filled(3, ROWS, COLUMNS)
        await eventually(
            lambda: cluster.in_step(remote)
            and remote.weights is not None
            and remote.weights is not first
            and remote.get_tensor_head("weights") is None
        )
        assert values_of(remote.weights) == node.snapshot()
        # The head came first, with the previous tensor still readable; then the whole value.
        assert heads[0].head == TensorHead(t.f32, (ROWS, COLUMNS))
        assert heads[0].region_offset is None
        assert heads[0].value is first
        assert heads[-1].value is remote.weights and heads[-1].head is None
    finally:
        await cluster.close()


async def test_a_head_during_a_load_starts_a_new_load() -> None:
    cluster, node, remote = await started(tensor_chunk_size=1024, tensor_fetch_window=1)
    try:
        loading = asyncio.ensure_future(remote.load_tensor("weights"))
        await eventually(lambda: bool(remote._loads) and remote._loads[0].done_bytes > 0)
        first = remote._loads[0]

        node.weights = filled(3, ROWS, COLUMNS)
        loaded = await asyncio.wait_for(loading, 10)
        # The load that was in flight ended; its late chunks were dropped by identity.
        assert first.done_bytes < first.total_bytes
        assert cluster.in_step(remote)
        assert values_of(loaded) == node.snapshot() == [3.0] * (ROWS * COLUMNS)
        assert remote.weights is loaded
    finally:
        await cluster.close()


async def test_a_whole_value_during_a_load_ends_it() -> None:
    # 24 bytes are above the node's inline limit of 16, so `plain` attaches as a head.
    cluster, node, remote = await started(
        allocation=0, inline_tensor_limit=16, tensor_chunk_size=4, tensor_fetch_window=1
    )
    try:
        assert remote.get_tensor_head("plain") == TensorHead(t.f32, (2, 3))
        loading = asyncio.ensure_future(remote.load_tensor("plain"))
        # Six one-element chunks pass quickly: watch every turn of the loop.
        while not (1 in remote._loads and remote._loads[1].done_bytes > 0):
            assert not loading.done()
            await asyncio.sleep(0)
        first = remote._loads[1]

        # The node now sends the tensor inline.
        assert cluster.server is not None
        cluster.server.inline_tensor_limit = 0
        node.plain = Tensor.from_values(t.f32, (2, 3), [1, 2, 3, 4, 5, 6])

        loaded = await asyncio.wait_for(loading, 10)
        assert values_of(loaded) == [1, 2, 3, 4, 5, 6]
        assert remote.plain is loaded
        assert first.done_bytes < first.total_bytes
        assert remote.get_tensor_head("plain") is None
        assert remote.tensor_state("plain") is TensorState.LOADED
        # Replies to the requests of the load that ended change nothing.
        await asyncio.sleep(0.02)
        assert values_of(remote.plain) == [1, 2, 3, 4, 5, 6]
        assert not remote._loads
    finally:
        await cluster.close()


async def test_a_chunk_whose_age_does_not_match_abandons_the_load_and_resynchronizes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cluster, node, remote = await started()
    try:
        # A notification is lost: the copy stays at the age before it.
        original = cluster.client._resource_notification
        dropped: list[int] = []

        def lossy(action: int, tdu: Any) -> None:
            if not dropped:
                dropped.append(action)
                return
            original(action, tdu)

        cluster.client._resource_notification = lossy  # type: ignore[method-assign]
        node.fill_rows(2, 1, 5)
        await eventually(lambda: bool(dropped))
        assert not cluster.in_step(remote)

        with caplog.at_level(logging.WARNING, logger="esiur.net"):
            loaded = await asyncio.wait_for(remote.load_tensor("weights"), 10)
        assert "abandoned a load" in caplog.text
        assert "is at revision 0 and a chunk of it was read at revision 1" in caplog.text
        assert cluster.in_step(remote)
        assert values_of(loaded) == node.snapshot()
        assert not remote._unsynchronized and not remote._resynchronizing
    finally:
        await cluster.close()


async def test_a_load_survives_a_resynchronization_of_the_resource() -> None:
    cluster, node, remote = await started(tensor_chunk_size=1024, tensor_fetch_window=2)
    try:
        node.fill_rows(0, 64, 2)
        await eventually(lambda: cluster.in_step(remote))
        loading = asyncio.ensure_future(remote.load_tensor("weights"))
        await eventually(lambda: bool(remote._loads) and remote._loads[0].done_bytes > 0)
        # Another property cannot be trusted: this library detaches and attaches again, and
        # the node answers no region read in between.
        remote._request_resynchronization(1, 0)
        loaded = await asyncio.wait_for(loading, 10)
        assert values_of(loaded) == node.snapshot()
        assert not remote._resynchronizing
    finally:
        await cluster.close()


async def test_a_region_too_large_to_send_is_fetched_into_the_loaded_tensor() -> None:
    cluster, node, remote = await started()
    try:
        loaded = await remote.load_tensor("weights")
        seen: list[PropertyModification] = []
        states: list[TensorState] = []

        def told(modification: PropertyModification) -> None:
            seen.append(modification)
            states.append(remote.tensor_state("weights"))

        remote.on_modification("weights", told)

        # 40 rows are 40 KiB: the notification carries a head, and the proxy reads the box.
        node.fill_rows(8, 40, 7)
        await eventually(lambda: bool(seen))
        assert seen[0].head == TensorHead(t.f32, (40, COLUMNS))
        assert seen[0].region_offset == (8, 0)
        assert seen[0].region is None
        assert states[0] is TensorState.LOADING

        await eventually(
            lambda: cluster.in_step(remote)
            and remote.tensor_state("weights") is TensorState.LOADED
        )
        assert values_of(remote.weights) == node.snapshot()
        assert node.cell(47, 255) == 7
        assert same_elements(remote.weights, loaded)
        # Told again when the box is in.
        assert seen[-1].value is remote.weights and seen[-1].head is None
    finally:
        await cluster.close()


async def test_a_region_without_elements_only_advances_an_unloaded_property() -> None:
    cluster, node, remote = await started()
    try:
        seen: list[PropertyModification] = []
        remote.on_modification("weights", seen.append)
        node.fill_rows(8, 40, 7)
        await eventually(lambda: cluster.in_step(remote))
        assert remote.weights is None and not remote._loads
        assert seen[0].head == TensorHead(t.f32, (40, COLUMNS))
        assert seen[0].region_offset == (8, 0)
        # The consumer reads what it shows.
        part = await remote.get_region("weights", (8, 0), (1, 2))
        assert values_of(part) == [7, 7]
    finally:
        await cluster.close()


async def test_unload_tensor_returns_the_property_to_its_head() -> None:
    cluster, node, remote = await started()
    try:
        await remote.load_tensor("weights")
        seen: list[Any] = []
        remote.on_property("weights", seen.append)
        remote.unload_tensor("weights")
        assert seen == [None]
        assert remote.weights is None
        assert remote.get_tensor_head("weights") == TensorHead(t.f32, (ROWS, COLUMNS))
        assert remote.tensor_state("weights") is TensorState.UNLOADED

        node.fill_rows(1, 1, 2)
        await eventually(lambda: cluster.in_step(remote))
        assert remote.weights is None

        # No longer kept loaded: a new tensor stays a head.
        node.weights = filled(4, ROWS, COLUMNS)
        await eventually(lambda: cluster.in_step(remote))
        assert remote.weights is None

        again = await remote.load_tensor("weights")
        assert values_of(again) == node.snapshot()
    finally:
        await cluster.close()


async def test_unload_tensor_ends_a_load_in_flight() -> None:
    cluster, _node, remote = await started(tensor_chunk_size=1024, tensor_fetch_window=1)
    try:
        loading = asyncio.ensure_future(remote.load_tensor("weights"))
        await eventually(lambda: bool(remote._loads) and remote._loads[0].done_bytes > 0)
        remote.unload_tensor("weights")
        with pytest.raises(RuntimeError, match="Property `weights` was unloaded."):
            await loading
        await asyncio.sleep(0.02)
        assert remote.weights is None and not remote._loads
    finally:
        await cluster.close()


async def test_a_load_fails_when_the_connection_closes() -> None:
    cluster, _node, remote = await started(tensor_chunk_size=1024, tensor_fetch_window=1)
    loading = asyncio.ensure_future(remote.load_tensor("weights"))
    await eventually(lambda: bool(remote._loads) and remote._loads[0].done_bytes > 0)
    reading = asyncio.ensure_future(remote.get_region("weights", (0, 0), (1, 1)))
    await asyncio.sleep(0)
    await cluster.close()
    with pytest.raises(AsyncException) as lost:
        await loading
    assert lost.value.code == ExceptionCode.HOST_NOT_REACHABLE
    with pytest.raises(AsyncException):
        await reading
    with pytest.raises(AsyncException) as gone:
        await remote.get_region("weights", (0, 0), (1, 1))
    assert gone.value.code == ExceptionCode.HOST_NOT_REACHABLE


async def test_the_nodes_inline_limit_makes_a_small_tensor_a_head() -> None:
    cluster, _node, remote = await started(allocation=0, inline_tensor_limit=16)
    try:
        # 24 bytes, above the node's 16.
        assert remote.plain is None
        head = remote.get_tensor_head("plain")
        assert head is not None and head.shape == (2, 3)
        plain = await remote.load_tensor("plain")
        assert values_of(plain) == [0.0] * 6
    finally:
        await cluster.close()


# ---- region writes -----------------------------------------------------------------------------


async def test_a_region_write_changes_the_node_and_comes_back_as_a_notification() -> None:
    cluster, node, remote = await started()
    try:
        loaded = await remote.load_tensor("weights")
        before = values_of(loaded)
        assert node.instance is not None

        revision = await remote.set_region("weights", (7, 0), filled(5, 1, COLUMNS))

        assert revision == node.instance.age_of(0)
        assert node.cell(7, 100) == 5
        assert node.cell(8, 0) == 0
        assert node.region_writes == 1
        assert node.last_write is not None
        name, region, sender = node.last_write
        assert name == "weights" and region.offset == (7, 0) and sender is cluster.server

        # The writer's copy changes by the notification, like every other subscriber's; on a
        # connection the notification of the write precedes its reply.
        assert remote.age("weights") == revision
        assert values_of(remote.weights) == node.snapshot() != before
    finally:
        await cluster.close()


async def test_two_clients_see_a_region_write_of_one() -> None:
    cluster, node, remote = await started(allocation=0)
    other = EpConnection()
    try:
        a, b = MemorySocket.pair()
        serving = EpConnection(warehouse=cluster.warehouse)
        serving.start_responder_handshake()
        serving.assign(b)
        other.start_initiator_handshake("example.test")
        other.assign(a)
        await other.when_ready()
        second = await other.get("sys/node")
        assert values_of(second.weights) == values_of(remote.weights)

        revision = await remote.set_region("weights", (3, 0), filled(2, 2, COLUMNS))
        await eventually(lambda: second.age("weights") == revision)
        assert values_of(second.weights) == values_of(remote.weights) == node.snapshot()
        assert node.cell(4, 9) == 2
    finally:
        other.close()
        await other.wait_closed()
        await cluster.close()


async def test_an_empty_region_is_a_write_like_any_other_and_a_read_of_one_has_no_elements() -> (
    None
):
    # docs/tensor-region-writes.md, "Node", and docs/tensor-large.md (review-follow-ups.md,
    # item 7): Base is checked, the property takes the next revision, every attached connection
    # gets PropertyRegionModified with a tensor of no elements, and no element changes.
    cluster, node, remote = await started(allocation=0)
    other = EpConnection()
    try:
        assert node.instance is not None
        a, b = MemorySocket.pair()
        serving = EpConnection(warehouse=cluster.warehouse)
        serving.start_responder_handshake()
        serving.assign(b)
        other.start_initiator_handshake("example.test")
        other.assign(a)
        await other.when_ready()
        second = await other.get("sys/node")
        seen: list[PropertyModification] = []
        second.on_modification("weights", seen.append)

        stale = remote.age("weights")
        node.fill_rows(0, 1, 1)
        await eventually(lambda: cluster.in_step(remote) and cluster.in_step(second))
        before = node.snapshot()
        age = node.instance.age_of(0)
        seen.clear()
        empty = Tensor(t.f32, (0, COLUMNS), b"")

        # A conditional one loses against a revision it does not build on.
        with pytest.raises(AsyncException) as conflict:
            await remote.set_region("weights", (3, 0), empty, base_age=stale)
        assert conflict.value.code == ExceptionCode.REVISION_CONFLICT
        assert node.instance.age_of(0) == age and node.region_writes == 0

        revision = await remote.set_region("weights", (3, 0), empty, base_age=age)
        assert revision > age and revision == node.instance.age_of(0)
        assert node.region_writes == 1
        assert node.snapshot() == before
        assert remote.age("weights") == revision
        await eventually(lambda: second.age("weights") == revision)
        (change,) = seen
        assert change.age == revision and change.region is not None
        assert change.region.offset == (3, 0)
        assert as_tensor(change.region.value).shape == (0, COLUMNS)  # type: ignore[union-attr]
        assert values_of(second.weights) == values_of(remote.weights) == before

        # At the end of a dimension it fits; past it, it does not.
        at_end = await remote.set_region("weights", (ROWS, 0), empty)
        assert at_end > revision and node.snapshot() == before
        with pytest.raises(AsyncException) as outside:
            await cluster.client.send_request(
                EpPacketRequest.SET_PROPERTY_REGION,
                node.instance.id,
                0,
                None,
                TypedList(t.u32, [ROWS + 1, 0]),
                empty,
            )
        assert outside.value.message == (
            "Property `weights` is Tensor<Float32>[64,256] and has no region of size [0,256] "
            "at offset [65,0]."
        )
        assert node.instance.age_of(0) == at_end

        # A read of an empty region answers [Age, Value] with a tensor of no elements, from the
        # node and from the copy; past the end it is refused.
        message = (
            "Property `weights` is Tensor<Float32>[64,256] and has no region of size [0,256] "
            "at offset [65,0]."
        )
        for offset, size in (((3, 0), (0, COLUMNS)), ((ROWS, 0), (0, 4)), ((2, COLUMNS), (5, 0))):
            read_age, value = await cluster.client.send_request(
                EpPacketRequest.GET_PROPERTY_REGION,
                node.instance.id,
                0,
                TypedList(t.u32, list(offset)),
                TypedList(t.u32, list(size)),
            )
            assert read_age == node.instance.age_of(0)
            for part in (as_tensor(value), as_tensor(await remote.get_region("weights", offset, size))):
                assert part is not None and part.shape == size, (offset, size)
                assert part.to_bytes() == b""
        with pytest.raises(AsyncException) as past:
            await cluster.client.send_request(
                EpPacketRequest.GET_PROPERTY_REGION,
                node.instance.id,
                0,
                TypedList(t.u32, [ROWS + 1, 0]),
                TypedList(t.u32, [0, COLUMNS]),
            )
        assert (past.value.type, past.value.message) == (ErrorType.EXCEPTION, message)
        with pytest.raises(ValueError, match=r"has no region of size \[0,256\] at offset \[65,0\]"):
            await remote.get_region("weights", (ROWS + 1, 0), (0, COLUMNS))
    finally:
        other.close()
        await other.wait_closed()
        await cluster.close()


async def test_a_conditional_write_loses_against_another_modification_and_succeeds_on_retry() -> (
    None
):
    cluster, node, remote = await started()
    try:
        assert node.instance is not None
        seen = remote.age("weights")

        # Somebody else changes the property after the copy the writer looked at.
        node.fill_rows(0, 1, 1)
        with pytest.raises(AsyncException) as conflict:
            await remote.set_region("weights", (2, 0), filled(8, 1, COLUMNS), base_age=seen)
        assert conflict.value.type == ErrorType.EXCEPTION
        assert conflict.value.code == ExceptionCode.REVISION_CONFLICT
        assert conflict.value.message == (
            f"Property `weights` is at revision {node.instance.age_of(0)} and the write "
            f"builds on revision {seen}."
        )
        assert node.cell(2, 0) == 0

        await eventually(lambda: cluster.in_step(remote))
        revision = await remote.set_region(
            "weights", (2, 0), filled(8, 1, COLUMNS), base_age=remote.age("weights")
        )
        assert revision == node.instance.age_of(0)
        assert node.cell(2, 255) == 8
    finally:
        await cluster.close()


async def test_a_region_write_is_refused_where_the_property_or_the_resource_says_so() -> None:
    cluster, node, remote = await started()
    try:
        cell = Tensor.from_values(t.f32, (1, 1), [1])
        with pytest.raises(AsyncException) as not_writable:
            await remote.set_region("plain", (0, 0), cell)
        assert not_writable.value.type == ErrorType.EXCEPTION
        assert not_writable.value.code == ExceptionCode.RUNTIME_EXCEPTION
        assert not_writable.value.message == "Property `plain` does not accept region writes."
        assert values_of(node.plain)[0] == 0

        node.refusal = "Rows are frozen."
        with pytest.raises(AsyncException) as refused:
            await remote.set_region("weights", (0, 0), filled(1, 1, COLUMNS))
        assert refused.value.message == "Rows are frozen."
        assert node.cell(0, 0) == 0
        node.refusal = None

        # Checked by the proxy before anything is sent, with the node's messages.
        with pytest.raises(ValueError, match=r"has no region of size \[1,256\] at offset \[64,0\]"):
            await remote.set_region("weights", (64, 0), filled(1, 1, COLUMNS))
        with pytest.raises(ValueError, match="cannot take a region of Tensor<Float64>") as wrong:
            await remote.set_region("weights", (0, 0), Tensor.from_values(t.f64, (1, 1), [1]))
        assert str(wrong.value) == (
            "Property `weights` is Tensor<Float32>[64,256] and cannot take a region of "
            "Tensor<Float64>."
        )
        with pytest.raises(TypeError):
            await remote.set_region("weights", (0, 0), [1.0])

        assert node.region_writes == 0
        assert node.instance is not None and node.instance.age_of(0) == 0
    finally:
        await cluster.close()


async def test_the_node_checks_a_region_write_itself() -> None:
    cluster, node, _remote = await started()
    try:
        assert node.instance is not None
        rid = node.instance.id
        client = cluster.client

        async def refusal(*arguments: Any) -> AsyncException:
            with pytest.raises(AsyncException) as refused:
                await client.send_request(EpPacketRequest.SET_PROPERTY_REGION, *arguments)
            return refused.value

        offset = TypedList(t.u32, [1, 0])
        wrong = await refusal(rid, 0, None, offset, Tensor.from_values(t.f64, (1, 1), [1]))
        assert wrong.message == (
            "Property `weights` is Tensor<Float32>[64,256] and cannot take a region of "
            "Tensor<Float64>."
        )
        outside = await refusal(rid, 0, None, TypedList(t.u32, [64, 0]), filled(1, 1, 4))
        assert outside.message == (
            "Property `weights` is Tensor<Float32>[64,256] and has no region of size [1,4] "
            "at offset [64,0]."
        )
        rank = await refusal(rid, 0, None, TypedList(t.u32, [1]), filled(1, 1, 4))
        assert "has no region of size [1,4] at offset [1]" in rank.message
        no_tensor = await refusal(rid, 0, None, offset, "row")
        assert no_tensor.message == "Property `weights` cannot take a region that is no tensor."
        assert (await refusal(rid, 9, None, offset, filled(1, 1, 4))).code == (
            ExceptionCode.PROPERTY_NOT_FOUND
        )
        assert (await refusal(4242, 0, None, offset, filled(1, 1, 4))).code == (
            ExceptionCode.RESOURCE_NOT_FOUND
        )
        assert (await refusal(rid, 0, None, offset)).code == ExceptionCode.PARSE_ERROR
        # A base that is no number matches no age.
        base = await refusal(rid, 0, "nine", offset, filled(1, 1, 4))
        assert base.code == ExceptionCode.REVISION_CONFLICT

        node.counter = 1
        node.instance.type.properties[2].region_writable = True  # type: ignore[attr-defined]
        try:
            holds_none = await refusal(rid, 2, None, TypedList(t.u32, [0]), filled(1, 1))
        finally:
            node.instance.type.properties[2].region_writable = False  # type: ignore[attr-defined]
        assert holds_none.message == "Property `counter` holds no tensor to take a region of."
        assert node.region_writes == 0
    finally:
        await cluster.close()


async def test_a_region_write_needs_the_permission_to_set_the_property() -> None:
    from esiur.security.permissions import ActionType, PermissionsManager, Ruling

    class NoWrites(PermissionsManager):
        def applicable(  # type: ignore[override]
            self, resource: Any, session: Any, action: ActionType, member: Any, inquirer: Any = None
        ) -> Ruling:
            return Ruling.DENIED if action == ActionType.SET_PROPERTY else Ruling.ALLOWED

    cluster = Cluster()
    cluster.warehouse.register_permissions(NoWrites())
    await cluster.warehouse.put("sys", MemoryStore())
    await cluster.warehouse.put("sys/node", cluster.node)
    await cluster.warehouse.open()
    cluster.client = EpConnection()
    cluster.server = EpConnection(warehouse=cluster.warehouse)
    a, b = MemorySocket.pair()
    cluster.server.start_responder_handshake()
    cluster.server.assign(b)
    cluster.client.start_initiator_handshake("example.test")
    cluster.client.assign(a)
    await cluster.client.when_ready()
    try:
        remote = await cluster.attach()
        with pytest.raises(AsyncException) as denied:
            await remote.set_region("weights", (0, 0), filled(1, 1, COLUMNS))
        assert denied.value.code == ExceptionCode.SET_PROPERTY_DENIED
        assert cluster.node.region_writes == 0 and cluster.node.cell(0, 0) == 0
    finally:
        await cluster.close()


def test_instance_write_region_and_read_region() -> None:
    async def run() -> None:
        warehouse = Warehouse()
        await warehouse.put("sys", MemoryStore())
        node = await warehouse.put("sys/node", LargeNode())
        await warehouse.open()
        instance = node.instance
        assert instance is not None
        changes: list[Any] = []
        instance.add_property_listener(changes.append)

        row = filled(3, 1, COLUMNS)
        revision = instance.write_region(0, (5, 0), row)
        assert revision == 1 == instance.age_of(0)
        assert node.cell(5, 7) == 3
        # The region of the notification is the received value itself, and it builds on the
        # age the property had.
        assert changes[0].region.value is row
        assert changes[0].base_age == 0 and changes[0].age == 1

        age, region = instance.read_region(0, (5, 0), (1, 2))
        assert age == 1 and region.values() == [3, 3]
        with pytest.raises(AsyncException) as conflict:
            instance.write_region(0, (5, 0), row, base_age=0)
        assert conflict.value.code == ExceptionCode.REVISION_CONFLICT
        assert instance.write_region(0, (6, 0), row, base_age=1) == 2
        with pytest.raises(ValueError, match="does not accept region writes"):
            instance.write_region(1, (0, 0), filled(1, 1, 1))
        with pytest.raises(ValueError, match="holds no tensor to take a region of"):
            instance.read_region(2, (0,), (1,))
        await warehouse.close()

    asyncio.run(run())


# ---- the node against the request bytes of esiur-dotnet ----------------------------------------


class VectorNode(Resource):
    first = Property(t.i32, default=0)
    second = Property(t.i32, default=0)
    weights = Property(
        t.tensor(t.f32, (2, 3)),
        default_factory=lambda: Tensor.from_values(t.f32, (2, 3), [1, 2, 3, 4, 5, 6]),
        region_writable=True,
    )


async def test_the_node_answers_the_request_bytes_of_esiur_dotnet_with_its_reply_bytes() -> None:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    # The vectors name resource 7.
    node: VectorNode | None = None
    for number in range(16):
        candidate = await warehouse.put(f"sys/n{number}", VectorNode())
        assert candidate.instance is not None
        if candidate.instance.id == 7:
            node = candidate
            break
    assert node is not None and node.instance is not None
    await warehouse.open()

    client = EpConnection()
    server = EpConnection(warehouse=warehouse)
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    try:
        remote = await client.attach(7)
        replies: dict[int, tuple[int, str]] = {}
        dispatch = client._dispatch_reply

        def recording(action: int, callback_id: int, tdu: ParsedTdu | None) -> None:
            replies[callback_id] = (action, tdu.tdu_bytes.hex() if tdu is not None else "")
            dispatch(action, callback_id, tdu)

        client._dispatch_reply = recording  # type: ignore[method-assign]

        async def ask(action: EpPacketRequest, vector: str, callback_id: int) -> tuple[int, str]:
            client.send(EpPacket.compose_request(action, callback_id, bytes.fromhex(vector)))
            await eventually(lambda: callback_id in replies)
            return replies[callback_id]

        # Bring the property to revision 9, which the conditional write builds on.
        for value in range(8):
            node.first = value
        node.instance.modified_region("weights", (0, 0), (1, 3))
        assert node.instance.age_of(2) == 9

        written = await ask(EpPacketRequest.SET_PROPERTY_REGION, SET_REGION_ARGS_BASE_9, 0x7001)
        assert written == (EpPacketReply.COMPLETED, compose(UInt64(10)).hex())
        assert values_of(node.weights) == [1, 2, 3, 7, 8, 9]

        # A second time it has lost: the property moved on.
        lost = await ask(EpPacketRequest.SET_PROPERTY_REGION, SET_REGION_ARGS_BASE_9, 0x7002)
        assert lost[0] == EpPacketReply.EXECUTION_ERROR
        assert parse(bytes.fromhex(lost[1])) == [
            ExceptionCode.REVISION_CONFLICT,
            "Property `weights` is at revision 10 and the write builds on revision 9.",
        ]

        node.first = 100
        node.instance.modified_region("weights", (0, 0), (1, 3))
        assert node.instance.age_of(2) == 12

        # The offset and the size arrive as a descriptor and a type continuation.
        read = await ask(EpPacketRequest.GET_PROPERTY_REGION, GET_REGION_ARGS, 0x7003)
        assert read == (EpPacketReply.COMPLETED, GET_REGION_REPLY)

        unconditional = await ask(EpPacketRequest.SET_PROPERTY_REGION, SET_REGION_ARGS, 0x7004)
        assert unconditional == (EpPacketReply.COMPLETED, SET_REGION_REPLY)

        await eventually(lambda: remote.age("weights") == 13)
        assert values_of(remote.weights) == [1, 2, 3, 7, 8, 9]
    finally:
        client.close()
        await client.wait_closed()
        await warehouse.close()


# ---- requests this library does not know -------------------------------------------------------


async def test_an_unknown_request_code_is_answered_with_not_supported() -> None:
    cluster = await Cluster.start()
    try:
        # 0x16 is no request of the protocol (0x07 is GetLeaseRegion); a node and a pure client
        # both say so.
        for asking in (cluster.client, cluster.server):
            assert asking is not None
            with pytest.raises(AsyncException) as unknown:
                await asyncio.wait_for(asking.send_request(0x16, 1), 5)
            assert unknown.value.type == ErrorType.MANAGEMENT
            assert unknown.value.code == ExceptionCode.NOT_SUPPORTED
            assert unknown.value.message == "Request 0x16 is not supported."

        # Python has no reattach: the request is known, and answered as not implemented.
        with pytest.raises(AsyncException) as reattach:
            await cluster.client.send_request(EpPacketRequest.REATTACH_RESOURCE, 1)
        assert reattach.value.code == ExceptionCode.NOT_IMPLEMENTED
        # A pure client hosts nothing, so it does not serve regions either.
        assert cluster.server is not None
        with pytest.raises(AsyncException) as unserved:
            await cluster.server.send_request(EpPacketRequest.GET_PROPERTY_REGION, 1)
        assert unserved.value.code == ExceptionCode.NOT_IMPLEMENTED
    finally:
        await cluster.close()
