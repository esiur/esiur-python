"""A batched function served through real connections in memory (esiur-dotnet
``docs/serving.md``): several clients batched together, ``BUSY`` at the caller, a deadline, a
cancel and a closed connection while a call waits and while its batch runs, the status attached
by a peer, an error a function raises keeping its code, and ``current_call()``."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import numpy
import pytest
from memory_socket import MemorySocket
from test_tensor_calls import eventually, failure

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import t
from esiur.net import EpConnection, current_call
from esiur.resource import MemoryStore, Resource, Warehouse, function
from esiur.security import AllowAll
from esiur.serving import Batcher, ManualClock, Priority

BUSY = ExceptionCode.BUSY


def fields(error: AsyncException) -> tuple[ErrorType, int, str]:
    return error.type, error.code, error.message


class Classifier(Resource):
    """A model behind a batcher: it doubles rows of four. While :attr:`gate` is set each batch
    waits for it."""

    def __init__(self, **options: Any) -> None:
        self.gate: asyncio.Event | None = None
        self.batches: list[list[float]] = []
        self.cancelled = 0
        #: What current_call() gave the model.
        self.model_calls: list[Any] = []
        #: The connections :meth:`which` was called on.
        self.connections: list[Any] = []
        self.batcher = Batcher.for_tensors(self._model, **options)

    async def _model(self, batch: Any) -> Any:
        self.batches.append([float(row[0]) for row in batch])
        self.model_calls.append(current_call())
        gate = self.gate
        if gate is not None:
            try:
                await gate.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        return batch * 2

    def hold(self) -> None:
        self.gate = asyncio.Event()

    def next_batch(self) -> None:
        """Let the running batch end; the next one waits again."""
        assert self.gate is not None
        gate, self.gate = self.gate, asyncio.Event()
        gate.set()

    def release(self) -> None:
        if self.gate is not None:
            self.gate.set()
        self.gate = None

    @function(t.tensor(t.f32, (None, 4)), [t.tensor(t.f32, (None, 4))])
    async def double(self, x: Any) -> Any:
        return await self.batcher.run(x)

    @function(t.tensor(t.f32, (None, 4)), [t.tensor(t.f32, (None, 4))])
    async def double_first(self, x: Any) -> Any:
        return await self.batcher.run(x, Priority.HIGH)

    @function(t.dynamic, [t.i32])
    async def fail(self, code: int) -> Any:
        raise AsyncException(ErrorType.MANAGEMENT, code, f"failed with {code}")

    @function(t.dynamic, [])
    async def call_of(self) -> Any:
        call = current_call()
        assert call is not None
        return call.time_left

    @function(t.void, [])
    async def which(self) -> None:
        await asyncio.sleep(0)  # the calls of the other connections run meanwhile
        call = current_call()
        assert call is not None
        self.connections.append(call.connection)

    @function(t.dynamic, [])
    def plain_call_of(self) -> Any:
        call = current_call()
        return None if call is None else call.time_left


class Node:
    warehouse: Warehouse
    classifier: Classifier
    clock: ManualClock
    clients: list[EpConnection]
    servers: list[EpConnection]
    remotes: list[Any]


@asynccontextmanager
async def started(clients: int = 1, **options: Any) -> AsyncIterator[Node]:
    node = Node()
    node.clock = ManualClock()
    node.warehouse = Warehouse()
    node.warehouse.register_permissions(AllowAll())
    node.classifier = Classifier(clock=node.clock, **options)
    await node.warehouse.put("sys", MemoryStore())
    await node.warehouse.put("sys/classifier", node.classifier)
    await node.warehouse.put("sys/classifier/status", node.classifier.batcher.status)
    await node.warehouse.open()
    node.clients, node.servers, node.remotes = [], [], []
    for _ in range(clients):
        client = EpConnection()
        server = EpConnection(warehouse=node.warehouse)
        client_socket, server_socket = MemorySocket.pair()
        server.start_responder_handshake()
        server.assign(server_socket)
        client.start_initiator_handshake("example.test")
        client.assign(client_socket)
        await client.when_ready()
        node.clients.append(client)
        node.servers.append(server)
        node.remotes.append(await client.get("sys/classifier"))
    try:
        yield node
    finally:
        node.classifier.release()
        for client in node.clients:
            client.close()
        for client, server in zip(node.clients, node.servers, strict=True):
            await asyncio.wait_for(client.wait_closed(), 2)
            await asyncio.wait_for(server.wait_closed(), 2)
        await asyncio.wait_for(node.classifier.batcher.close(), 2)
        await node.warehouse.close()


def rows(value: float, count: int = 1) -> Any:
    return numpy.full((count, 4), value, numpy.float32)


async def started_batches(node: Node, count: int) -> None:
    await eventually(lambda: len(node.classifier.batches) >= count, f"{count} batches")


async def waiting(node: Node, count: int) -> None:
    batcher = node.classifier.batcher
    await eventually(lambda: batcher.queue_depth == count, f"{count} calls waiting")


# ---- batching -----------------------------------------------------------------------------------


async def test_the_calls_of_several_clients_run_in_one_batch() -> None:
    async with started(clients=4) as node:
        node.classifier.hold()
        first = node.remotes[0].double(rows(0))
        await started_batches(node, 1)
        calls = [remote.double(rows(i + 1, i + 1)) for i, remote in enumerate(node.remotes)]
        await waiting(node, 4)
        node.classifier.release()
        assert (await first).tolist() == [[0, 0, 0, 0]]
        results = await asyncio.gather(*calls)
        # Each caller gets its own rows, whatever ran beside it.
        for i, result in enumerate(results):
            assert result.shape == (i + 1, 4) and (result == 2 * (i + 1)).all()
        assert len(node.classifier.batches) == 2
        assert sorted(node.classifier.batches[1]) == [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
        node.clock.advance(0)
        status = node.classifier.batcher.status
        assert (status.completed, status.batch_size) == (5, 5.5)


# ---- busy ---------------------------------------------------------------------------------------


async def test_busy_reaches_the_caller_as_code_52() -> None:
    async with started(clients=2, queue_limit=2) as node:
        node.classifier.hold()
        a, b = node.remotes
        running = a.double(rows(1))
        await started_batches(node, 1)
        queued = [a.double(rows(2)), a.double(rows(3))]
        await waiting(node, 2)
        refused = await failure(b.double(rows(4)))
        assert fields(refused) == (
            ErrorType.EXCEPTION, BUSY, "The queue is full: 2 calls are waiting.",
        )  # fmt: skip
        # A call of a higher priority takes the place of the newest of the lowest.
        first = b.double_first(rows(5))
        assert fields(await failure(queued[1])) == fields(refused)
        await waiting(node, 2)

        closing = asyncio.ensure_future(node.classifier.batcher.close())
        stopping = await failure(a.double(rows(6)))
        assert fields(stopping) == (ErrorType.EXCEPTION, BUSY, "The service is stopping.")
        node.classifier.release()
        assert (await running).tolist() == [[2] * 4]
        assert [(await call).tolist() for call in (first, queued[0])] == [[[10] * 4], [[4] * 4]]
        await asyncio.wait_for(closing, 2)


async def test_an_error_a_function_raises_keeps_its_code_and_its_message() -> None:
    async with started() as node:
        (remote,) = node.remotes
        for code in (ExceptionCode.BUSY, ExceptionCode.RATE_LIMIT_EXCEEDED, 9000):
            error = await failure(remote.fail(int(code)))
            # An Execution error, whatever type it was raised with, and the message alone.
            assert fields(error) == (ErrorType.EXCEPTION, code, f"failed with {int(code)}")


# ---- cancellation -------------------------------------------------------------------------------


async def test_a_deadline_while_a_call_waits_takes_it_out_of_the_queue() -> None:
    async with started(clients=2) as node:
        node.classifier.hold()
        a, b = node.remotes
        running = a.double(rows(1))
        await started_batches(node, 1)
        late = b.call_with("double", [rows(2)], deadline=0.05)
        stays = a.double(rows(3))
        error = await failure(late)
        assert error.code == ExceptionCode.DEADLINE_EXCEEDED
        await waiting(node, 1)
        node.classifier.release()
        await asyncio.gather(running, stays)
        # The model never saw the call.
        assert node.classifier.batches == [[1], [3]]
        node.clock.advance(0)
        assert node.classifier.batcher.status.cancelled == 1


async def test_a_deadline_while_the_batch_runs_drops_that_result_only() -> None:
    async with started(clients=2) as node:
        node.classifier.hold()
        a, b = node.remotes
        blocker = a.double(rows(0))
        await started_batches(node, 1)
        stays = a.double(rows(1))
        late = b.call_with("double", [rows(2)], deadline=0.2)
        await waiting(node, 2)
        node.classifier.next_batch()
        await started_batches(node, 2)
        assert sorted(node.classifier.batches[1]) == [1, 2]
        assert (await failure(late)).code == ExceptionCode.DEADLINE_EXCEEDED
        await asyncio.sleep(0.05)
        assert node.classifier.cancelled == 0  # the batch goes on
        node.classifier.release()
        await blocker
        assert (await stays).tolist() == [[2] * 4]
        node.clock.advance(0)
        status = node.classifier.batcher.status
        assert (status.cancelled, status.completed) == (1, 2)


async def test_a_cancel_while_a_call_waits_and_while_its_batch_runs() -> None:
    async with started(clients=2) as node:
        node.classifier.hold()
        a, b = node.remotes
        blocker = a.double(rows(0))
        await started_batches(node, 1)
        gone = asyncio.ensure_future(b.double(rows(5)))
        await waiting(node, 1)
        gone.cancel()  # the caller gives up: TerminateExecution
        await waiting(node, 0)
        stays = a.double(rows(1))
        leaves = asyncio.ensure_future(b.double(rows(2)))
        await waiting(node, 2)
        node.classifier.next_batch()
        await started_batches(node, 2)
        leaves.cancel()
        await eventually(lambda: node.classifier.batcher._cancelled == 2, "the cancel")
        assert node.classifier.cancelled == 0
        node.classifier.release()
        await blocker
        assert (await stays).tolist() == [[2] * 4]
        assert node.classifier.batches == [[0], [1, 2]]


async def test_when_every_call_of_a_running_batch_has_ended_the_model_is_cancelled() -> None:
    async with started() as node:
        node.classifier.hold()
        (remote,) = node.remotes
        calls = [asyncio.ensure_future(remote.double(rows(i))) for i in (1, 2)]
        await started_batches(node, 1)
        assert len(node.classifier.batches[0]) == 2
        for call in calls:
            call.cancel()
        await eventually(lambda: node.classifier.cancelled == 1, "the model to be cancelled")
        node.classifier.release()
        assert (await remote.double(rows(3))).tolist() == [[6] * 4]


async def test_a_closed_connection_while_a_call_waits_and_while_its_batch_runs() -> None:
    async with started(clients=3) as node:
        node.classifier.hold()
        a, b, c = node.remotes
        blocker = a.double(rows(0))
        await started_batches(node, 1)
        b.double(rows(9)).add_done_callback(lambda future: future.exception())
        await waiting(node, 1)
        node.clients[1].close()  # its call leaves the queue
        await waiting(node, 0)
        stays = a.double(rows(1))
        c.double(rows(2)).add_done_callback(lambda future: future.exception())
        await waiting(node, 2)
        node.classifier.next_batch()
        await started_batches(node, 2)
        node.clients[2].close()  # its result is dropped; the batch goes on
        await eventually(lambda: node.classifier.batcher._cancelled == 2, "the close")
        assert node.classifier.cancelled == 0
        node.classifier.release()
        await blocker
        assert (await stays).tolist() == [[2] * 4]
        assert node.classifier.batches == [[0], [1, 2]]


# ---- the status ---------------------------------------------------------------------------------


async def test_a_peer_attaches_to_the_status_and_cannot_write_it() -> None:
    async with started(queue_limit=7) as node:
        (client,) = node.clients
        status = await client.get("sys/classifier/status")
        typedef = status.typedef
        assert typedef.name == "ServingStatus"
        declared = {p.name: str(p.value_type) for p in typedef.properties}
        assert declared == {
            "queueDepth": "Int32",
            "queueLimit": "Int32",
            "running": "Int32",
            "completed": "Uint64",
            "failed": "Uint64",
            "refused": "Uint64",
            "cancelled": "Uint64",
            "latencyP50": "Float64",
            "latencyP95": "Float64",
            "latencyP99": "Float64",
            "batchSize": "Float64",
        }
        assert all(typedef.is_read_only(p) for p in typedef.properties)
        assert status.queueLimit == 7 and status.completed == 0

        await node.remotes[0].double(rows(1, 3))
        node.clock.advance(0)
        await eventually(lambda: status.completed == 1, "the change to reach the peer")
        assert status.batchSize == 3

        index = typedef.find_property("completed").index
        error = await failure(client.set_property(status.instance_id, index, 99))
        assert error.code == ExceptionCode.READ_ONLY_PROPERTY
        assert node.classifier.batcher.status.completed == 1


# ---- current_call -------------------------------------------------------------------------------


async def test_current_call_gives_the_connection_and_the_time_left() -> None:
    assert current_call() is None
    async with started() as node:
        (remote,) = node.remotes
        left = await remote.call_with("call_of", [], deadline=10)
        assert 9 < left <= 10
        assert await remote.call_of() is None
        # A plain function too.
        assert 4 < await remote.call_with("plain_call_of", [], deadline=5) <= 5
        # A model serves many calls: it has none.
        await remote.double(rows(1))
        assert node.classifier.model_calls == [None]
    assert current_call() is None


@pytest.mark.parametrize("deadline", [None, 3])
async def test_current_call_is_the_call_of_the_running_task(deadline: float | None) -> None:
    async with started(clients=3) as node:
        calls = [
            remote.call_with("which", [], deadline=deadline) for remote in node.remotes
        ]
        await asyncio.gather(*calls)
        assert sorted(map(id, node.classifier.connections)) == sorted(map(id, node.servers))
