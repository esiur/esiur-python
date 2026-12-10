"""Cancelling a call with ``TerminateExecution`` (esiur-dotnet ``docs/call-deadline.md``,
"Cancel"; port of esiur-ts ``test/protocol/call-cancel.test.ts``) between two Python peers in
memory.

:func:`ask` sends a call with no cancel of the caller's own, and :func:`terminate` the request, so
that what the node does is seen. A caller cancels a call by cancelling the task that awaits it
(or its future): the task sees ``asyncio.CancelledError``. This library has no streams, so the
tests of a stream are not ported, nor is the one of a rate policy's delay: managers here answer at
once.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any, ClassVar

import pytest
from memory_socket import MemorySocket
from test_call_deadline import Service, hold_reads, settled
from test_tensor_calls import actions_sent, counting, eventually, failure, sent_packets

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import LeaseErrors, UInt16, UInt32, compose, t
from esiur.data.leases import compose_call_request
from esiur.net import EpConnection
from esiur.net import call_deadline as module
from esiur.net.call_deadline import ServedDeadline
from esiur.net.packets import (
    EpPacket,
    EpPacketMethod,
    EpPacketNotification,
    EpPacketReply,
    EpPacketRequest,
)
from esiur.resource import MemoryStore, Warehouse, function
from esiur.security import ActionType, AllowAll, CallbackPermissions, Ruling

CANCELLED = (ErrorType.MANAGEMENT, ExceptionCode.CANCELLED, "The call was cancelled.")

BIG = (64, 64)  # 16 KiB


def fields(error: AsyncException) -> tuple[ErrorType, int, str]:
    return error.type, error.code, error.message


class Cancellable(Service):
    """The service of the deadline tests, with a static function that waits."""

    #: What :meth:`slow_twice` waits for.
    static_gate: ClassVar[asyncio.Event | None] = None
    #: Whether :meth:`slow_twice` was cancelled.
    static_log: ClassVar[list[str]] = []

    @function(t.i32, [t.i32], static=True)
    async def slow_twice(x: int) -> int:  # type: ignore[misc]
        try:
            if Cancellable.static_gate is not None:
                await Cancellable.static_gate.wait()
        except asyncio.CancelledError:
            Cancellable.static_log.append("cancelled")
            raise
        return 2 * x


class Node:
    """A node serving one :class:`Cancellable`, and a client connected to it in memory. Tensors
    of more than 1 KiB are leased, both ways."""

    warehouse: Warehouse
    service: Cancellable
    client: EpConnection
    server: EpConnection
    client_socket: MemorySocket
    server_socket: MemorySocket
    remote: Any
    #: Whether the managers refuse ``TerminateExecution``.
    refuse_terminate = False

    def index(self, name: str) -> int:
        found = self.remote.typedef.find_function(name)
        assert found is not None
        return int(found.index)

    @property
    def instance_id(self) -> int:
        assert self.service.instance is not None
        return self.service.instance.id

    def packets(self, socket: MemorySocket, method: EpPacketMethod) -> list[EpPacket]:
        found = []
        for data in sent_packets(socket, 0, method):
            packet = EpPacket()
            packet.parse(data)
            found.append(packet)
        return found

    def replies(self, callback_id: int) -> list[int]:
        """The replies of the node to one request, by action."""
        return [
            int(packet.action)
            for packet in self.packets(self.server_socket, EpPacketMethod.REPLY)
            if packet.callback_id == callback_id
        ]

    def reply_order(self) -> list[int]:
        """The callback ids of the replies of the node, in the order it sent them."""
        return [
            int(packet.callback_id)
            for packet in self.packets(self.server_socket, EpPacketMethod.REPLY)
        ]

    def calls(self) -> list[int]:
        """The callback ids of the calls the client sent."""
        return [
            int(packet.callback_id)
            for packet in self.packets(self.client_socket, EpPacketMethod.REQUEST)
            if packet.action in (EpPacketRequest.INVOKE_FUNCTION, EpPacketRequest.STATIC_CALL)
        ]

    def terminations(self) -> list[int]:
        """The callback ids the ``TerminateExecution`` requests the client sent name."""
        return [
            int(self.client.decode(packet.tdu))
            for packet in self.packets(self.client_socket, EpPacketMethod.REQUEST)
            if packet.action == EpPacketRequest.TERMINATE_EXECUTION
        ]

    def termination_ids(self) -> list[int]:
        """The callback ids of the ``TerminateExecution`` requests the client sent."""
        return [
            int(packet.callback_id)
            for packet in self.packets(self.client_socket, EpPacketMethod.REQUEST)
            if packet.action == EpPacketRequest.TERMINATE_EXECUTION
        ]

    @property
    def served(self) -> int:
        """The calls in progress at the node."""
        hosted = self.server._hosted
        assert hosted is not None
        return len(hosted._served_calls)

    @property
    def idle(self) -> bool:
        """Whether the node holds nothing for a call any more."""
        leases = self.server.leases
        return (
            leases.held_count == leases.admitted_argument_load == leases.outstanding_reads == 0
            and not leases._admissions
        )


def ask(node: Node, name: str, args: list[Any], milliseconds: int | None = None) -> tuple[int, Any]:
    """Call a function with no cancel of the caller's own; its tensors are leased."""
    values, _, _ = node.client._prepare_leases(args, call=object())
    composed = compose_call_request(
        [UInt32(node.instance_id), UInt16(node.index(name))],
        values,
        resources=node.client._compose_resource,
        sender_parity=0,
        deadline=milliseconds,
    )
    return node.client._send_composed_request(EpPacketRequest.INVOKE_FUNCTION, composed.value)


def terminate(node: Node, callback_id: int) -> tuple[int, Any]:
    """Send ``TerminateExecution`` for a call: its callback id and the future of its answer."""
    return node.client._send_composed_request(
        EpPacketRequest.TERMINATE_EXECUTION, compose(UInt32(callback_id))
    )


@asynccontextmanager
async def started(
    *, client: dict[str, Any] | None = None, server: dict[str, Any] | None = None
) -> AsyncIterator[Node]:
    node = Node()
    node.warehouse = Warehouse()
    node.warehouse.register_permissions(AllowAll())

    def judge(resource: Any, session: Any, action: ActionType, *rest: Any) -> Ruling:
        refused = action == ActionType.TERMINATE_EXECUTION and node.refuse_terminate
        return Ruling.DENIED if refused else Ruling.DONT_CARE

    node.warehouse.register_permissions(CallbackPermissions(judge))
    node.service = Cancellable()
    await node.warehouse.put("sys", MemoryStore())
    await node.warehouse.put("sys/service", node.service)
    await node.warehouse.open()
    node.client = EpConnection(inline_tensor_limit=1024, **(client or {}))
    node.server = EpConnection(
        warehouse=node.warehouse, inline_tensor_limit=1024, **(server or {})
    )
    node.client_socket, node.server_socket = MemorySocket.pair()
    node.server.start_responder_handshake()
    node.server.assign(node.server_socket)
    node.client.start_initiator_handshake("example.test")
    node.client.assign(node.client_socket)
    await node.client.when_ready()
    node.remote = await node.client.get("sys/service")
    try:
        yield node
    finally:
        for event in (node.service.gate, node.service.cleanup, Cancellable.static_gate):
            if event is not None:
                event.set()
        Cancellable.static_gate = None
        Cancellable.static_log = []
        node.client.close()
        await asyncio.wait_for(node.client.wait_closed(), 2)
        await asyncio.wait_for(node.server.wait_closed(), 2)
        await node.warehouse.close()


@pytest.fixture
async def node() -> AsyncIterator[Node]:
    async with started() as made:
        yield made


@pytest.fixture(autouse=True)
def no_errors_logged(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    yield
    for record in caplog.get_records("call"):
        assert record.levelno < logging.ERROR, record.getMessage()


@pytest.fixture
def cancels_only_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    """A node that cancels only streams: it answers ``TerminateExecution`` for a call
    ``NOT_ALLOWED`` and runs the call on."""
    monkeypatch.setattr(ServedDeadline, "cancel", lambda self: False)


def awaiting(call: Any) -> asyncio.Task[Any]:
    """A task that awaits a call, as an application's would."""

    async def wait() -> Any:
        return await call

    return asyncio.ensure_future(wait())


async def cancelled(task: asyncio.Task[Any]) -> None:
    """Cancels ``task``, which then raises ``CancelledError``."""
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# ---- the clock of a served call -----------------------------------------------------------------


async def test_a_cancel_ends_a_call_once_and_the_deadline_does_not_end_it_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(module, "monotonic_now", lambda: now[0])
    answers: list[tuple[int | None, int]] = []
    told: list[str] = []
    done: list[str] = []

    def answer(milliseconds: int | None, ending: AsyncException) -> None:
        answers.append((milliseconds, ending.code))

    served = ServedDeadline(answer, lambda: done.append("done"))
    served.start(250)
    served.when_passed(lambda: told.append("told"))
    assert served.cancel()
    assert answers == [(None, ExceptionCode.CANCELLED)]
    assert served.ending is not None and fields(served.ending) == CANCELLED
    assert served.check() and served.cancelled
    assert told == ["told"] and done == ["done"]
    now[0] = 101.0
    assert not served.cancel()
    assert answers == [(None, ExceptionCode.CANCELLED)] and done == ["done"]

    # A deadline that passed by the clock, behind a late timer, wins over a cancel.
    late = ServedDeadline(answer)
    late.start(100)
    now[0] = 101.2
    assert not late.cancel()
    assert answers[1] == (100, ExceptionCode.DEADLINE_EXCEEDED)
    assert not late.cancelled

    # One that was cleared, as a call is when it is answered, is not cancelled.
    cleared = ServedDeadline(answer, lambda: done.append("done"))
    cleared.clear()
    assert done == ["done"] * 2
    assert not cleared.cancel()
    cleared.clear()
    assert len(answers) == 2 and done == ["done"] * 2

    # A call with no deadline is cancelled all the same.
    plain = ServedDeadline(answer)
    assert plain.cancel() and answers[2] == (None, ExceptionCode.CANCELLED)


# ---- a node that is sent TerminateExecution for a call ------------------------------------------


async def test_a_running_function_is_cancelled_answered_once_then_the_request(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = node.service
    service.gate, service.cleanup = asyncio.Event(), asyncio.Event()
    registered: list[Any] = []
    register = node.server.leases.register_owned_leases
    monkeypatch.setattr(
        node.server.leases,
        "register_owned_leases",
        lambda *args, **kwargs: registered.append(args) or register(*args, **kwargs),
    )
    # A function that swallows its cancellation and returns a result that would be leased.
    id_, reply = ask(node, "stubborn", [counting(BIG)])
    await eventually(lambda: service.calls == 1)

    request, terminated = terminate(node, id_)
    assert await settled(terminated) is None
    assert fields(await failure(settled(reply))) == CANCELLED
    await eventually(lambda: service.log == ["cancelled"])
    # The call is answered before the request.
    order = node.reply_order()
    assert order.index(id_) < order.index(request)
    assert node.served == 0

    # Admission and handles are given back when the function returns, and its result is dropped.
    await asyncio.sleep(0.05)
    assert node.server.leases.held_count == 1
    service.cleanup.set()
    await eventually(lambda: service.returned == 1 and node.idle and not node.server._tasks)
    assert registered == []
    assert node.server.leases.owned_count == 0
    assert node.replies(id_) == [EpPacketReply.PERMISSION_ERROR]
    # A second one finds no call in progress.
    _, again = terminate(node, id_)
    assert (await failure(settled(again))).code == ExceptionCode.NOT_ALLOWED


async def test_a_function_that_is_cancelled_sees_cancelled_error(node: Node) -> None:
    node.service.gate = asyncio.Event()
    id_, reply = ask(node, "add", [1])
    await eventually(lambda: node.service.calls == 1)
    _, terminated = terminate(node, id_)
    await settled(terminated)
    assert fields(await failure(settled(reply))) == CANCELLED
    await eventually(lambda: node.service.log == ["cancelled"] and not node.server._tasks)
    assert node.replies(id_) == [EpPacketReply.PERMISSION_ERROR]
    node.service.gate.set()
    assert await settled(node.remote.add(4)) == 5


async def test_a_static_call_is_cancelled(node: Node) -> None:
    Cancellable.static_gate = asyncio.Event()
    call = node.remote.call_with("slow_twice", [2])
    await eventually(lambda: len(node.calls()) == 1)
    (id_,) = node.calls()
    await asyncio.sleep(0.02)
    _, terminated = terminate(node, id_)
    await settled(terminated)
    assert fields(await failure(settled(call))) == CANCELLED
    await eventually(lambda: Cancellable.static_log == ["cancelled"])
    assert node.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_call_that_loads_its_arguments_stops_and_is_not_run(node: Node) -> None:
    release = hold_reads(node.client)
    id_, reply = ask(node, "size", [counting(BIG)])
    await eventually(lambda: node.server.leases.outstanding_reads > 0)
    _, terminated = terminate(node, id_)
    await settled(terminated)
    assert fields(await failure(settled(reply))) == CANCELLED
    await eventually(lambda: node.idle)
    assert node.served == 0
    release()
    await asyncio.sleep(0.05)
    assert node.service.calls == 0
    assert node.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


@pytest.mark.parametrize("queue", ["connection", "process"])
async def test_a_call_is_taken_out_of_the_queue_for_admission_and_the_next_one_goes_on(
    queue: str,
) -> None:
    async with started(
        server={"maximum_argument_load": 24 * 1024} if queue == "connection" else None
    ) as node:
        if queue == "process":
            node.warehouse.maximum_argument_load = 24 * 1024
        node.service.gate = asyncio.Event()
        first = node.remote.size(counting(BIG))
        await eventually(lambda: node.service.calls == 1)
        second_id, second = ask(node, "size", [counting(BIG)])
        third = node.remote.size(counting(BIG))
        await asyncio.sleep(0.05)
        assert node.service.calls == 1

        _, terminated = terminate(node, second_id)
        await settled(terminated)
        assert fields(await failure(settled(second))) == CANCELLED
        node.service.gate.set()
        assert await settled(first) == 64
        assert await settled(third) == 64
        assert node.service.calls == 2
        await eventually(lambda: node.idle)
        assert node.replies(second_id) == [EpPacketReply.PERMISSION_ERROR]


async def test_not_allowed_for_a_callback_id_with_no_call_in_progress(node: Node) -> None:
    _, terminated = terminate(node, 99_999)
    error = await failure(settled(terminated))
    assert (error.type, error.code) == (ErrorType.MANAGEMENT, ExceptionCode.NOT_ALLOWED)
    id_, reply = ask(node, "add", [1])
    assert await settled(reply) == 2
    _, terminated = terminate(node, id_)
    assert (await failure(settled(terminated))).code == ExceptionCode.NOT_ALLOWED
    assert node.replies(id_) == [EpPacketReply.COMPLETED]
    assert node.served == 0


async def test_a_call_answered_with_an_error_is_no_longer_in_progress(node: Node) -> None:
    id_, reply = ask(node, "gives_up", [])
    assert (await failure(settled(reply))).code == ExceptionCode.RUNTIME_EXCEPTION
    assert node.served == 0
    _, terminated = terminate(node, id_)
    assert (await failure(settled(terminated))).code == ExceptionCode.NOT_ALLOWED


async def test_the_call_runs_on_when_the_managers_refuse_the_request(node: Node) -> None:
    node.refuse_terminate = True
    node.service.gate = asyncio.Event()
    id_, reply = ask(node, "add", [1])
    await eventually(lambda: node.service.calls == 1)
    _, terminated = terminate(node, id_)
    error = await failure(settled(terminated))
    assert (error.type, error.code) == (ErrorType.MANAGEMENT, ExceptionCode.NOT_ALLOWED)
    assert node.service.log == []
    node.service.gate.set()
    assert await settled(reply) == 2
    assert node.replies(id_) == [EpPacketReply.COMPLETED]


async def test_a_call_is_answered_once_when_its_deadline_passes_while_the_managers_judge(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    node.service.gate = asyncio.Event()
    id_, reply = ask(node, "add", [1], 300)
    await eventually(lambda: node.service.calls == 1)
    hosted = node.server._hosted
    assert hosted is not None
    permit = hosted._permit

    def slow(resource: Any, action: ActionType, *rest: Any) -> None:
        # The deadline passes while the managers judge the request, with its timer behind them.
        if action == ActionType.TERMINATE_EXECUTION:
            time.sleep(0.5)
        permit(resource, action, *rest)

    monkeypatch.setattr(hosted, "_permit", slow)
    _, terminated = terminate(node, id_)
    assert (await failure(settled(terminated))).code == ExceptionCode.NOT_ALLOWED
    assert (await failure(settled(reply))).code == ExceptionCode.DEADLINE_EXCEEDED
    assert node.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_call_cancelled_before_its_deadline_is_answered_once(node: Node) -> None:
    node.service.gate = asyncio.Event()
    call = node.remote.call_with("add", [1], deadline=0.15)
    await eventually(lambda: node.service.calls == 1)
    (id_,) = node.calls()
    _, terminated = terminate(node, id_)
    await settled(terminated)
    assert fields(await failure(settled(call))) == CANCELLED
    await asyncio.sleep(0.25)
    node.service.gate.set()
    await asyncio.sleep(0.02)
    assert node.service.log == ["cancelled"]
    assert node.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_call_of_a_closed_session_is_not_reached(node: Node) -> None:
    node.service.gate = asyncio.Event()
    _, reply = ask(node, "add", [1])
    await eventually(lambda: node.served == 1)
    node.client.close()
    assert (await failure(settled(reply))).code == ExceptionCode.HOST_NOT_REACHABLE
    await asyncio.wait_for(node.server.wait_closed(), 2)
    assert node.served == 0


# ---- a caller that cancels a call ---------------------------------------------------------------


async def test_a_caller_that_cancels_sends_terminate_and_the_node_stops_the_function(
    node: Node,
) -> None:
    node.service.gate = asyncio.Event()
    task = awaiting(node.remote.add(1))
    await eventually(lambda: node.service.calls == 1)
    (id_,) = node.calls()
    await cancelled(task)
    await eventually(lambda: node.terminations() == [id_])
    # The call is forgotten; the TerminateExecution waits for its answer.
    assert list(node.client._requests) == node.termination_ids()
    await eventually(lambda: node.service.log == ["cancelled"])
    await eventually(lambda: not node.client._requests)
    node.service.gate.set()
    await asyncio.sleep(0.02)
    assert node.replies(id_) == [EpPacketReply.PERMISSION_ERROR]
    (request,) = node.termination_ids()
    assert node.replies(request) == [EpPacketReply.COMPLETED]
    assert await settled(node.remote.add(4)) == 5


async def test_cancelling_the_future_of_a_call_is_a_cancel_too(node: Node) -> None:
    node.service.gate = asyncio.Event()
    call = node.remote.call_with("add", [1], deadline=60)
    await eventually(lambda: node.service.calls == 1)
    call.cancel()
    await eventually(lambda: node.service.log == ["cancelled"])
    assert node.terminations() == node.calls()
    await eventually(lambda: not node.client._requests)


async def test_a_task_that_times_out_cancels_its_call(node: Node) -> None:
    node.service.gate = asyncio.Event()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(node.remote.add(1), 0.05)
    await eventually(lambda: node.service.log == ["cancelled"])
    assert node.terminations() == node.calls()
    await eventually(lambda: not node.client._requests)


async def test_nothing_is_sent_after_the_call_is_answered(node: Node) -> None:
    call = node.remote.add(1)
    assert await settled(call) == 2
    call.cancel()
    await asyncio.sleep(0.02)
    assert node.terminations() == []
    assert not node.client._requests


async def test_nothing_is_sent_while_a_leased_result_loads(node: Node) -> None:
    release = hold_reads(node.server)
    task = awaiting(node.remote.make(64))
    await eventually(lambda: node.client.leases.outstanding_reads > 0)
    await cancelled(task)
    release()
    await eventually(lambda: node.server.leases.owned_count == 0)
    assert node.terminations() == []
    assert node.replies(node.calls()[0]) == [EpPacketReply.LEASED]


async def test_cancelling_ends_the_argument_leases_so_a_node_that_loads_stops(
    node: Node, cancels_only_streams: None
) -> None:
    release = hold_reads(node.client)
    task = awaiting(node.remote.size(counting(BIG)))
    await eventually(lambda: node.server.leases.outstanding_reads > 0)
    assert node.client.leases.owned_count == 1
    await cancelled(task)
    await eventually(lambda: node.client.leases.owned_count == 0)
    ended = actions_sent(node.client_socket, 0, EpPacketMethod.NOTIFICATION)
    assert ended.count(EpPacketNotification.LEASE_ENDED) == 1
    release()
    await eventually(lambda: node.idle)
    assert node.service.calls == 0


async def test_nothing_is_sent_for_a_call_cancelled_while_handles_of_another_connection_load(
    node: Node,
) -> None:
    async with started() as source:
        handle = await source.client.invoke_leased(source.instance_id, source.index("make"), 64)
        release = hold_reads(source.server)
        task = awaiting(node.remote.call_with("size", [handle]))
        await eventually(lambda: source.client.leases.outstanding_reads > 0)
        await cancelled(task)
        release()
        await settled(handle.load())
        await asyncio.sleep(0.05)
        assert node.calls() == []
        assert node.terminations() == []
        assert not node.client._requests


async def test_not_allowed_and_the_late_reply_are_ignored_without_noise(
    node: Node, cancels_only_streams: None
) -> None:
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: unhandled.append(context))
    try:
        node.service.gate = asyncio.Event()
        task = awaiting(node.remote.add(1))
        await eventually(lambda: node.service.calls == 1)
        (id_,) = node.calls()
        await cancelled(task)
        await eventually(lambda: bool(node.termination_ids()) and not node.client._requests)
        (request,) = node.termination_ids()
        assert node.replies(request) == [EpPacketReply.PERMISSION_ERROR]
        node.service.gate.set()
        await eventually(lambda: len(node.replies(id_)) == 1)
        assert node.replies(id_) == [EpPacketReply.COMPLETED]
        await asyncio.sleep(0.02)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert unhandled == []
    assert node.client.is_connected
    assert await settled(node.remote.add(4)) == 5


async def test_a_cancel_reaches_the_node_a_function_calls_in_turn(node: Node) -> None:
    """Python has no relay: a function that awaits a call of another connection is cancelled with
    its own call, and so is the call it awaits, which then is cancelled at its node."""
    async with started() as relay:
        node.service.gate = asyncio.Event()

        async def forward() -> None:
            await node.remote.add(1)

        relay.service.work = forward
        task = awaiting(relay.remote.run())
        await eventually(lambda: node.service.calls == 1)
        await cancelled(task)
        await eventually(lambda: node.service.log == ["cancelled"])
        assert node.terminations() == node.calls()
        assert relay.terminations() == relay.calls()
        await eventually(lambda: not node.client._requests and not relay.client._requests)


async def test_the_error_and_its_message_are_shared() -> None:
    assert LeaseErrors.CANCELLED == "The call was cancelled."
    assert int(ExceptionCode.CANCELLED) == 51
    assert fields(module.call_cancelled()) == CANCELLED
