"""Call deadlines (esiur-dotnet ``docs/call-deadline.md``) between two Python peers in memory.

A caller with a deadline and its node both watch it, so most tests take one of them away:
:meth:`Pair.ask` sends a request with a ``Deadline`` and no timer here, and
:func:`ignore_deadlines` makes a node that does not know the item.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import time
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from memory_socket import MemorySocket
from test_tensor_calls import (
    actions_sent,
    counting,
    eventually,
    failure,
    reads_sent,
    sent_packets,
)
from test_tensor_leases import (
    argument,
    call_target,
    comparable,
    describe,
    expect_packet,
    request_of,
)

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    Int128,
    LeaseErrors,
    ParserError,
    ParserLimitError,
    QuantizedTensorError,
    Tensor,
    TensorDeclarationError,
    UInt16,
    UInt32,
    UInt64,
    as_tensor,
    compose,
    t,
)
from esiur.data.leases import (
    CallValueError,
    call_target_count,
    compose_call_request,
    read_call_request,
)
from esiur.net import EpConnection, EpResource, TensorLease
from esiur.net import call_deadline as module
from esiur.net import connection as connection_module
from esiur.net import hosting as hosting_module
from esiur.net.call_deadline import DeadlineTimer, ServedDeadline, call_deadline
from esiur.net.packets import (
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
)["callDeadlines"]

EXCEEDED = ExceptionCode.DEADLINE_EXCEEDED


def exceeded(milliseconds: int) -> tuple[ErrorType, int, str]:
    return ErrorType.MANAGEMENT, EXCEEDED, f"The deadline of {milliseconds} ms passed."


def fields(error: AsyncException) -> tuple[ErrorType, int, str]:
    return error.type, error.code, error.message


# ---- the wire -----------------------------------------------------------------------------------


def test_the_fixture_covers_every_case() -> None:
    for request in ("InvokeFunction", "StaticCall", "ProcedureCall"):
        sent = {d["deadline"] for d in FIXTURE if d["request"] == request and d["composed"]}
        assert sent >= {0, 250, 70_000, 2_147_483_647}
    assert {d["name"] for d in FIXTURE if d["error"]} >= {
        "negative", "above-the-bound", "string", "boolean", "float",
    }  # fmt: skip
    assert len(FIXTURE) == 20


@pytest.mark.parametrize("entry", FIXTURE, ids=lambda entry: entry["name"])
def test_the_fixture(entry: dict[str, Any]) -> None:
    request = request_of(entry["request"])
    data = bytes.fromhex(entry["packet"])
    expect_packet(data, EpPacketMethod.REQUEST, request, entry["callbackId"])
    if entry["composed"]:
        composed = compose_call_request(
            call_target(entry),
            [argument(a["value"]) for a in entry["arguments"]],
            sender_parity=0,
            deadline=entry["deadline"],
        )
        packet = EpPacket.compose_request(request, entry["callbackId"], composed.value)
        assert packet.hex() == entry["packet"]
        assert list(composed.leases) == entry["leases"]

    if entry["error"] is not None:
        with pytest.raises(CallValueError) as refused:
            read_call_request(data, 5, call_target_count(request), sender_parity=0)
        assert str(refused.value) == entry["error"] == LeaseErrors.DEADLINE
        return
    started: list[int] = []
    read = read_call_request(
        data, 5, call_target_count(request), sender_parity=0, on_deadline=started.append
    )
    assert read.deadline == entry["deadline"]
    assert started == ([] if entry["deadline"] is None else [entry["deadline"]])
    assert [lease.lease_id for lease in read.leases] == entry["leases"]
    assert [{"index": i, "value": describe(v)} for i, v in enumerate(read.arguments)] == [
        {"index": a["index"], "value": comparable(a["value"])} for a in entry["arguments"]
    ]


def test_the_errors_of_a_request_come_in_order_leases_then_deadline_then_arguments() -> None:
    def read(*items: Any) -> tuple[str, list[int]]:
        started: list[int] = []
        with pytest.raises(CallValueError) as refused:
            read_call_request(
                compose([UInt32(7), UInt16(0), *items]),
                0,
                2,
                sender_parity=0,
                on_deadline=started.append,
            )
        return str(refused.value), started

    assert read("no list", "no leases", "no deadline") == (LeaseErrors.LEASES_TYPE, [])
    assert read("no list", None, "no deadline") == (LeaseErrors.DEADLINE, [])
    # The clock of a deadline that is one starts before the arguments are read.
    assert read("no list", None, 5) == (LeaseErrors.ARGUMENTS, [5])


def test_a_deadline_is_read_at_any_width_and_what_follows_it_is_ignored() -> None:
    value = compose([UInt32(7), UInt16(0), [], None, Int128(250), "later"])
    assert read_call_request(value, 0, 2, sender_parity=0).deadline == 250
    value = compose([UInt32(7), UInt16(0), [], None, Int128(1 << 100)])
    with pytest.raises(CallValueError, match="The deadline must be"):
        read_call_request(value, 0, 2, sender_parity=0)


@pytest.mark.parametrize("value", [-1, 2**31, True, 1.0, "250"])
def test_a_deadline_that_is_none_is_not_composed(value: Any) -> None:
    with pytest.raises(ValueError, match="The deadline must be"):
        compose_call_request([UInt32(7), UInt16(0)], [], deadline=value)


# ---- the clock ----------------------------------------------------------------------------------


def test_the_seconds_of_a_caller_are_whole_milliseconds() -> None:
    assert call_deadline(None) is None
    assert call_deadline(0.25) == 250
    assert call_deadline(3) == 3000
    assert call_deadline(0.57) == 570  # 0.57 * 1000 is below 570
    assert call_deadline(0.0019) == 1
    assert call_deadline(2_147_483.647) == 2_147_483_647
    for passed in (0, -5, 0.0004, float("-inf")):
        assert call_deadline(passed) == 0


async def test_a_deadline_answers_once_by_the_clock_and_not_once_cleared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(module, "monotonic_now", lambda: now[0])
    answers: list[int | None] = []
    told: list[str] = []

    def answer(milliseconds: int | None, ending: AsyncException) -> None:
        answers.append(milliseconds)

    deadline = ServedDeadline(answer)
    assert not deadline.is_set and not deadline.check()
    now[0] = 100.2  # what passed since the request arrived counts
    deadline.start(250)
    deadline.when_passed(lambda: told.append("before"))
    assert deadline.is_set and not deadline.check()
    now[0] = 100.2499
    assert not deadline.check()
    now[0] = 100.25  # its timer has not fired
    assert deadline.check() and deadline.check()
    deadline.when_passed(lambda: told.append("after"))
    assert answers == [250] and told == ["before", "after"]

    cleared = ServedDeadline(answer)
    cleared.start(250)
    cleared.clear()
    now[0] = 200.0
    assert not cleared.check()

    # 0 has passed as it arrives.
    ServedDeadline(answer).start(0)
    assert answers == [250, 0]


async def test_a_timer_that_fires_early_is_set_again(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    asked = [0]

    def clock() -> float:
        asked[0] += 1
        return now[0]

    monkeypatch.setattr(module, "monotonic_now", clock)
    fired: list[float] = []
    timer = DeadlineTimer(100.005, lambda: fired.append(now[0]))
    # The clock stands still, so every time it fires is early.
    await eventually(lambda: asked[0] >= 4)
    assert fired == []
    now[0] = 100.005
    await eventually(lambda: bool(fired))
    assert fired == [100.005]
    timer.stop()


# ---- the peers ----------------------------------------------------------------------------------


class Service(Resource):
    def __init__(self) -> None:
        self.calls = 0
        self.log: list[str] = []
        #: What :meth:`work` and the others wait for.
        self.gate: asyncio.Event | None = None
        #: What a function that was cancelled waits for before it ends.
        self.cleanup: asyncio.Event | None = None
        self.returned = 0
        self.read_error: BaseException | None = None
        self.outcomes: list[list[Any]] = []
        self.task: asyncio.Task[Any] | None = None
        #: What :meth:`run` does.
        self.work: Callable[[], Awaitable[Any]] | None = None

    async def _wait(self) -> None:
        self.calls += 1
        self.task = asyncio.current_task()
        if self.gate is not None:
            await self.gate.wait()

    @function(t.i32, [t.i32])
    async def add(self, x: int) -> int:
        try:
            await self._wait()
            return x + 1
        except asyncio.CancelledError:
            self.log.append("cancelled")
            raise

    @function(t.i32, [t.i32])
    async def ordered(self, x: int) -> int:
        self.log.append(str(x))
        return x

    @function(t.i32, [t.i32])
    def deadline_is_mine(self, deadline: int) -> int:
        return deadline

    @function(t.i32, [t.tensor(t.f32)])
    async def size(self, x: Tensor) -> int:
        await self._wait()
        tensor = as_tensor(x)
        assert tensor is not None
        return tensor.shape[0]

    @function(t.tensor(t.f32), [t.i32])
    async def make(self, rows: int) -> Tensor:
        await self._wait()
        return counting((rows, 64))

    @function(t.tensor(t.f32), [t.tensor(t.f32)])
    async def stubborn(self, x: Tensor) -> Tensor:
        """Swallows every cancellation, and returns."""
        self.calls += 1
        for event in (self.gate, self.cleanup):
            while event is not None and not event.is_set():
                try:
                    await event.wait()
                except asyncio.CancelledError:
                    self.log.append("cancelled")
                    break
        self.returned += 1
        return counting((64, 64))

    @function(t.i32, [])
    async def broken_cleanup(self) -> int:
        try:
            await self._wait()
        finally:
            self.log.append("cleanup")
            raise RuntimeError("The cleanup failed.")

    @function(t.i32, [])
    async def gives_up(self) -> int:
        self.calls += 1
        raise asyncio.CancelledError

    @function(t.i32, [])
    def gives_up_at_once(self) -> int:
        self.calls += 1
        raise asyncio.CancelledError

    @function(t.tensor(t.f32), [])
    def block(self) -> Tensor:
        self.calls += 1
        time.sleep(0.5)
        return counting((64, 64))

    @function(t.i32, [t.tensor(t.f32)])
    async def reads(self, x: TensorLease) -> int:
        self.calls += 1
        read = asyncio.ensure_future(x.get_region((0, 0), (1, 1)))
        try:
            await asyncio.wait({read})
        except asyncio.CancelledError:
            self.log.append("stopped")
        await asyncio.wait({read})
        self.read_error = read.exception()
        # The handle is the call's until the function returns.
        assert self.cleanup is not None
        await self.cleanup.wait()
        self.returned += 1
        return 1

    @function(t.i32, [t.tensor(t.f32), t.tensor(t.f32)])
    async def reads_on(self, x: TensorLease, y: TensorLease) -> int:
        """Loads ``x``, is cancelled or let go on, and reads both."""
        await x.load()
        self.calls += 1
        assert self.gate is not None
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            self.log.append("cancelled")
        outcomes: list[Any] = []
        for read in (
            lambda: x.load(),
            lambda: x.get_region((0, 1), (1, 1)),
            lambda: y.get_region((0, 1), (1, 1)),
            lambda: y.load(),
        ):
            try:
                tensor = as_tensor(await read())
                assert tensor is not None
                outcomes.append(tensor.values()[-1])
            except AsyncException as error:
                outcomes.append((error.code, error.message))
        y.release()
        try:
            await y.load()
        except AsyncException as error:
            outcomes.append((error.code, error.message))
        outcomes.append(y.lease_id)
        self.outcomes.append(outcomes)
        return 1

    @function(t.i32, [])
    async def run(self) -> int:
        assert self.work is not None
        await self.work()
        return 0

    @function(t.i32, [t.dynamic])
    def use(self, x: Any) -> int:
        assert isinstance(x, EpResource)
        return 0

    @function(t.i32, [t.i32], static=True)
    def twice(x: int) -> int:  # type: ignore[misc]
        return 2 * x


class Pair:
    """A node serving one :class:`Service`, and a client connected to it in memory. Tensors of
    more than 1 KiB are leased, both ways."""

    warehouse: Warehouse
    service: Service
    client: EpConnection
    server: EpConnection
    client_socket: MemorySocket
    server_socket: MemorySocket
    remote: Any

    def index(self, name: str) -> int:
        found = self.remote.typedef.find_function(name)
        assert found is not None
        return int(found.index)

    @property
    def instance_id(self) -> int:
        assert self.service.instance is not None
        return self.service.instance.id

    def ask(self, name: str, args: list[Any], milliseconds: int) -> tuple[int, Any]:
        """Call a function with a deadline that only the node watches."""
        values, _, _ = self.client._prepare_leases(args, call=object())
        composed = compose_call_request(
            [UInt32(self.instance_id), UInt16(self.index(name))],
            values,
            resources=self.client._compose_resource,
            sender_parity=0,
            deadline=milliseconds,
        )
        return self.client._send_composed_request(EpPacketRequest.INVOKE_FUNCTION, composed.value)

    def replies(self, callback_id: int) -> list[int]:
        """The replies of the node to one call, by action."""
        found = []
        for data in sent_packets(self.server_socket, 0, EpPacketMethod.REPLY):
            packet = EpPacket()
            packet.parse(data)
            if packet.callback_id == callback_id:
                found.append(int(packet.action))
        return found

    def calls(self) -> list[bytes]:
        """The calls the client sent."""
        found = []
        for data in sent_packets(self.client_socket, 0, EpPacketMethod.REQUEST):
            packet = EpPacket()
            packet.parse(data)
            if packet.action in (EpPacketRequest.INVOKE_FUNCTION, EpPacketRequest.STATIC_CALL):
                found.append(data)
        return found

    def deadlines(self) -> list[int | None]:
        return [read_call_request(data, 5, 2, sender_parity=0).deadline for data in self.calls()]

    @property
    def idle(self) -> bool:
        """Whether the node holds nothing for a call any more."""
        leases = self.server.leases
        return (
            leases.held_count == leases.admitted_argument_load == leases.outstanding_reads == 0
            and not leases._admissions
        )


@asynccontextmanager
async def started(
    *, client: dict[str, Any] | None = None, server: dict[str, Any] | None = None
) -> AsyncIterator[Pair]:
    pair = Pair()
    pair.warehouse = Warehouse()
    pair.warehouse.register_permissions(AllowAll())
    pair.service = Service()
    await pair.warehouse.put("sys", MemoryStore())
    await pair.warehouse.put("sys/service", pair.service)
    await pair.warehouse.open()
    pair.client = EpConnection(inline_tensor_limit=1024, **(client or {}))
    pair.server = EpConnection(
        warehouse=pair.warehouse, inline_tensor_limit=1024, **(server or {})
    )
    pair.client_socket, pair.server_socket = MemorySocket.pair()
    pair.server.start_responder_handshake()
    pair.server.assign(pair.server_socket)
    pair.client.start_initiator_handshake("example.test")
    pair.client.assign(pair.client_socket)
    await pair.client.when_ready()
    pair.remote = await pair.client.get("sys/service")
    try:
        yield pair
    finally:
        for event in (pair.service.gate, pair.service.cleanup):
            if event is not None:
                event.set()
        pair.client.close()
        await asyncio.wait_for(pair.client.wait_closed(), 2)
        await asyncio.wait_for(pair.server.wait_closed(), 2)
        await pair.warehouse.close()


@pytest.fixture
async def pair() -> AsyncIterator[Pair]:
    async with started() as made:
        yield made


@pytest.fixture
def ignore_deadlines(monkeypatch: pytest.MonkeyPatch) -> None:
    """A node of before deadlines, which reads past the item."""
    monkeypatch.setattr(ServedDeadline, "start", lambda self, milliseconds: None)


@pytest.fixture(autouse=True)
def no_errors_logged(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    yield
    for record in caplog.get_records("call"):
        assert record.levelno < logging.ERROR, record.getMessage()


def hold_reads(connection: EpConnection) -> Callable[[], None]:
    """Makes a side keep the lease reads it gets, and answer none until the returned function is
    called."""
    leases = connection.leases
    answer = leases.serve_read
    held: list[tuple[Any, ...]] = []
    leases.serve_read = lambda *args: held.append(args)  # type: ignore[method-assign]

    def release() -> None:
        leases.serve_read = answer  # type: ignore[method-assign]
        for args in held:
            answer(*args)

    return release


def settled(awaitable: Awaitable[Any]) -> Awaitable[Any]:
    return asyncio.wait_for(awaitable, 10)


BIG = (64, 64)  # 16 KiB


# ---- a caller with a deadline -------------------------------------------------------------------


async def test_nothing_is_sent_for_a_deadline_that_has_passed_or_is_none(pair: Pair) -> None:
    sent = len(pair.client_socket.sent)
    for deadline in (0, -5, 0.0004):
        call = pair.remote.call_with("add", [1], deadline=deadline)
        assert call.done()
        assert fields(await failure(call)) == exceeded(0)
    for value in (float("nan"), 2_147_483.648, float("inf"), 10**400, "1", True):
        call = pair.remote.call_with("add", [1], deadline=value)
        assert (await failure(call)).message == LeaseErrors.DEADLINE
    assert len(pair.client_socket.sent) == sent
    assert not pair.client._requests


async def test_every_call_that_takes_options_sends_exactly_the_deadline(pair: Pair) -> None:
    client, remote = pair.client, pair.remote
    add = pair.index("add")
    target = (UInt32(pair.instance_id), UInt16(add))
    assert await client.send_call(EpPacketRequest.INVOKE_FUNCTION, target, [1], deadline=60) == 2
    assert await client.invoke_with(pair.instance_id, add, [1], deadline=60) == 2
    assert await remote.call_with("add", [1], deadline=60) == 2
    assert await remote.call_with("add", {0: 1}, deadline=60) == 2
    assert await remote.call_with("add", [1], leased=True, deadline=60) == 2
    assert await remote.call_with("twice", [4], deadline=60) == 8
    assert pair.deadlines() == [60_000] * 6

    static = (UInt64(remote.type_id or remote.typedef.id), UInt16(pair.index("twice")))
    call = client.send_call(EpPacketRequest.STATIC_CALL, static, [4], deadline=2_147_483.647)
    assert await call == 8
    assert pair.deadlines()[-1] == 2_147_483_647

    # An argument the function calls `deadline` is the function's.
    assert await remote.call_with("deadline_is_mine", [7], deadline=60) == 7
    assert await remote.deadline_is_mine(7) == 7
    assert pair.deadlines()[-2:] == [60_000, None]
    assert await remote.add(1) == 2
    assert pair.deadlines()[-1] is None


async def test_a_caller_gives_up_on_time_against_a_node_that_ignores_the_deadline(
    pair: Pair, ignore_deadlines: None
) -> None:
    pair.service.gate = asyncio.Event()
    before = time.perf_counter()
    call = pair.remote.call_with("add", [1], deadline=0.15)
    assert fields(await failure(settled(call))) == exceeded(150)
    assert time.perf_counter() - before >= 0.15
    assert not pair.client._requests
    # The late reply is one to an unknown id.
    pair.service.gate.set()
    await eventually(
        lambda: EpPacketReply.COMPLETED
        in actions_sent(pair.server_socket, 0, EpPacketMethod.REPLY)[-1:]
    )
    assert await pair.remote.add(4) == 5


async def test_giving_up_ends_the_argument_leases_and_a_node_that_loads_stops(
    pair: Pair, ignore_deadlines: None
) -> None:
    hold_reads(pair.client)
    call = pair.remote.call_with("size", [counting(BIG)], deadline=0.5)
    await eventually(lambda: pair.server.leases.outstanding_reads > 0)
    assert pair.client.leases.owned_count == 1
    assert fields(await failure(settled(call))) == exceeded(500)
    assert pair.client.leases.owned_count == 0
    ended = actions_sent(pair.client_socket, 0, EpPacketMethod.NOTIFICATION)
    assert ended.count(EpPacketNotification.LEASE_ENDED) == 1
    await eventually(lambda: pair.idle)
    assert pair.service.calls == 0


async def test_the_leases_of_a_leased_reply_that_comes_too_late_are_released(
    pair: Pair, ignore_deadlines: None
) -> None:
    pair.service.gate = asyncio.Event()
    call = pair.remote.call_with("make", [64], deadline=0.1)
    assert fields(await failure(settled(call))) == exceeded(100)
    pair.service.gate.set()
    await eventually(
        lambda: EpPacketReply.LEASED in actions_sent(pair.server_socket, 0, EpPacketMethod.REPLY)
    )
    await eventually(lambda: pair.server.leases.owned_count == 0)
    assert pair.client.leases.held_count == 0


async def test_loading_a_leased_result_counts(pair: Pair) -> None:
    hold_reads(pair.server)
    call = pair.remote.call_with("make", [64], deadline=0.5)
    await eventually(lambda: pair.client.leases.outstanding_reads > 0)
    assert fields(await failure(settled(call))) == exceeded(500)
    assert pair.client.leases.held_count == pair.client.leases.outstanding_reads == 0
    await eventually(lambda: pair.server.leases.owned_count == 0)
    # The node had answered.
    assert pair.replies(call_id(pair.calls()[-1])) == [EpPacketReply.LEASED]


def call_id(data: bytes) -> int:
    packet = EpPacket()
    packet.parse(data)
    return int(packet.callback_id)


async def test_a_timer_stops_when_the_call_resolves_is_cancelled_or_the_connection_closes(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    timers: list[DeadlineTimer] = []

    def make(*args: Any) -> DeadlineTimer:
        timers.append(DeadlineTimer(*args))
        return timers[-1]

    monkeypatch.setattr(connection_module, "DeadlineTimer", make)
    assert await pair.remote.call_with("add", [1], deadline=60) == 2
    pair.service.gate = asyncio.Event()
    cancelled = pair.remote.call_with("add", [1], deadline=60)
    cancelled.cancel()
    open_call = pair.remote.call_with("add", [1], deadline=60)
    await eventually(lambda: pair.service.calls == 3)
    pair.client.close()
    assert (await failure(settled(open_call))).code == ExceptionCode.HOST_NOT_REACHABLE
    await asyncio.sleep(0)
    assert len(timers) == 3
    assert all(timer._handle is None for timer in timers)


async def test_a_call_that_first_loads_a_handle_sends_what_is_left(pair: Pair) -> None:
    async with started() as source:
        handle = await source.client.invoke_leased(source.instance_id, source.index("make"), 64)
        release = hold_reads(source.server)
        call = pair.remote.call_with("size", [handle], deadline=30)
        await eventually(lambda: source.client.leases.outstanding_reads > 0)
        await asyncio.sleep(0.1)
        assert pair.calls() == []
        release()
        assert await settled(call) == 64
        (sent,) = pair.deadlines()
        assert sent is not None and 20_000 < sent <= 29_901

        # One that passes meanwhile sends nothing.
        other = await source.client.invoke_leased(source.instance_id, source.index("make"), 64)
        release = hold_reads(source.server)
        call = pair.remote.call_with("size", [other], deadline=0.1)
        assert fields(await failure(settled(call))) == exceeded(100)
        release()
        await settled(other.load())
        await asyncio.sleep(0)
        assert len(pair.calls()) == 1
        assert not pair.client._requests


# ---- a node with a call that has a deadline -----------------------------------------------------


async def test_a_deadline_of_0_is_answered_before_the_target_is_looked_up(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[Any] = []
    monkeypatch.setattr(pair.server._hosted, "_permit", lambda *args: asked.append(args))
    id_, reply = pair.ask("add", [1], 0)
    assert fields(await failure(settled(reply))) == exceeded(0)
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]

    for action, target in (
        (EpPacketRequest.INVOKE_FUNCTION, [UInt32(999), UInt16(0)]),
        (EpPacketRequest.STATIC_CALL, [UInt64(999), UInt16(0)]),
    ):
        value = compose_call_request(target, [], deadline=0).value
        id_, reply = pair.client._send_composed_request(action, value)
        assert fields(await failure(settled(reply))) == exceeded(0)
        assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]
        assert asked == []
        value = compose_call_request(target, [], deadline=60_000).value
        _, reply = pair.client._send_composed_request(action, value)
        assert (await failure(settled(reply))).code in (
            ExceptionCode.RESOURCE_NOT_FOUND,
            ExceptionCode.TYPEDEF_NOT_FOUND,
        )
    assert pair.service.calls == 0


@pytest.mark.parametrize("value", [-1, 2**31, "250", True, 250.5])
async def test_a_deadline_that_is_none_is_a_parse_error(pair: Pair, value: Any) -> None:
    request = compose([UInt32(pair.instance_id), UInt16(pair.index("add")), [1], None, value])
    id_, reply = pair.client._send_composed_request(EpPacketRequest.INVOKE_FUNCTION, request)
    assert fields(await failure(settled(reply))) == (
        ErrorType.MANAGEMENT,
        ExceptionCode.PARSE_ERROR,
        LeaseErrors.DEADLINE,
    )
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]
    assert pair.service.calls == 0


async def test_a_call_that_waits_past_its_deadline_for_admission_is_not_run() -> None:
    async with started(server={"maximum_argument_load": 20_000}) as pair:
        pair.service.gate = asyncio.Event()
        first = pair.remote.size(counting(BIG))  # 16 384 bytes
        await eventually(lambda: pair.service.calls == 1)
        id_, second = pair.ask("size", [counting(BIG)], 500)
        third = pair.remote.size(counting((10, 64)))  # 2560 bytes, which fit beside the first
        await eventually(lambda: len(pair.server.leases._admissions) == 2)
        assert fields(await failure(settled(second))) == exceeded(500)
        # It gave up its place, and the next in line is admitted.
        await eventually(lambda: pair.service.calls == 2)
        pair.service.gate.set()
        assert await settled(first) == 64
        assert await settled(third) == 10
        await eventually(lambda: pair.idle)
        assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]
        assert pair.service.calls == 2


async def test_calls_run_in_the_order_they_came_with_a_deadline_or_not(pair: Pair) -> None:
    pair.service.gate = asyncio.Event()
    made = [
        pair.remote.call_with("ordered", [i], deadline=60 if i % 2 else None) for i in range(6)
    ]
    await asyncio.gather(*made)
    assert pair.service.log == [str(i) for i in range(6)]


async def test_a_call_that_loads_past_its_deadline_stops_and_is_not_run(pair: Pair) -> None:
    release = hold_reads(pair.client)
    id_, reply = pair.ask("size", [counting(BIG)], 500)
    await eventually(lambda: pair.server.leases.outstanding_reads > 0)
    assert fields(await failure(settled(reply))) == exceeded(500)
    await eventually(lambda: pair.idle)
    release()
    assert await settled(pair.remote.add(1)) == 2
    assert pair.service.calls == 1
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_call_behind_one_that_blocks_past_its_deadline_is_not_run(pair: Pair) -> None:
    first = pair.remote.block()
    id_, second = pair.ask("add", [1], 100)
    assert fields(await failure(settled(second))) == exceeded(100)
    assert as_tensor(await settled(first)) is not None
    assert pair.service.calls == 1
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_running_function_is_cancelled_and_the_call_answered_once(pair: Pair) -> None:
    pair.service.gate = asyncio.Event()
    id_, reply = pair.ask("add", [1], 300)
    assert fields(await failure(settled(reply))) == exceeded(300)
    await eventually(lambda: pair.service.log == ["cancelled"])
    await eventually(lambda: not pair.server._tasks)
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]
    # A caller that sees its own clock sees the same error.
    call = pair.remote.call_with("add", [1], deadline=0.3)
    assert fields(await failure(settled(call))) == exceeded(300)
    await eventually(lambda: pair.service.log == ["cancelled"] * 2)


async def test_a_function_that_runs_on_keeps_its_arguments_and_its_late_result_is_dropped(
    pair: Pair,
) -> None:
    service = pair.service
    service.gate, service.cleanup = asyncio.Event(), asyncio.Event()
    id_, reply = pair.ask("stubborn", [counting(BIG)], 500)
    assert fields(await failure(settled(reply))) == exceeded(500)
    await eventually(lambda: service.log == ["cancelled"])
    # The call is answered, and the function still uses what it was given.
    await asyncio.sleep(0.05)
    assert pair.server.leases.held_count == 1
    assert pair.server.leases.admitted_argument_load == 16_384
    service.cleanup.set()
    await eventually(lambda: pair.idle and not pair.server._tasks)
    assert service.returned == 1
    assert pair.server.leases.owned_count == 0  # its leasable result took no lease
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_function_that_raises_in_its_cleanup_is_answered_once(pair: Pair) -> None:
    pair.service.gate = asyncio.Event()
    id_, reply = pair.ask("broken_cleanup", [], 300)
    assert fields(await failure(settled(reply))) == exceeded(300)
    await eventually(lambda: pair.service.log == ["cleanup"] and not pair.server._tasks)
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


@pytest.mark.parametrize("name", ["add", "gives_up", "gives_up_at_once"])
async def test_a_function_cancelled_for_another_reason_is_answered_once(
    pair: Pair, name: str
) -> None:
    pair.service.gate = asyncio.Event()
    id_, reply = pair.ask(name, [1] if name == "add" else [], 30_000)
    if name == "add":
        await eventually(lambda: pair.service.task is not None)
        assert pair.service.task is not None
        pair.service.task.cancel()
    error = await failure(settled(reply))
    assert (error.type, error.code) == (ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION)
    await eventually(lambda: not pair.server._tasks)
    assert pair.replies(id_) == [EpPacketReply.EXECUTION_ERROR]
    assert pair.server.is_connected


async def test_the_deadline_stops_a_read_in_flight_and_does_not_end_the_handle(pair: Pair) -> None:
    service = pair.service
    service.cleanup = asyncio.Event()
    release = hold_reads(pair.client)
    id_, reply = pair.ask("reads", [counting(BIG)], 300)
    assert fields(await failure(settled(reply))) == exceeded(300)
    await eventually(lambda: service.read_error is not None)
    assert isinstance(service.read_error, AsyncException)
    assert service.read_error.code == ExceptionCode.TRANSFER_FAILED
    assert pair.server.leases.held_count == 1
    release()
    service.cleanup.set()
    await eventually(lambda: service.returned == 1)
    await eventually(lambda: pair.idle)
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_function_that_runs_past_its_deadline_reads_only_what_it_has_loaded(
    pair: Pair,
) -> None:
    service = pair.service
    service.gate = asyncio.Event()
    other = pair.remote.reads_on(counting(BIG), counting(BIG))
    await eventually(lambda: service.calls == 1)
    _, reply = pair.ask("reads_on", [counting(BIG), counting(BIG)], 500)
    await eventually(lambda: service.calls == 2)
    sent = len(pair.server_socket.sent)
    assert fields(await failure(settled(reply))) == exceeded(500)
    await eventually(lambda: len(service.outcomes) == 1)
    (outcomes,) = service.outcomes
    id_ = outcomes[-1]
    stopped = (
        ExceptionCode.TRANSFER_FAILED,
        f"A read of lease {id_} was stopped: the call has ended.",
    )
    released = (ExceptionCode.TRANSFER_FAILED, f"Lease {id_} was released.")
    assert outcomes[:-1] == [4095, 1, stopped, stopped, released]
    assert reads_sent(pair.server_socket, sent) == 0

    # The handles of another call are not touched.
    service.gate.set()
    assert await settled(other) == 1
    assert service.outcomes[1][:4] == [4095, 1, 1, 4095]
    await eventually(lambda: pair.idle)


async def test_the_result_of_a_function_that_held_the_loop_past_the_deadline_is_dropped(
    pair: Pair,
) -> None:
    id_, reply = pair.ask("block", [], 300)
    assert fields(await failure(settled(reply))) == exceeded(300)
    await eventually(lambda: not pair.server._tasks)
    assert pair.service.calls == 1
    assert pair.server.leases.owned_count == 0
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_call_that_finds_its_own_deadline_passed_ends_by_itself(pair: Pair) -> None:
    async def block() -> None:
        pair.service.task = asyncio.current_task()
        sleeping(0.3)()

    pair.service.work = block
    _, reply = pair.ask("run", [], 100)
    assert fields(await failure(settled(reply))) == exceeded(100)
    await eventually(lambda: not pair.server._tasks)
    task = pair.service.task
    assert task is not None and task.done() and not task.cancelled()


async def test_a_result_just_before_the_deadline_is_the_answer_once(pair: Pair) -> None:
    id_, reply = pair.ask("add", [1], 500)
    assert await settled(reply) == 2
    await asyncio.sleep(0.6)
    assert pair.replies(id_) == [EpPacketReply.COMPLETED]
    assert pair.service.log == []


async def test_an_error_before_the_deadline_is_the_answer(pair: Pair) -> None:
    id_, reply = pair.ask("broken_cleanup", [], 30_000)
    error = await failure(settled(reply))
    assert fields(error) == (
        ErrorType.EXCEPTION,
        ExceptionCode.RUNTIME_EXCEPTION,
        "RuntimeError: The cleanup failed.",
    )
    assert pair.replies(id_) == [EpPacketReply.EXECUTION_ERROR]


async def test_a_connection_that_closes_first_cancels_the_function_once_and_answers_nobody(
    pair: Pair,
) -> None:
    service = pair.service
    service.gate, service.cleanup = asyncio.Event(), asyncio.Event()
    id_, reply = pair.ask("stubborn", [counting(BIG)], 600)
    add_id, add = pair.ask("add", [1], 600)
    await eventually(lambda: service.calls == 2)
    pair.client.close()
    assert (await failure(settled(reply))).code == ExceptionCode.HOST_NOT_REACHABLE
    assert (await failure(settled(add))).code == ExceptionCode.HOST_NOT_REACHABLE
    await eventually(lambda: service.log == ["cancelled"] * 2)
    # Past the deadline: the function that runs on is not told again.
    await asyncio.sleep(0.65)
    assert service.log == ["cancelled"] * 2
    service.cleanup.set()
    await eventually(lambda: service.returned == 1 and not pair.server._tasks)
    assert pair.replies(id_) == pair.replies(add_id) == []
    assert pair.server.leases.owned_count == 0


async def test_a_connection_that_closes_gives_up_the_loads_of_a_call(pair: Pair) -> None:
    hold_reads(pair.client)
    id_, reply = pair.ask("size", [counting(BIG)], 30_000)
    await eventually(lambda: pair.server.leases.outstanding_reads > 0)
    pair.client.close()
    assert (await failure(settled(reply))).code == ExceptionCode.HOST_NOT_REACHABLE
    await eventually(lambda: pair.idle and not pair.server._tasks)
    assert pair.service.calls == 0
    assert pair.replies(id_) == []


# ---- what is due after the deadline -------------------------------------------------------------


def sleeping(seconds: float, then: Callable[..., Any] | None = None) -> Callable[..., Any]:
    """Holds the event loop past a deadline, whose timer is then late."""

    def sleep(*args: Any, **options: Any) -> Any:
        time.sleep(seconds)
        return then(*args, **options) if then is not None else None

    return sleep


def raising(error: Exception) -> Callable[..., Any]:
    def fail(*args: Any, **options: Any) -> Any:
        raise error

    return fail


async def test_a_call_refused_after_its_deadline_is_answered_by_the_deadline(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = hosting_module._refuse(ExceptionCode.INVOKE_DENIED)
    monkeypatch.setattr(pair.server._hosted, "_permit", sleeping(0.3, raising(refusal)))
    id_, reply = pair.ask("add", [1], 100)
    assert fields(await failure(settled(reply))) == exceeded(100)
    await eventually(lambda: not pair.server._tasks)
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_arguments_that_fail_after_the_deadline_are_answered_by_the_deadline(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = raising(QuantizedTensorError("broken"))
    monkeypatch.setattr(hosting_module, "validate_quantized_arguments", sleeping(0.3, broken))
    id_, reply = pair.ask("add", [1], 100)
    assert fields(await failure(settled(reply))) == exceeded(100)
    await eventually(lambda: not pair.server._tasks)
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_call_bound_after_its_deadline_is_not_run(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hosting_module, "validate_quantized_arguments", sleeping(0.3))
    id_, reply = pair.ask("add", [1], 100)
    assert fields(await failure(settled(reply))) == exceeded(100)
    await eventually(lambda: not pair.server._tasks)
    assert pair.service.calls == 0
    assert pair.replies(id_) == [EpPacketReply.PERMISSION_ERROR]


async def test_a_call_admitted_after_its_deadline_reads_nothing(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pair.server._hosted, "_permit", sleeping(0.3))
    sent = len(pair.server_socket.sent)
    _, reply = pair.ask("size", [counting(BIG)], 100)
    assert fields(await failure(settled(reply))) == exceeded(100)
    await eventually(lambda: pair.idle and not pair.server._tasks)
    assert reads_sent(pair.server_socket, sent) == 0
    assert pair.service.calls == 0


async def test_a_result_is_not_taken_back_when_the_deadline_passes_while_it_is_composed(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A result that is leased.
    monkeypatch.setattr(pair.server, "send", sleeping(0.5, pair.server.send))
    id_, reply = pair.ask("make", [64], 300)
    # This request takes no leased reply.
    assert (await failure(settled(reply))).code == ExceptionCode.PARSE_ERROR
    await eventually(lambda: not pair.server._tasks)
    assert pair.replies(id_) == [EpPacketReply.LEASED]
    monkeypatch.undo()

    # One that cannot be composed.
    broken = raising(AsyncException(ErrorType.EXCEPTION, 900, "broken"))
    monkeypatch.setattr(pair.server, "_prepare_leases", sleeping(0.5, broken))
    id_, reply = pair.ask("make", [64], 300)
    assert fields(await failure(settled(reply))) == (ErrorType.EXCEPTION, 900, "broken")
    assert pair.replies(id_) == [EpPacketReply.EXECUTION_ERROR]


async def test_the_timer_of_a_call_that_ended_stops(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[ServedDeadline] = []

    def make(*args: Any) -> ServedDeadline:
        made.append(ServedDeadline(*args))
        return made[-1]

    monkeypatch.setattr(hosting_module, "ServedDeadline", make)
    target = [UInt32(pair.instance_id), UInt16(999)]
    value = compose_call_request(target, [], deadline=60_000).value
    _, reply = pair.client._send_composed_request(EpPacketRequest.INVOKE_FUNCTION, value)
    assert (await failure(settled(reply))).code == ExceptionCode.METHOD_NOT_FOUND
    _, reply = pair.ask("gives_up", [], 60_000)
    await failure(settled(reply))
    pair.service.gate = asyncio.Event()
    _, reply = pair.ask("add", [1], 60_000)
    await eventually(lambda: pair.service.task is not None)
    pair.client.close()
    await failure(settled(reply))
    await eventually(lambda: not pair.server._tasks)
    assert len(made) == 3
    for deadline in made:
        assert deadline._timer is not None and deadline._timer._handle is None
        assert not deadline._callbacks


async def test_a_deadline_of_an_old_session_answers_nothing_in_the_next(pair: Pair) -> None:
    service = pair.service
    service.gate, service.cleanup = asyncio.Event(), asyncio.Event()
    _, reply = pair.ask("stubborn", [counting(BIG)], 600)
    await eventually(lambda: service.calls == 1)
    pair.client.close()
    await failure(settled(reply))
    await eventually(lambda: service.log == ["cancelled"])

    # The same connections, in a new session.
    near, far = MemorySocket.pair()
    pair.server.start_responder_handshake()
    pair.server.assign(far)
    pair.client.start_initiator_handshake("example.test")
    pair.client.assign(near)
    await pair.client.when_ready()
    sent = len(far.sent)
    await asyncio.sleep(0.7)
    assert len(far.sent) == sent
    assert service.log == ["cancelled"]


async def test_a_withdrawn_call_leaves_no_timer_behind() -> None:
    async with started(server={"maximum_argument_load": 20_000}) as pair:
        pair.service.gate = asyncio.Event()
        first = pair.remote.size(counting(BIG))
        await eventually(lambda: pair.service.calls == 1)
        _, second = pair.ask("size", [counting(BIG)], 300)
        await eventually(lambda: len(pair.server.leases._admissions) == 1)
        timer = pair.server.leases._admissions[0].timer
        assert timer is not None
        assert fields(await failure(settled(second))) == exceeded(300)
        await eventually(lambda: not pair.server.leases._admissions)
        assert timer.cancelled()
        pair.service.gate.set()
        assert await settled(first) == 64


async def test_a_call_whose_handle_loads_too_late_is_not_sent_though_its_timer_is_late(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with started() as source:
        handle = await source.client.invoke_leased(source.instance_id, source.index("make"), 64)
        release = hold_reads(source.server)
        monkeypatch.setattr(connection_module, "DeadlineTimer", lambda *args: _NoTimer())
        call = pair.remote.call_with("size", [handle], deadline=0.1)
        await eventually(lambda: source.client.leases.outstanding_reads > 0)
        await asyncio.sleep(0.15)
        release()
        assert fields(await failure(settled(call))) == exceeded(100)
        assert pair.calls() == []


class _NoTimer:
    def stop(self) -> None:
        pass


async def test_what_is_left_of_a_deadline_is_never_more_than_it_was(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100_000.1
    # What a double makes of it.
    milliseconds = next(
        ms for ms in range(30_000, 40_000) if ((now + ms / 1000) - now) * 1000 > ms
    )
    async with started() as source:
        handle = await source.client.invoke_leased(source.instance_id, source.index("make"), 64)
        monkeypatch.setattr(connection_module, "monotonic_now", lambda: now)
        monkeypatch.setattr(connection_module, "DeadlineTimer", lambda *args: _NoTimer())
        call = pair.remote.call_with("size", [handle], deadline=milliseconds / 1000)
        assert await settled(call) == 64
        assert pair.deadlines() == [milliseconds]


# ---- what a call shares with others -------------------------------------------------------------


class Thing(Resource):
    count = Property(t.i32, default=0)
    ping = Event(t.string)


class Peers:
    """A :class:`Pair` whose client hosts a :class:`Thing`, which the functions of the node
    reach over the same connection."""

    def __init__(self, pair: Pair, thing: Thing) -> None:
        self.pair = pair
        self.node = pair.server
        self.service = pair.service
        self.thing = thing
        assert pair.client._hosted is not None
        self.hosted = pair.client._hosted

    def hold(self, action: EpPacketRequest) -> tuple[list[int], Callable[[], None]]:
        """Makes the client keep the requests of ``action`` it gets until the returned function
        is called; and the requests kept."""
        handler = self.hosted._handlers[action]
        gate = asyncio.Event()
        kept: list[int] = []

        async def held(callback_id: int, tdu: Any) -> None:
            kept.append(callback_id)
            await gate.wait()
            await handler(callback_id, tdu)

        self.hosted._handlers[action] = held

        def release() -> None:
            self.hosted._handlers[action] = handler
            gate.set()

        return kept, release

    async def cut(self, work: Callable[[], Awaitable[Any]]) -> None:
        """Runs ``work`` in a function whose deadline passes meanwhile."""
        self.service.work = work
        _, reply = self.pair.ask("run", [], 300)
        assert fields(await failure(settled(reply))) == exceeded(300)

    async def run(self, work: Callable[[], Awaitable[Any]]) -> Any:
        self.service.work = work
        return await settled(self.pair.remote.run())

    def attaches(self) -> int:
        sent = actions_sent(self.pair.server_socket, 0, EpPacketMethod.REQUEST)
        return sent.count(EpPacketRequest.ATTACH_RESOURCE)

    async def get(self) -> Any:
        return await self.node.get("sys/thing")

    async def follows(self) -> bool:
        """Whether the node's proxy is told of a change."""
        proxy = await self.get()
        self.thing.count += 1
        await eventually(lambda: proxy.count == self.thing.count)
        return True


@pytest.fixture
async def peers() -> AsyncIterator[Peers]:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    thing = await warehouse.put("sys/thing", Thing())
    await warehouse.open()
    async with started(client={"warehouse": warehouse}) as pair:
        yield Peers(pair, thing)
    await warehouse.close()


@pytest.mark.parametrize("action", ["ATTACH_RESOURCE", "TYPEDEF_BY_ID"])
@pytest.mark.parametrize("way", ["argument", "function"])
async def test_a_deadline_cuts_an_attach_for_its_own_call_only(
    peers: Peers, action: str, way: str
) -> None:
    kept, release = peers.hold(EpPacketRequest[action])
    if way == "argument":  # attached while the arguments are bound
        _, cut = peers.pair.ask("use", [peers.thing], 300)
    else:
        peers.service.work = peers.get
        _, cut = peers.pair.ask("run", [], 300)
    await eventually(lambda: len(kept) == 1)
    other = asyncio.ensure_future(peers.pair.remote.use(peers.thing))
    assert fields(await failure(settled(cut))) == exceeded(300)
    release()
    assert await settled(other) == 0
    assert await settled(peers.pair.remote.use(peers.thing)) == 0
    assert peers.attaches() == 1
    assert await peers.follows()
    assert not peers.node._attaching and not peers.node._needed


async def test_an_attach_whose_only_caller_was_cut_is_finished(peers: Peers) -> None:
    _, release = peers.hold(EpPacketRequest.TYPEDEF_BY_ID)
    await peers.cut(peers.get)
    release()
    await eventually(lambda: len(peers.node._attached) == 1)
    assert await peers.follows()
    assert peers.attaches() == 1


async def test_an_attach_that_fails_without_its_caller_says_nothing(peers: Peers) -> None:
    kept, release = peers.hold(EpPacketRequest.ATTACH_RESOURCE)
    await peers.cut(lambda: peers.node.attach(999))
    assert len(kept) == 1
    release()
    await eventually(lambda: not peers.node._attaching)
    gc.collect()  # a failure nobody took is logged here
    assert (await failure(settled(peers.node.attach(999)))).code == (
        ExceptionCode.RESOURCE_NOT_FOUND
    )


async def test_a_connection_that_closes_ends_an_attach_for_everyone(peers: Peers) -> None:
    kept, _ = peers.hold(EpPacketRequest.TYPEDEF_BY_ID)
    attach = [asyncio.ensure_future(peers.get()) for _ in range(2)]
    await eventually(lambda: len(kept) == 1)
    # An attach that has not begun, too.
    attach.append(asyncio.ensure_future(peers.node.attach(999)))
    await asyncio.sleep(0)
    peers.pair.client.close()
    for waiting in attach:
        assert (await failure(settled(waiting))).code == ExceptionCode.HOST_NOT_REACHABLE
    await eventually(lambda: not peers.node._tasks)
    assert not peers.node._attaching and not peers.node._needed
    gc.collect()


@pytest.mark.parametrize("member", ["on_event", "off_event"])
async def test_a_deadline_does_not_cut_a_subscription_halfway(
    peers: Peers, member: str
) -> None:
    proxy = await peers.get()
    heard: list[str] = []
    cut: list[str] = []
    subscribed = peers.hosted._events.setdefault(peers.thing.instance.id, set())
    if member == "off_event":
        await proxy.on_event("ping", cut.append)
        kept, release = peers.hold(EpPacketRequest.UNSUBSCRIBE)
    else:
        kept, release = peers.hold(EpPacketRequest.SUBSCRIBE)
    await peers.cut(lambda: getattr(proxy, member)("ping", cut.append))
    assert len(kept) == 1
    release()
    # Nobody listens, so the peer pushes nothing.
    await eventually(lambda: not peers.node._tasks)
    assert not subscribed and not proxy._subscribed
    await peers.run(lambda: proxy.on_event("ping", heard.append))
    peers.thing.ping.emit("hello")
    await eventually(lambda: heard == ["hello"])
    assert cut == []


async def test_a_deadline_does_not_cut_a_detach_halfway(peers: Peers) -> None:
    proxy = await peers.get()
    _, release = peers.hold(EpPacketRequest.DETACH_RESOURCE)
    await peers.cut(lambda: peers.node.detach(proxy.instance_id))
    release()
    await eventually(lambda: not peers.node._attached)
    assert await peers.get() is not proxy
    assert await peers.follows()


async def test_a_subscribe_that_is_cut_leaves_the_notification_it_waits_for(
    peers: Peers,
) -> None:
    proxy = await peers.get()
    gate = asyncio.Event()
    applying = peers.node._notifications = peers.node._spawn(gate.wait())
    await peers.cut(lambda: peers.node.subscribe(proxy.instance_id, 0))
    await asyncio.sleep(0)
    assert not applying.done()
    gate.set()
    await applying


async def test_a_call_that_shares_work_with_one_that_is_cut_is_answered(pair: Pair) -> None:
    work = asyncio.ensure_future(asyncio.sleep(30))
    pair.service.work = lambda: work
    _, cut = pair.ask("run", [], 300)
    other = pair.remote.run()
    id_, timed = pair.ask("run", [], 30_000)
    assert fields(await failure(settled(cut))) == exceeded(300)
    for reply in (other, timed):
        assert fields(await failure(settled(reply))) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            "CancelledError: The function was cancelled.",
        )
    await eventually(lambda: not pair.server._tasks)
    assert pair.replies(id_) == [EpPacketReply.EXECUTION_ERROR]


async def test_a_request_that_is_cancelled_is_answered_while_the_connection_lives(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cancelled(callback_id: int, tdu: Any) -> None:
        raise asyncio.CancelledError

    assert pair.server._hosted is not None
    monkeypatch.setitem(
        pair.server._hosted._handlers, EpPacketRequest.TYPEDEF_BY_RESOURCE_ID, cancelled
    )
    reply = pair.client.fetch_typedef_by_resource_id(pair.instance_id)
    assert fields(await failure(settled(reply))) == (
        ErrorType.EXCEPTION,
        ExceptionCode.RUNTIME_EXCEPTION,
        "CancelledError: The request was cancelled.",
    )


@pytest.mark.parametrize(
    "make",
    [
        lambda: hosting_module._refuse(ExceptionCode.INVOKE_DENIED),
        lambda: AsyncException(ErrorType.MANAGEMENT, 900, "no"),
        lambda: TensorDeclarationError("no"),
        lambda: ParserLimitError("no"),
        lambda: ParserError("no"),
        lambda: ValueError("no"),
    ],
)
async def test_a_failed_request_is_let_go_at_once(
    pair: Pair,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    make: Callable[[], Exception],
) -> None:
    class Arguments(list[Any]):
        pass

    alive: list[weakref.ref[Any]] = []

    def permit(*_: Any) -> None:
        raise make()

    assert pair.server._hosted is not None
    read = pair.server._hosted._call_value

    def call_value(*args: Any) -> Any:
        call = read(*args)
        call.arguments = Arguments(call.arguments)
        alive.append(weakref.ref(call.arguments))
        return call

    monkeypatch.setattr(pair.server._hosted, "_permit", permit)
    monkeypatch.setattr(pair.server._hosted, "_call_value", call_value)
    # A log record keeps what it logs.
    monkeypatch.setattr(hosting_module.logger, "error", lambda *args, **options: None)
    gc.collect()
    gc.disable()
    try:
        _, reply = pair.ask("add", [1], 30_000)
        await failure(settled(reply))
        await eventually(lambda: not pair.server._tasks)
        await asyncio.sleep(0)
        assert len(alive) == 1 and alive[0]() is None
    finally:
        gc.enable()
