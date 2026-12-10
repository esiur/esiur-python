"""Batching the calls to a model (esiur-dotnet ``docs/serving.md``, "The batcher").

A function keeps its ordinary declaration; its body hands its input to a :class:`Batcher` and
waits for its own result::

    class Model(Resource):
        def __init__(self, session) -> None:
            self.batcher = Batcher.for_tensors(session.run, maximum_batch_size=32)

        @function(t.tensor(t.f32, (None, 1000)), [t.tensor(t.f32, (None, 3, 224, 224))])
        async def classify(self, images):
            return await self.batcher.run(images)

Calls wait in one queue, bounded by ``queue_limit``, and run together, at most
``maximum_batch_size`` rows at a time and ``concurrency`` batches at once. A plain model runs on
a thread of the batcher's own pool, so the event loop keeps serving; an ``async`` one runs on the
event loop. A refusal is an Execution error with code ``BUSY`` (52).
"""

from __future__ import annotations

import asyncio
import contextvars
import enum
import inspect
import itertools
import math
from collections import deque
from collections.abc import Awaitable, Callable, Hashable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generic, TypeVar, cast

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data.tensor import tensor_descriptor

from . import tensor_batch
from .clock import Clock, LoopClock, Timer
from .status import ServingStatus

TInput = TypeVar("TInput")
TResult = TypeVar("TResult")

#: The message of a call refused because the batcher is closing.
STOPPING = "The service is stopping."

#: Completed calls the latencies of the status are taken over.
LATENCY_WINDOW = 1024
#: Batches the mean batch size of the status is taken over.
BATCH_SIZE_WINDOW = 128


def queue_full(limit: int) -> str:
    """The message of a call refused because the queue holds its ``limit`` of calls."""
    return f"The queue is full: {limit} calls are waiting."


def busy(message: str) -> AsyncException:
    """The error of a refused call: Execution, ``BUSY`` (52)."""
    return AsyncException(ErrorType.EXCEPTION, ExceptionCode.BUSY, message)


class Priority(enum.IntEnum):
    """How soon a call runs. A waiting call of a higher priority always goes first."""

    LOW = 0
    NORMAL = 1
    HIGH = 2


class _Batch:
    __slots__ = ("cancelled", "done", "entries", "live", "rows", "task")

    def __init__(self, entries: list[_Entry]) -> None:
        self.entries = entries
        self.rows = sum(entry.size for entry in entries)
        #: Calls of the batch that have not ended.
        self.live = len(entries)
        #: Whether every call of the batch ended, or the batcher's close cancelled it.
        self.cancelled = False
        self.done = False
        self.task: asyncio.Task[None] | None = None


class _Entry:
    __slots__ = (
        "batch",
        "ended",
        "entered_at",
        "future",
        "input",
        "key",
        "order",
        "priority",
        "settled",
        "size",
    )

    def __init__(
        self,
        value: Any,
        priority: Priority,
        size: int,
        key: Hashable,
        order: int,
        entered_at: float,
        future: asyncio.Future[Any],
    ) -> None:
        self.input = value
        self.priority = priority
        self.size = size
        self.key = key
        self.order = order
        self.entered_at = entered_at
        self.future = future
        self.batch: _Batch | None = None
        #: The call ended before its result: its task was cancelled.
        self.ended = False
        #: The call got its result or its error.
        self.settled = False


#: The batch the running model serves.
_CURRENT_BATCH: contextvars.ContextVar[_Batch | None] = contextvars.ContextVar(
    "esiur_serving_batch", default=None
)


def batch_cancelled() -> bool:
    """Whether the batch the running model serves was cancelled: every one of its calls has
    ended, or the batcher's close gave up on it. A plain model, which runs on a thread that
    cannot be stopped from outside, asks between its steps and may stop early; what it returns
    then is dropped. False outside a model a batcher runs."""
    batch = _CURRENT_BATCH.get()
    return batch is not None and batch.cancelled


def _is_coroutine_callable(model: Any) -> bool:
    if inspect.iscoroutinefunction(model):
        return True
    call = getattr(model, "__call__", None)  # noqa: B004 - an object with an async __call__
    return call is not None and inspect.iscoroutinefunction(call)


def _percentile(ordered: list[float], percent: float) -> float:
    """The nearest-rank percentile of values in ascending order."""
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return ordered[rank - 1]


class Batcher(Generic[TInput, TResult]):
    """Runs the calls to ``model`` in batches. ``model`` takes a list of inputs and returns a
    list of results, in order and of the same length.

    Options:

    * ``maximum_batch_size`` (32): rows in one batch. A single call with more rows runs alone.
    * ``maximum_delay`` (0): seconds a free model waits for a batch to fill, counted from the
      oldest waiting call. With 0 a batch starts as soon as the model is free.
    * ``queue_limit`` (256): calls that may wait. Those in a running batch are not counted.
    * ``concurrency`` (1): batches that may run at once, and the threads of the pool a plain
      model runs on.
    * ``size`` (1 per call): how many rows an input counts for.
    * ``key`` (none): inputs run together only if their keys are equal.
    * ``status_interval`` (0.5): the least seconds between two changes of :attr:`status`.
    * ``is_async``: whether ``model`` is to be awaited on the event loop. By default an ``async``
      function or method, or an object with an ``async`` ``__call__``, is; anything else runs on
      the pool.
    * ``clock``: the time the batcher keeps (:class:`~esiur.serving.LoopClock` by default; tests
      give a :class:`~esiur.serving.ManualClock`).

    A batcher belongs to the event loop of its first call.
    """

    def __init__(
        self,
        model: Callable[[list[TInput]], Sequence[TResult] | Awaitable[Sequence[TResult]]],
        *,
        maximum_batch_size: int = 32,
        maximum_delay: float = 0.0,
        queue_limit: int = 256,
        concurrency: int = 1,
        size: Callable[[TInput], int] | None = None,
        key: Callable[[TInput], Hashable] | None = None,
        status_interval: float = 0.5,
        is_async: bool | None = None,
        clock: Clock | None = None,
    ) -> None:
        _whole("maximum_batch_size", maximum_batch_size, 1)
        _whole("queue_limit", queue_limit, 1)
        _whole("concurrency", concurrency, 1)
        if not maximum_delay >= 0:
            raise ValueError("maximum_delay is a number of seconds, 0 or more.")
        if not status_interval > 0:
            raise ValueError("status_interval is a number of seconds above 0.")
        self._model = model
        self._is_async = _is_coroutine_callable(model) if is_async is None else bool(is_async)
        self._maximum_batch_size = maximum_batch_size
        self._maximum_delay = float(maximum_delay)
        self._queue_limit = queue_limit
        self._concurrency = concurrency
        self._size = size
        self._key = key
        #: Called once with each input as it enters (for_tensors: whether it is a tensor with
        #: a dimension to join along); what it raises fails that call.
        self._check: Callable[[Any], Any] | None = None
        self._status_interval = float(status_interval)
        self._clock: Clock = clock if clock is not None else LoopClock()

        #: Waiting calls by their order of entry.
        self._waiting: dict[int, _Entry] = {}
        self._order = itertools.count()
        self._running: set[_Batch] = set()
        self._running_calls = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._dispatch_set = False
        self._delay_timer: Timer | None = None

        self._completed = 0
        self._failed = 0
        self._refused = 0
        self._cancelled = 0
        self._latencies: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self._batch_rows: deque[int] = deque(maxlen=BATCH_SIZE_WINDOW)
        self._status = ServingStatus()
        self._status.queue_limit = queue_limit
        self._status_timer: Timer | None = None
        self._published_at: float | None = None

        self._closing = False
        self._closed = False
        self._close_timer: Timer | None = None
        self._close_done: asyncio.Event | None = None

    # ---- the two forms --------------------------------------------------------------------

    @classmethod
    def for_tensors(
        cls,
        model: Callable[[Any], Any],
        *,
        size: Callable[[Any], int] | None = None,
        key: Callable[[Any], Hashable] | None = None,
        is_async: bool | None = None,
        **options: Any,
    ) -> Batcher[Any, Any]:
        """A batcher whose inputs are tensors (:class:`~esiur.data.Tensor` or ``ndarray``): it
        joins them along dimension 0 (:func:`~esiur.serving.tensor_batch.join`), calls ``model``
        once with the joined tensor, and cuts the result at the same rows
        (:func:`~esiur.serving.tensor_batch.split`). A batch of one call is passed to the model
        and its result returned as they are, without a copy. An input counts for its rows unless
        ``size`` says otherwise, and inputs run together when their element types and their
        sizes after the first are equal, and, given ``key``, their keys too. A tensor with no
        dimension to join along fails its call and no other. The other options are those of
        :class:`Batcher`."""
        asynchronous = _is_coroutine_callable(model) if is_async is None else bool(is_async)
        if asynchronous:

            async def run_async(inputs: list[Any]) -> list[Any]:
                rows = [tensor_batch.rows_of(value) for value in inputs]
                return _cut(await model(_joined(inputs)), rows)

            batched: Callable[[list[Any]], Any] = run_async
        else:

            def run(inputs: list[Any]) -> list[Any]:
                rows = [tensor_batch.rows_of(value) for value in inputs]
                return _cut(model(_joined(inputs)), rows)

            batched = run
        if key is None:
            combined: Callable[[Any], Hashable] = _tensor_key
        else:
            given = key

            def combined(value: Any) -> Hashable:
                return (_tensor_key(value), given(value))

        batcher: Batcher[Any, Any] = cls(
            batched,
            size=size if size is not None else tensor_batch.rows_of,
            key=combined,
            is_async=asynchronous,
            **options,
        )
        batcher._check = tensor_batch.describe
        return batcher

    # ---- what a function calls ------------------------------------------------------------

    @property
    def status(self) -> ServingStatus:
        """The load of this batcher, as a resource a peer may attach to once it is put in the
        warehouse."""
        return self._status

    @property
    def queue_depth(self) -> int:
        """Calls waiting now (:attr:`status` shows it at most every ``status_interval``)."""
        return len(self._waiting)

    @property
    def running(self) -> int:
        """Calls in the batches running now."""
        return self._running_calls

    async def run(self, input: TInput, priority: Priority = Priority.NORMAL) -> TResult:
        """Run ``input`` in a batch and give its own result. A call that is refused fails with
        ``BUSY``; one whose batch fails, with the error of the batch. Cancelling the task that
        awaits it (its deadline, its caller's cancel or its closed connection, in a served call)
        takes it out of the queue, or drops its result, and never cuts its batch short.

        A call whose task is already being cancelled as it enters counts as cancelled. One whose
        input fails ``size``, ``key`` or, for tensors, the check of the input fails alone and is
        counted nowhere. Then a closing batcher refuses it."""
        rank = Priority(priority)
        loop = self._bind()
        if _being_cancelled():
            self._cancelled += 1
            self._changed()
            raise asyncio.CancelledError
        if self._check is not None:
            self._check(input)
        size = 1 if self._size is None else self._size(input)
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(f"The size of an input is a whole number of rows; received {size!r}.")
        if size < 0:
            raise ValueError(f"The size of an input cannot be negative: {size}.")
        key: Hashable = None if self._key is None else self._key(input)
        hash(key)
        if self._closing:
            self._refuse()
            raise busy(STOPPING)
        self._purge()
        if len(self._waiting) >= self._queue_limit:
            victim = self._victim(rank)
            if victim is None:
                self._refuse()
                raise busy(queue_full(self._queue_limit))
            # The newest waiting call of the lowest priority gives its place
            # (docs/serving.md, "Decisions for the owner", 4).
            del self._waiting[victim.order]
            victim.settled = True
            victim.future.set_exception(busy(queue_full(self._queue_limit)))
            self._refuse()
        entry = _Entry(
            input, rank, size, key, next(self._order), self._clock.now(), loop.create_future()
        )
        self._waiting[entry.order] = entry
        self._schedule()
        self._changed()
        try:
            return cast(TResult, await entry.future)
        except asyncio.CancelledError:
            self._end(entry)
            raise

    async def close(self, timeout: float | None = None) -> None:
        """Refuse new calls with ``BUSY`` ("The service is stopping.") and let the calls waiting
        and running finish; after ``timeout`` seconds (none: no limit) the ones left fail with
        that error, and the running batches are cancelled. Returns once no call is left. Stops
        the status, which keeps its last values. A negative ``timeout`` raises ``ValueError``."""
        if timeout is not None and not timeout >= 0:
            raise ValueError("The time limit cannot be negative.")
        if self._close_done is None:
            self._close_done = asyncio.Event()
        if not self._closing:
            self._closing = True
            if timeout is not None:
                self._close_timer = self._clock.call_later(timeout, self._give_up)
            self._check_closed()
        await self._close_done.wait()

    # ---- the queue ------------------------------------------------------------------------

    def _bind(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("A batcher belongs to the event loop of its first call.")
        return loop

    def _victim(self, priority: Priority) -> _Entry | None:
        """The newest waiting call of the lowest priority, when that is below ``priority``."""
        lowest = min(entry.priority for entry in self._waiting.values())
        if lowest >= priority:
            return None
        for entry in reversed(self._waiting.values()):
            if entry.priority == lowest:
                return entry
        return None  # pragma: no cover - the lowest is there

    def _purge(self) -> None:
        """Take out of the queue the calls whose task was cancelled, before their task ran."""
        gone = [entry for entry in self._waiting.values() if entry.future.cancelled()]
        for entry in gone:
            self._end(entry)

    def _end(self, entry: _Entry) -> None:
        """The task of a call was cancelled: it leaves the queue, or its result will be
        dropped; when it was the last call of its batch to end, the batch is cancelled."""
        if entry.ended or entry.settled:
            return
        entry.ended = True
        self._cancelled += 1
        batch = entry.batch
        if batch is None:
            self._waiting.pop(entry.order, None)
        else:
            batch.live -= 1
            if batch.live == 0:
                self._cancel_batch(batch)
        self._changed()
        self._check_closed()

    def _refuse(self) -> None:
        self._refused += 1
        self._changed()

    # ---- forming batches ------------------------------------------------------------------

    def _schedule(self) -> None:
        """Look for a batch to start at the next turn of the event loop, so the calls that
        arrive in one turn can run together."""
        if self._dispatch_set or self._closed or self._loop is None:
            return
        self._dispatch_set = True
        self._loop.call_soon(self._dispatch, context=contextvars.Context())

    def _dispatch(self) -> None:
        self._dispatch_set = False
        if self._closed:
            return
        self._purge()
        while len(self._running) < self._concurrency and self._waiting:
            entries = self._form()
            if entries is None:
                break
            self._start(entries)
        self._arm_delay()
        self._check_closed()

    def _form(self) -> list[_Entry] | None:
        """The calls of the next batch (docs/serving.md, "Forming a batch"), taken out of the
        queue; ``None`` when no key is ready."""
        now = self._clock.now()
        # Per key: its rows, its oldest call, and its first call (the oldest of the highest
        # priority). The queue is in the order of entry.
        groups: dict[Hashable, list[Any]] = {}
        for entry in self._waiting.values():
            group = groups.get(entry.key)
            if group is None:
                groups[entry.key] = [entry.size, entry.entered_at, entry]
            else:
                group[0] += entry.size
                if entry.priority > group[2].priority:
                    group[2] = entry
        ready = [
            group[2]
            for group in groups.values()
            if group[0] >= self._maximum_batch_size or now - group[1] >= self._maximum_delay
        ]
        if not ready:
            return None
        first = min(ready, key=lambda entry: (-entry.priority, entry.order))
        candidates = sorted(
            (e for e in self._waiting.values() if e.key == first.key and e is not first),
            key=lambda entry: (-entry.priority, entry.order),
        )
        chosen = [first]
        rows = first.size
        for entry in candidates:
            if rows + entry.size <= self._maximum_batch_size:
                chosen.append(entry)
                rows += entry.size
        for entry in chosen:
            del self._waiting[entry.order]
        return chosen

    def _arm_delay(self) -> None:
        """Set the timer of the oldest waiting call's delay, when a batch could start then."""
        if self._delay_timer is not None:
            self._delay_timer.cancel()
            self._delay_timer = None
        if not self._waiting or len(self._running) >= self._concurrency:
            return
        oldest = next(iter(self._waiting.values()))
        left = oldest.entered_at + self._maximum_delay - self._clock.now()
        self._delay_timer = self._clock.call_later(max(0.0, left), self._delay_passed)

    def _delay_passed(self) -> None:
        self._delay_timer = None
        self._schedule()

    # ---- running batches ------------------------------------------------------------------

    def _start(self, entries: list[_Entry]) -> None:
        batch = _Batch(entries)
        for entry in entries:
            entry.batch = batch
        self._running.add(batch)
        self._running_calls += len(entries)
        self._batch_rows.append(batch.rows)
        assert self._loop is not None
        batch.task = self._loop.create_task(self._run_batch(batch))
        self._changed()

    def _cancel_batch(self, batch: _Batch) -> None:
        """Signal the cancellation of a batch: :func:`batch_cancelled` turns true, and the task
        of an ``async`` model is cancelled."""
        if batch.cancelled or batch.done:
            return
        batch.cancelled = True
        if self._is_async and batch.task is not None:
            batch.task.cancel()

    def _run_plain(self, batch: _Batch, inputs: list[TInput]) -> Any:
        token = _CURRENT_BATCH.set(batch)
        try:
            return self._model(inputs)
        finally:
            _CURRENT_BATCH.reset(token)

    async def _run_batch(self, batch: _Batch) -> None:
        inputs = [entry.input for entry in batch.entries]
        try:
            if self._is_async:
                _CURRENT_BATCH.set(batch)
                results: Any = await cast(Awaitable[Any], self._model(inputs))
            else:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=self._concurrency, thread_name_prefix="esiur-serving"
                    )
                assert self._loop is not None
                results = await self._loop.run_in_executor(
                    self._pool, self._run_plain, batch, inputs
                )
            outcome = _results(results, len(inputs))
        except asyncio.CancelledError:
            # Every call ended, or the close gave up on the batch: nobody waits for it.
            if self._closing:
                self._fail(batch, busy(STOPPING), refusal=True)
            else:
                self._fail(batch, _abandoned())
        except Exception as error:  # noqa: BLE001 - every call of the batch fails with it
            self._fail(batch, error)
        else:
            now = self._clock.now()
            for entry, result in zip(batch.entries, outcome, strict=True):
                if entry.ended or entry.settled or entry.future.done():
                    continue
                entry.settled = True
                entry.future.set_result(result)
                self._completed += 1
                self._latencies.append((now - entry.entered_at) * 1000)
        finally:
            batch.done = True
            self._running.discard(batch)
            self._running_calls -= len(batch.entries)
            self._changed()
            self._schedule()
            self._check_closed()

    def _fail(self, batch: _Batch, error: BaseException, refusal: bool = False) -> None:
        """Fail the live calls of a batch with ``error``: counted as refused when the batcher
        refuses them as it stops, otherwise as failed, whatever the error."""
        for entry in batch.entries:
            if entry.ended or entry.settled or entry.future.done():
                continue
            entry.settled = True
            entry.future.set_exception(error)
            if refusal:
                self._refused += 1
            else:
                self._failed += 1

    # ---- closing --------------------------------------------------------------------------

    def _give_up(self) -> None:
        """The time limit of the close passed: what is left fails with ``BUSY``."""
        self._close_timer = None
        if self._closed:
            return
        error = busy(STOPPING)
        for entry in list(self._waiting.values()):
            del self._waiting[entry.order]
            if entry.future.done():
                continue
            entry.settled = True
            entry.future.set_exception(error)
            self._refused += 1
        for batch in list(self._running):
            self._fail(batch, error, refusal=True)
            self._cancel_batch(batch)
        self._finish_close()

    def _check_closed(self) -> None:
        if self._closing and not self._closed and not self._waiting and not self._running:
            self._finish_close()

    def _finish_close(self) -> None:
        self._closed = True
        for timer in (self._delay_timer, self._close_timer, self._status_timer):
            if timer is not None:
                timer.cancel()
        self._delay_timer = self._close_timer = self._status_timer = None
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        if self._close_done is not None:
            self._close_done.set()

    # ---- the status -----------------------------------------------------------------------

    def _changed(self) -> None:
        """Something the status shows changed: it is set when ``status_interval`` has passed
        since it was last set, or at once."""
        if self._status_timer is not None or self._closed:
            return
        now = self._clock.now()
        left = 0.0
        if self._published_at is not None:
            left = max(0.0, self._published_at + self._status_interval - now)
        self._status_timer = self._clock.call_later(left, self._publish)

    def _publish(self) -> None:
        self._status_timer = None
        if self._closed:
            return
        self._published_at = self._clock.now()
        status = self._status
        latencies = sorted(self._latencies)
        values: dict[str, Any] = {
            "queue_depth": len(self._waiting),
            "running": self._running_calls,
            "completed": self._completed,
            "failed": self._failed,
            "refused": self._refused,
            "cancelled": self._cancelled,
            "latency_p50": _percentile(latencies, 50) if latencies else 0.0,
            "latency_p95": _percentile(latencies, 95) if latencies else 0.0,
            "latency_p99": _percentile(latencies, 99) if latencies else 0.0,
            "batch_size": (
                sum(self._batch_rows) / len(self._batch_rows) if self._batch_rows else 0.0
            ),
        }
        for name, value in values.items():
            if getattr(status, name) != value:
                setattr(status, name, value)


def _whole(name: str, value: Any, least: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name} is a whole number, {least} or more.")


def _abandoned() -> Exception:
    return RuntimeError("The batch was cancelled.")


def _being_cancelled() -> bool:
    """Whether the task that calls is being cancelled (Python 3.11 and later can tell)."""
    task = asyncio.current_task()
    cancelling = getattr(task, "cancelling", None)
    return cancelling is not None and cancelling() > 0


def _results(results: Any, calls: int) -> list[Any]:
    """The results of a batch, one per call, or why they are not."""
    if inspect.isawaitable(results):
        close = getattr(results, "close", None)
        if close is not None:
            close()
        raise TypeError("The model returned an awaitable; a batcher given is_async=True awaits it.")
    if results is None:
        raise RuntimeError(f"The model returned no results; {calls} were expected.")
    if not isinstance(results, list | tuple):
        raise TypeError(
            f"The model returned {type(results).__name__}; a list of {calls} results was "
            "expected."
        )
    if len(results) != calls:
        raise RuntimeError(f"The model returned {len(results)} results; {calls} were expected.")
    return list(results)


def _joined(inputs: list[Any]) -> Any:
    """The input of a model for tensors: one call's tensor as it is, or the tensors joined."""
    return inputs[0] if len(inputs) == 1 else tensor_batch.join(inputs)


def _cut(result: Any, rows: list[int]) -> list[Any]:
    """The result of a model for tensors, cut at the rows of the calls; for one call, the
    result as it is."""
    total = sum(rows)
    if result is None:
        raise RuntimeError(f"The model returned no tensor; {total} rows were expected.")
    descriptor = tensor_descriptor(result)
    if descriptor is None:
        raise RuntimeError(
            f"The model returned {type(result).__name__}; a tensor of {total} rows was expected."
        )
    sizes = descriptor.sizes or ()
    if not sizes:
        raise RuntimeError(f"The model returned a tensor of rank 0; {total} rows were expected.")
    if sizes[0] != total:
        raise RuntimeError(f"The model returned {sizes[0]} rows; {total} were expected.")
    return [result] if len(rows) == 1 else tensor_batch.split(result, rows)


def _tensor_key(value: Any) -> Hashable:
    """Tensors run together when their element types and sizes after the first are equal."""
    descriptor = tensor_batch.describe(value)
    return (descriptor.element, tuple(descriptor.sizes or ())[1:])


__all__ = ["STOPPING", "Batcher", "Priority", "batch_cancelled", "busy", "queue_full"]
