"""The batcher of ``esiur.serving`` (esiur-dotnet ``docs/serving.md``, "Tests"), with a clock the
tests move themselves. The calls through real connections are in ``test_serving_net.py``."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Hashable
from typing import Any

import numpy
import pytest
from test_tensor_calls import eventually, failure

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import RaggedTensor, Tensor, TruIdentifier, t
from esiur.data.tru import TENSOR_ELEMENTS
from esiur.serving import (
    STOPPING,
    Batcher,
    LoopClock,
    ManualClock,
    Priority,
    ServingStatus,
    batch_cancelled,
    busy,
    queue_full,
    tensor_batch,
)

BUSY = ExceptionCode.BUSY


async def turns(count: int = 10) -> None:
    """Let the event loop run what is ready."""
    for _ in range(count):
        await asyncio.sleep(0)


def refusal(message: str) -> tuple[ErrorType, int, str]:
    return ErrorType.EXCEPTION, BUSY, message


def fields(error: AsyncException) -> tuple[ErrorType, int, str]:
    return error.type, error.code, error.message


class Model:
    """An ``async`` model whose inputs are ``(name, rows)``: it gives each name back in capitals,
    and records its batches. With :attr:`gate` set it waits for it."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []
        self.gate: asyncio.Event | None = None
        self.cancelled: list[list[str]] = []

    async def __call__(self, inputs: list[tuple[str, int]]) -> list[str]:
        names = [name for name, _ in inputs]
        self.batches.append(names)
        if self.gate is not None:
            try:
                await self.gate.wait()
            except asyncio.CancelledError:
                self.cancelled.append(names)
                raise
        return [name.upper() for name in names]

    def hold(self) -> None:
        self.gate = asyncio.Event()

    def release(self) -> None:
        assert self.gate is not None
        self.gate.set()
        self.gate = None


def rows(value: tuple[str, int]) -> int:
    return value[1]


def batcher(
    model: Callable[..., Any] | None = None, clock: ManualClock | None = None, **options: Any
) -> Batcher[Any, Any]:
    options.setdefault("size", rows)
    return Batcher(model or Model(), clock=clock or ManualClock(), **options)


def call(batcher: Batcher[Any, Any], name: str, size: int = 1, **options: Any) -> asyncio.Task[Any]:
    return asyncio.ensure_future(batcher.run((name, size), **options))


# ---- forming batches ----------------------------------------------------------------------------


async def test_a_batch_starts_at_once_when_the_delay_is_0() -> None:
    model = Model()
    serving = batcher(model)
    assert await serving.run(("a", 1)) == "A"
    assert model.batches == [["a"]]
    # Calls that arrive in one turn of the event loop run together.
    a, b = call(serving, "b"), call(serving, "c")
    assert await asyncio.gather(a, b) == ["B", "C"]
    assert model.batches == [["a"], ["b", "c"]]


async def test_calls_gather_while_the_model_runs() -> None:
    model = Model()
    serving = batcher(model, maximum_batch_size=3)
    model.hold()
    first = call(serving, "a")
    await turns()
    assert model.batches == [["a"]]
    waiting = [call(serving, name) for name in "bcde"]
    await turns()
    assert model.batches == [["a"]]  # one batch at a time
    model.release()
    assert await asyncio.gather(first, *waiting) == ["A", "B", "C", "D", "E"]
    assert model.batches == [["a"], ["b", "c", "d"], ["e"]]


async def test_a_batch_starts_at_the_size_or_at_the_delay() -> None:
    clock = ManualClock()
    model = Model()
    serving = batcher(model, clock=clock, maximum_batch_size=4, maximum_delay=0.5)
    calls = [call(serving, name) for name in "abc"]
    await turns()
    assert model.batches == []
    clock.advance(0.25)
    await turns()
    assert model.batches == []
    clock.advance(0.25)  # the oldest has waited the delay
    await turns()
    assert model.batches == [["a", "b", "c"]]
    assert await asyncio.gather(*calls) == ["A", "B", "C"]

    # The size: four rows start a batch at once.
    calls = [call(serving, "d", 2), call(serving, "e", 1)]
    await turns()
    assert model.batches == [["a", "b", "c"]]
    calls.append(call(serving, "f", 1))
    await turns()
    assert model.batches[-1] == ["d", "e", "f"]
    await asyncio.gather(*calls)

    # The delay is counted from the oldest waiting call.
    early = call(serving, "g")
    await turns()
    clock.advance(0.375)
    late = call(serving, "h")
    await turns()
    clock.advance(0.125)
    await turns()
    assert model.batches[-1] == ["g", "h"]
    await asyncio.gather(early, late)


async def test_priorities_are_strict() -> None:
    model = Model()
    serving = batcher(model, maximum_batch_size=2)
    model.hold()
    running = call(serving, "running")
    await turns()
    low = call(serving, "low", priority=Priority.LOW)
    normal = call(serving, "normal")
    high = call(serving, "high", priority=Priority.HIGH)
    later_high = call(serving, "high2", priority=Priority.HIGH)
    await turns()
    model.release()
    await asyncio.gather(running, low, normal, high, later_high)
    # Highest priority first, oldest first within one.
    assert model.batches[1:] == [["high", "high2"], ["normal", "low"]]


async def test_the_first_call_is_the_highest_priority_then_the_oldest_of_any_ready_key() -> None:
    model = Model()
    serving = batcher(model, key=lambda value: value[0][0], maximum_batch_size=8)
    model.hold()
    running = call(serving, "x")
    await turns()
    a1 = call(serving, "a1")
    b1 = call(serving, "b1", priority=Priority.HIGH)
    a2 = call(serving, "a2", priority=Priority.HIGH)
    b2 = call(serving, "b2")
    await turns()
    model.release()
    await asyncio.gather(running, a1, b1, a2, b2)
    # b1 and a2 are both high; b1 is older and fixes the key.
    assert model.batches[1:] == [["b1", "b2"], ["a2", "a1"]]


async def test_inputs_run_together_only_when_their_keys_are_equal() -> None:
    model = Model()
    serving = batcher(model, key=lambda value: value[0][0])
    model.hold()
    running = call(serving, "x")
    await turns()
    calls = [call(serving, name) for name in ("a1", "b1", "a2", "b2", "a3")]
    await turns()
    model.release()
    await asyncio.gather(running, *calls)
    assert model.batches[1:] == [["a1", "a2", "a3"], ["b1", "b2"]]


async def test_a_call_that_does_not_fit_is_skipped_and_smaller_ones_after_it_are_added() -> None:
    model = Model()
    serving = batcher(model, maximum_batch_size=4)
    model.hold()
    running = call(serving, "x")
    await turns()
    calls = [call(serving, "a", 3), call(serving, "b", 2), call(serving, "c", 1)]
    await turns()
    model.release()
    await asyncio.gather(running, *calls)
    assert model.batches[1:] == [["a", "c"], ["b"]]


async def test_a_call_with_more_rows_than_a_batch_runs_alone_and_is_not_passed_over() -> None:
    model = Model()
    serving = batcher(model, maximum_batch_size=4)
    model.hold()
    running = call(serving, "x")
    await turns()
    calls = [call(serving, "a", 1), call(serving, "big", 9), call(serving, "b", 1)]
    await turns()
    model.release()
    assert await asyncio.gather(running, *calls) == ["X", "A", "BIG", "B"]
    assert model.batches[1:] == [["a", "b"], ["big"]]
    # Alone, at once.
    assert await serving.run(("huge", 100)) == "HUGE"
    assert model.batches[-1] == ["huge"]


async def test_a_size_or_a_key_that_throws_fails_that_call_and_no_other() -> None:
    def size(value: tuple[str, int]) -> int:
        if value[0] == "bad size":
            raise ValueError("no size")
        return value[1]

    def key(value: tuple[str, int]) -> Hashable:
        if value[0] == "bad key":
            raise KeyError("no key")
        if value[0] == "unhashable":
            return [1]  # type: ignore[return-value]
        return None

    def size_of(value: tuple[str, int]) -> Any:
        return "two" if value[0] == "text" else size(value)

    model = Model()
    serving = batcher(model, size=size_of, key=key)
    good = call(serving, "good")
    with pytest.raises(ValueError, match="no size"):
        await serving.run(("bad size", 1))
    with pytest.raises(KeyError, match="no key"):
        await serving.run(("bad key", 1))
    with pytest.raises(TypeError):
        await serving.run(("unhashable", 1))
    with pytest.raises(ValueError, match=r"^The size of an input cannot be negative: -1\.$"):
        await serving.run(("negative", -1))
    with pytest.raises(TypeError, match="whole number of rows; received 'two'"):
        await serving.run(("text", 1))
    assert await good == "GOOD"
    assert model.batches == [["good"]]
    # Counted nowhere.
    assert (serving._completed, serving._failed, serving._refused, serving._cancelled) == (
        1, 0, 0, 0,
    )  # fmt: skip
    # Before a closing batcher refuses it, the input is looked at.
    await serving.close()
    with pytest.raises(ValueError, match="cannot be negative"):
        await serving.run(("negative", -1))
    assert serving._refused == 0


async def test_a_call_already_being_cancelled_as_it_enters_counts_as_cancelled() -> None:
    if not hasattr(asyncio.Task, "cancelling"):
        pytest.skip("Python 3.10 cannot tell that a task is being cancelled.")
    model = Model()
    serving = batcher(model)

    async def enter() -> Any:
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        return await serving.run(("late", 1))

    with pytest.raises(asyncio.CancelledError):
        await asyncio.ensure_future(enter())
    await turns()
    assert serving._cancelled == 1
    assert serving.queue_depth == 0 and model.batches == []
    assert await call(serving, "next") == "NEXT"


# ---- a full queue -------------------------------------------------------------------------------


async def test_a_full_queue_refuses_the_new_call() -> None:
    model = Model()
    serving = batcher(model, queue_limit=2)
    model.hold()
    running = call(serving, "x")
    await turns()
    waiting = [call(serving, "a"), call(serving, "b")]
    await turns()
    # The running call does not count.
    error = await failure(serving.run(("c", 1)))
    assert fields(error) == refusal("The queue is full: 2 calls are waiting.")
    assert fields(error) == fields(busy(queue_full(2)))
    # Nor does one of the same priority, or lower, take a place.
    error = await failure(serving.run(("d", 1), Priority.LOW))
    assert error.code == BUSY
    model.release()
    assert await asyncio.gather(running, *waiting) == ["X", "A", "B"]
    assert model.batches[1:] == [["a", "b"]]


async def test_under_pressure_the_newest_waiting_call_of_the_lowest_priority_is_refused() -> None:
    model = Model()
    serving = batcher(model, queue_limit=3)
    model.hold()
    running = call(serving, "x")
    await turns()
    low1 = call(serving, "low1", priority=Priority.LOW)
    normal = call(serving, "normal")
    low2 = call(serving, "low2", priority=Priority.LOW)
    await turns()
    high = call(serving, "high", priority=Priority.HIGH)
    await turns()
    assert fields(await failure(low2)) == refusal("The queue is full: 3 calls are waiting.")
    # A normal call takes the place of the other low one.
    second = call(serving, "normal2")
    await turns()
    assert (await failure(low1)).code == BUSY
    # Then nothing waiting is lower: the new one is refused.
    assert (await failure(serving.run(("normal3", 1)))).code == BUSY
    model.release()
    assert await asyncio.gather(running, normal, high, second) == ["X", "NORMAL", "HIGH", "NORMAL2"]
    assert model.batches[1:] == [["high", "normal", "normal2"]]


# ---- cancellation -------------------------------------------------------------------------------


async def test_a_call_cancelled_while_it_waits_never_reaches_the_model() -> None:
    model = Model()
    serving = batcher(model)
    model.hold()
    running = call(serving, "x")
    await turns()
    gone = call(serving, "gone")
    stays = call(serving, "stays")
    await turns()
    gone.cancel()
    await turns()
    model.release()
    assert await asyncio.gather(running, stays) == ["X", "STAYS"]
    assert gone.cancelled()
    assert model.batches == [["x"], ["stays"]]
    # A call cancelled in the turn it entered the queue, before its task unwinds, is not taken
    # into the batch that forms meanwhile.
    early = call(serving, "early")
    await asyncio.sleep(0)  # it has entered the queue
    early.cancel()
    await turns()
    assert early.cancelled()
    assert model.batches == [["x"], ["stays"]]
    assert serving.queue_depth == serving.running == 0


async def test_a_call_cancelled_while_its_batch_runs_drops_its_result_only() -> None:
    model = Model()
    serving = batcher(model)
    model.hold()
    gone, stays = call(serving, "gone"), call(serving, "stays")
    await turns()
    assert model.batches == [["gone", "stays"]]
    gone.cancel()
    await turns()
    # The batch goes on: one cancelled call does not cut it short.
    assert model.cancelled == []
    model.release()
    assert await stays == "STAYS"
    assert gone.cancelled()


async def test_an_async_model_is_cancelled_when_every_call_of_its_batch_has_ended() -> None:
    model = Model()
    serving = batcher(model)
    model.hold()
    calls = [call(serving, "a"), call(serving, "b")]
    await turns()
    for task in calls:
        task.cancel()
    await turns()
    assert model.cancelled == [["a", "b"]]
    # The model is free again.
    model.gate = None
    assert await serving.run(("c", 1)) == "C"


async def test_a_plain_model_is_told_when_every_call_of_its_batch_has_ended() -> None:
    started = threading.Event()
    seen: list[bool] = []
    threads: list[str] = []

    def model(inputs: list[tuple[str, int]]) -> list[str]:
        threads.append(threading.current_thread().name)
        started.set()
        while not batch_cancelled():
            threading.Event().wait(0.001)
        seen.append(batch_cancelled())
        return ["late"] * len(inputs)

    serving = batcher(model)
    calls = [call(serving, "a"), call(serving, "b")]
    await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
    assert not batch_cancelled()  # outside a model
    calls[0].cancel()
    await turns()
    assert seen == []  # one ended, the other waits
    calls[1].cancel()
    await eventually(lambda: seen == [True], "the model to see the cancellation")
    # On the batcher's own thread, not the event loop's.
    assert threads[0].startswith("esiur-serving")
    await serving.close()


# ---- failures -----------------------------------------------------------------------------------


async def test_a_model_that_throws_fails_every_call_of_the_batch() -> None:
    error = RuntimeError("the model broke")

    async def model(inputs: list[Any]) -> list[Any]:
        raise error

    serving = batcher(model)
    calls = [call(serving, "a"), call(serving, "b")]
    for task in calls:
        with pytest.raises(RuntimeError) as raised:
            await task
        assert raised.value is error
    # Not run again.
    assert await asyncio.gather(*[call(serving, "c")], return_exceptions=True) == [error]


@pytest.mark.parametrize(
    ("returned", "message"),
    [
        (["one"], "The model returned 1 results; 2 were expected."),
        (["one", "two", "three"], "The model returned 3 results; 2 were expected."),
        (None, "The model returned no results; 2 were expected."),
    ],
)
async def test_a_model_that_returns_the_wrong_number_of_results_fails_every_call(
    returned: list[str] | None, message: str
) -> None:
    async def model(inputs: list[Any]) -> list[Any]:
        return returned

    serving = batcher(model)
    calls = [call(serving, "a"), call(serving, "b")]
    for task in calls:
        with pytest.raises(RuntimeError, match=f"^{message}$"):
            await task
    assert serving._failed == 2


async def test_a_model_that_returns_no_list_fails_every_call() -> None:
    serving = batcher(lambda inputs: "not a list")
    with pytest.raises(TypeError, match="The model returned str; a list of 1 results was"):
        await serving.run(("a", 1))
    await serving.close()


async def test_a_model_for_tensors_that_returns_the_wrong_rows_fails_every_call() -> None:
    def model(batch: Any) -> Any:
        return batch[:1]

    serving = Batcher.for_tensors(model)
    calls = [asyncio.ensure_future(serving.run(numpy.ones((n, 2), numpy.float32))) for n in (1, 2)]
    for task in calls:
        with pytest.raises(RuntimeError, match=r"^The model returned 1 rows; 3 were expected\.$"):
            await task
    for returned, message in (
        (None, "The model returned no tensor; 1 rows were expected."),
        (numpy.array(1, numpy.float32), "The model returned a tensor of rank 0; 1 rows were expected."),
        (5, "The model returned int; a tensor of 1 rows was expected."),
    ):
        serving = Batcher.for_tensors(lambda batch, returned=returned: returned)
        with pytest.raises(RuntimeError, match=f"^{message}$"):
            await serving.run(numpy.ones((1, 2), numpy.float32))


async def test_a_tensor_with_no_dimension_to_join_along_fails_its_call_only() -> None:
    serving = Batcher.for_tensors(lambda batch: batch * 2, maximum_delay=0)
    good = asyncio.ensure_future(serving.run(numpy.ones((2, 2), numpy.float32)))
    with pytest.raises(ValueError, match="^A tensor of rank 0 has no dimension to join along.$"):
        await serving.run(numpy.ones((), numpy.float32))
    with pytest.raises(TypeError, match="takes a tensor; received str"):
        await serving.run("text")
    assert (await good).tolist() == [[2, 2], [2, 2]]
    # Checked before a size the node gives, and counted nowhere.
    sized = Batcher.for_tensors(lambda batch: batch, size=lambda value: 1)
    with pytest.raises(TypeError, match="takes a tensor; received str"):
        await sized.run("text")
    with pytest.raises(ValueError, match="no dimension to join along"):
        await sized.run(numpy.ones((), numpy.float32))
    for each in (serving, sized):
        assert (each._completed, each._failed, each._refused, each._cancelled) in (
            (1, 0, 0, 0), (0, 0, 0, 0),
        )  # fmt: skip
        await each.close()


# ---- the model --------------------------------------------------------------------------------


async def test_an_async_model_runs_on_the_event_loop_a_method_included() -> None:
    class Holder:
        def __init__(self) -> None:
            self.loop_thread: list[bool] = []

        async def run(self, inputs: list[Any]) -> list[Any]:
            self.loop_thread.append(threading.current_thread() is threading.main_thread())
            return inputs

    holder = Holder()
    serving = Batcher(holder.run)
    assert await serving.run(5) == 5
    assert holder.loop_thread == [True]


async def test_is_async_says_so_for_a_model_that_is_not_recognized() -> None:
    async def inner(inputs: list[Any]) -> list[Any]:
        return [value * 2 for value in inputs]

    def model(inputs: list[Any]) -> Any:
        return inner(inputs)

    assert await Batcher(model, is_async=True).run(4) == 8
    # Not said: it runs on a thread, and what it returns is refused.
    serving = Batcher(model)
    with pytest.raises(TypeError, match="is_async=True"):
        await serving.run(4)
    await serving.close()


async def test_a_plain_model_runs_on_the_pool_of_concurrency_threads() -> None:
    names: set[str] = set()
    both = threading.Barrier(2, timeout=5)

    def model(inputs: list[Any]) -> list[Any]:
        names.add(threading.current_thread().name)
        both.wait()  # two batches at once
        return inputs

    serving = Batcher(model, concurrency=2, maximum_batch_size=1)
    assert await asyncio.gather(serving.run(1), serving.run(2)) == [1, 2]
    assert len(names) == 2 and all(name.startswith("esiur-serving") for name in names)
    await serving.close()


async def test_the_options_are_checked() -> None:
    model = Model()
    for options in (
        {"maximum_batch_size": 0},
        {"queue_limit": 0},
        {"concurrency": 0},
        {"maximum_delay": -1},
        {"status_interval": 0},
        {"maximum_batch_size": True},
    ):
        with pytest.raises(ValueError):
            Batcher(model, **options)
    with pytest.raises(ValueError):
        await Batcher(model).run(1, priority=7)  # type: ignore[arg-type]


# ---- joining and cutting ----------------------------------------------------------------------


def _bits(element: int) -> list[Any]:
    if element == TruIdentifier.BOOL:
        return [True, False, True, True, False, False]
    if element in (TruIdentifier.FLOAT32, TruIdentifier.FLOAT64, TruIdentifier.FLOAT16):
        return [0.5, -1.0, 2.0, 3.5, 0.0, 8.0]
    if element in (TruIdentifier.BFLOAT16, TruIdentifier.FLOAT8_E4M3, TruIdentifier.FLOAT8_E5M2):
        return [0.5, -1.0, 2.0, 3.0, 0.0, 4.0]
    return [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("element", sorted(TENSOR_ELEMENTS), ids=lambda e: TENSOR_ELEMENTS[e][0])
def test_join_and_split_every_element_type(element: int) -> None:
    values = _bits(element)
    a = Tensor.from_values(element, (1, 2), values[:2])
    b = Tensor.from_values(element, (2, 2), values[2:])
    empty = Tensor.from_values(element, (0, 2), [])
    joined = tensor_batch.join([a, empty, b])
    assert isinstance(joined, Tensor)
    assert joined.shape == (3, 2) and joined.element == element
    assert joined.values() == a.values() + b.values()
    parts = tensor_batch.split(joined, [1, 0, 2])
    assert parts == [a, empty, b]
    # Each part has its own elements.
    assert all(part.writable for part in parts)
    joined.data[0:1] = b"\x00"  # the parts do not change
    assert parts[0] == a


@pytest.mark.parametrize(
    "dtype", ["bool", "u1", "i1", "<u2", "<i2", "<u4", "<i4", "<f4", "<u8", "<i8", "<f8", "<f2"]
)
def test_join_and_split_arrays_give_arrays(dtype: str) -> None:
    a = numpy.arange(4).astype(dtype).reshape(2, 2)
    b = numpy.arange(2).astype(dtype).reshape(1, 2)
    joined = tensor_batch.join([a, b])
    assert isinstance(joined, numpy.ndarray) and joined.shape == (3, 2)
    first, second = tensor_batch.split(joined, [2, 1])
    assert numpy.array_equal(first, a) and numpy.array_equal(second, b)
    assert not numpy.shares_memory(first, joined)
    # Mixed with a Tensor: a Tensor.
    mixed = tensor_batch.join([a, Tensor.from_numpy(b)])
    assert isinstance(mixed, Tensor) and mixed == Tensor.from_numpy(joined)


def test_join_and_split_refuse_what_does_not_agree() -> None:
    f32 = numpy.ones((1, 2), numpy.float32)
    with pytest.raises(ValueError, match="There are no tensors to join."):
        tensor_batch.join([])
    with pytest.raises(ValueError, match=r"Tensor 1, Tensor<Float64>\[1,2\], does not join"):
        tensor_batch.join([f32, numpy.ones((1, 2), numpy.float64)])
    with pytest.raises(ValueError, match=r"Tensor 1, Tensor<Float32>\[1,3\], does not join"):
        tensor_batch.join([f32, numpy.ones((1, 3), numpy.float32)])
    with pytest.raises(ValueError, match="no dimension to join along"):
        tensor_batch.join([numpy.ones((), numpy.float32)])
    with pytest.raises(ValueError, match=r"Tensor<Float32>\[1,2\] has 1 rows; the calls have 2."):
        tensor_batch.split(f32, [1, 1])
    with pytest.raises(ValueError, match="negative"):
        tensor_batch.split(f32, [2, -1])


def test_empty_tensors_join_and_split() -> None:
    empty = Tensor.from_values(t.i32, (0, 3), [])
    joined = tensor_batch.join([empty, empty])
    assert joined.shape == (0, 3)
    assert tensor_batch.split(joined, [0, 0]) == [empty, empty]
    arrays = tensor_batch.join([numpy.zeros((0, 3), numpy.int32)])
    assert arrays.shape == (0, 3)


def test_pad_gives_one_tensor_and_a_mask() -> None:
    a = Tensor.from_values(t.i32, (3,), [1, 2, 3])
    b = Tensor.from_values(t.i32, (1,), [4])
    empty = Tensor.from_values(t.i32, (0,), [])
    padded, mask = tensor_batch.pad([a, b, empty], -1)
    assert padded.shape == mask.shape == (3, 3)
    assert padded.tolist() == [[1, 2, 3], [4, -1, -1], [-1, -1, -1]]
    assert mask.element == TruIdentifier.BOOL
    assert mask.tolist() == [[True, True, True], [True, False, False], [False, False, False]]
    padded, mask = tensor_batch.pad([numpy.array([1.5], numpy.float32), numpy.zeros(2, numpy.float32)])
    assert padded.dtype == numpy.float32 and padded.tolist() == [[1.5, 0], [0, 0]]
    assert mask.tolist() == [[True, False], [True, True]]
    with pytest.raises(ValueError, match="is not a sequence"):
        tensor_batch.pad([numpy.zeros((1, 2))])
    # No sequence: [0,0].
    padded, mask = tensor_batch.pad([])
    assert padded.shape == mask.shape == (0, 0)
    assert (padded.element, mask.element) == (TruIdentifier.FLOAT32, TruIdentifier.BOOL)
    padded, _ = tensor_batch.pad([], element=TruIdentifier.INT32)
    assert padded.element == TruIdentifier.INT32


def test_to_ragged_gives_one_ragged_value() -> None:
    a = Tensor.from_values(t.i32, (3,), [1, 2, 3])
    b = Tensor.from_values(t.i32, (0,), [])
    c = Tensor.from_values(t.i32, (1,), [4])
    ragged = tensor_batch.to_ragged([a, b, c])
    assert isinstance(ragged, RaggedTensor)
    assert ragged.shape == (3, "~")
    assert list(ragged.offsets[0]) == [0, 3, 3, 4]
    assert ragged.values_tensor.values() == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="is not a sequence"):
        tensor_batch.to_ragged([numpy.zeros((1, 2))])
    # No sequence: an empty value.
    empty = tensor_batch.to_ragged([], element=TruIdentifier.INT32)
    assert empty.shape == (0, "~") and empty.element == TruIdentifier.INT32
    assert list(empty.offsets[0]) == [0] and empty.values_tensor.values() == []


async def test_a_batcher_for_tensors_joins_and_cuts() -> None:
    shapes: list[tuple[int, ...]] = []

    def model(batch: Any) -> Any:
        shapes.append(batch.shape)
        return batch * 10

    serving = Batcher.for_tensors(model, maximum_batch_size=4)
    inputs = [numpy.full((n, 2), n, numpy.float32) for n in (1, 2, 3)]
    results = await asyncio.gather(*[serving.run(value) for value in inputs])
    assert [result.tolist() for result in results] == [
        [[10, 10]], [[20, 20], [20, 20]], [[30, 30]] * 3,
    ]  # fmt: skip
    assert shapes == [(3, 2), (3, 2)]  # 1 + 2 rows, then 3
    # Different trailing sizes or element types are different keys.
    other = await asyncio.gather(
        serving.run(numpy.ones((1, 2), numpy.float32)),
        serving.run(numpy.ones((1, 3), numpy.float32)),
        serving.run(numpy.ones((1, 2), numpy.float64)),
    )
    assert [value.shape for value in other] == [(1, 2), (1, 3), (1, 2)]
    assert shapes[2:] == [(1, 2), (1, 3), (1, 2)]
    await serving.close()


async def test_a_batch_of_one_call_is_neither_copied_in_nor_out() -> None:
    seen: list[Any] = []

    def model(batch: Any) -> Any:
        seen.append(batch)
        return batch

    serving = Batcher.for_tensors(model)
    value = numpy.ones((2, 2), numpy.float32)
    result = await serving.run(value)
    assert seen[0] is value and result is value
    # Two calls: joined and split, each part a copy.
    first, second = await asyncio.gather(serving.run(value), serving.run(value))
    assert seen[1].shape == (4, 2)
    assert not numpy.shares_memory(first, seen[1]) and not numpy.shares_memory(second, seen[1])
    await serving.close()


async def test_a_key_given_for_tensors_is_added_to_the_tensor_key() -> None:
    shapes: list[tuple[int, ...]] = []

    def model(batch: Any) -> Any:
        shapes.append(batch.shape)
        return batch

    # The key of the node splits calls of one shape; it never joins calls of different shapes.
    serving = Batcher.for_tensors(model, key=lambda value: int(value[0, 0]) % 2)
    model_inputs = [
        numpy.full((1, 2), 1, numpy.float32),
        numpy.full((1, 2), 2, numpy.float32),
        numpy.full((1, 2), 3, numpy.float32),
        numpy.full((1, 3), 1, numpy.float32),
    ]
    await asyncio.gather(*[serving.run(value) for value in model_inputs])
    assert sorted(shapes) == [(1, 2), (1, 3), (2, 2)]
    # A size the node gives replaces the rows.
    sized = Batcher.for_tensors(model, size=lambda value: 4, maximum_batch_size=4)
    shapes.clear()
    await asyncio.gather(*[sized.run(numpy.ones((1, 2), numpy.float32)) for _ in range(2)])
    assert shapes == [(1, 2), (1, 2)]
    await serving.close()
    await sized.close()


# ---- the status -------------------------------------------------------------------------------


async def test_the_status_counts_the_calls() -> None:
    clock = ManualClock()
    model = Model()
    serving = batcher(model, clock=clock, queue_limit=2, maximum_batch_size=2)
    status = serving.status
    assert isinstance(status, ServingStatus)
    assert (status.queue_limit, status.queue_depth, status.latency_p50, status.batch_size) == (
        2, 0, 0, 0,
    )  # fmt: skip
    model.hold()
    running = [call(serving, "a"), call(serving, "b")]
    await turns()
    clock.advance(0)
    assert (status.running, status.queue_depth, status.batch_size) == (2, 0, 2.0)
    waiting = [call(serving, "c"), call(serving, "d")]
    await turns()
    refused = await failure(serving.run(("e", 1)))
    assert refused.code == BUSY
    waiting[1].cancel()
    await turns()
    clock.advance(0.5)
    assert (status.queue_depth, status.refused, status.cancelled) == (1, 1, 1)
    clock.advance(0.25)
    model.release()
    await asyncio.gather(*running, waiting[0])
    clock.advance(0.25)
    assert (status.completed, status.running, status.queue_depth) == (3, 0, 0)
    assert status.batch_size == 1.5  # two batches: 2 rows, then 1
    # From entering the queue: a and b took 0.75 s, c 0.75 s too (it entered at 0 as well).
    assert (status.latency_p50, status.latency_p95, status.latency_p99) == (750, 750, 750)

    async def broken(inputs: list[Any]) -> list[Any]:
        raise RuntimeError("no")

    serving._model = broken
    with pytest.raises(RuntimeError):
        await serving.run(("f", 1))
    clock.advance(0.5)
    assert (status.failed, status.completed) == (1, 3)


def test_the_latencies_are_nearest_rank_percentiles_of_the_last_1024() -> None:
    from esiur.serving.batcher import LATENCY_WINDOW, _percentile

    ordered = [float(value) for value in range(1, 101)]
    assert (_percentile(ordered, 50), _percentile(ordered, 95), _percentile(ordered, 99)) == (
        50, 95, 99,
    )  # fmt: skip
    assert _percentile([7.0], 99) == 7
    assert LATENCY_WINDOW == 1024


async def test_the_status_changes_at_most_every_interval_and_only_what_changed() -> None:
    clock = ManualClock()
    model = Model()
    serving = batcher(model, clock=clock, status_interval=0.5)
    status = serving.status
    changes: list[tuple[float, str, Any]] = []
    # The members themselves, not a view of the class, which the spies replace.
    original = dict(ServingStatus.__dict__)

    for attribute in ("queue_depth", "running", "completed", "batch_size"):
        member = original[attribute]

        class Spy:
            def __init__(self, member: Any, attribute: str) -> None:
                self.member, self.attribute = member, attribute

            def __get__(self, obj: Any, owner: Any) -> Any:
                return self.member.__get__(obj, owner)

            def __set__(self, obj: Any, value: Any) -> None:
                changes.append((clock.now(), self.attribute, value))
                self.member.__set__(obj, value)

        setattr(type(status), attribute, Spy(member, attribute))
    try:
        model.hold()
        first = call(serving, "a")
        await turns()
        clock.advance(0)  # the first change is set at once
        assert changes == [(0, "running", 1), (0, "batch_size", 1.0)]
        second = call(serving, "b")
        await turns()
        clock.advance(0.25)
        assert len(changes) == 2  # not before the interval
        clock.advance(0.25)
        assert changes[2:] == [(0.5, "queue_depth", 1)]
        model.release()
        await asyncio.gather(first, second)
        clock.advance(0.25)
        assert len(changes) == 3
        clock.advance(0.25)
        # Only what changed: queue_depth went to 0, completed to 2; running is 0 again.
        assert sorted(changes[3:]) == [
            (1.0, "completed", 2), (1.0, "queue_depth", 0), (1.0, "running", 0),
        ]  # fmt: skip
        # Nothing changes: nothing is set, and no timer is left.
        clock.advance(5)
        assert len(changes) == 6 and clock.pending == 0
    finally:
        for attribute in ("queue_depth", "running", "completed", "batch_size"):
            setattr(type(status), attribute, original[attribute])


# ---- stopping ---------------------------------------------------------------------------------


async def test_close_refuses_new_calls_and_lets_those_waiting_and_running_finish() -> None:
    model = Model()
    serving = batcher(model)
    model.hold()
    running = call(serving, "a")
    await turns()
    waiting = call(serving, "b")
    await turns()
    closing = asyncio.ensure_future(serving.close())
    await turns()
    assert fields(await failure(serving.run(("c", 1)))) == refusal(STOPPING)
    assert fields(busy(STOPPING)) == refusal("The service is stopping.")
    assert not closing.done()
    model.release()
    assert await asyncio.gather(running, waiting) == ["A", "B"]
    await asyncio.wait_for(closing, 5)
    assert model.batches == [["a"], ["b"]]
    assert fields(await failure(serving.run(("d", 1)))) == refusal(STOPPING)
    await serving.close()  # again: at once


async def test_close_cancels_what_is_left_at_its_time_limit() -> None:
    clock = ManualClock()
    model = Model()
    serving = batcher(model, clock=clock, maximum_batch_size=1)
    model.hold()
    running = call(serving, "a")
    await turns()
    waiting = call(serving, "b")
    await turns()
    closing = asyncio.ensure_future(serving.close(timeout=2))
    await turns()
    clock.advance(1.5)
    await turns()
    assert not closing.done()
    clock.advance(0.5)
    await asyncio.wait_for(closing, 5)
    assert fields(await failure(running)) == refusal(STOPPING)
    assert fields(await failure(waiting)) == refusal(STOPPING)
    await turns()
    assert model.cancelled == [["a"]]  # the running batch was cancelled
    assert model.batches == [["a"]]


async def test_close_with_nothing_to_do_returns_at_once() -> None:
    serving: Batcher[Any, Any] = Batcher(Model())
    with pytest.raises(ValueError, match="The time limit cannot be negative."):
        await serving.close(timeout=-1)
    await asyncio.wait_for(serving.close(timeout=10), 1)


async def test_a_model_that_answers_busy_itself_counts_as_failed() -> None:
    async def model(inputs: list[Any]) -> list[Any]:
        raise busy("Try elsewhere.")

    clock = ManualClock()
    serving = batcher(model, clock=clock)
    error = await failure(serving.run(("a", 1)))
    assert fields(error) == refusal("Try elsewhere.")
    assert (serving._failed, serving._refused) == (1, 0)


async def test_the_loop_clock_never_fires_early() -> None:
    clock = LoopClock()
    fired: list[float] = []
    due = clock.now() + 0.02
    clock.call_later(0.02, lambda: fired.append(clock.now()))
    cancelled = clock.call_later(0.01, lambda: fired.append(-1))
    cancelled.cancel()
    await eventually(lambda: bool(fired), "the timer")
    assert fired[0] >= due
    await asyncio.sleep(0.02)
    assert len(fired) == 1


def test_a_manual_clock_runs_what_comes_due_in_order() -> None:
    clock = ManualClock(10)
    ran: list[tuple[str, float]] = []
    clock.call_later(2, lambda: ran.append(("b", clock.now())))
    clock.call_later(1, lambda: ran.append(("a", clock.now())))
    clock.call_later(1, lambda: ran.append(("a2", clock.now())))
    clock.advance(1.5)
    assert ran == [("a", 11), ("a2", 11)] and clock.now() == 11.5
    clock.advance(1)
    assert ran[-1] == ("b", 12) and clock.now() == 12.5
    with pytest.raises(ValueError):
        clock.advance(-1)
