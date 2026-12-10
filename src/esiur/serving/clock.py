"""The time a batcher keeps: when a call entered its queue, how long a free model waits for more
calls, how often its status changes, and how long its close waits. A test gives a batcher a
:class:`ManualClock` and moves it itself (esiur-dotnet ``docs/serving.md``, "Tests")."""

from __future__ import annotations

import asyncio
import contextvars
import heapq
import itertools
import time
from collections.abc import Callable
from typing import Protocol


class Timer(Protocol):
    """A callback a :class:`Clock` will run, until it is cancelled."""

    def cancel(self) -> None: ...


class Clock(Protocol):
    """Seconds that never go back, and callbacks run after some of them."""

    def now(self) -> float:
        """The time, in seconds; only differences mean anything."""
        ...

    def call_later(self, delay: float, callback: Callable[[], None]) -> Timer:
        """Run ``callback`` once :meth:`now` has moved on by ``delay`` seconds, never before.
        It runs in a context of its own, so what it starts does not inherit the context of the
        code that set it."""
        ...


#: One step of the clock of the event loop: its timer may fire early by that much.
_LOOP_CLOCK_STEP = time.get_clock_info("monotonic").resolution


class _LoopTimer:
    __slots__ = ("_callback", "_due", "_handle", "_loop")

    def __init__(
        self, loop: asyncio.AbstractEventLoop, due: float, callback: Callable[[], None]
    ) -> None:
        self._loop = loop
        self._due = due
        self._callback = callback
        self._handle: asyncio.TimerHandle | None = None
        self._arm()

    def _arm(self) -> None:
        left = self._due - time.perf_counter()
        if left <= 0:
            self._handle = None
            self._loop.call_soon(self._callback, context=contextvars.Context())
            return
        self._handle = self._loop.call_later(
            max(left, _LOOP_CLOCK_STEP), self._fire, context=contextvars.Context()
        )

    def _fire(self) -> None:
        self._handle = None
        if time.perf_counter() < self._due:
            self._arm()
        else:
            self._callback()

    def cancel(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        self._callback = _nothing


def _nothing() -> None:
    pass


class LoopClock:
    """The clock a batcher keeps by default: ``time.perf_counter``, with timers of the running
    event loop. A timer of the loop that fires early is set again, so a callback never runs
    before its time by :meth:`now`."""

    def now(self) -> float:
        return time.perf_counter()

    def call_later(self, delay: float, callback: Callable[[], None]) -> Timer:
        return _LoopTimer(asyncio.get_running_loop(), time.perf_counter() + delay, callback)


class _ManualTimer:
    __slots__ = ("callback", "cancelled", "due")

    def __init__(self, due: float, callback: Callable[[], None]) -> None:
        self.due = due
        self.callback = callback
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class ManualClock:
    """A clock that moves only when :meth:`advance` is called, for tests. The callbacks that come
    due run inside :meth:`advance`, in the order of their time and then of their setting."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)
        self._timers: list[tuple[float, int, _ManualTimer]] = []
        self._order = itertools.count()

    def now(self) -> float:
        return self._now

    def call_later(self, delay: float, callback: Callable[[], None]) -> Timer:
        timer = _ManualTimer(self._now + max(0.0, float(delay)), callback)
        heapq.heappush(self._timers, (timer.due, next(self._order), timer))
        return timer

    @property
    def pending(self) -> int:
        """Callbacks set and not run or cancelled yet."""
        return sum(1 for _, _, timer in self._timers if not timer.cancelled)

    def advance(self, seconds: float = 0.0) -> None:
        """Move the clock on by ``seconds`` (0 runs what is due now), running each callback that
        comes due at its own time."""
        if seconds < 0:
            raise ValueError("A clock does not go back.")
        target = self._now + seconds
        while self._timers and self._timers[0][0] <= target:
            due, _, timer = heapq.heappop(self._timers)
            if timer.cancelled:
                continue
            self._now = max(self._now, due)
            timer.cancelled = True
            contextvars.Context().run(timer.callback)
        self._now = target


__all__ = ["Clock", "LoopClock", "ManualClock", "Timer"]
