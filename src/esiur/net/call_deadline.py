"""The deadlines of calls (esiur-dotnet ``docs/call-deadline.md``; port of esiur-ts
``protocol/CallDeadline.ts``): the clock and the timer both sides use, and what a node keeps of
a call it serves.
"""

from __future__ import annotations

import asyncio
import logging
import math
import numbers
import time
from collections.abc import Callable
from typing import Any

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data.leases import MAXIMUM_CALL_DEADLINE, LeaseErrors

logger = logging.getLogger("esiur.net")

#: One step of the clock of the event loop: a timer may fire early by that much.
_LOOP_CLOCK_STEP = time.get_clock_info("monotonic").resolution


def monotonic_now() -> float:
    """Seconds of a clock that never goes back. ``time.monotonic``, the clock of the event loop,
    counts in steps of 15.6 ms on Windows before Python 3.13."""
    return time.perf_counter()


def deadline_exceeded(milliseconds: int) -> AsyncException:
    """The error of a call whose request carried ``milliseconds`` as its ``Deadline``."""
    return AsyncException(
        ErrorType.MANAGEMENT,
        ExceptionCode.DEADLINE_EXCEEDED,
        LeaseErrors.deadline_exceeded(milliseconds),
    )


def call_deadline(seconds: Any) -> int | None:
    """The ``deadline=`` of a call as its request carries it, in whole milliseconds; ``None`` for
    none, and 0 for one that has passed. Raises ``TypeError`` for one that is no number,
    and ``ValueError`` for NaN or one above the largest."""
    if seconds is None:
        return None
    if isinstance(seconds, bool) or not isinstance(seconds, numbers.Real):
        raise TypeError(LeaseErrors.DEADLINE)
    try:
        # Rounded before the fraction is dropped: 0.57 * 1000 is a little less than 570.
        milliseconds = round(float(seconds) * 1000, 6)
    except OverflowError:
        raise ValueError(LeaseErrors.DEADLINE) from None
    if math.isnan(milliseconds) or milliseconds > MAXIMUM_CALL_DEADLINE:
        raise ValueError(LeaseErrors.DEADLINE)
    return math.floor(milliseconds) if milliseconds > 0 else 0


class DeadlineTimer:
    """Runs ``callback`` once :func:`monotonic_now` reaches ``ends_at``, never before."""

    __slots__ = ("_callback", "_ends_at", "_handle")

    def __init__(self, ends_at: float, callback: Callable[[], None]) -> None:
        self._ends_at = ends_at
        self._callback = callback
        self._handle: asyncio.TimerHandle | None = None
        self._arm()

    def _arm(self) -> None:
        left = max(self._ends_at - monotonic_now(), _LOOP_CLOCK_STEP)
        self._handle = asyncio.get_running_loop().call_later(left, self._fire)

    def _fire(self) -> None:
        self._handle = None
        if monotonic_now() < self._ends_at:
            self._arm()
        else:
            self._callback()

    def stop(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None


class ServedDeadline:
    """The deadline of one call this node serves. It is made as the request is read off the
    connection, which starts its clock, and does nothing until the request turns out to carry a
    deadline. ``answer`` answers the call with ``DEADLINE_EXCEEDED``: it is called once, and not
    once the deadline was cleared."""

    __slots__ = (
        "_answer",
        "_arrived_at",
        "_callbacks",
        "_cleared",
        "_ends_at",
        "_passed",
        "_timer",
        "milliseconds",
    )

    def __init__(self, answer: Callable[[int], None]) -> None:
        self._arrived_at = monotonic_now()
        self._answer = answer
        #: The ``Deadline`` of the request; ``None`` for a call with none.
        self.milliseconds: int | None = None
        self._ends_at = math.inf
        self._timer: DeadlineTimer | None = None
        self._callbacks: list[Callable[[], Any]] = []
        self._passed = False
        self._cleared = False

    def start(self, milliseconds: int) -> None:
        """The request carries this ``Deadline``."""
        self.milliseconds = milliseconds
        self._ends_at = self._arrived_at + milliseconds / 1000
        if not self.check():
            self._timer = DeadlineTimer(self._ends_at, self._pass)

    @property
    def is_set(self) -> bool:
        """Whether the call has a deadline."""
        return self.milliseconds is not None

    def check(self) -> bool:
        """Whether the deadline ended the call, by the clock: a timer that is late, behind a
        function that held the event loop, does not let a late result through. The call is ended
        here if it is due."""
        if not self._passed and not self._cleared and monotonic_now() >= self._ends_at:
            self._pass()
        return self._passed

    def when_passed(self, callback: Callable[[], Any]) -> None:
        """Call ``callback`` at the deadline, after the call is answered; now if it has
        passed."""
        if self._passed:
            callback()
        elif not self._cleared:
            self._callbacks.append(callback)

    def _pass(self) -> None:
        if self._passed or self._cleared:
            return
        assert self.milliseconds is not None
        self._passed = True
        if self._timer is not None:
            self._timer.stop()
        self._answer(self.milliseconds)
        callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.exception("EP call deadline failed")

    def clear(self) -> None:
        """The call ended another way."""
        self._cleared = True
        self._callbacks.clear()
        if self._timer is not None:
            self._timer.stop()


__all__ = ["DeadlineTimer", "ServedDeadline", "call_deadline", "deadline_exceeded", "monotonic_now"]
