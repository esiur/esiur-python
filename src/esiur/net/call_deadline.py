"""The deadlines of calls (esiur-dotnet ``docs/call-deadline.md``; port of esiur-ts
``protocol/CallDeadline.ts``): the clock and the timer both sides use, and what a node keeps of
a call it serves, which a deadline or a cancel ends.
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


def call_cancelled() -> AsyncException:
    """The error of a call its caller cancelled (docs/call-deadline.md, "Cancel")."""
    return AsyncException(ErrorType.MANAGEMENT, ExceptionCode.CANCELLED, LeaseErrors.CANCELLED)


class ServedDeadline:
    """The deadline of one call this node serves. It is made as the request is read off the
    connection, which starts its clock; its timer does nothing until the request turns out to
    carry a deadline. It is also what ends the call when its caller cancels it (:meth:`cancel`):
    a deadline and a cancel end a call the same way, once, each with its own error.

    ``answer(milliseconds, ending)`` answers the call with ``ending``: ``DEADLINE_EXCEEDED``, with
    the ``Deadline`` the request carried, or ``CANCELLED``, with ``None``. It is called once, and
    not once the call was cleared. ``done`` is called once the call is answered or cleared: it is
    no longer in progress."""

    __slots__ = (
        "_answer",
        "_arrived_at",
        "_callbacks",
        "_cleared",
        "_done",
        "_ends_at",
        "_passed",
        "_timer",
        "ending",
        "milliseconds",
    )

    def __init__(
        self,
        answer: Callable[[int | None, AsyncException], None],
        done: Callable[[], None] | None = None,
    ) -> None:
        self._arrived_at = monotonic_now()
        self._answer = answer
        self._done = done
        #: The ``Deadline`` of the request; ``None`` for a call with none.
        self.milliseconds: int | None = None
        #: The error that ended the call, by its deadline or a cancel; ``None`` until then.
        self.ending: AsyncException | None = None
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

    def time_left(self) -> float | None:
        """Seconds left until the deadline, by the clock, never below 0; ``None`` for a call
        with none (or whose ``Deadline`` has not been read yet)."""
        if self.milliseconds is None:
            return None
        return max(0.0, self._ends_at - monotonic_now())

    @property
    def cancelled(self) -> bool:
        """Whether a cancel, not the deadline, ended the call."""
        return self.ending is not None and self.ending.code == ExceptionCode.CANCELLED

    def check(self) -> bool:
        """Whether the deadline or a cancel ended the call. The deadline is judged by the clock:
        a timer that is late, behind a function that held the event loop, does not let a late
        result through. The call is ended here if its deadline is due."""
        if not self._passed and not self._cleared and monotonic_now() >= self._ends_at:
            self._pass()
        return self._passed

    def when_passed(self, callback: Callable[[], Any]) -> None:
        """Call ``callback`` when the deadline or a cancel ends the call, after it is answered;
        now if it has ended."""
        if self._passed:
            callback()
        elif not self._cleared:
            self._callbacks.append(callback)

    def cancel(self) -> bool:
        """Its caller cancels the call (docs/call-deadline.md, "Cancel"): it ends as at its
        deadline, with ``CANCELLED``. False when the call has already ended or been answered, its
        deadline included when it has passed by the clock and its timer is late: that ends it
        here."""
        if self.check() or self._cleared:
            return False
        self._end(None, call_cancelled())
        return True

    def _pass(self) -> None:
        assert self.milliseconds is not None
        self._end(self.milliseconds, deadline_exceeded(self.milliseconds))

    def _end(self, milliseconds: int | None, ending: AsyncException) -> None:
        """Ends the call once: it is answered, then everything that works for it is told."""
        if self._passed or self._cleared:
            return
        self._passed = True
        self.ending = ending
        if self._timer is not None:
            self._timer.stop()
        # Taken first: answering clears the call, which is then no longer in progress.
        callbacks, self._callbacks = self._callbacks, []
        self._answer(milliseconds, ending)
        if self._done is not None:
            self._done()
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.exception("EP call deadline failed")

    def clear(self) -> None:
        """The call ended another way: it was answered, or it returned."""
        first = not self._cleared and not self._passed
        self._cleared = True
        if not self._passed:
            self._callbacks.clear()
        if self._timer is not None:
            self._timer.stop()
        if first and self._done is not None:
            self._done()


__all__ = [
    "DeadlineTimer",
    "ServedDeadline",
    "call_cancelled",
    "call_deadline",
    "deadline_exceeded",
    "monotonic_now",
]
