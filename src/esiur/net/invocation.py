"""Which call a function serves (esiur-dotnet ``docs/serving.md``, "Decisions for the owner", 6):
:func:`current_call` gives a running function its connection and the time left of its deadline,
as ``InvocationContext`` does in .NET.

::

    @function(t.f32, [t.f32])
    async def relay(self, x):
        call = current_call()
        # The deadline of this call, passed on to the next.
        return await self.upstream.call_with("relay", [x], deadline=call.time_left)
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .call_deadline import ServedDeadline
    from .connection import EpConnection


class InvocationContext:
    """A call this node serves, as its function sees it."""

    __slots__ = ("_deadline", "connection")

    def __init__(self, connection: EpConnection, deadline: ServedDeadline) -> None:
        #: The connection the call arrived on.
        self.connection = connection
        self._deadline = deadline

    @property
    def time_left(self) -> float | None:
        """Seconds left until the call's deadline, by the clock, never below 0; ``None`` for a
        call without a deadline. A function that calls another resource passes it on as the
        ``deadline=`` of that call."""
        return self._deadline.time_left()

    def __repr__(self) -> str:
        return f"<InvocationContext time_left={self.time_left!r}>"


#: The call the running task serves. It is set in the task of each call, as the call starts,
#: so tasks the function starts inherit it; outside a served call it is ``None``.
_CURRENT_CALL: ContextVar[InvocationContext | None] = ContextVar(
    "esiur_current_call", default=None
)


def current_call() -> InvocationContext | None:
    """The call the running function serves: its connection and the time left of its deadline.
    ``None`` outside a call this node serves, such as in a model a batcher runs for many calls
    (``esiur.serving``)."""
    return _CURRENT_CALL.get()


__all__ = ["InvocationContext", "current_call"]
