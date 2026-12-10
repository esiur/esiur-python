"""A Python node that serves a batched model, for the TypeScript and Go clients' interop tests
(esiur-dotnet ``docs/serving.md``, "Tests": "TypeScript and Go clients call a .NET and a Python
node, read the status, and get ``Busy``").

Run from the repository root::

    .venv/Scripts/python.exe tools/serving_node.py [options-json]

It prints one line, ``{"phase": "ready", "ws": <port>, "tcp": <port>}``, once it listens on both
transports of 127.0.0.1, and runs until it is killed (or interrupted). It does not watch its
standard input: on Windows a thread blocked reading it stalled the node's event loop. Options, all
optional: ``{"ws": port, "tcp": port, "queueLimit": 2, "maximumBatchSize": 8,
"statusInterval": 0.5, "maximumDelay": 0}`` (ports default to free ones; seconds for the times).

It hosts:

* ``sys/serving``, a :class:`Serving` (TypeDef ``Serving``), whose ``infer`` is behind a
  ``Batcher.for_tensors`` with the options above (by default a queue of 2 calls, so ``BUSY`` is
  easy to provoke);
* ``sys/serving/status``, the batcher's ``ServingStatus``.

The tests of this repository put the same resource in their own node
(``tests/test_interop_ts_client.py``).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from esiur.core import AsyncException, ErrorType
from esiur.data import Tensor, as_tensor, t
from esiur.net import EpServer
from esiur.resource import MemoryStore, Resource, Warehouse, function
from esiur.security import AllowAll
from esiur.serving import Batcher, ServingStatus


class Serving(Resource):
    """A model that doubles rows of four Float32, behind a batcher, and the means to hold it."""

    def __init__(
        self,
        *,
        queue_limit: int = 2,
        maximum_batch_size: int = 8,
        status_interval: float = 0.5,
        maximum_delay: float = 0.0,
    ) -> None:
        #: While set, every batch that starts waits for it.
        self._gate: asyncio.Event | None = None
        #: The rows of each batch the model has started, in order.
        self.rows: list[int] = []
        self.batcher = Batcher.for_tensors(
            self._model,
            queue_limit=queue_limit,
            maximum_batch_size=maximum_batch_size,
            status_interval=status_interval,
            maximum_delay=maximum_delay,
        )

    @property
    def status(self) -> ServingStatus:
        return self.batcher.status

    async def _model(self, batch: Any) -> Any:
        tensor = as_tensor(batch)
        assert tensor is not None
        self.rows.append(tensor.shape[0])
        gate = self._gate
        if gate is not None:
            await gate.wait()
        return Tensor.from_values(t.f32, tensor.shape, [value * 2 for value in tensor.values()])

    @function(t.tensor(t.f32, (None, 4)), [t.tensor(t.f32, (None, 4))])
    async def infer(self, x: Any) -> Any:
        """Doubles each element of ``x``, in a batch with the calls beside it."""
        return await self.batcher.run(x)

    @function(t.void, [])
    def hold(self) -> None:
        """Every batch that starts from now on waits until :meth:`release`."""
        if self._gate is None:
            self._gate = asyncio.Event()

    @function(t.void, [])
    def release(self) -> None:
        """Let the batches that wait go on, and the next ones run at once."""
        if self._gate is not None:
            self._gate.set()
        self._gate = None

    @function(t.dynamic, [])
    def state(self) -> list[int]:
        """``[waiting, running, batches]`` now, not throttled as the status is: calls waiting,
        calls in running batches, and batches the model has started."""
        batcher = self.batcher
        return [
            len(batcher._waiting),
            batcher._running_calls,
            len(self.rows),
        ]

    @function(t.dynamic, [])
    def batches(self) -> list[int]:
        """The rows of each batch the model has started, in order."""
        return list(self.rows)

    @function(t.void, [t.i32, t.string])
    def fail(self, code: int, message: str) -> None:
        """Raises ``AsyncException(MANAGEMENT, code, message)``: the caller gets an Execution
        error with that code and message (docs/serving.md, "Decisions for the owner", 2)."""
        raise AsyncException(ErrorType.MANAGEMENT, code, message)

    @function(t.void, [])
    def stop(self) -> None:
        """Start closing the batcher, with no time limit: calls are refused ``BUSY`` ("The
        service is stopping.") from now on, for good."""
        asyncio.ensure_future(self.batcher.close())


async def build(warehouse: Warehouse, options: dict[str, Any] | None = None) -> Serving:
    """Put ``sys/serving`` and ``sys/serving/status`` in a warehouse whose ``sys`` store
    exists."""
    options = options or {}
    serving = Serving(
        queue_limit=int(options.get("queueLimit", 2)),
        maximum_batch_size=int(options.get("maximumBatchSize", 8)),
        status_interval=float(options.get("statusInterval", 0.5)),
        maximum_delay=float(options.get("maximumDelay", 0.0)),
    )
    await warehouse.put("sys/serving", serving)
    await warehouse.put("sys/serving/status", serving.status)
    return serving


async def main(options: dict[str, Any]) -> None:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    serving = await build(warehouse, options)
    await warehouse.open()
    server = await EpServer.listen(warehouse, port=int(options.get("ws", 0)), transport="ws")
    tcp = await server.add_listener("tcp", "127.0.0.1", int(options.get("tcp", 0)))
    print(json.dumps({"phase": "ready", "ws": server.port, "tcp": tcp}), flush=True)

    try:
        await asyncio.Event().wait()  # until the process is ended
    finally:
        serving.release()
        await server.close()
        await serving.batcher.close(timeout=1)
        await warehouse.close()


if __name__ == "__main__":
    asyncio.run(main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}))
