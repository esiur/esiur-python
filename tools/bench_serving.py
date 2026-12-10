"""Serving benchmark (esiur-dotnet ``docs/serving.md``, "Tests"): a model that takes 5 ms plus
0.05 ms per row, called by 64 callers, with the batcher and without it; and what the batcher adds
to a call on a node that is otherwise idle. Run from the repository root::

    .venv/Scripts/python.exe tools/bench_serving.py            # 3 s per measurement
    .venv/Scripts/python.exe tools/bench_serving.py 10         # 10 s

Without the batcher the function runs the model itself, one call at a time, as a node does today.
With it the function awaits ``Batcher.for_tensors(model, maximum_batch_size=32).run(x)``; the
model, a plain function that sleeps (as NumPy, PyTorch and ONNX Runtime release the interpreter
lock while they compute), runs on the batcher's thread.

Each throughput is measured twice: with the callers in the node's process, awaiting the function
(``in process``), and through 8 loopback TCP connections of 8 callers each (``connected``). The
added latency is the median over sequential calls of one caller, with the batcher minus without;
the 5 ms model and a model that returns at once are both measured.

Targets: at least 8 times the calls a second with the batcher, and at most 0.1 ms added when idle.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy

from esiur.data import t
from esiur.net import EpConnection, EpServer
from esiur.resource import MemoryStore, Resource, Warehouse, function
from esiur.security import AllowAll
from esiur.serving import Batcher

CALLERS = 64
CONNECTIONS = 8
BASE = 0.005
PER_ROW = 0.00005
IDLE_CALLS = 300


def model(batch: Any) -> Any:
    """5 ms, and 0.05 ms per row; it releases the interpreter lock meanwhile."""
    time.sleep(BASE + PER_ROW * batch.shape[0])
    return batch


def instant(batch: Any) -> Any:
    return batch


class Service(Resource):
    def __init__(self) -> None:
        self.batcher = Batcher.for_tensors(model, maximum_batch_size=32)

    @function(t.tensor(t.f32, (None, 16)), [t.tensor(t.f32, (None, 16))])
    def plain(self, x: Any) -> Any:
        return model(x)

    @function(t.tensor(t.f32, (None, 16)), [t.tensor(t.f32, (None, 16))])
    async def batched(self, x: Any) -> Any:
        return await self.batcher.run(x)


def row() -> Any:
    return numpy.ones((1, 16), numpy.float32)


async def throughput(call: Any, seconds: float, callers: int = CALLERS) -> float:
    """Calls a second of ``callers`` that each call ``call(x)`` in a loop."""
    stop = time.perf_counter() + seconds
    counts = [0] * callers

    async def caller(index: int) -> None:
        x = row()
        while time.perf_counter() < stop:
            await call(x)
            counts[index] += 1

    started = time.perf_counter()
    await asyncio.gather(*(caller(i) for i in range(callers)))
    return sum(counts) / (time.perf_counter() - started)


async def median_call(call: Any, count: int = IDLE_CALLS) -> float:
    """The median seconds of one call, sequential."""
    x = row()
    for _ in range(20):
        await call(x)
    times = []
    for _ in range(count):
        start = time.perf_counter()
        await call(x)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


async def plain_on_loop(x: Any) -> Any:
    return model(x)


async def main(seconds: float) -> None:
    print(f"Python {sys.version.split()[0]}, {seconds:g} s per throughput")
    runs = []
    for _ in range(50):
        start = time.perf_counter()
        model(row())
        runs.append(time.perf_counter() - start)
    measured = statistics.median(runs)
    print(f"the model of 1 row takes {measured * 1000:.3f} ms here (meant: 5.05 ms)")

    # In process.
    batcher = Batcher.for_tensors(model, maximum_batch_size=32)
    without = await throughput(plain_on_loop, seconds)
    with_batcher = await throughput(batcher.run, seconds)
    print(
        f"in process: {without:.0f} calls/s without, {with_batcher:.0f} with "
        f"({with_batcher / without:.1f} x)"
    )
    status = batcher.status
    await asyncio.sleep(0.6)
    print(f"  batch size {status.batch_size:.1f}, p50 {status.latency_p50:.2f} ms")

    idle_without = await median_call(plain_on_loop)
    idle_with = await median_call(batcher.run)
    await batcher.close()
    fast = Batcher.for_tensors(instant)

    async def instant_on_loop(x: Any) -> Any:
        return instant(x)

    fast_without = await median_call(instant_on_loop)
    fast_with = await median_call(fast.run)
    await fast.close()
    print(
        f"idle, 5 ms model: {idle_without * 1000:.3f} ms without, {idle_with * 1000:.3f} ms "
        f"with: {(idle_with - idle_without) * 1000:+.3f} ms"
    )
    print(
        f"idle, instant model: {fast_without * 1000:.3f} ms without, {fast_with * 1000:.3f} ms "
        f"with: {(fast_with - fast_without) * 1000:+.3f} ms"
    )

    # Connected.
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    service = await warehouse.put("sys/service", Service())
    await warehouse.open()
    async with await EpServer.listen(warehouse, port=0, transport="tcp") as server:
        clients = [
            await EpConnection.connect(f"tcp://127.0.0.1:{server.port}")
            for _ in range(CONNECTIONS)
        ]
        remotes = [await client.get("sys/service") for client in clients]
        # Each caller keeps to one connection: 8 callers on each.
        async def connected(name: str) -> float:
            stop = time.perf_counter() + seconds
            counts = [0] * CALLERS

            async def caller(index: int) -> None:
                remote = remotes[index % CONNECTIONS]
                x = row()
                while time.perf_counter() < stop:
                    await remote.call(name, x)
                    counts[index] += 1

            started = time.perf_counter()
            await asyncio.gather(*(caller(i) for i in range(CALLERS)))
            return sum(counts) / (time.perf_counter() - started)

        without = await connected("plain")
        with_batcher = await connected("batched")
        print(
            f"connected: {without:.0f} calls/s without, {with_batcher:.0f} with "
            f"({with_batcher / without:.1f} x)"
        )
        idle_without = await median_call(lambda x: remotes[0].call("plain", x))
        idle_with = await median_call(lambda x: remotes[0].call("batched", x))
        print(
            f"connected, idle: {idle_without * 1000:.3f} ms without, {idle_with * 1000:.3f} ms "
            f"with: {(idle_with - idle_without) * 1000:+.3f} ms"
        )
        for client in clients:
            client.close()
            await client.wait_closed()
    await service.batcher.close()
    await warehouse.close()


if __name__ == "__main__":
    asyncio.run(main(float(sys.argv[1]) if len(sys.argv) > 1 else 3.0))
