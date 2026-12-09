"""Receive-path benchmark: one tensor returned by a call over loopback TCP.

Measures what the client's ``EpConnection`` copies while it reassembles the reply packet from the
socket's 64 KiB reads, and how long the call takes. Run from the repository root::

    .venv/Scripts/python.exe tools/bench_receive.py            # 8 MiB and 64 MiB
    .venv/Scripts/python.exe tools/bench_receive.py 8 64 256   # sizes in MiB

"Copied" is the bytes the receive path copied into packet snapshots, summed over the call: before
the change ``_drain`` copied everything buffered on every read; now it copies each packet once,
when the packet is whole (``esiur.net.connection._snapshot``).
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from esiur.data import Tensor, set_numpy_mapping, t
from esiur.net import EpConnection, EpServer, ParserConfiguration
from esiur.net import connection as connection_module
from esiur.resource import MemoryStore, Resource, Warehouse, function
from esiur.security import AllowAll

MIB = 1024 * 1024
REPEATS = 5


class Source(Resource):
    def __init__(self) -> None:
        self.tensors: dict[int, Tensor] = {}

    @function(t.tensor(t.f32), [t.i32])
    def make(self, mebibytes: int) -> Tensor:
        if mebibytes not in self.tensors:
            count = mebibytes * MIB // 4
            self.tensors[mebibytes] = Tensor(t.f32, (count,), bytearray(count * 4))
        return self.tensors[mebibytes]


class Counter:
    """Counts what the client's receive path copies."""

    def __init__(self) -> None:
        self.reads = 0
        self.copied = 0

    def install(self) -> None:
        receive = EpConnection.network_receive
        counter = self

        def network_receive(connection: EpConnection, sender: Any, data: bytes) -> None:
            if connection is counter.client:
                counter.reads += 1
                if not hasattr(connection_module, "_snapshot"):
                    # The old _drain snapshots the whole buffer, this read included.
                    counter.copied += len(connection._buffer) + len(data)
            receive(connection, sender, data)

        EpConnection.network_receive = network_receive  # type: ignore[method-assign]
        snapshot = getattr(connection_module, "_snapshot", None)
        if snapshot is not None:

            def counted(buffer: bytearray, start: int, end: int) -> bytes:
                counter.copied += end - start
                result: bytes = snapshot(buffer, start, end)
                return result

            connection_module._snapshot = counted

    client: EpConnection | None = None


async def main(sizes: list[int]) -> None:
    set_numpy_mapping(False)
    limits = ParserConfiguration(
        maximum_packet_size=1024 * MIB, maximum_allocation_size=512 * MIB
    )
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/source", Source())
    await warehouse.open()
    server = await EpServer.listen(warehouse, port=0, transport="tcp", parser=limits)
    counter = Counter()
    counter.install()
    try:
        client = await EpConnection.connect(f"tcp://127.0.0.1:{server.port}", parser=limits)
        counter.client = client
        source = await client.get("sys/source")
        print(f"{'tensor':>8} {'reads':>7} {'copied':>12} {'x packet':>9} {'median ms':>10}")
        for mebibytes in sizes:
            await source.call("make", mebibytes)  # warm up: the node builds the tensor once
            times: list[float] = []
            reads = copied = 0
            for _ in range(REPEATS):
                counter.reads = counter.copied = 0
                started = time.perf_counter()
                result = await source.call("make", mebibytes)
                times.append(time.perf_counter() - started)
                assert len(result.data) == mebibytes * MIB
                reads, copied = counter.reads, counter.copied
            print(
                f"{mebibytes:>5} MiB {reads:>7} {copied / MIB:>8.1f} MiB {copied / (mebibytes * MIB):>8.1f}x"
                f" {statistics.median(times) * 1000:>10.1f}"
            )
        client.close()
        await client.wait_closed()
    finally:
        await server.close()
        await warehouse.close()


if __name__ == "__main__":
    asyncio.run(main([int(size) for size in sys.argv[1:]] or [8, 64]))
