"""Tensors beyond one packet and region writes between this library and a real esiur-dotnet
peer, in both directions (docs/tensor-large.md and docs/tensor-region-writes.md of esiur-dotnet).

Opt-in: set ``ESIUR_DOTNET_INTEROP`` to the path of the built interop program of esiur-ts
(``interop/bin/Release/net10.0/InteropServer.dll``); without it every test here is skipped.

As a node the program hosts ``sys/large`` (interop/LargeTensorProbe.cs): ``Weights``, a
region-writable ``Tensor<Float32>[64,256]`` whose element ``i`` is ``i / 2``, and ``Plain``, a
``Tensor<Float32>[2,3]`` that is not region writable. As a client
(interop/LargeTensorClient.cs) it expects a node with the same two tensors, named ``weights`` and
``plain``, and prints one ``ESIUR-DOTNET-LARGE-*`` line for every step that went well.
"""

from __future__ import annotations

import asyncio
import math
import os
import shutil
import socket
import subprocess
import threading
import time
from array import array
from collections.abc import AsyncIterator, Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from hosted_types import (
    BROKEN,
    E4M3_VALUES,
    E5M2_VALUES,
    broken,
    fp8_record,
    per_channel,
    unchecked,
)

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    RAGGED,
    QuantizedTensor,
    QuantizedTensorError,
    RaggedTensor,
    Tensor,
    TensorHead,
    TensorRegion,
    UInt16,
    UInt32,
    as_tensor,
    t,
)
from esiur.data.leases import compose_call_request
from esiur.data.tru import is_well_known_id
from esiur.net import (
    EpConnection,
    EpServer,
    ParserConfiguration,
    PropertyModification,
    TensorLease,
    TensorState,
)
from esiur.net.call_deadline import ServedDeadline, monotonic_now
from esiur.net.hosting import HostedSession
from esiur.net.packets import EpPacketRequest
from esiur.resource import MemoryStore, Property, Resource, Warehouse, function
from esiur.security import AllowAll

ROWS = 64
COLUMNS = 256
TOTAL_BYTES = ROWS * COLUMNS * 4
#: What ``Reset`` puts in ``Weights``, and what the C# client expects of ``weights``.
INITIAL = [i * 0.5 for i in range(ROWS * COLUMNS)]
#: Below the 65536 bytes of the tensor, as the C# client's own limit.
ALLOCATION_LIMIT = 16 * 1024
CHUNK = 8192

DLL = os.environ.get("ESIUR_DOTNET_INTEROP", "")

pytestmark = pytest.mark.skipif(
    not DLL, reason="set ESIUR_DOTNET_INTEROP to the path of InteropServer.dll"
)


def program() -> list[str]:
    if shutil.which("dotnet") is None or not Path(DLL).is_file():
        pytest.fail(f"ESIUR_DOTNET_INTEROP is set, but dotnet or '{DLL}' was not found")
    return ["dotnet", DLL]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def eventually(condition: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never became true"
        await asyncio.sleep(0.01)


def values_of(value: Any) -> list[Any]:
    tensor = as_tensor(value)
    assert tensor is not None
    return tensor.values()


def row_of(value: float, columns: int = COLUMNS) -> Tensor:
    return Tensor.from_values(t.f32, (1, columns), [value] * columns)


def rows(values: list[Any], first: int, count: int = 1) -> list[Any]:
    return values[first * COLUMNS : (first + count) * COLUMNS]


def checksum(values: list[Any]) -> float:
    """``Checksum`` of LargeTensorProbe: the sum of row ``r`` times ``r + 1``."""
    return float(sum(value * (i // COLUMNS + 1) for i, value in enumerate(values)))


async def run_dotnet_client(port: int, mode: str) -> tuple[str, str]:
    """Runs the esiur-dotnet client in ``mode`` against the node on ``port``; gives its output
    and a report for failed assertions, once it has exited with 0."""
    process = await asyncio.create_subprocess_exec(
        *program(),
        env={
            **os.environ,
            "ESIUR_INTEROP_CLIENT_ENDPOINT": f"ws://127.0.0.1:{port}",
            "ESIUR_INTEROP_CLIENT_MODE": mode,
        },
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), 90)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    stdout = out.decode(errors="replace")
    report = f"exit code {process.returncode}\n{stdout}\n{err.decode(errors='replace')}"
    assert process.returncode == 0, report
    return stdout, report


# ---- a Python client and the esiur-dotnet node -------------------------------------------------


@pytest.fixture(scope="module")
def dotnet_node() -> Iterator[str]:
    """The esiur-dotnet interop node on a port of its own; gives its WebSocket address."""
    port = free_port()
    process = subprocess.Popen(
        program(),
        env={**os.environ, "ESIUR_INTEROP_PORT": str(port)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    stdout = process.stdout
    ready = threading.Event()

    def read() -> None:
        # Read to the end, so that the node never blocks on a full pipe.
        for line in stdout:
            if f"ESIUR-INTEROP-READY {port}" in line:
                ready.set()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        if not ready.wait(60):
            process.kill()
            stderr = process.stderr.read() if process.stderr else ""
            pytest.fail(f"the esiur-dotnet interop node did not start: {stderr}")
        yield f"ws://127.0.0.1:{port}"
    finally:
        process.kill()
        process.wait(10)
        reader.join(10)
        process.stdout.close()
        if process.stderr:
            process.stderr.close()


async def connect(address: str, **settings: Any) -> EpConnection:
    """A client that cannot take the node's tensor in one value."""
    parser = ParserConfiguration(maximum_allocation_size=ALLOCATION_LIMIT)
    return await EpConnection.connect(address, parser=parser, **settings)


async def fresh_large(connection: EpConnection) -> Any:
    """The node keeps its state, so each test starts from ``Reset``: the tensor is replaced,
    which this client is told with a head."""
    large = await connection.get("sys/large")
    before = large.age("Weights")
    await large.Reset()
    await eventually(lambda: large.age("Weights") > before)
    return large


async def node_values(large: Any) -> list[Any]:
    """The tensor as the node holds it, row by row."""
    values: list[Any] = []
    for row in range(ROWS):
        values.extend(await large.Row(row))
    return values


async def test_the_tensor_of_a_dotnet_node_arrives_as_a_head(dotnet_node: str) -> None:
    async with await connect(dotnet_node) as connection:
        large = await connection.get("sys/large")
        # As the attach reply gave them: a head, and the small tensor with its elements.
        assert large.Weights is None
        assert large.get_tensor_head("Weights") == TensorHead(t.f32, (ROWS, COLUMNS))
        assert large.get_tensor_head("Weights").byte_length == TOTAL_BYTES
        assert large.tensor_state("Weights") is TensorState.UNLOADED
        assert large.get_tensor_head("Plain") is None
        plain = as_tensor(large.Plain)
        assert plain is not None and str(plain) == "Tensor<Float32>[2,3]"

        # A whole value above the limit is a head in a notification too.
        seen: list[PropertyModification] = []
        large.on_modification("Weights", seen.append)
        before = large.age("Weights")
        await large.Reset()
        await eventually(lambda: bool(seen))
        assert seen[0].head == TensorHead(t.f32, (ROWS, COLUMNS))
        assert seen[0].value is None and seen[0].region_offset is None
        assert seen[0].age == large.age("Weights") > before
        assert large.Weights is None
        assert large.tensor_state("Weights") is TensorState.UNLOADED


async def test_a_region_of_an_unloaded_tensor_of_a_dotnet_node(dotnet_node: str) -> None:
    async with await connect(dotnet_node) as connection:
        large = await fresh_large(connection)
        region = as_tensor(await large.get_region("Weights", (5, 0), (2, COLUMNS)))
        assert region is not None and str(region) == "Tensor<Float32>[2,256]"
        assert region.values() == rows(INITIAL, 5, 2)
        corner = await large.get_region("Weights", (63, 254), (1, 2))
        assert values_of(corner) == [8191.0, 8191.5]
        # Nothing was loaded by it.
        assert large.Weights is None
        assert large.tensor_state("Weights") is TensorState.UNLOADED

        # 20 rows are 20480 bytes, above what this client said it allocates.
        with pytest.raises(AsyncException) as too_large:
            await large.get_region("Weights", (0, 0), (20, COLUMNS))
        assert too_large.value.type == ErrorType.EXCEPTION
        assert too_large.value.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
        assert (
            "Composed tensor would allocate 20480 bytes at the peer, exceeding its advertised "
            "16384-byte limit." in str(too_large.value)
        )


async def test_load_tensor_reads_the_tensor_of_a_dotnet_node(dotnet_node: str) -> None:
    async with await connect(dotnet_node, tensor_chunk_size=CHUNK) as connection:
        large = await fresh_large(connection)
        progress: list[tuple[int, int]] = []
        loaded = await large.load_tensor("Weights", lambda done, total: progress.append((done, total)))
        assert values_of(loaded) == INITIAL
        assert large.Weights is loaded
        assert large.get_tensor_head("Weights") is None
        assert large.tensor_state("Weights") is TensorState.LOADED
        assert [done for done, _ in progress] == [
            CHUNK * n for n in range(1, TOTAL_BYTES // CHUNK + 1)
        ]
        assert all(size == TOTAL_BYTES for _, size in progress)
        assert await large.Checksum() == checksum(INITIAL)

        # The loaded copy stays live: a region that fits comes with its elements...
        await large.FillRows(2, 1, 5.0)
        await eventually(lambda: rows(values_of(large.Weights), 2) == [5.0] * COLUMNS)
        # ...and one that does not as a head, whose box this client reads.
        seen: list[PropertyModification] = []
        large.on_modification("Weights", seen.append)
        await large.FillRows(8, 40, 7.0)
        await eventually(lambda: bool(seen) and seen[-1].head is None)
        assert seen[0].head == TensorHead(t.f32, (40, COLUMNS))
        assert seen[0].region_offset == (8, 0)
        expected = list(INITIAL)
        expected[2 * COLUMNS : 3 * COLUMNS] = [5.0] * COLUMNS
        expected[8 * COLUMNS : 48 * COLUMNS] = [7.0] * (40 * COLUMNS)
        assert values_of(large.Weights) == expected
        assert await large.Checksum() == checksum(expected)
        assert not large._unsynchronized


@pytest.mark.parametrize("chunk", [1024, 4096])
async def test_a_load_while_a_dotnet_node_writes_ends_with_its_tensor(
    dotnet_node: str, chunk: int
) -> None:
    async with await connect(
        dotnet_node, tensor_chunk_size=chunk, tensor_fetch_window=2
    ) as connection:
        large = await fresh_large(connection)
        loading = asyncio.ensure_future(large.load_tensor("Weights"))
        # Rows change on the node while the chunks are read: some before their chunk was
        # read, some after, one of them twice, and a box of several rows.
        writes = [(0, 1, 11.0), (63, 1, 12.0), (30, 3, 13.0), (5, 1, 14.0), (31, 1, 15.0)]
        for row, count, value in writes:
            await large.FillRows(row, count, value)
            await asyncio.sleep(0)
        loaded = await asyncio.wait_for(loading, 30)
        assert large.Weights is loaded
        # And once more when the copy is loaded.
        await large.FillRows(40, 2, 16.0)

        expected = list(INITIAL)
        for row, count, value in [*writes, (40, 2, 16.0)]:
            expected[row * COLUMNS : (row + count) * COLUMNS] = [value] * (count * COLUMNS)
        await eventually(
            lambda: large.tensor_state("Weights") is TensorState.LOADED
            and values_of(large.Weights) == expected
        )
        # What the node itself holds.
        assert await node_values(large) == expected
        assert await large.Checksum() == checksum(expected)
        assert not large._unsynchronized and not large._resynchronizing


async def test_a_region_write_to_a_dotnet_node(dotnet_node: str) -> None:
    async with (
        await connect(dotnet_node, tensor_chunk_size=CHUNK) as connection,
        await connect(dotnet_node) as other,
    ):
        large = await fresh_large(connection)
        watcher = await other.get("sys/large")
        await large.load_tensor("Weights")
        seen: list[PropertyModification] = []
        large.on_modification("Weights", seen.append)
        told: list[PropertyModification] = []
        watcher.on_modification("Weights", told.append)
        age = large.age("Weights")

        revision = await large.set_region("Weights", (7, 0), row_of(5))
        assert revision == age + 1
        # The write comes back as a region update, to the writer and to everyone else.
        await eventually(lambda: bool(seen) and bool(told))
        assert seen[0].region_offset == (7, 0) and seen[0].head is None
        assert seen[0].region is not None
        assert values_of(seen[0].region.value) == [5.0] * COLUMNS
        assert seen[0].age == large.age("Weights") == revision
        assert rows(values_of(large.Weights), 6, 3) == (
            rows(INITIAL, 6) + [5.0] * COLUMNS + rows(INITIAL, 8)
        )
        # The other client holds no elements: the region only advances its age.
        assert watcher.Weights is None and watcher.age("Weights") == revision
        assert told[0].region_offset == (7, 0)

        # The node has the elements.
        assert list(await large.Row(7)) == [5.0] * COLUMNS
        assert list(await large.Row(8)) == rows(INITIAL, 8)
        assert values_of(await watcher.get_region("Weights", (7, 254), (2, 2))) == [
            5.0,
            5.0,
            INITIAL[8 * COLUMNS + 254],
            INITIAL[8 * COLUMNS + 255],
        ]


async def test_a_conditional_region_write_to_a_dotnet_node(dotnet_node: str) -> None:
    async with await connect(dotnet_node) as connection:
        large = await fresh_large(connection)
        seen = large.age("Weights")
        # An unloaded tensor is written by regions too.
        first = await large.set_region("Weights", (7, 0), row_of(5))
        await eventually(lambda: large.age("Weights") == first)

        # A write that builds on a revision the property has left.
        with pytest.raises(AsyncException) as conflict:
            await large.set_region("Weights", (2, 0), row_of(8), base_age=seen)
        assert conflict.value.type == ErrorType.EXCEPTION
        assert conflict.value.code == ExceptionCode.REVISION_CONFLICT
        assert (
            f"Property `Weights` is at revision {first} and the write builds on revision {seen}."
            in str(conflict.value)
        )
        assert list(await large.Row(2)) == rows(INITIAL, 2)
        assert large.age("Weights") == first

        # And the same write on the revision the property has.
        retried = await large.set_region(
            "Weights", (2, 0), row_of(8), base_age=large.age("Weights")
        )
        assert retried == first + 1
        await eventually(lambda: large.age("Weights") == retried)
        assert list(await large.Row(2)) == [8.0] * COLUMNS


async def test_region_writes_a_dotnet_node_refuses(dotnet_node: str) -> None:
    async with await connect(dotnet_node) as connection:
        large = await fresh_large(connection)
        age = large.age("Weights")

        with pytest.raises(AsyncException) as plain:
            await large.set_region("Plain", (0, 0), Tensor.from_values(t.f32, (1, 1), [1]))
        assert plain.value.type == ErrorType.EXCEPTION
        assert "Property `Plain` does not accept region writes." in str(plain.value)

        # What the proxy can see is refused before anything is sent, with the node's words.
        with pytest.raises(ValueError, match="cannot take a region of Tensor<Float64>"):
            await large.set_region("Weights", (0, 0), Tensor.from_values(t.f64, (1, 1), [1]))
        with pytest.raises(ValueError, match="Tensor<Float32>\\[64,256\\]"):
            await large.set_region("Weights", (ROWS, 0), row_of(1))

        assert await large.Checksum() == checksum(INITIAL)
        assert large.age("Weights") == age


# ---- the esiur-dotnet client and a Python node -------------------------------------------------


class Large(Resource):
    """What interop/LargeTensorClient.cs expects at ``sys/large``."""

    weights = Property(
        t.tensor(t.f32, (ROWS, COLUMNS)),
        default_factory=lambda: Tensor.from_values(t.f32, (ROWS, COLUMNS), INITIAL),
        region_writable=True,
    )
    plain = Property(
        t.tensor(t.f32, (2, 3)),
        default_factory=lambda: Tensor.from_values(t.f32, (2, 3), [0] * 6),
    )

    def __init__(self) -> None:
        super().__init__()
        self.written: list[TensorRegion] = []

    def on_region_writing(self, name: str, region: TensorRegion, sender: Any) -> None:
        self.written.append(region)


@pytest_asyncio.fixture
async def python_node() -> AsyncIterator[tuple[EpServer, Large]]:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    large = await warehouse.put("sys/large", Large())
    await warehouse.open()
    server = await EpServer.listen(warehouse, port=0)
    try:
        yield server, large
    finally:
        await server.close()
        await warehouse.close()


async def test_the_dotnet_client_uses_the_large_tensor_of_a_python_node(
    python_node: tuple[EpServer, Large],
) -> None:
    server, large = python_node
    stdout, report = await run_dotnet_client(server.port, "large")
    lines = [line.strip() for line in stdout.splitlines()]

    def line(prefix: str) -> str:
        found = [text for text in lines if text.startswith(prefix)]
        assert len(found) == 1, f"{prefix}: {report}"
        return found[0]

    # Every line the client has, in its order.
    steps = ["HEAD", "REGION-OK", "LOADED", "WROTE", "CONFLICT", "CONDITIONAL", "REFUSED"]
    printed = [text.split()[0] for text in lines if text.startswith("ESIUR-DOTNET-LARGE-")]
    assert printed == [f"ESIUR-DOTNET-LARGE-{step}" for step in steps], report

    assert line("ESIUR-DOTNET-LARGE-HEAD") == f"ESIUR-DOTNET-LARGE-HEAD 64x256 {TOTAL_BYTES}"
    assert line("ESIUR-DOTNET-LARGE-LOADED") == f"ESIUR-DOTNET-LARGE-LOADED {ROWS * COLUMNS}"
    # The tensor was never changed before, so the two writes are the revisions 1 and 2.
    assert line("ESIUR-DOTNET-LARGE-WROTE") == "ESIUR-DOTNET-LARGE-WROTE 1"
    assert (
        "Property `weights` is at revision 1 and the write builds on revision 0."
        in line("ESIUR-DOTNET-LARGE-CONFLICT")
    )
    assert line("ESIUR-DOTNET-LARGE-CONDITIONAL") == "ESIUR-DOTNET-LARGE-CONDITIONAL 2"
    assert "Property `plain` does not accept region writes." in line("ESIUR-DOTNET-LARGE-REFUSED")

    # What the client wrote is what this node holds.
    expected = list(INITIAL)
    expected[7 * COLUMNS : 8 * COLUMNS] = [5.0] * COLUMNS
    expected[2 * COLUMNS : 3 * COLUMNS] = [8.0] * COLUMNS
    assert values_of(large.weights) == expected
    assert [(region.offset, region.value.shape) for region in large.written] == [
        ((7, 0), (1, COLUMNS)),
        ((2, 0), (1, COLUMNS)),
    ]
    assert large.instance is not None
    assert large.instance.age_of(0) == 2 and large.instance.age_of(1) == 0
    assert values_of(large.plain) == [0] * 6


# ---- leased arguments and results with esiur-dotnet (docs/tensor-arguments.md) ----------------


def counting(rows: int, columns: int) -> Tensor:
    """A float tensor whose element ``i`` is ``i``, as ``Ramp`` of LeaseProbe makes them."""
    return Tensor(t.f32, (rows, columns), array("f", range(rows * columns)).tobytes())


def triangle(n: int) -> float:
    return n * (n - 1) / 2


def float_total(value: Any) -> float:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return float(sum(array("f", bytes(tensor.to_bytes()))))


async def test_a_python_caller_leases_an_8_mib_argument_to_a_dotnet_node(dotnet_node: str) -> None:
    # sys/lease is interop/LeaseProbe.cs at the default limits, which allocate below 8 MiB.
    async with await EpConnection.connect(dotnet_node) as client:
        probe = await client.get("sys/lease")
        calls = await probe.Calls()
        big = counting(2048, 1024)
        assert await asyncio.wait_for(probe.Total(big), 30) == triangle(2048 * 1024)
        assert client.leases.owned_count == 0  # ended with the reply
        # Runs of one type, the second leased between two inline tensors.
        small = counting(2, 2)
        result = await asyncio.wait_for(probe.Three(small, big, small), 30)
        assert result == 6 + 1000 * triangle(2048 * 1024) + 6_000_000
        assert client.leases.owned_count == 0
        assert await probe.Calls() == calls + 2


async def test_a_python_caller_loads_a_16_mib_result_a_dotnet_node_leases(dotnet_node: str) -> None:
    async with await EpConnection.connect(dotnet_node) as client:
        probe = await client.get("sys/lease")
        made = as_tensor(await asyncio.wait_for(probe.Ramp(4096, 1024), 30))
        assert made is not None and made.shape == (4096, 1024)
        assert float_total(made) == triangle(4096 * 1024)
        assert client.leases.held_count == 0  # loaded, then released


async def test_handles_between_a_python_caller_and_a_dotnet_node(dotnet_node: str) -> None:
    parser = ParserConfiguration(maximum_allocation_size=8 * 1024)
    async with await EpConnection.connect(
        dotnet_node, inline_tensor_limit=1024, parser=parser
    ) as client:
        probe = await client.get("sys/lease")
        # A TensorLease parameter of the node reads one region of the caller's tensor.
        assert await probe.Corner(counting(64, 64)) == 65 + 66
        await eventually(lambda: client.leases.owned_count == 0)
        # The handle API: a region read, then the handle returned to the node, which reads
        # nothing of it.
        handle = await probe.call_leased("Ramp", 64, 64)
        assert isinstance(handle, TensorLease)
        assert str(handle.head) == "Tensor<Float32>[64,64]"
        region = as_tensor(await handle.get_region((1, 1), (1, 2)))
        assert region is not None and region.values() == [65, 66]
        assert await probe.Total(handle) == triangle(64 * 64)
        assert not handle.is_ended
        handle.release()


async def test_a_dotnet_node_refuses_an_argument_above_its_declared_maximum(
    dotnet_node: str,
) -> None:
    async with await EpConnection.connect(dotnet_node, inline_tensor_limit=1024) as client:
        probe = await client.get("sys/lease")
        calls = await probe.Calls()
        with pytest.raises(AsyncException) as refused:
            await asyncio.wait_for(probe.Bounded(counting(32, 32)), 10)
        assert refused.value.type == ErrorType.MANAGEMENT
        assert refused.value.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
        assert (
            "is declared at most 1024 bytes and cannot hold Tensor<Float32>[32,32] (4096 bytes)."
            in str(refused.value)
        )
        assert await probe.Calls() == calls
        await eventually(lambda: client.leases.owned_count == 0)


class LeaseNode(Resource):
    """What interop/LeaseClient.cs expects at ``sys/lease``."""

    @function(t.f64, [t.tensor(t.f32)])
    def total(self, x: Tensor) -> float:
        return float_total(x)

    @function(t.tensor(t.f32), [t.i32, t.i32])
    def ramp(self, rows: int, columns: int) -> Tensor:
        return counting(rows, columns)


async def test_the_dotnet_client_leases_arguments_and_results_with_a_python_node() -> None:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/lease", LeaseNode())
    await warehouse.open()
    # The node leases results above 1024 bytes; the client leases arguments above 1024 bytes.
    server = await EpServer.listen(warehouse, port=0, inline_tensor_limit=1024)
    try:
        stdout, report = await run_dotnet_client(server.port, "lease")
        printed = [
            line.strip().split()[0]
            for line in stdout.splitlines()
            if line.startswith("ESIUR-DOTNET-LEASE-")
        ]
        assert printed == [
            "ESIUR-DOTNET-LEASE-ARGUMENT-OK",
            "ESIUR-DOTNET-LEASE-RESULT-OK",
            "ESIUR-DOTNET-LEASE-OK",
        ], report
    finally:
        await server.close()
        await warehouse.close()


# ---- FP8 tensors and Esiur.QuantizedTensor with esiur-dotnet (docs/tensor-quantized.md) -------
#
# sys/quantized of the node is interop/QuantizedProbe.cs: Small (Tensor<Float8E4M3>), Wide
# (Tensor<Float8E5M2>), Weights (the first example under "Bytes"), NegateAndDouble and Broken,
# whose result breaks rule 3.


def bytes_of(value: Any) -> list[int]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return list(tensor.to_bytes())


def floats_of(value: Any) -> list[float]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return [float(item) for item in tensor.values()]


def f32_of(values: list[float]) -> list[float]:
    """The values as Float32 holds them."""
    return list(array("f", values))


async def test_a_python_client_with_no_registry_reads_fp8_and_quantized_properties_of_dotnet(
    dotnet_node: str,
) -> None:
    # The interop milestone: a record defined by the other side, decoded by a client with no
    # registry of its own; the well-known definition needs no fetch.
    async with await EpConnection.connect(dotnet_node) as client:
        assert client.registry is None and client.warehouse is None
        probe = await client.get("sys/quantized")
        small = as_tensor(probe.Small)
        assert small is not None and (small.element, small.shape) == (t.f8e4m3.identifier, (6,))
        assert bytes_of(small) == [0x38, 0xC0, 0x7E, 0x7F, 0x01, 0x80]
        wide = as_tensor(probe.Wide)
        assert wide is not None and (wide.element, wide.shape) == (t.f8e5m2.identifier, (6,))
        assert bytes_of(wide) == [0x3C, 0xC0, 0x7B, 0x7C, 0x7E, 0x01]
        weights = probe.Weights
        assert isinstance(weights, QuantizedTensor)
        assert weights.Blocks == [1, 0] and weights.ZeroPoint is None
        assert (weights.Packing, weights.Width) == (0, 0)
        assert as_tensor(weights.Values).element == t.i8.identifier  # type: ignore[union-attr]
        weights.validate()
        assert floats_of(weights.dequantize()) == [0.5, -1, 1.5, -1, 1.25, -1.5]
        # The resource's type was fetched; the record's never was.
        assert not any(is_well_known_id(type_id) for type_id in client._typedefs)


@pytest.mark.parametrize(
    ("element", "values"),
    [(t.f8e4m3, E4M3_VALUES), (t.f8e5m2, E5M2_VALUES)],
    ids=["Float8E4M3", "Float8E5M2"],
)
async def test_a_dotnet_function_negates_fp8_values_of_a_python_record(
    dotnet_node: str, element: Any, values: list[int]
) -> None:
    async with await EpConnection.connect(dotnet_node) as client:
        probe = await client.get("sys/quantized")
        result = await asyncio.wait_for(probe.NegateAndDouble(fp8_record(element, values)), 10)
        assert isinstance(result, QuantizedTensor)
        assert as_tensor(result.Values).element == element.identifier  # type: ignore[union-attr]
        # 1, NaN, -0, the largest finite value and the smallest subnormal, signs changed.
        assert bytes_of(result.Values) == [byte ^ 0x80 for byte in values]
        assert floats_of(result.Scale) == [1.0]
        assert result.Blocks is None and result.ZeroPoint is None

    # A per-axis E5M2 record: the blocks and every scale come back.
    async with await EpConnection.connect(dotnet_node) as client:
        probe = await client.get("sys/quantized")
        record = QuantizedTensor(
            Blocks=[0, 1],
            Scale=Tensor.from_values(t.f32, (5,), [0.5, 3, 0.125, 7, 1.5]),
            Values=Tensor(t.f8e5m2, (1, 5), bytes(E5M2_VALUES)),
        )
        result = await asyncio.wait_for(probe.NegateAndDouble(record), 10)
        assert result.Blocks == [0, 1]
        assert bytes_of(result.Values) == [byte ^ 0x80 for byte in E5M2_VALUES]
        assert floats_of(result.Scale) == [1, 6, 0.25, 14, 3]


async def test_per_channel_int8_values_are_leased_to_dotnet_and_back(dotnet_node: str) -> None:
    # 8 KiB of values: above this client's inline limit (position 6), and above the allocation
    # it advertises, so the node leases the result's Values too (position 8).
    parser = ParserConfiguration(maximum_allocation_size=2048)
    async with await EpConnection.connect(
        dotnet_node, inline_tensor_limit=1024, parser=parser
    ) as client:
        served: list[int] = []
        serve_read = client.leases.serve_read

        def counted(callback_id: int, tdu: Any) -> None:
            served.append(callback_id)
            serve_read(callback_id, tdu)

        client.leases.serve_read = counted  # type: ignore[method-assign]
        probe = await client.get("sys/quantized")
        record = per_channel(128, 64)
        result = await asyncio.wait_for(probe.NegateAndDouble(record), 20)
        assert served, "the node read the leased Values"
        assert isinstance(result, QuantizedTensor) and result.Blocks == [1, 0]
        assert as_tensor(result.Values).element == t.i8.identifier  # type: ignore[union-attr]
        assert as_tensor(result.Values).shape == (128, 64)  # type: ignore[union-attr]
        assert bytes_of(result.Values) == bytes_of(record.Values)
        assert floats_of(result.Scale) == f32_of([2 * v for v in floats_of(record.Scale)])
        await eventually(lambda: client.leases.owned_count == client.leases.held_count == 0)

        # The handle API: the record with a TensorLease in its leased field, which from_leased
        # loads.
        negate = probe.typedef.find_function("NegateAndDouble").index
        leased = await asyncio.wait_for(client.invoke_leased(probe.instance_id, negate, record), 20)
        assert isinstance(leased, QuantizedTensor)
        assert isinstance(leased.Values, TensorLease)
        assert leased.Values.head == TensorHead(t.i8, (128, 64))
        whole = await asyncio.wait_for(QuantizedTensor.from_leased(leased), 20)
        assert bytes_of(whole.Values) == bytes_of(record.Values)
        leased.Values.release()
        await eventually(lambda: client.leases.owned_count == client.leases.held_count == 0)


async def test_a_record_that_breaks_the_rules_is_refused_by_dotnet_and_by_python_with_one_message(
    dotnet_node: str,
) -> None:
    async with await EpConnection.connect(dotnet_node, inline_tensor_limit=1024) as client:
        probe = await client.get("sys/quantized")
        # On send, here.
        with pytest.raises(QuantizedTensorError, match="Width` must be 0 without a packing"):
            probe.NegateAndDouble(broken())
        # On receipt, by the esiur-dotnet node, with the same message.
        with pytest.raises(AsyncException) as inline:
            await asyncio.wait_for(probe.NegateAndDouble(unchecked(broken())), 10)
        assert (inline.value.type, inline.value.code, inline.value.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            BROKEN,
        )
        # The same with leased Values: refused from the head, before any of it is read.
        served: list[int] = []
        serve_read = client.leases.serve_read

        def counted(callback_id: int, tdu: Any) -> None:
            served.append(callback_id)
            serve_read(callback_id, tdu)

        client.leases.serve_read = counted  # type: ignore[method-assign]
        big = broken()
        big.Values = Tensor(t.i8, (64, 64), bytes(64 * 64))
        big = unchecked(big)
        with pytest.raises(AsyncException) as leased:
            await asyncio.wait_for(probe.NegateAndDouble(big), 10)
        assert (leased.value.type, leased.value.code, leased.value.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            BROKEN,
        )
        assert served == []
        await eventually(lambda: client.leases.owned_count == 0)
        # A result that breaks rule 3 is answered as an execution error by the node.
        with pytest.raises(AsyncException) as result:
            await asyncio.wait_for(probe.Broken(), 10)
        assert (result.value.type, result.value.code, result.value.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            "QuantizedTensor `Scale` must not be null.",
        )


class QuantizedNode(Resource):
    """What interop/QuantizedClient.cs expects at ``sys/quantized``: the same surface as
    QuantizedProbe.cs, under the names of the esiur-ts node."""

    # 1, -2, 448, NaN, the smallest subnormal and -0.
    small = Property(
        t.tensor(t.f8e4m3),
        default_factory=lambda: Tensor(t.f8e4m3, (6,), bytes([0x38, 0xC0, 0x7E, 0x7F, 0x01, 0x80])),
    )
    # 1, -2, 57344, +Infinity, NaN and the smallest subnormal.
    wide = Property(
        t.tensor(t.f8e5m2),
        default_factory=lambda: Tensor(t.f8e5m2, (6,), bytes([0x3C, 0xC0, 0x7B, 0x7C, 0x7E, 0x01])),
    )
    # The first example under "Bytes": per-channel Int8 weights.
    weights = Property(
        t.quantized_tensor,
        default_factory=lambda: QuantizedTensor(
            Blocks=[1, 0],
            Scale=Tensor.from_values(t.f32, (2,), [0.5, 0.25]),
            Values=Tensor.from_values(t.i8, (2, 3), [1, -2, 3, -4, 5, -6]),
        ),
    )

    @function(t.quantized_tensor, [t.quantized_tensor], name="negateAndDouble")
    def negate_and_double(self, record: QuantizedTensor) -> QuantizedTensor:
        record.validate()
        values = as_tensor(record.Values)
        scale = as_tensor(record.Scale)
        assert values is not None and scale is not None
        fp8 = values.element in (t.f8e4m3.identifier, t.f8e5m2.identifier)
        return QuantizedTensor(
            Blocks=record.Blocks,
            Packing=record.Packing,
            Scale=Tensor.from_values(t.f32, scale.shape, [2 * v for v in scale.values()]),
            Values=(
                Tensor(values.element, values.shape, bytes(b ^ 0x80 for b in values.to_bytes()))
                if fp8
                else values
            ),
            Width=record.Width,
            ZeroPoint=record.ZeroPoint,
        )

    @function(t.quantized_tensor)
    def broken(self) -> QuantizedTensor:
        """A result that breaks rule 3: this node refuses to send it."""
        return QuantizedTensor(Values=Tensor.from_values(t.i8, (2,), [1, 2]))


async def test_the_dotnet_client_exchanges_fp8_tensors_and_quantized_records_with_a_python_node() -> (
    None
):
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/quantized", QuantizedNode())
    await warehouse.open()
    # The node leases results above 1024 bytes; the client leases arguments above 1024 bytes.
    server = await EpServer.listen(warehouse, port=0, inline_tensor_limit=1024)
    try:
        stdout, report = await run_dotnet_client(server.port, "quantized")
        printed = [
            line.strip().split()[0]
            for line in stdout.splitlines()
            if line.startswith("ESIUR-DOTNET-QUANTIZED-")
        ]
        assert printed == [
            "ESIUR-DOTNET-QUANTIZED-PROPERTIES-OK",
            "ESIUR-DOTNET-QUANTIZED-FP8-OK",
            "ESIUR-DOTNET-QUANTIZED-LEASED-OK",
            "ESIUR-DOTNET-QUANTIZED-OK",
        ], report
    finally:
        await server.close()
        await warehouse.close()


# ---- ragged tensors with esiur-dotnet (docs/tensor-ragged.md) ----------------------------------
#
# sys/ragged of the node is interop/RaggedProbe.cs: Tokens, a region-writable
# Ragged<Float32>[*,~] of rows of 2, 3 and 1 entries, element i being i; Large, a region-writable
# Ragged<Float32>[*,~,256] of rows of 10, 0, 20 and 10 entries (40 KiB, above the allocation
# limit of these clients); Total(x), the sum of the elements; and Make(rows), rows of
# 0, 10 and 20 entries in turn. A client with SetProperty permission may write them.

WIDTH = 256


def ragged_counting(lengths: list[int], width: int | None = None) -> RaggedTensor:
    """RaggedLive.Counting of RaggedProbe.cs: rows of ``lengths`` entries, ``width`` elements
    to an entry; element ``i`` is ``i``."""
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    last = offsets[-1]
    tail = () if width is None else (width,)
    values = Tensor.from_values(
        t.f32, (last, *tail), [float(i) for i in range(last * (width or 1))]
    )
    return RaggedTensor(t.f32, (len(lengths), RAGGED, *tail), [offsets], values)


def offsets_of(value: RaggedTensor) -> list[list[int]]:
    return [list(value.offset_values(i)) for i in range(len(value.offset_lists))]


async def ragged_client(address: str, **settings: Any) -> EpConnection:
    """The client of interop/tensor-ragged.test.ts: 16 KiB in one value, arguments above 1024
    bytes leased."""
    parser = ParserConfiguration(maximum_allocation_size=ALLOCATION_LIMIT)
    return await EpConnection.connect(
        address, parser=parser, **({"inline_tensor_limit": 1024} | settings)
    )


async def test_ragged_properties_of_a_dotnet_node(dotnet_node: str) -> None:
    async with await ragged_client(dotnet_node) as client:
        probe = await client.get("sys/ragged")
        large_type = probe.typedef.find_property("Large").value_type  # type: ignore[union-attr]
        assert str(large_type) == f"Ragged<Float32>[*,~,{WIDTH}]"
        tokens = probe.Tokens
        assert isinstance(tokens, RaggedTensor)
        assert str(tokens) == "Ragged<Float32>[3,~]"
        assert offsets_of(tokens) == [[0, 2, 5, 6]]

        # Above this client's allocation limit: a ragged head with its offsets.
        assert probe.Large is None
        assert probe.tensor_state("Large") is TensorState.UNLOADED
        head = probe.get_tensor_head("Large")
        assert isinstance(head, TensorHead) and head.ragged is not None
        assert head.shape == (40, WIDTH)
        assert head.describe_with_values() == (
            f"Ragged<Float32>[4,~,{WIDTH}] with values Tensor<Float32>[40,{WIDTH}]"
        )
        assert list(head.ragged.offset_values(0)) == [0, 10, 10, 30, 40]

        large = ragged_counting([10, 0, 20, 10], WIDTH)
        # Rows of the head: one region of its values tensor.
        rows = await asyncio.wait_for(probe.get_rows("Large", 0, 2), 20)
        assert str(rows) == f"Ragged<Float32>[2,~,{WIDTH}]"
        assert rows == large.slice_rows(0, 2)
        assert await asyncio.wait_for(probe.get_rows("Large", 3, 1), 20) == large.slice_rows(3, 1)
        assert str(await probe.get_rows("Large", 4, 0)) == f"Ragged<Float32>[0,~,{WIDTH}]"

        loaded = await asyncio.wait_for(probe.load_tensor("Large"), 20)
        assert isinstance(loaded, RaggedTensor) and loaded == large
        assert probe.tensor_state("Large") is TensorState.LOADED


async def test_rows_written_to_a_dotnet_node(dotnet_node: str) -> None:
    async with await ragged_client(dotnet_node) as client:
        probe = await client.get("sys/ragged")
        before = probe.Tokens.values_tensor.values()
        revision = await asyncio.wait_for(probe.set_rows("Tokens", 1, [[20, 21, 22], [23]]), 10)
        await eventually(lambda: probe.age("Tokens") >= revision)
        assert probe.Tokens.values_tensor.values() == [before[0], before[1], 20, 21, 22, 23]
        assert offsets_of(probe.Tokens) == [[0, 2, 5, 6]]
        with pytest.raises(ValueError) as lengths:
            await probe.set_rows("Tokens", 1, [[1], [2]])
        assert str(lengths.value) == (
            "Item [0] has 1 entries where the offsets of `Tokens` give 3; SetRows keeps the row "
            "lengths."
        )
        # A region of the values tensor, sent back as a region update.
        await asyncio.wait_for(
            probe.set_region("Tokens", (0,), Tensor.from_values(t.f32, (2,), [0, 1])), 10
        )
        await eventually(lambda: probe.Tokens.values_tensor.values()[:2] == [0, 1])
        # The node refuses a ragged value as the value of a region.
        index = probe.typedef.find_property("Tokens").index  # type: ignore[union-attr]
        with pytest.raises(AsyncException) as refused:
            await asyncio.wait_for(
                client.set_property_region(probe.instance_id, index, None, (0,), ragged_counting([1])),
                10,
            )
        assert refused.value.type == ErrorType.MANAGEMENT
        assert refused.value.code == ExceptionCode.PARSE_ERROR


async def test_ragged_arguments_and_results_with_a_dotnet_node(dotnet_node: str) -> None:
    async with await ragged_client(dotnet_node) as client:
        probe = await client.get("sys/ragged")
        assert await asyncio.wait_for(probe.Total(ragged_counting([2, 3, 1])), 10) == 15
        # The values are above the inline limit: leased, the offsets inline.
        large = ragged_counting([10, 0, 20, 10], WIDTH)
        expected = float(sum(large.values_tensor.values()))
        assert await asyncio.wait_for(probe.Total(large), 20) == expected
        # Above this client's allocation limit, the node leases the result, which is loaded.
        made = await asyncio.wait_for(probe.Make(3), 20)
        assert isinstance(made, RaggedTensor)
        assert str(made) == f"Ragged<Float32>[3,~,{WIDTH}]"
        assert offsets_of(made) == [[0, 0, 10, 30]]
        assert made.values_tensor.shape == (30, WIDTH)
        # Under the handle API: the head with its offsets, regions of the values tensor.
        handle = await asyncio.wait_for(probe.call_leased("Make", 3), 20)
        assert isinstance(handle, TensorLease) and handle.head.ragged is not None
        assert str(handle.head) == f"Ragged<Float32>[3,~,{WIDTH}]"
        region = await asyncio.wait_for(handle.get_region((10, 0), (1, 2)), 20)
        assert values_of(region) == [float(10 * WIDTH), float(10 * WIDTH + 1)]
        handle.release()
        await eventually(lambda: client.leases.owned_count == client.leases.held_count == 0)


async def test_a_ragged_property_unfit_for_a_dotnet_client_and_its_rows(dotnet_node: str) -> None:
    """docs/tensor-type.md, "Slow subscribers", on the esiur-dotnet node: a whole value whose
    offsets pass one client's limits leaves the property unfit for that client; the regions
    after it are not sent to it, so the copy it holds is not resynchronized and the resource
    keeps its attachment. GetRows then cannot have the node's revision."""
    writer = await ragged_client(dotnet_node)
    # Takes a row of Large in one value, and not offsets of more than 3071 rows.
    small = await EpConnection.connect(
        dotnet_node, parser=ParserConfiguration(maximum_allocation_size=12 * 1024)
    )
    probe: Any = None
    try:
        probe = await writer.get("sys/ragged")
        watched = await small.get("sys/ragged")
        lost: list[Any] = []
        small.on_resource_lost = lambda resource, error: lost.append((resource, error))
        held = watched.age("Large")
        assert watched.tensor_state("Large") is TensorState.UNLOADED
        # A first row of 10 entries and 3072 empty ones: offsets of 12292 bytes.
        many = ragged_counting([10] + [0] * 3072, WIDTH)
        await asyncio.wait_for(probe.set("Large", many), 20)
        await eventually(lambda: probe.age("Large") > held)
        await asyncio.wait_for(
            probe.set_region("Large", (0, 0), Tensor.from_values(t.f32, (1, 1), [-1])), 10
        )
        await eventually(lambda: probe.age("Large") > held + 1)
        written = probe.age("Large")
        # The resource keeps its attachment: a region of another property still arrives.
        await asyncio.wait_for(
            probe.set_region("Tokens", (0,), Tensor.from_values(t.f32, (1,), [-5])), 10
        )
        await eventually(lambda: watched.Tokens.values_tensor.values()[0] == -5)
        assert watched.age("Large") == held
        assert not watched._unsynchronized and not watched._resynchronizing
        assert watched.attached and not lost

        with pytest.raises(RuntimeError) as unread:
            await asyncio.wait_for(watched.get_rows("Large", 0, 1), 20)
        assert str(unread.value) == (
            f"The rows of `Large` cannot be read: the node has revision {written} of the "
            f"property and this proxy holds revision {held}."
        )
        # The node gave up the attachment for the whole state and refused it again (rule 6).
        assert not watched.attached
        assert len(lost) == 1 and lost[0][0] is watched
        assert lost[0][1].code == ExceptionCode.PARSER_LIMIT_EXCEEDED
    finally:
        # The node keeps its state: the next test finds the values it started with.
        if probe is not None:
            await asyncio.wait_for(probe.set("Large", ragged_counting([10, 0, 20, 10], WIDTH)), 20)
            await asyncio.wait_for(probe.set("Tokens", ragged_counting([2, 3, 1])), 10)
        small.close()
        writer.close()
        await small.wait_closed()
        await writer.wait_closed()


class RaggedNode(Resource):
    """What interop/RaggedClient.cs expects at ``sys/ragged``: the surface of RaggedProbe.cs
    under the names of the esiur-ts node."""

    tokens = Property(
        t.ragged(t.f32, (None, RAGGED)),
        default_factory=lambda: ragged_counting([2, 3, 1]),
        region_writable=True,
    )
    large = Property(
        t.ragged(t.f32, (None, RAGGED, WIDTH)),
        default_factory=lambda: ragged_counting([10, 0, 20, 10], WIDTH),
        region_writable=True,
    )

    @function(t.f64, [t.ragged(t.f32)])
    def total(self, x: RaggedTensor) -> float:
        return float(sum(x.values_tensor.values()))

    @function(t.ragged(t.f32, (None, RAGGED, WIDTH)), [t.i32])
    def make(self, rows: int) -> RaggedTensor:
        return ragged_counting([i % 3 * 10 for i in range(rows)], WIDTH)


async def test_the_dotnet_client_uses_the_ragged_tensors_of_a_python_node() -> None:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    node = RaggedNode()
    await warehouse.put("sys/ragged", node)
    await warehouse.open()
    # The node leases results above 1024 bytes; the client takes 16 KiB in one value.
    server = await EpServer.listen(warehouse, port=0, inline_tensor_limit=1024)
    try:
        stdout, report = await run_dotnet_client(server.port, "ragged")
        printed = [
            line.strip().split()[0]
            for line in stdout.splitlines()
            if line.startswith("ESIUR-DOTNET-RAGGED-")
        ]
        assert printed == [
            "ESIUR-DOTNET-RAGGED-PROPERTIES-OK",
            "ESIUR-DOTNET-RAGGED-ROWS-OK",
            "ESIUR-DOTNET-RAGGED-CALLS-OK",
            "ESIUR-DOTNET-RAGGED-OK",
        ], report
        assert node.tokens.values_tensor.values() == [0, 1, 10, 11, 12, 13]
        assert offsets_of(node.tokens) == [[0, 2, 5, 6]]
    finally:
        await server.close()
        await warehouse.close()


# ---- call deadlines (docs/call-deadline.md) -----------------------------------------------------


def exceeded(error: AsyncException, milliseconds: int) -> None:
    assert (error.type, error.code) == (ErrorType.MANAGEMENT, ExceptionCode.DEADLINE_EXCEEDED)
    assert f"The deadline of {milliseconds} ms passed." in error.message


async def test_a_python_client_calls_a_dotnet_node_with_deadlines(dotnet_node: str) -> None:
    async with await EpConnection.connect(dotnet_node) as connection:
        probe = await connection.get("sys/deadline")
        # The counters of the node are never reset.
        started, cancelled = await probe.Started(), await probe.Cancelled()

        async def counted(starts: int, cancels: int) -> None:
            until = time.monotonic() + 10
            expected = (started + starts, cancelled + cancels)
            while (found := (await probe.Started(), await probe.Cancelled())) != expected:
                assert time.monotonic() < until, f"{found}, not {expected}"
                await asyncio.sleep(0.02)

        # One that both sides watch.
        before = time.perf_counter()
        with pytest.raises(AsyncException) as error:
            await probe.call_with("Slow", [30_000], deadline=0.6)
        exceeded(error.value, 600)
        assert 0.6 <= time.perf_counter() - before < 10
        await counted(1, 1)

        # One that only the node does, which answers it.
        slow = probe.typedef.find_function("Slow")
        assert slow is not None

        def ask(milliseconds: int) -> asyncio.Future[Any]:
            composed = compose_call_request(
                [UInt32(probe.instance_id), UInt16(slow.index)],
                [30_000],
                sender_parity=connection.lease_parity,
                deadline=milliseconds,
            )
            return connection._send_composed_request(
                EpPacketRequest.INVOKE_FUNCTION, composed.value
            )[1]

        with pytest.raises(AsyncException) as error:
            await asyncio.wait_for(ask(300), 10)
        exceeded(error.value, 300)
        await counted(2, 2)
        # 0 has passed as it arrives: it is answered, and nothing runs.
        with pytest.raises(AsyncException) as error:
            await asyncio.wait_for(ask(0), 10)
        exceeded(error.value, 0)

        # In time.
        assert await probe.call_with("Slow", [50], deadline=20) == 50
        assert 0 < await probe.call_with("TimeLeft", [], deadline=60) <= 60_000
        assert await probe.TimeLeft() == -1
        await counted(3, 2)


async def test_a_python_client_cancels_a_call_of_a_dotnet_node(dotnet_node: str) -> None:
    # docs/call-deadline.md, "Cancel": cancelling the task that awaits a call sends
    # TerminateExecution, which the esiur-dotnet node honours by cancelling the function.
    async with await EpConnection.connect(dotnet_node) as connection:
        probe = await connection.get("sys/deadline")
        started, cancelled = await probe.Started(), await probe.Cancelled()

        async def counted(starts: int, cancels: int) -> None:
            until = time.monotonic() + 3
            expected = (started + starts, cancelled + cancels)
            while (found := (await probe.Started(), await probe.Cancelled())) != expected:
                assert time.monotonic() < until, f"{found}, not {expected}"
                await asyncio.sleep(0.02)

        async def slow() -> Any:
            return await probe.Slow(5000)

        task = asyncio.ensure_future(slow())
        await counted(1, 0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Told well before its 5 s are up.
        await counted(1, 1)
        assert connection.is_connected
        assert await probe.Slow(10) == 10


class DeadlineNode(Resource):
    """What DeadlineClient.cs calls, but for its stream."""

    #: The deadline of the call that runs. A Python function is not told of its own.
    current: ContextVar[ServedDeadline] = ContextVar("current")

    def __init__(self) -> None:
        self.starts = 0
        self.cancels = 0

    @function(t.i32, [t.i32])
    async def slow(self, ms: int) -> int:
        self.starts += 1
        try:
            await asyncio.sleep(ms / 1000)
        except asyncio.CancelledError:
            self.cancels += 1
            raise
        return ms

    @function(t.i32, [])
    def timeleft(self) -> int:
        deadline = self.current.get()
        return math.ceil((deadline._ends_at - monotonic_now()) * 1000) if deadline.is_set else -1

    @function(t.i32, [])
    def started(self) -> int:
        return self.starts

    @function(t.i32, [])
    def cancelled(self) -> int:
        return self.cancels

    @function(t.i32, [])
    def ended(self) -> int:
        return 0


async def test_the_dotnet_client_calls_a_python_node_with_deadlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = HostedSession._call

    async def remembering(session: Any, *args: Any) -> None:
        DeadlineNode.current.set(args[-1].deadline)
        await call(session, *args)

    monkeypatch.setattr(HostedSession, "_call", remembering)
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    node = await warehouse.put("sys/deadline", DeadlineNode())
    await warehouse.open()
    async with await EpServer.listen(warehouse, port=0) as server:
        # This library serves no streams: the client skips that step of a node with no `ticks`.
        stdout, report = await run_dotnet_client(server.port, "deadline")
    await warehouse.close()
    assert "ESIUR-DOTNET-DEADLINE-EXCEEDED-OK" in stdout, report
    assert "ESIUR-DOTNET-DEADLINE-INTIME-OK" in stdout, report
    assert "ESIUR-DOTNET-DEADLINE-OK" in stdout, report
    assert (node.starts, node.cancels) == (2, 1)
