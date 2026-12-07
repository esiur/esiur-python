"""Tensors beyond one packet and region writes between this library and a real esiur-ts peer, in
both directions (docs/tensor-large.md and docs/tensor-region-writes.md of esiur-dotnet).

The esiur-ts server (``ts_server`` in conftest.py) hosts ``sys/large`` behind an
``inlineTensorLimit`` of 4096 bytes: its ``weights`` (``Tensor<Float32>[64,256]``, region
writable) and ``fixed`` (the same, not region writable) reach a client as heads. The esiur-ts
client (tools/ts-test-client.mjs with ``{"large": true}``) uses the ``LargeNode`` of
``test_tensor_large.py`` behind the same limit.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest
from test_hosting_net import build_warehouse
from test_interop_ts_client import read_phase
from test_tensor_large import COLUMNS, ROWS, LargeNode, filled

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import Tensor, TensorHead, as_tensor, t
from esiur.net import EpConnection, EpServer, PropertyModification, TensorState
from esiur.security import AllowAll

#: What ``reset`` of the esiur-ts ``Large`` puts in ``weights``: every element is its index.
INITIAL = [float(i) for i in range(ROWS * COLUMNS)]
#: The ``inlineTensorLimit`` of the esiur-ts server, and the limit the Python server is given.
INLINE_LIMIT = 4096
CHUNK = 8192
#: The esiur-ts client reports whole tensors on one line.
REPORT_LIMIT = 1 << 22


def url(server: dict[str, Any]) -> str:
    return f"ws://127.0.0.1:{server['port']}"


async def eventually(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never became true"
        await asyncio.sleep(0.01)


def values_of(value: Any) -> list[Any]:
    tensor = as_tensor(value)
    assert tensor is not None
    return tensor.values()


def rows(values: list[Any], first: int, count: int = 1) -> list[Any]:
    return values[first * COLUMNS : (first + count) * COLUMNS]


async def fresh_large(connection: EpConnection) -> Any:
    """The server keeps its state for the session, so each test starts from a reset: ``weights``
    is replaced, which this client is told with a head."""
    large = await connection.get("sys/large")
    before = large.age("weights")
    await large.reset()
    await eventually(lambda: large.age("weights") > before and large.refusal == "")
    return large


# ---- a Python client and an esiur-ts node ------------------------------------------------------


async def test_a_large_tensor_of_a_ts_node_arrives_as_a_head(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        large = await connection.get("sys/large")
        # As the attach reply gave it, before anything else was done.
        for name in ("weights", "fixed"):
            assert getattr(large, name) is None
            assert large.get_tensor_head(name) == TensorHead(t.f32, (ROWS, COLUMNS))
            assert large.tensor_state(name) is TensorState.UNLOADED
        assert large.writes >= 0  # the properties after the heads are read

        # A whole value above the limit is a head in a notification too.
        seen: list[PropertyModification] = []
        large.on_modification("weights", seen.append)
        before = large.age("weights")
        await large.reset()
        await eventually(lambda: bool(seen))
        assert seen[0].head == TensorHead(t.f32, (ROWS, COLUMNS))
        assert seen[0].value is None and seen[0].region_offset is None
        # Revisions count the changes of the whole resource; `reset` changes two properties.
        assert seen[0].age == large.age("weights") > before
        assert large.weights is None
        assert large.tensor_state("weights") is TensorState.UNLOADED

        # The 24-byte tensor of sys/model is below the limit and inline.
        model = await connection.get("sys/model")
        assert model.get_tensor_head("weights") is None
        assert as_tensor(model.weights) is not None


async def test_a_region_of_an_unloaded_tensor_of_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        large = await fresh_large(connection)
        region = await large.get_region("weights", (3, 10), (2, 4))
        tensor = as_tensor(region)
        assert tensor is not None and str(tensor) == "Tensor<Float32>[2,4]"
        assert tensor.values() == [778, 779, 780, 781, 1034, 1035, 1036, 1037]
        # Nothing was loaded by it.
        assert large.weights is None
        assert large.tensor_state("weights") is TensorState.UNLOADED

        with pytest.raises(ValueError, match="Tensor<Float32>\\[64,256\\]"):
            await large.get_region("weights", (63, 0), (2, COLUMNS))


async def test_load_tensor_reads_the_tensor_of_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(
        url(ts_server), tensor_chunk_size=CHUNK, tensor_fetch_window=2
    ) as connection:
        large = await fresh_large(connection)
        progress: list[tuple[int, int]] = []
        loaded = await large.load_tensor("weights", lambda done, total: progress.append((done, total)))
        assert values_of(loaded) == INITIAL
        assert large.weights is loaded
        assert large.get_tensor_head("weights") is None
        assert large.tensor_state("weights") is TensorState.LOADED
        # 65536 bytes in chunks of 8192.
        total = ROWS * COLUMNS * 4
        assert [done for done, _ in progress] == [CHUNK * n for n in range(1, total // CHUNK + 1)]
        assert all(size == total for _, size in progress)

        # The loaded copy stays live: a region below the limit comes with its elements...
        await large.fillRows(2, 1, 5)
        await eventually(lambda: rows(values_of(large.weights), 2) == [5.0] * COLUMNS)
        # ...and one above it as a head, whose box this client reads.
        seen: list[PropertyModification] = []
        large.on_modification("weights", seen.append)
        await large.fillRows(8, 40, 7)
        await eventually(lambda: bool(seen) and seen[-1].head is None)
        assert seen[0].head == TensorHead(t.f32, (40, COLUMNS))
        assert seen[0].region_offset == (8, 0)
        expected = list(INITIAL)
        expected[2 * COLUMNS : 3 * COLUMNS] = [5.0] * COLUMNS
        expected[8 * COLUMNS : 48 * COLUMNS] = [7.0] * (40 * COLUMNS)
        assert values_of(large.weights) == expected
        assert large.tensor_state("weights") is TensorState.LOADED
        assert not large._unsynchronized


async def test_a_bound_of_the_client_loads_the_tensor_of_a_ts_node_at_attach(
    ts_server: dict[str, Any],
) -> None:
    async with await EpConnection.connect(url(ts_server)) as first:
        await fresh_large(first)
        async with await EpConnection.connect(
            url(ts_server), maximum_tensor_size=1024 * 1024, tensor_chunk_size=CHUNK
        ) as connection:
            large = await connection.get("sys/large")
            assert values_of(large.weights) == INITIAL
            assert values_of(large.fixed) == INITIAL
            assert large.get_tensor_head("weights") is None


async def test_a_region_write_to_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with (
        await EpConnection.connect(url(ts_server), tensor_chunk_size=CHUNK) as connection,
        await EpConnection.connect(url(ts_server)) as other,
    ):
        large = await fresh_large(connection)
        watcher = await other.get("sys/large")
        await large.load_tensor("weights")
        seen: list[PropertyModification] = []
        large.on_modification("weights", seen.append)
        told: list[PropertyModification] = []
        watcher.on_modification("weights", told.append)
        writes = large.writes
        age = large.age("weights")

        revision = await large.set_region("weights", (1, 0), filled(9, 1, COLUMNS))
        # The resource counts the write in `writes` first, which takes a revision too.
        assert revision > age
        # The write comes back as a region update, to the writer and to everyone else.
        await eventually(lambda: bool(seen) and bool(told))
        assert seen[0].region_offset == (1, 0) and seen[0].head is None
        assert seen[0].region is not None
        assert values_of(seen[0].region.value) == [9.0] * COLUMNS
        assert large.age("weights") == revision
        assert rows(values_of(large.weights), 0, 3) == (
            rows(INITIAL, 0) + [9.0] * COLUMNS + rows(INITIAL, 2)
        )
        # The other client holds no elements: the region only advances its age.
        assert watcher.weights is None and watcher.age("weights") == revision
        assert told[0].region_offset == (1, 0)
        await eventually(lambda: large.writes == writes + 1)

        # The node has the elements: a region read gives them.
        assert values_of(await watcher.get_region("weights", (1, 254), (2, 2))) == [9, 9, 766, 767]


async def test_a_conditional_region_write_to_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        large = await fresh_large(connection)
        age = large.age("weights")
        # An unloaded tensor is written by regions too.
        revision = await large.set_region("weights", (0, 0), filled(3, 1, 4), base_age=age)
        assert revision > age
        await eventually(lambda: large.age("weights") == revision)

        with pytest.raises(AsyncException) as conflict:
            await large.set_region("weights", (0, 0), filled(4, 1, 4), base_age=age)
        assert conflict.value.type == ErrorType.EXCEPTION
        assert conflict.value.code == ExceptionCode.REVISION_CONFLICT
        assert (
            f"Property `weights` is at revision {revision} and the write builds on revision {age}."
            in str(conflict.value)
        )
        # Nothing was written by the refused one.
        assert values_of(await large.get_region("weights", (0, 0), (1, 5))) == [3, 3, 3, 3, 4]
        assert large.age("weights") == revision


async def test_region_writes_a_ts_node_refuses(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        large = await fresh_large(connection)
        age = large.age("weights")

        with pytest.raises(AsyncException) as fixed:
            await large.set_region("fixed", (0, 0), filled(1, 1, 4))
        assert fixed.value.type == ErrorType.EXCEPTION
        assert "Property `fixed` does not accept region writes." in str(fixed.value)

        # What the proxy can see is refused before anything is sent, with the same words.
        with pytest.raises(ValueError, match="cannot take a region of Tensor<Float64>"):
            await large.set_region("weights", (0, 0), Tensor.from_values(t.f64, (1, 1), [1]))
        with pytest.raises(ValueError, match="Tensor<Float32>\\[64,256\\]"):
            await large.set_region("weights", (ROWS, 0), filled(1, 1, 4))

        # The resource itself refuses.
        await large.set("refusal", "closed for the night")
        with pytest.raises(AsyncException) as closed:
            await large.set_region("weights", (0, 0), filled(1, 1, 4))
        assert closed.value.type == ErrorType.EXCEPTION
        assert "closed for the night" in str(closed.value)

        assert values_of(await large.get_region("weights", (0, 0), (1, 4))) == [0, 1, 2, 3]
        assert large.age("weights") == age
        await large.set("refusal", "")


# ---- an esiur-ts client and a Python node ------------------------------------------------------


async def test_a_ts_client_uses_the_large_tensors_of_a_python_node(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    warehouse, _, _ = await build_warehouse(AllowAll())
    node = await warehouse.put("sys/node", LargeNode())
    # `weights` last: revisions count the changes of the whole resource.
    node.plain = Tensor.from_values(t.f32, (2, 3), [1, 2, 3, 4, 5, 6])
    node.weights = Tensor.from_values(t.f32, (ROWS, COLUMNS), INITIAL)
    assert node.instance is not None
    index = 0  # `weights` is the first property of LargeNode
    age0 = node.instance.age_of(index)
    total = ROWS * COLUMNS * 4

    async with await EpServer.listen(warehouse, port=0, inline_tensor_limit=INLINE_LIMIT) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"large": True, "tensorChunkSize": CHUNK}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=REPORT_LIMIT,
        )
        try:
            large = (await read_phase(process, "attached"))["large"]
            # Head on attach; the tensor below the limit is inline.
            assert large["head"] == {"text": "Tensor<Float32>[64,256]", "shape": [ROWS, COLUMNS]}
            assert large["unloaded"] is None
            assert large["plainHead"] is None
            assert large["plain"]["values"] == [1, 2, 3, 4, 5, 6]

            # A region of the unloaded tensor.
            assert large["region"] == {
                "shape": [2, 4],
                "values": [778, 779, 780, 781, 1034, 1035, 1036, 1037],
                "type": "Tensor<Float32>[2,4]",
            }
            assert large["stillUnloaded"] is None

            # The whole tensor, in chunks of 8192 bytes.
            assert large["loaded"]["shape"] == [ROWS, COLUMNS]
            assert large["loaded"]["values"] == INITIAL
            assert large["loadedIsProperty"] is True
            assert large["headAfterLoad"] is None
            assert [done for done, _ in large["progress"]] == [
                CHUNK * n for n in range(1, total // CHUNK + 1)
            ]
            assert all(size == total for _, size in large["progress"])

            # A region write, applied here and sent back as a region update.
            assert large["age0"] == age0
            assert large["revision"] == age0 + 1
            assert large["age1"] == age0 + 1
            assert large["afterWrite"] == rows(INITIAL, 0) + [9.0] * COLUMNS + rows(INITIAL, 2)
            # A conditional write on the current revision, and one on a revision that has passed.
            assert large["conditional"] == age0 + 2
            assert large["age2"] == age0 + 2
            assert large["conflict"] == {
                "type": int(ErrorType.EXCEPTION),
                "code": int(ExceptionCode.REVISION_CONFLICT),
                "message": (
                    f"Property `weights` is at revision {age0 + 2} "
                    f"and the write builds on revision {age0}."
                ),
            }
            # Refused by this node...
            assert large["notWritable"]["type"] == int(ErrorType.EXCEPTION)
            assert (
                "Property `plain` does not accept region writes."
                in large["notWritable"]["message"]
            )
            # ...and by the esiur-ts proxy before anything was sent.
            assert "Tensor<Float32>[64,256]" in large["outside"]["message"]
            assert "cannot take a region of Tensor<Float64>" in large["wrongElement"]["message"]

            expected = list(INITIAL)
            expected[COLUMNS : 2 * COLUMNS] = [9.0] * COLUMNS
            expected[2 * COLUMNS : 3 * COLUMNS] = [4.0] * COLUMNS
            assert large["afterRefusals"]["values"] == expected
            assert values_of(node.weights) == expected
            assert node.region_writes == 2
            assert node.instance.age_of(index) == age0 + 2
            assert node.last_write is not None and node.last_write[0] == "weights"
            assert node.last_write[1].offset == (2, 0)

            # 40 rows are above the limit: the client is sent a head and reads the box. Then
            # the resource refuses.
            node.fill_rows(8, 40, 7)
            node.refusal = "closed for the night"
            assert process.stdin is not None
            process.stdin.write(b"go\n")
            await process.stdin.drain()
            final = (await read_phase(process, "final"))["large"]
            expected[8 * COLUMNS : 48 * COLUMNS] = [7.0] * (40 * COLUMNS)
            assert final["weights"]["values"] == expected
            assert final["age"] == age0 + 3
            assert final["refusedByNode"]["type"] == int(ErrorType.EXCEPTION)
            assert "closed for the night" in final["refusedByNode"]["message"]
            assert values_of(node.weights) == expected
            assert node.region_writes == 2
            assert await asyncio.wait_for(process.wait(), 30) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    await warehouse.close()


async def test_a_ts_client_with_a_bound_loads_the_tensor_of_a_python_node_at_attach(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    warehouse, _, _ = await build_warehouse(AllowAll())
    node = await warehouse.put("sys/node", LargeNode())
    node.weights = Tensor.from_values(t.f32, (ROWS, COLUMNS), INITIAL)
    async with await EpServer.listen(warehouse, port=0, inline_tensor_limit=INLINE_LIMIT) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"bound": True, "tensorChunkSize": CHUNK, "maximumTensorSize": 1 << 20}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=REPORT_LIMIT,
        )
        try:
            bound = (await read_phase(process, "attached"))["bound"]
            assert bound["head"] is None
            assert bound["weights"]["values"] == INITIAL
            assert process.stdin is not None
            process.stdin.write(b"go\n")
            await process.stdin.drain()
            await read_phase(process, "final")
            assert await asyncio.wait_for(process.wait(), 30) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    await warehouse.close()
