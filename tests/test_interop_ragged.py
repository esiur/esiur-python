"""Ragged tensors between this library and a real esiur-ts peer, in both directions
(esiur-dotnet ``docs/tensor-ragged.md``).

The esiur-ts server (``ts_server`` in conftest.py) hosts ``sys/tokenizer`` behind an
``inlineTensorLimit`` of 4096 bytes: ``tokens`` (``Ragged<Int32>[*,~]``) travels inline and
``long`` (``Ragged<Float32>[*,~]`` with 8000 bytes of values) as a ragged head. The esiur-ts client
(tools/ts-test-client.mjs with ``{"ragged": true}``) uses the ``Tokenizer`` of ``hosted_types.py``
behind a limit of 1024 bytes.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from hosted_types import Tokenizer, token_batch
from test_hosting_net import build_warehouse
from test_interop_ts_client import read_phase

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import RAGGED, RaggedTensor, Tensor, TensorHead, as_tensor, t
from esiur.net import EpConnection, EpServer, TensorLease, TensorState
from esiur.security import AllowAll


def url(server: dict[str, Any]) -> str:
    return f"ws://127.0.0.1:{server['port']}"


async def eventually(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never became true"
        await asyncio.sleep(0.01)


def rows_of(value: RaggedTensor) -> list[list[Any]]:
    out = []
    for row in value.rows():
        tensor = as_tensor(row)
        assert tensor is not None
        out.append(tensor.values())
    return out


LONG = [list(map(float, range(1000))), [], list(map(float, range(1000, 2000)))]


async def fresh(connection: EpConnection) -> Any:
    """The server keeps its state for the session: each test starts from a reset."""
    tokenizer = await connection.get("sys/tokenizer")
    before = tokenizer.age("tokens")
    await tokenizer.reset()
    await eventually(lambda: tokenizer.age("tokens") > before)
    return tokenizer


# ---- a Python client and an esiur-ts node ------------------------------------------------------


async def test_ragged_properties_of_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        tokenizer = await fresh(connection)
        assert isinstance(tokenizer.tokens, RaggedTensor)
        assert str(tokenizer.tokens) == "Ragged<Int32>[3,~]"
        assert rows_of(tokenizer.tokens) == [[1, 2], [3, 4, 5], [6]]
        # Above the node's inlineTensorLimit: a ragged head, its offsets with it.
        await eventually(lambda: tokenizer.get_tensor_head("long") is not None)
        head = tokenizer.get_tensor_head("long")
        assert isinstance(head, TensorHead) and head.ragged is not None
        assert head.describe_with_values() == "Ragged<Float32>[3,~] with values Tensor<Float32>[2000]"
        assert list(head.ragged.offset_values(0)) == [0, 1000, 1000, 2000]
        assert tokenizer.tensor_state("long") is TensorState.UNLOADED

        # A region update of the values tensor.
        await tokenizer.setToken(4, 50)
        await eventually(lambda: rows_of(tokenizer.tokens) == [[1, 2], [3, 4, 50], [6]])

        # Rows of the head, read as one region of its values tensor.
        rows = await tokenizer.get_rows("long", 1, 2)
        assert str(rows) == "Ragged<Float32>[2,~]"
        assert rows_of(rows) == LONG[1:]
        assert rows_of(await tokenizer.get_rows("long", 0, 1)) == LONG[:1]

        loaded = await tokenizer.load_tensor("long")
        assert isinstance(loaded, RaggedTensor) and rows_of(loaded) == LONG
        assert tokenizer.tensor_state("long") is TensorState.LOADED


async def test_rows_written_to_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        tokenizer = await fresh(connection)
        revision = await tokenizer.set_rows("tokens", 1, [[30, 40, 50], [60]])
        assert revision > 0
        await eventually(lambda: rows_of(tokenizer.tokens) == [[1, 2], [30, 40, 50], [60]])
        assert rows_of(await tokenizer.get_rows("tokens", 1, 1)) == [[30, 40, 50]]
        # The head's rows: written as a region, from the offsets the head gave.
        await tokenizer.set_rows("long", 2, [[-1.0] * 1000])
        assert rows_of(await tokenizer.get_rows("long", 2, 1)) == [[-1.0] * 1000]

        # The node refuses a ragged value as the value of a region.
        index = tokenizer.typedef.find_property("tokens").index
        try:
            await connection.set_property_region(
                tokenizer.instance_id, index, None, (0,), token_batch()
            )
        except AsyncException as error:
            assert error.type == ErrorType.MANAGEMENT
            assert error.code == ExceptionCode.PARSE_ERROR
        else:
            raise AssertionError("the node took a ragged value as a region")


async def test_ragged_arguments_and_results_with_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        tokenizer = await connection.get("sys/tokenizer")
        ids = RaggedTensor.from_rows([[101, 7592, 102], [], [101, 102]], t.i32)
        embedded = await tokenizer.embed(ids)
        assert str(embedded) == "Ragged<Float32>[3,~,4]"
        assert [list(embedded.offset_values(0))] == [[0, 3, 3, 5]]
        assert embedded.values_tensor.values() == [
            float(v) for v in (101, 7592, 102, 101, 102) for _ in range(4)
        ]
        assert await tokenizer.echo(ids) == ids
        nested = RaggedTensor.from_rows([[[1, 2], [3]], [[4]]], t.i32, (None, RAGGED, RAGGED))
        assert await tokenizer.describe(nested) == "Ragged<Int32>[2,~,~] 0,2,3;0,2,3,4"
        assert await tokenizer.describe(RaggedTensor.from_rows([], t.i32)) == (
            "Ragged<Int32>[0,~] 0"
        )
        # A declaration of a tensor takes no ragged value: the node refuses it.
        try:
            await connection.invoke(
                tokenizer.instance_id,
                tokenizer.typedef.find_function("total").index,
                Tensor(t.f32, (2,), bytes(8)),
            )
        except AsyncException as error:
            assert error.type == ErrorType.EXCEPTION
        else:
            raise AssertionError("the node took a tensor for a ragged argument")


async def test_leased_ragged_values_with_a_ts_node(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server), inline_tensor_limit=1024) as connection:
        tokenizer = await connection.get("sys/tokenizer")
        # A result above the node's limit is leased: loaded whole, a ragged value.
        made = await tokenizer.make(4, 500)
        assert isinstance(made, RaggedTensor)
        assert str(made) == "Ragged<Float32>[4,~]"
        assert list(made.offset_values(0)) == [0, 500, 1000, 1500, 2000]
        assert made.values_tensor.values() == [float(i) for i in range(2000)]
        # Under the handle API: the head with its offsets, regions of the values tensor.
        handle = await tokenizer.call_leased("make", 4, 500)
        assert isinstance(handle, TensorLease) and handle.head.ragged is not None
        assert str(handle.head) == "Ragged<Float32>[4,~]"
        region = await handle.get_region((1500,), (3,))
        assert as_tensor(region).values() == [1500.0, 1501.0, 1502.0]  # type: ignore[union-attr]
        assert await handle.load() == made
        handle.release()
        # An argument above this client's limit is leased: the node reads it from here.
        assert await tokenizer.total(made) == float(sum(range(2000)))
        await eventually(lambda: connection.leases.owned_count == connection.leases.held_count == 0)


# ---- an esiur-ts client and a Python node ------------------------------------------------------


async def test_a_ts_client_uses_the_ragged_tensors_of_a_python_node(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    warehouse, _, _ = await build_warehouse(AllowAll())
    tokenizer = await warehouse.put("sys/tokenizer", Tokenizer())
    async with await EpServer.listen(warehouse, port=0, inline_tensor_limit=4096) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"ragged": True}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            result = (await read_phase(process, "attached"))["ragged"]
            assert result["tokens"] == {
                "type": "Ragged<Int32>[3,~]",
                "offsets": [[0, 2, 5, 6]],
                "values": [1, 2, 3, 4, 5, 6],
            }
            assert result["head"] == {
                "type": "Ragged<Float32>[3,~]",
                "values": "Tensor<Float32>[2000]",
                "offsets": [[0, 1000, 1000, 2000]],
            }
            assert result["rows"] == {
                "type": "Ragged<Float32>[2,~]",
                "offsets": [[0, 0, 1000]],
                "values": [float(i) for i in range(1000, 2000)],
            }
            assert result["loaded"] == {"type": "Ragged<Float32>[3,~]", "same": True}
            assert result["region"] == [[1, 2], [3, 4, 50], [6]]
            assert result["setRows"] == [[1, 2], [30, 40, 50], [60]]
            assert rows_of(tokenizer.tokens) == [[1, 2], [30, 40, 50], [60]]
            assert result["embed"] == {
                "type": "Ragged<Float32>[3,~,4]",
                "offsets": [[0, 3, 3, 5]],
                "values": [float(v) for v in (101, 7592, 102, 101, 102) for _ in range(4)],
            }
            assert result["made"] == {
                "type": "Ragged<Float32>[4,~]",
                "offsets": [[0, 500, 1000, 1500, 2000]],
                "counts": True,
            }
            assert result["handle"] == {"head": "Ragged<Float32>[4,~]", "region": [1500, 1501, 1502]}
            assert result["total"] == float(sum(range(2000)))
            assert result["regionValue"] == {
                "type": ErrorType.MANAGEMENT,
                "code": ExceptionCode.PARSE_ERROR,
                "message": "The value of a region is a tensor, not Ragged<Int32>[1,~].",
            }
            assert (result["heldAfter"], result["ownedAfter"]) == (0, 0)

            (connection,) = server.connections
            await eventually(
                lambda: connection.leases.owned_count == connection.leases.held_count == 0
            )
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
