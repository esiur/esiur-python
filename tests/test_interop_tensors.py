"""Tensors between this library and a real esiur-ts peer, in both directions.

The esiur-ts server (``ts_server`` in conftest.py) hosts ``sys/model``, whose ``weights`` is a
``Tensor<Float32>[2,3]`` that ``fillRow`` changes in part. The esiur-ts client
(tools/ts-test-client.mjs with ``{"model": true}``) uses the ``Model`` of ``hosted_types.py``.
"""

from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import Callable
from typing import Any

import pytest
from hosted_types import Greeter, Model
from test_hosting_net import build_warehouse
from test_interop_ts_client import read_phase

from esiur.data import Tensor, TensorDeclarationError, TruIdentifier, as_tensor, t
from esiur.net import EpConnection, EpServer
from esiur.security import AllowAll

INITIAL = [0.5, 0.25, 1, 2, 3, 4]
# BFloat16 bit patterns: 1, -2, a NaN with payload, the smallest subnormal, -0, the largest finite;
# doubled: 2, -4, the same NaN, twice the subnormal, -0, and an overflow to infinity.
BF16_INPUT = [0x3F80, 0xC000, 0x7FC5, 0x0001, 0x8000, 0x7F7F]
BF16_TWICE = [0x4000, 0xC080, 0x7FC5, 0x0002, 0x8000, 0x7F80]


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


async def fresh_model(connection: EpConnection) -> Any:
    """The server keeps its state for the session, so each test starts from a reset."""
    model = await connection.get("sys/model")
    await model.reset()
    await eventually(lambda: values_of(model.weights) == INITIAL)
    return model


async def test_a_tensor_property_of_a_ts_server(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        model = await fresh_model(connection)
        declared = model.typedef.find_property("weights")
        assert declared.value_type == t.tensor(t.f32, (2, 3))
        tensor = as_tensor(model.weights)
        assert tensor is not None and str(tensor) == "Tensor<Float32>[2,3]"
        assert list(model.levels) == [1.5, 2.5]  # a packed float list


async def test_region_updates_from_a_ts_server(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        model = await fresh_model(connection)
        before = model.weights
        seen: list[Any] = []
        model.on_property("weights", seen.append)

        await model.fillRow(1, 7.5)
        await eventually(lambda: len(seen) == 1)
        assert values_of(model.weights) == [0.5, 0.25, 1, 7.5, 7.5, 7.5]
        assert model.weights is not before

        await model.fillRow(0, -1)
        await model.fillRow(1, 2)
        await eventually(lambda: len(seen) == 3)
        assert values_of(model.weights) == [-1, -1, -1, 2, 2, 2]
        assert not model._unsynchronized


async def test_tensors_as_arguments_and_results_of_a_ts_server(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        model = await fresh_model(connection)
        doubled = as_tensor(await model.double(Tensor.from_values(t.f32, (2, 2), [1, 2, 3, 4])))
        assert doubled is not None
        assert (doubled.shape, doubled.values()) == ((2, 2), [2, 4, 6, 8])
        counted = as_tensor(await model.count(5))
        assert counted is not None and str(counted) == "Tensor<Int16>[5]"
        assert counted.values() == [0, 1, 2, 3, 4]
        with pytest.raises(TensorDeclarationError, match="cannot hold Tensor<Float64>"):
            model.double(Tensor.from_values(t.f64, (1,), [1]))


async def test_bfloat16_tensors_both_ways_with_a_ts_server(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        model = await connection.get("sys/model")
        assert model.typedef.find_function("twice").return_type == t.tensor(t.bf16)
        sent = Tensor(t.bf16, (2, 3), struct.pack("<6H", *BF16_INPUT))
        doubled = as_tensor(await model.twice(sent))
        assert doubled is not None and doubled.element == TruIdentifier.BFLOAT16
        assert str(doubled) == "Tensor<BFloat16>[2,3]"
        assert list(struct.unpack("<6H", doubled.data)) == BF16_TWICE
        with pytest.raises(TensorDeclarationError, match="cannot hold Tensor<UInt16>"):
            model.twice(Tensor(t.u16, (2, 3), struct.pack("<6H", *BF16_INPUT)))


async def test_a_copy_that_missed_an_update_is_fetched_whole_from_a_ts_server(
    ts_server: dict[str, Any],
) -> None:
    async with await EpConnection.connect(url(ts_server)) as connection:
        model = await fresh_model(connection)
        index = model.typedef.find_property("weights").index
        # As after a missed update: another age than the next region builds on, and elements
        # the node does not have.
        model._ages[index] -= 1
        model._values[index] = Tensor.from_values(t.f32, (2, 3), [0] * 6)

        await model.fillRow(1, 5)
        await eventually(lambda: values_of(model.weights) == [0.5, 0.25, 1, 5, 5, 5])
        assert not model._unsynchronized and not model._resynchronizing
        await model.fillRow(0, 6)
        await eventually(lambda: values_of(model.weights) == [6, 6, 6, 5, 5, 5])


async def test_a_ts_client_uses_the_tensors_of_a_python_server(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    warehouse, _, _ = await build_warehouse(AllowAll())
    await warehouse.put("sys/extra", Greeter())
    model = await warehouse.put("sys/model", Model())
    async with await EpServer.listen(warehouse, port=0) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"model": True}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            attached = (await read_phase(process, "attached"))["model"]
            assert attached["declared"] == "Tensor<Float32>[2,3]"
            assert attached["weights0"] == {
                "shape": [2, 3], "values": INITIAL, "type": "Tensor<Float32>[2,3]",
            }
            # The region this server published after the client's call.
            assert attached["afterRegion"]["values"] == [0.5, 0.25, 1, 7.5, 7.5, 7.5]
            assert attached["replaced"] is True
            assert attached["scaled"] == {
                "shape": [1, 4], "values": [2, 4, 6, 8], "type": "Tensor<Float32>[1,4]",
            }
            assert "is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3]" in (
                attached["badShape"]
            )
            assert attached["levels"] == [1.5, 2.5]
            assert attached["twice"] == {
                "type": "Tensor<BFloat16>[2,3]", "element": 0x19, "bits": BF16_TWICE,
            }

            # Regions and a whole value this server publishes on its own.
            model.fill_row(0, -2)
            model.fill_row(1, 3)
            assert process.stdin is not None
            process.stdin.write(b"go\n")
            await process.stdin.drain()
            final = await read_phase(process, "final")
            assert final["model"]["values"] == [-2, -2, -2, 3, 3, 3]
            assert await asyncio.wait_for(process.wait(), 30) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    await warehouse.close()
