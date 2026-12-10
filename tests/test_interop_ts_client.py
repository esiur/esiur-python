"""A real esiur-ts client against a Python server (tools/ts-test-client.mjs bundles esiur-ts)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hosted_types import BROKEN, Calls, Greeter, Quantizer, Waiter
from test_hosting_net import build_warehouse

from esiur.core import ErrorType, ExceptionCode
from esiur.data import Tensor, t
from esiur.net import EpConnection, EpServer
from esiur.net.packets import EpPacketRequest
from esiur.security import AllowAll


async def read_phase(process: asyncio.subprocess.Process, phase: str) -> dict[str, Any]:
    assert process.stdout is not None
    while True:
        line = await asyncio.wait_for(process.stdout.readline(), 90)
        if not line:
            stderr = await process.stderr.read() if process.stderr else b""
            raise AssertionError(f"the esiur-ts client ended early: {stderr.decode()}")
        try:
            value = json.loads(line)
        except ValueError:
            continue  # something the library logged
        if isinstance(value, dict) and value.get("phase") == phase:
            return value


async def test_a_ts_client_uses_a_python_server(ts_client_command: Callable[[int], list[str]]) -> None:
    warehouse, greeter, other = await build_warehouse(AllowAll())
    extra = await warehouse.put("sys/extra", Greeter())
    async with await EpServer.listen(warehouse, port=0) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            attached = await read_phase(process, "attached")

            # What the client learned from the TypeDef and the attach reply.
            assert attached["typeName"] == "Greeter"
            assert attached["properties"] == ["label", "partner", "serial", "visits"]
            assert attached["functions"] == sorted(
                ["greet", "fire_ping", "fire_tick", "range", "echo", "add", "fail", "slow", "version"]
            )
            assert attached["events"] == ["ping", "tick"]
            assert (attached["visits0"], attached["label0"], attached["serial0"]) == (
                0, "hello", "S-1",
            )
            assert attached["greeterId"] == greeter.instance.id
            assert attached["partnerId"] == attached["otherId"] == other.instance.id
            assert attached["cycle"] is True

            # Calls, with results and errors.
            assert attached["greet"] == "Hi TS"
            assert attached["add"] == 42
            assert attached["range"] == [0, 1, 2, 3]
            assert attached["slow"] == "QUIET"
            assert "RuntimeError: boom" in attached["fail"]
            assert "TypeError" in attached["badCall"]
            assert attached["echoId"] == other.instance.id  # a resource out and back in
            # The arguments as TypedMap<UInt8, Dynamic>, by index and out of order.
            assert attached["indexed"] == 42

            # What the client did to the server's objects.
            assert greeter.label == "written by ts"
            assert attached["visitsAfterGreets"] == greeter.visits == 1
            assert attached["pings"] == ["from ts"]
            assert attached["ticks"] == ["tick from ts"]

            # Changes the server makes on its own reach the client.
            greeter.visits = 99
            greeter.label = "from python"
            greeter.partner = extra  # a resource the client has not attached yet
            greeter.ping.emit("from python")
            greeter.tick.emit("tick from python")
            # This node owns a lease on the client's connection (docs/tensor-arguments.md): the
            # esiur-ts client reads it at the connection level, then releases it. 600 rows of
            # 4 KiB: three chunks of at most 1 MiB.
            (connection,) = server.connections
            rows = 600
            tensor = Tensor.from_values(t.f32, (rows, 1024), range(rows * 1024))
            lease_id = connection.leases.register_owned_lease(tensor)
            assert lease_id == 1  # this side accepted the connection: odd ids
            instruction = {"lease": {"id": lease_id, "shape": [rows, 1024], "missing": 7}}
            assert process.stdin is not None
            process.stdin.write(json.dumps(instruction).encode() + b"\n")
            await process.stdin.drain()

            final = await read_phase(process, "final")
            assert final["visits"] == 99
            assert final["label"] == "from python"
            assert final["partnerId"] == extra.instance.id
            assert final["pings"] == ["from ts", "from python"]
            assert final["ticks"] == ["tick from ts", "tick from python"]

            lease = final["lease"]
            assert lease["region"]["values"] == [1026, 1027, 2050, 2051]
            assert lease["loaded"] == {"type": "Tensor<Float32>[600,1024]", "counts": True}
            total = rows * 1024 * 4
            progress = lease["progress"]
            assert len(progress) == 3 and progress[-1] == [total, total]
            assert all(done <= 1024 * 1024 * (i + 1) for i, (done, _) in enumerate(progress))
            assert lease["released"] is True
            assert lease["missing"]["code"] == ExceptionCode.TRANSFER_FAILED
            assert lease["missing"]["message"] == (
                "Lease 7 could not be read: Lease 7 is not held on this connection."
            )
            # The release reached this node: it owns nothing on the connection any more.
            for _ in range(100):
                if connection.leases.owned_count == 0:
                    break
                await asyncio.sleep(0.02)
            assert connection.leases.owned_count == 0
            assert connection.leases.owned_result_bytes == 0
            assert await asyncio.wait_for(process.wait(), 30) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    await warehouse.close()


async def test_a_ts_client_calls_a_python_node_with_tensors_above_the_limits(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    # docs/tensor-arguments.md, layer 3: the esiur-ts client leases its arguments under even ids
    # and loads the results this node leases under odd ids.
    warehouse, _, _ = await build_warehouse(AllowAll())
    calls = await warehouse.put("sys/calls", Calls())
    async with await EpServer.listen(warehouse, port=0, inline_tensor_limit=1024) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"calls": True}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            result = (await read_phase(process, "attached"))["calls"]
            big = 2048 * 1024  # 8 MiB of Float32, above this node's 4 MiB allocation limit
            assert result["sum"] == triangle(big)
            assert result["three"] == 6 + 1000 * triangle(big) + 6_000_000
            assert result["argumentsOwnedAfter"] == 0
            assert result["made"] == {
                "type": "Tensor<Float32>[4096,1024]",
                "sum": triangle(4096 * 1024),
            }
            assert result["echoed"] == {"type": "Tensor<Float32>[2048,1024]", "same": True}
            assert result["corner"] == 65 + 66
            assert result["passBackIsOwn"] is True
            handle = result["handle"]
            assert handle["id"] % 2 == 1  # this node accepted the connection: odd ids
            assert handle["head"] == "Tensor<Float32>[64,64]"
            assert handle["region"]["values"] == [4092, 4093, 4094, 4095]
            assert handle["returned"] == triangle(64 * 64)  # returned to this node, its own
            assert handle["endedAfterReturn"] is False
            assert result["shaped"] == {
                "type": ErrorType.EXCEPTION,
                "code": ExceptionCode.RUNTIME_EXCEPTION,
                "message": "Argument `x` of `shaped` is declared Tensor<Float32>[*,4] and cannot "
                "hold Tensor<Float32>[64,64].",
            }
            assert (result["bounded"]["type"], result["bounded"]["code"]) == (
                ErrorType.MANAGEMENT,
                ExceptionCode.PARSER_LIMIT_EXCEEDED,
            )
            assert (result["heldAfter"], result["ownedAfter"]) == (0, 0)
            # shaped and bounded were refused before the function ran.
            assert calls.calls == 8

            (connection,) = server.connections
            for _ in range(100):
                if connection.leases.owned_count == connection.leases.held_count == 0:
                    break
                await asyncio.sleep(0.02)
            assert connection.leases.owned_count == connection.leases.held_count == 0
            assert connection.leases.admitted_argument_load == 0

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


async def test_a_ts_client_calls_a_python_node_with_deadlines(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    # docs/call-deadline.md
    warehouse, _, _ = await build_warehouse(AllowAll())
    waiter = await warehouse.put("sys/waiter", Waiter())
    async with await EpServer.listen(warehouse, port=0) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"deadlines": True}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            result = (await read_phase(process, "attached"))["deadlines"]

            def exceeded(milliseconds: int) -> dict[str, Any]:
                return {
                    "type": ErrorType.MANAGEMENT,
                    "code": ExceptionCode.DEADLINE_EXCEEDED,
                    "message": f"The deadline of {milliseconds} ms passed.",
                }

            assert (result["before"], result["asked"]) == (10, 10)
            assert result["caller"] == result["node"] == exceeded(300)
            assert result["passed"] == exceeded(0)
            # The function was told at each deadline, and did not run for the one of 0.
            assert waiter.started == 4
            assert waiter.stopped == 2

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


async def test_a_ts_client_cancels_calls_of_a_python_node(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    # docs/call-deadline.md, "Cancel"
    warehouse, _, _ = await build_warehouse(AllowAll())
    waiter = await warehouse.put("sys/waiter", Waiter())
    async with await EpServer.listen(warehouse, port=0) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"cancel": True}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            result = (await read_phase(process, "attached"))["cancel"]
            cancelled = {
                "type": ErrorType.MANAGEMENT,
                "code": ExceptionCode.CANCELLED,
                "message": "The call was cancelled.",
            }
            not_allowed = (ErrorType.MANAGEMENT, ExceptionCode.NOT_ALLOWED)
            # The caller's own cancel fails the call there at once, and its TerminateExecution
            # stops the function here.
            assert result["caller"] == cancelled
            assert result["callerMs"] < 1000
            # A TerminateExecution the client sent itself: the call is answered Cancelled, the
            # request Completed; a second one, and one for no call, NotAllowed.
            assert result["terminated"] == "no error"
            assert result["node"] == cancelled
            assert (result["again"]["type"], result["again"]["code"]) == not_allowed
            assert (result["unknown"]["type"], result["unknown"]["code"]) == not_allowed
            assert result["state"] == [2, 2]
            assert (waiter.started, waiter.stopped) == (2, 2)
            (connection,) = server.connections
            assert connection._hosted is not None and not connection._hosted._served_calls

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


async def test_a_ts_client_exchanges_fp8_tensors_and_quantized_records_with_a_python_node(
    ts_client_command: Callable[[int], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # docs/tensor-quantized.md, "Live exchange": the esiur-ts client reads this node's FP8 tensors
    # and its Esiur.QuantizedTensor, and calls negate with records it leases.
    # Every lease region this node reads from the esiur-ts client (position 6).
    reads: list[int] = []
    send = EpConnection._send_composed_request

    def counted(
        self: EpConnection, action: Any, value: bytes | None
    ) -> tuple[int, asyncio.Future[Any]]:
        if action == EpPacketRequest.GET_LEASE_REGION:
            reads.append(action)
        return send(self, action, value)

    monkeypatch.setattr(EpConnection, "_send_composed_request", counted)
    warehouse, _, _ = await build_warehouse(AllowAll())
    quantizer = await warehouse.put("sys/quantizer", Quantizer())
    async with await EpServer.listen(warehouse, port=0, inline_tensor_limit=1024) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"quantized": True}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            result = (await read_phase(process, "attached"))["quantized"]
            assert result["activations"] == {
                "type": "Tensor<Float8E4M3>[2,2]",
                "bytes": [0x38, 0xC0, 0x30, 0x7E],
            }
            assert result["gradients"] == {
                "type": "Tensor<Float8E5M2>[3]",
                "bytes": [0x3C, 0x7C, 0x7E],
            }
            fp8 = {
                "blocks": None,
                "packing": 0,
                "width": 0,
                "zeroPoint": None,
            }
            assert result["weights"] == {
                **fp8,
                "scale": {"shape": [], "values": [0.5], "type": "Tensor<Float32>[]"},
                "values": {
                    "type": "Tensor<Float8E4M3>[5]",
                    "bytes": [0x38, 0x7F, 0x80, 0x7E, 0x01],
                },
            }
            # 1, NaN, -0, the largest finite value and the smallest subnormal, signs changed, and
            # the scale doubled.
            doubled = {"shape": [], "values": [1], "type": "Tensor<Float32>[]"}
            assert result["e4m3"] == {
                **fp8,
                "scale": doubled,
                "values": {"type": "Tensor<Float8E4M3>[5]", "bytes": [0xB8, 0xFF, 0x00, 0xFE, 0x81]},
            }
            assert result["e5m2"] == {
                **fp8,
                "scale": doubled,
                "values": {"type": "Tensor<Float8E5M2>[5]", "bytes": [0xBC, 0xFE, 0x00, 0xFB, 0x81]},
            }
            # Per-channel Int8 values above both inline limits: position 6 (this node read the
            # client's leased Values) and position 8 (the reply's, a handle under the handle API).
            assert reads, "the node read the leased Values of the esiur-ts client"
            assert result["perChannel"] == {
                "blocks": [1, 0],
                "type": "Tensor<Int8>[64,64]",
                "same": True,
                "scale": True,
            }
            assert result["handle"] == {
                "isLease": True,
                "head": "Tensor<Int8>[64,64]",
                "loaded": True,
            }
            # Refused on send by esiur-ts, on receipt by this node, and on receipt by esiur-ts,
            # with one message.
            assert result["onSend"] == BROKEN
            refusal = {
                "type": ErrorType.EXCEPTION,
                "code": ExceptionCode.RUNTIME_EXCEPTION,
                "message": BROKEN,
            }
            assert result["argument"] == refusal
            assert result["reply"] == refusal
            assert (result["heldAfter"], result["ownedAfter"]) == (0, 0)
            # The records this node received: two FP8 ones and two leased ones, none refused.
            assert len(quantizer.received) == 4

            (connection,) = server.connections
            for _ in range(100):
                if connection.leases.owned_count == connection.leases.held_count == 0:
                    break
                await asyncio.sleep(0.02)
            assert connection.leases.owned_count == connection.leases.held_count == 0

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


def serving_node() -> Any:
    """tools/serving_node.py, the node the TypeScript and Go clients test serving against."""
    path = Path(__file__).resolve().parent.parent / "tools" / "serving_node.py"
    spec = importlib.util.spec_from_file_location("serving_node", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_a_ts_client_calls_a_batched_model_of_a_python_node(
    ts_client_command: Callable[[int], list[str]],
) -> None:
    # docs/serving.md: batches, Busy (52) as a number, the status, and an error that keeps its code.
    warehouse, _, _ = await build_warehouse(AllowAll())
    serving = await serving_node().build(warehouse, {"statusInterval": 0.1})
    async with await EpServer.listen(warehouse, port=0) as server:
        process = await asyncio.create_subprocess_exec(
            *ts_client_command(server.port),
            json.dumps({"serving": True}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            result = (await read_phase(process, "attached"))["serving"]
            assert result["statusType"] == "ServingStatus"
            assert result["statusProperties"] == [
                ["queueDepth", "Int32", True],
                ["queueLimit", "Int32", True],
                ["running", "Int32", True],
                ["completed", "UInt64", True],
                ["failed", "UInt64", True],
                ["refused", "UInt64", True],
                ["cancelled", "UInt64", True],
                ["latencyP50", "Float64", True],
                ["latencyP95", "Float64", True],
                ["latencyP99", "Float64", True],
                ["batchSize", "Float64", True],
            ]
            assert result["queueLimit"] == 2
            busy = int(ExceptionCode.BUSY)
            assert result["busy"] == {
                "type": ErrorType.EXCEPTION,
                "code": busy,
                "message": "The queue is full: 2 calls are waiting.",
            }
            assert [r["values"] for r in result["results"]] == [[2] * 4, [4] * 8, [6] * 4]
            assert [r["shape"] for r in result["results"]] == [[1, 4], [2, 4], [1, 4]]
            # The two calls that waited ran as one batch of 3 rows.
            assert result["batches"] == [1, 3]
            assert result["fail"] == {
                "type": ErrorType.EXCEPTION, "code": busy, "message": "Try elsewhere.",
            }  # fmt: skip
            status = result["status"]
            assert (status["queueDepth"], status["queueLimit"], status["running"]) == (0, 2, 0)
            assert (status["completed"], status["failed"], status["refused"]) == (3, 0, 1)
            assert (status["cancelled"], status["batchSize"]) == (0, 2)
            assert status["latencyP50"] > 0
            assert result["stopping"] == {
                "type": ErrorType.EXCEPTION, "code": busy, "message": "The service is stopping.",
            }  # fmt: skip

            assert process.stdin is not None
            process.stdin.write(b"go\n")
            await process.stdin.drain()
            await read_phase(process, "final")
            assert await asyncio.wait_for(process.wait(), 30) == 0
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    await serving.batcher.close(timeout=1)
    await warehouse.close()


def triangle(n: int) -> float:
    return n * (n - 1) / 2
