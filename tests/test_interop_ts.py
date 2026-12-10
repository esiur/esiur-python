"""Interop against a real esiur-ts server.

The ``ts_server`` fixture (tests/conftest.py) starts ``tools/ts-test-server.mjs``, an esiur-ts
``EpServer`` over WebSocket. Tests are skipped when Node or an esiur-ts checkout with its
dependencies is not available; point ``ESIUR_TS_PATH`` at a checkout other than ``../esiur-ts``.
"""

from __future__ import annotations

import asyncio
import time
from array import array
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import pytest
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
    LeaseErrors,
    LeaseRef,
    QuantizedTensor,
    QuantizedTensorError,
    Tensor,
    TensorHead,
    TypedList,
    UInt16,
    UInt32,
    as_tensor,
    compose,
    compose_tdu,
    t,
)
from esiur.data import TduIdentifier as Id
from esiur.data.leases import compose_call_request, compose_lease_ended, region_request_tail
from esiur.data.tru import is_well_known_id
from esiur.net import EpConnection, TensorLease
from esiur.net.packets import (
    EpAuthPacketHeader,
    EpPacket,
    EpPacketNotification,
    EpPacketRequest,
)


def url(server: dict[str, Any], scheme: str = "ws") -> str:
    return f"{scheme}://127.0.0.1:{server['port']}"


async def test_the_handshake_with_an_esiur_ts_server(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        assert client.is_authenticated and client.is_connected
        # The server advertises its parser budgets in its Acknowledge headers.
        assert client.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE) == 8 * 1024 * 1024
        assert client.remote_limit(EpAuthPacketHeader.MAXIMUM_COLLECTION_ITEMS) == 65_536


async def test_ep_scheme_urls_connect_over_websocket(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server, "ep")) as client:
        assert client.is_authenticated


async def test_a_resource_link_resolves_to_its_id(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        found = await client.send_request(EpPacketRequest.GET_RESOURCE_ID_BY_LINK, "sys/greeter")
        assert found == ts_server["greeterId"]


async def test_an_unknown_link_is_a_management_error(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        with pytest.raises(AsyncException) as missing:
            await client.send_request(EpPacketRequest.GET_RESOURCE_ID_BY_LINK, "sys/nothing")
        assert missing.value.type == ErrorType.MANAGEMENT
        assert missing.value.code == ExceptionCode.RESOURCE_NOT_FOUND
        # The connection is still usable after an error reply.
        assert (
            await client.send_request(EpPacketRequest.GET_RESOURCE_ID_BY_LINK, "sys/greeter")
            == ts_server["greeterId"]
        )


async def test_an_unknown_typedef_name_is_reported(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        with pytest.raises(AsyncException) as missing:
            await client.send_request(EpPacketRequest.TYPEDEF_IDS_BY_NAMES, ["No.Such.Type"])
        assert missing.value.code == ExceptionCode.TYPEDEF_NOT_FOUND


async def test_requests_in_flight_together_are_each_answered(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        results = await asyncio.gather(
            *(
                client.send_request(EpPacketRequest.GET_RESOURCE_ID_BY_LINK, "sys/greeter")
                for _ in range(50)
            )
        )
        assert results == [ts_server["greeterId"]] * 50


async def test_a_value_larger_than_one_websocket_frame_round_trips(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        with pytest.raises(AsyncException) as missing:
            await client.send_request(
                EpPacketRequest.GET_RESOURCE_ID_BY_LINK, "sys/" + "x" * 1_000_000
            )
        assert missing.value.code == ExceptionCode.RESOURCE_NOT_FOUND


async def test_a_request_the_ts_server_does_not_handle_is_refused(
    ts_server: dict[str, Any],
) -> None:
    # esiur-ts has no ProcedureCall handler. A request a node does not handle is answered with
    # NotSupported, so the caller is not left waiting.
    async with await EpConnection.connect(url(ts_server)) as client:
        with pytest.raises(AsyncException) as refused:
            await asyncio.wait_for(client.send_request(EpPacketRequest.PROCEDURE_CALL, "x"), 5)
        assert refused.value.code == ExceptionCode.NOT_SUPPORTED


async def test_the_ts_server_lists_its_features_and_answers_keep_alive(
    ts_server: dict[str, Any],
) -> None:
    # docs/protocol-compatibility.md of esiur-dotnet: the features header and KeepAlive.
    async with await EpConnection.connect(url(ts_server)) as client:
        assert {1, 2, 3, 4} <= set(client.remote_features)
        sent = datetime.now(timezone.utc)
        first = await asyncio.wait_for(
            client.send_request(EpPacketRequest.KEEP_ALIVE, sent, UInt32(0)), 5
        )
        assert isinstance(first[0], datetime)
        assert int(first[1]) == 0



async def test_calls_in_the_list_and_the_indexed_form_with_a_ts_server(
    ts_server: dict[str, Any],
) -> None:
    # docs/tensor-arguments.md, "Call requests": [ResourceId, Index, Arguments, Leases], the
    # arguments a positional list or a TypedMap<UInt8, Dynamic> by argument index.
    async with await EpConnection.connect(url(ts_server)) as client:
        greeter = await client.get("sys/greeter")
        add = greeter.typedef.find_function("add")
        assert add is not None
        target = (UInt32(ts_server["greeterId"]), UInt16(add.index))
        assert await client.send_call(EpPacketRequest.INVOKE_FUNCTION, target, [2, 40]) == 42
        assert await client.send_call(EpPacketRequest.INVOKE_FUNCTION, target, {1: 40, 0: 2}) == 42
        assert await greeter.add(2, 40) == 42


async def test_a_ts_server_refuses_a_call_value_that_breaks_a_rule(
    ts_server: dict[str, Any],
) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        greeter = await client.get("sys/greeter")
        add = greeter.typedef.find_function("add")
        assert add is not None

        def call(arguments: bytes, leases: bytes) -> Any:
            items = compose(UInt32(ts_server["greeterId"])) + compose(UInt16(add.index))
            value = compose_tdu(Id.LIST, items + arguments + leases)
            return client._request(EpPacketRequest.INVOKE_FUNCTION, lambda: value)

        refusals = [
            # A bare value is no argument form any more.
            (compose(2), compose(None), LeaseErrors.ARGUMENTS),
            # A head with Leases null.
            (
                compose_tdu(Id.LIST, TensorHead(t.f32, (2, 3)).compose()),
                compose(None),
                LeaseErrors.leases_null(1),
            ),
            # An empty Leases list.
            (compose([2, 40]), compose(TypedList(t.u32, [])), LeaseErrors.LEASES_EMPTY),
        ]
        for arguments, leases, message in refusals:
            with pytest.raises(AsyncException) as refused:
                await asyncio.wait_for(call(arguments, leases), 5)
            assert (refused.value.type, refused.value.code, refused.value.message) == (
                ErrorType.MANAGEMENT, ExceptionCode.PARSE_ERROR, message,
            )
        assert await greeter.add(2, 40) == 42  # still serving


async def test_an_argument_above_the_ts_servers_allocation_is_leased_not_refused(
    ts_server: dict[str, Any],
) -> None:
    # Layer 1 refused this tensor here; layer 3 sender rule 1 leases it instead, and the
    # esiur-ts node loads it.
    async with await EpConnection.connect(url(ts_server)) as client:
        model = await client.get("sys/model")
        allocation = client.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE)
        packet = client.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE)
        count = allocation // 4 + 1  # above the allocation limit, within a packet
        assert 0 < count * 4 < packet
        values = [float(i % 7) for i in range(count)]
        doubled = await asyncio.wait_for(
            model.double(Tensor.from_values(t.f32, (count,), values)), 30
        )
        assert as_tensor(doubled).values() == [v * 2 for v in values]  # type: ignore[union-attr]
        assert client.leases.owned_count == 0  # the argument lease ended with the reply
        doubled = await model.double(Tensor.from_values(t.f32, (2,), [1, 2]))
        assert as_tensor(doubled).values() == [2, 4]  # type: ignore[union-attr]


async def test_a_python_holder_reads_and_releases_a_lease_an_esiur_ts_node_owns(
    ts_server: dict[str, Any],
) -> None:
    # docs/tensor-arguments.md, "Holder: loading a lease": GetLeaseRegion, its [Age, Value]
    # reply, the read window, LeaseEnded, and the errors of the owner, against esiur-ts.
    async with await EpConnection.connect(
        url(ts_server), tensor_chunk_size=4096, lease_read_window=2
    ) as client:
        leaser = await client.get("sys/leaser")
        before = await leaser.owned()
        assert await leaser.lend(64, 64) >= 1  # 16 KiB; on this fresh connection, lease 1
        values = [float(i) for i in range(64 * 64)]
        handle = client.leases.create_handle(LeaseRef(1, TensorHead(t.f32, (64, 64))), "result")

        region = as_tensor(await handle.get_region((2, 3), (2, 2)))
        assert region is not None and region.values() == [131, 132, 195, 196]
        progress: list[tuple[int, int]] = []
        loaded = as_tensor(
            await handle.load(on_progress=lambda done, total: progress.append((done, total)))
        )
        assert loaded is not None and loaded.shape == (64, 64)
        assert [float(value) for value in loaded.values()] == values
        # Four chunks of 4 KiB, two in flight at most.
        assert progress == [(4096, 16384), (8192, 16384), (12288, 16384), (16384, 16384)]
        assert client.leases.outstanding_reads == 0

        def read(lease_id: int, offset: tuple[int, ...], size: tuple[int, ...]) -> Any:
            return client.send_request(
                EpPacketRequest.GET_LEASE_REGION,
                UInt32(lease_id),
                *region_request_tail(offset, size),
                resolve_resources=False,
            )

        # The owner's refusals, word for word.
        with pytest.raises(AsyncException) as refused:
            await asyncio.wait_for(read(1, (0, 0), (1, 65)), 5)
        assert (refused.value.type, refused.value.code, refused.value.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            "Lease 1 is Tensor<Float32>[64,64] and has no region of size [1,65] at offset [0,0].",
        )

        # Released: the node ends its lease, and a read of it is LeaseNotFound.
        handle.release()
        for _ in range(100):
            if await leaser.owned() == before:
                break
            await asyncio.sleep(0.02)
        assert await leaser.owned() == before
        with pytest.raises(AsyncException) as refused:
            await asyncio.wait_for(read(1, (0, 0), (1, 1)), 5)
        assert (refused.value.type, refused.value.code, refused.value.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.LEASE_NOT_FOUND,
            "Lease 1 is not held on this connection.",
        )
        error = await asyncio.wait_for(handle.load(), 5)
        assert as_tensor(error) is not None  # the loaded copy stays readable

        # A LeaseEnded naming ids the node does not know is ignored.
        client.send(
            EpPacket.compose_notification(
                EpPacketNotification.LEASE_ENDED, compose_lease_ended([7, 8], None)
            )
        )
        assert await leaser.lend(2, 2) >= 1  # lease 3
        other = client.leases.create_handle(LeaseRef(3, TensorHead(t.f32, (2, 2))), "result")
        assert as_tensor(await other.load()).values() == [0, 1, 2, 3]  # type: ignore[union-attr]
        other.release()


async def test_a_call_with_a_deadline(ts_server: dict[str, Any]) -> None:
    # docs/call-deadline.md
    async with await EpConnection.connect(url(ts_server)) as client:
        waiter = await client.get("sys/waiter")
        started, stopped = await waiter.state()
        index = waiter.typedef.find_function("wait").index

        async def exceeded(call: Any, milliseconds: int) -> None:
            with pytest.raises(AsyncException) as late:
                await asyncio.wait_for(call, 10)
            assert (late.value.type, late.value.code, late.value.message) == (
                ErrorType.MANAGEMENT,
                ExceptionCode.DEADLINE_EXCEEDED,
                f"The deadline of {milliseconds} ms passed.",
            )

        def ask(milliseconds: int, deadline: int) -> Any:
            """A call with no timer here."""
            request = compose_call_request(
                [UInt32(waiter.instance_id), UInt16(index)], [milliseconds], deadline=deadline
            )
            _, reply = client._send_composed_request(
                EpPacketRequest.INVOKE_FUNCTION, request.value
            )
            return reply

        assert await waiter.call_with("wait", [10], deadline=60) == 10
        assert await ask(10, 60_000) == 10
        await exceeded(waiter.call_with("wait", [5000], deadline=0.3), 300)
        await exceeded(ask(5000, 300), 300)
        await exceeded(ask(5000, 0), 0)
        # The function was told at each deadline, and did not run for the one of 0.
        assert await waiter.state() == [started + 4, stopped + 2]


async def test_a_call_cancelled_by_its_caller(ts_server: dict[str, Any]) -> None:
    # docs/call-deadline.md, "Cancel": cancelling the task that awaits a call sends
    # TerminateExecution, which the esiur-ts node honours.
    async with await EpConnection.connect(url(ts_server)) as client:
        waiter = await client.get("sys/waiter")
        started, stopped = await waiter.state()
        index = waiter.typedef.find_function("wait").index

        async def state(expected: list[int]) -> None:
            for _ in range(250):
                if await waiter.state() == expected:
                    return
                await asyncio.sleep(0.02)
            assert await waiter.state() == expected

        async def wait() -> Any:
            return await waiter.wait(5000)

        task = asyncio.ensure_future(wait())
        await state([started + 1, stopped])
        before = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await state([started + 1, stopped + 1])
        assert time.perf_counter() - before < 2
        # Nothing is left waiting here: the late answers are ignored.
        for _ in range(100):
            if not client._requests:
                break
            await asyncio.sleep(0.02)
        assert not client._requests

        # A TerminateExecution sent here for a call with no cancel of its own.
        request = compose_call_request(
            [UInt32(waiter.instance_id), UInt16(index)], [5000], sender_parity=client.lease_parity
        )
        callback_id, reply = client._send_composed_request(
            EpPacketRequest.INVOKE_FUNCTION, request.value
        )
        await state([started + 2, stopped + 1])
        terminate = compose(UInt32(callback_id))
        _, terminated = client._send_composed_request(
            EpPacketRequest.TERMINATE_EXECUTION, terminate
        )
        assert await asyncio.wait_for(terminated, 5) is None
        with pytest.raises(AsyncException) as error:
            await asyncio.wait_for(reply, 5)
        assert (error.value.type, error.value.code, error.value.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.CANCELLED,
            "The call was cancelled.",
        )
        _, again = client._send_composed_request(EpPacketRequest.TERMINATE_EXECUTION, terminate)
        with pytest.raises(AsyncException) as error:
            await asyncio.wait_for(again, 5)
        assert error.value.code == ExceptionCode.NOT_ALLOWED
        await state([started + 2, stopped + 2])


async def test_connecting_to_a_closed_port_fails() -> None:
    with pytest.raises(OSError):
        await EpConnection.connect("ws://127.0.0.1:1", connect_timeout=5)


# ---- tensors above the limits as arguments and results (docs/tensor-arguments.md, layer 3) ------


def counting(rows: int, columns: int) -> Tensor:
    """A float tensor whose element ``i`` is ``i``, as ``sys/calls`` makes them."""
    return Tensor(t.f32, (rows, columns), array("f", range(rows * columns)).tobytes())


def total(value: Any) -> float:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return float(sum(array("f", bytes(tensor.to_bytes()))))


def triangle(n: int) -> float:
    return n * (n - 1) / 2


async def settled(read: Callable[[], Any], expected: Any) -> None:
    """Waits for an esiur-ts count to reach ``expected``: its releases arrive as notifications."""
    for _ in range(200):
        if await read() == expected:
            return
        await asyncio.sleep(0.02)
    assert await read() == expected


async def test_a_python_caller_sends_an_8_mib_argument_to_an_esiur_ts_node_as_a_lease(
    ts_server: dict[str, Any],
) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        calls = await client.get("sys/calls")
        big = counting(2048, 1024)  # 8 MiB, above the node's 4 MiB allocation limit
        assert await asyncio.wait_for(calls.sum(big), 30) == triangle(2048 * 1024)
        assert client.leases.owned_count == 0  # ended with the reply
        # The map form, the lease at index 1 between two inline tensors.
        small = counting(2, 2)
        result = await asyncio.wait_for(calls.call_with("three", {0: small, 1: big, 2: small}), 30)
        assert result == 6 + 1000 * triangle(2048 * 1024) + 6_000_000
        assert client.leases.owned_count == 0
        assert await calls.heldLeases() == 0


async def test_a_python_caller_loads_a_16_mib_result_an_esiur_ts_node_leases(
    ts_server: dict[str, Any],
) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        calls = await client.get("sys/calls")
        made = await asyncio.wait_for(calls.make(4096, 1024), 30)  # 16 MiB
        assert as_tensor(made).shape == (4096, 1024)  # type: ignore[union-attr]
        assert total(made) == triangle(4096 * 1024)
        await settled(calls.ownedLeases, 0)  # loaded, then released
        # An 8 MiB argument comes back as a leased result.
        big = counting(2048, 1024)
        echoed = await asyncio.wait_for(calls.echo(big), 30)
        assert bytes(as_tensor(echoed).to_bytes()) == bytes(big.to_bytes())  # type: ignore[union-attr]
        await settled(calls.ownedLeases, 0)
        assert client.leases.owned_count == 0


async def test_handles_between_a_python_caller_and_an_esiur_ts_node(
    ts_server: dict[str, Any],
) -> None:
    async with await EpConnection.connect(url(ts_server), inline_tensor_limit=1024) as client:
        calls = await client.get("sys/calls")
        # A TensorLease parameter at the node reads one region of the caller's tensor.
        assert await calls.corner(counting(64, 64)) == 65 + 66
        # The handle API: read in parts, then released.
        handle = await calls.call_leased("make", 64, 64)
        assert isinstance(handle, TensorLease)
        assert str(handle.head) == "Tensor<Float32>[64,64]"
        region = as_tensor(await handle.get_region((63, 60), (1, 4)))
        assert region is not None and region.values() == [4092, 4093, 4094, 4095]
        # Returned to its owner: the node uses its own tensor, nothing is read.
        assert await calls.sum(handle) == triangle(64 * 64)
        assert not handle.is_ended
        handle.release()
        await settled(calls.ownedLeases, 0)
        # The node passes an argument lease back: the caller gets its own tensor.
        argument = counting(64, 64)
        assert await calls.passBack(argument) is argument
        assert client.leases.owned_count == 0


async def test_an_esiur_ts_node_refuses_heads_before_any_read(ts_server: dict[str, Any]) -> None:
    async with await EpConnection.connect(url(ts_server), inline_tensor_limit=1024) as client:
        calls = await client.get("sys/calls")
        shaped = calls.typedef.find_function("shaped").index  # type: ignore[union-attr]
        error = await asyncio.wait_for(
            refusal(client.invoke(calls.instance_id, shaped, counting(64, 64))), 10
        )
        message = (
            "Argument `arg0` of `shaped` is declared Tensor<Float32>[*,4] and cannot hold "
            "Tensor<Float32>[64,64]."
        )
        assert (error.type, error.code, error.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            message,
        )
        bounded = calls.typedef.find_function("bounded").index  # type: ignore[union-attr]
        error = await asyncio.wait_for(
            refusal(client.invoke(calls.instance_id, bounded, counting(32, 32))), 10
        )
        assert (error.type, error.code) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
        assert client.leases.owned_count == 0


async def refusal(call: Any) -> AsyncException:
    with pytest.raises(AsyncException) as error:
        await call
    return error.value


# ---- FP8 tensors and Esiur.QuantizedTensor (docs/tensor-quantized.md, "Live exchange") ---------


def _bytes_of(value: Any) -> list[int]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return list(tensor.to_bytes())


def _floats_of(value: Any) -> list[float]:
    tensor = as_tensor(value)
    assert tensor is not None, f"{value!r} is no tensor"
    return [float(item) for item in tensor.values()]


async def test_a_python_client_with_no_registry_reads_fp8_and_quantized_properties_of_ts(
    ts_server: dict[str, Any],
) -> None:
    # The interop milestone: a record defined by the other side, decoded by a client with no
    # registry of its own; the well-known definition needs no fetch.
    async with await EpConnection.connect(url(ts_server)) as client:
        assert client.registry is None and client.warehouse is None
        quantizer = await client.get("sys/quantizer")
        activations = as_tensor(quantizer.activations)
        assert activations is not None
        assert (activations.element, activations.shape) == (t.f8e4m3.identifier, (2, 2))
        assert _bytes_of(activations) == [0x38, 0xC0, 0x30, 0x7E]
        gradients = as_tensor(quantizer.gradients)
        assert gradients is not None and gradients.element == t.f8e5m2.identifier
        assert _bytes_of(gradients) == [0x3C, 0x7C, 0x7E]
        weights = quantizer.weights
        assert isinstance(weights, QuantizedTensor)
        assert weights.Blocks is None and weights.ZeroPoint is None
        assert (weights.Packing, weights.Width) == (0, 0)
        assert as_tensor(weights.Values).element == t.f8e4m3.identifier  # type: ignore[union-attr]
        assert _bytes_of(weights.Values) == E4M3_VALUES
        assert _floats_of(weights.Scale) == [0.5]
        weights.validate()
        # The resource's type was fetched; the record's never was.
        assert not any(is_well_known_id(type_id) for type_id in client._typedefs)


@pytest.mark.parametrize(
    ("element", "values"),
    [(t.f8e4m3, E4M3_VALUES), (t.f8e5m2, E5M2_VALUES)],
    ids=["Float8E4M3", "Float8E5M2"],
)
async def test_a_ts_function_negates_fp8_values_of_a_python_record(
    ts_server: dict[str, Any], element: Any, values: list[int]
) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        quantizer = await client.get("sys/quantizer")
        result = await asyncio.wait_for(quantizer.negate(fp8_record(element, values)), 10)
        assert isinstance(result, QuantizedTensor)
        assert as_tensor(result.Values).element == element.identifier  # type: ignore[union-attr]
        # 1, NaN, -0, the largest finite value and the smallest subnormal, signs changed.
        assert _bytes_of(result.Values) == [byte ^ 0x80 for byte in values]
        assert _floats_of(result.Scale) == [1.0]
        assert result.Blocks is None and result.ZeroPoint is None


async def test_per_channel_int8_values_are_leased_to_ts_and_back(
    ts_server: dict[str, Any],
) -> None:
    # 8 KiB of values: above this client's inline limit (position 6) and the node's (position 8).
    async with await EpConnection.connect(url(ts_server), inline_tensor_limit=1024) as client:
        reads: list[Any] = []
        serve_read = client.leases.serve_read

        def counted(callback_id: int, tdu: Any) -> None:
            reads.append(callback_id)
            serve_read(callback_id, tdu)

        client.leases.serve_read = counted  # type: ignore[method-assign]
        quantizer = await client.get("sys/quantizer")
        record = per_channel(128, 64)
        result = await asyncio.wait_for(quantizer.negate(record), 20)
        assert reads, "the node read the leased Values"
        assert result.Blocks == [1, 0]
        assert as_tensor(result.Values).element == t.i8.identifier  # type: ignore[union-attr]
        assert _bytes_of(result.Values) == _bytes_of(record.Values)
        assert _floats_of(result.Scale) == [
            float(Tensor.from_values(t.f32, (), [2 * v]).values()[0])
            for v in _floats_of(record.Scale)
        ]

        # The handle API: the record with a TensorLease in its leased field, which from_leased
        # loads.
        negate = quantizer.typedef.find_function("negate").index  # type: ignore[union-attr]
        leased = await asyncio.wait_for(
            client.invoke_leased(quantizer.instance_id, negate, record), 20
        )
        assert isinstance(leased, QuantizedTensor)
        assert isinstance(leased.Values, TensorLease)
        assert leased.Values.head == TensorHead(t.i8, (128, 64))
        whole = await asyncio.wait_for(QuantizedTensor.from_leased(leased), 20)
        assert _bytes_of(whole.Values) == _bytes_of(record.Values)
        leased.Values.release()
        for _ in range(100):
            if client.leases.owned_count == client.leases.held_count == 0:
                break
            await asyncio.sleep(0.02)
        assert client.leases.owned_count == client.leases.held_count == 0


async def test_a_record_that_breaks_the_rules_is_refused_by_ts_and_by_python_with_one_message(
    ts_server: dict[str, Any],
) -> None:
    async with await EpConnection.connect(url(ts_server)) as client:
        quantizer = await client.get("sys/quantizer")
        received = await quantizer.receivedCount()
        # On send, here.
        with pytest.raises(QuantizedTensorError, match="Width` must be 0 without a packing"):
            quantizer.negate(broken())
        # On receipt, by the esiur-ts node, with the same message.
        error = await asyncio.wait_for(refusal(quantizer.negate(unchecked(broken()))), 10)
        assert (error.type, error.code, error.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            BROKEN,
        )
        assert await quantizer.receivedCount() == received
        # A reply the esiur-ts node sends unchecked, refused here on receipt.
        error = await asyncio.wait_for(refusal(quantizer.broken()), 10)
        assert (error.type, error.code, error.message) == (
            ErrorType.EXCEPTION,
            ExceptionCode.RUNTIME_EXCEPTION,
            BROKEN,
        )
