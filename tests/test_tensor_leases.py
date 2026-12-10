"""Tensor arguments and results that stay with their owner (docs/tensor-arguments.md of
esiur-dotnet), the data and the wire: the call value with ``Leases``, the ``Leased`` reply,
``GetLeaseRegion`` and its reply, ``LeaseEnded``, which tensors of a message are leased, and the
size of a chunk.

The vectors are the lease sections of the shared fixture (``tests/fixtures/tensor-v1.json``,
produced by esiur-ts). The connection tests run a Python client against a Python node in memory.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    CallValueError,
    LeaseErrors,
    LeasePosition,
    LeaseRef,
    ParserError,
    ParserLimitError,
    QuantizedTensor,
    QuantizedTensorError,
    RaggedHead,
    RaggedTensor,
    Tensor,
    TensorHead,
    Tru,
    TypedList,
    TypedTuple,
    TypeRegistry,
    UInt16,
    UInt32,
    UInt64,
    UndecodableValue,
    as_tensor,
    chunk_bytes,
    compose,
    parse,
    parse_notification,
    plan_box_chunks,
    plan_chunks,
    t,
)
from esiur.data.leases import (
    LeaseEndedValue,
    LeaseRegionRequest,
    call_target_count,
    choose_leases,
    compose_call_request,
    compose_lease_ended,
    compose_lease_region_request,
    compose_leased_reply,
    compose_region_reply,
    is_leased_answerable,
    lease_parity,
    parity_of,
    plan_leases,
    read_call_request,
    read_lease_ended,
    read_lease_region_request,
    read_leased_reply,
    read_region_reply,
)
from esiur.data.tensor import dtype_name
from esiur.data.tensor_chunks import count_box_chunks, iter_box_chunks
from esiur.data.tru import TENSOR_ELEMENTS, TruIdentifier, TruRagged, is_well_known_id
from esiur.data.wellknown import well_known_by_id, well_known_definition_of
from esiur.net import EpConnection, ParserConfiguration
from esiur.net.packets import (
    EpAuthPacketHeader,
    EpPacket,
    EpPacketMethod,
    EpPacketNotification,
    EpPacketReply,
    EpPacketRequest,
)
from esiur.resource import MemoryStore, Resource, Warehouse, function
from esiur.security import AllowAll

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "tensor-v1.json").read_text(encoding="utf-8")
)
# The dtype of each element by this library's own table, the one the JSON form uses: not always
# the lowercased element name (``float8_e4m3fn`` for ``Float8E4M3``).
DTYPES = {dtype_name(identifier): identifier for identifier in TENSOR_ELEMENTS}
DTYPE_NAMES = {identifier: name for name, identifier in DTYPES.items()}

# A head is a tensor descriptor with no content, which no reader outside the call value and the
# Leased reply accepts.
HEAD_WITHOUT_CONTENT = r"requires \d+ content bytes; none follow the descriptor\."
# Where the fixture leaves the text to each library, this one's own refusal is pinned, so a parse
# that breaks for another reason is not taken for the refusal.
OWN_REFUSALS = {
    # This library's tuple reader refuses every continuation, with a head or without (as Go's
    # does; .NET reads only TypeOfTarget there), so this vector stops before any head rule.
    # esiur-ts now reads tuple continuations and refuses it as a head without content. No
    # composer writes a continuation in a tuple. Pinned so the day continuations are read here
    # it fails and is looked at again.
    "head-as-a-continuation-in-a-tuple": r"^Unsupported TDU class\.$",
}


def named(section: str) -> list[Any]:
    return [pytest.param(entry, id=entry["name"]) for entry in FIXTURE[section]]


# ---- the record types of the lease sections ----------------------------------------------------


@dataclass
class LeasedLayer:
    weights: Any = None
    moments: Any = None
    bias: Any = None
    label: Any = None


@dataclass
class LeasedOuter:
    inner: Any = None
    step: Any = None


TYPES = TypeRegistry()
TYPES.register_record(
    LeasedLayer,
    [
        ("weights", t.tensor(t.f32, (2048, 1024))),
        ("moments", t.tensor(t.f32)),
        ("bias", t.tensor(t.f32, (2,))),
        ("label", t.string),
    ],
)
TYPES.register_record(LeasedOuter, [("inner", t.dynamic), ("step", t.string)])
RECORDS: dict[int, type] = {1: LeasedLayer, 2: LeasedOuter}


def record_class(type_def_id: str) -> type:
    """The class of a record of the lease sections, whose TypeDef id is a decimal string. An id
    in the reserved range comes from the built-in table, never from ``records`` or ``TYPES``."""
    type_id = int(type_def_id)
    if is_well_known_id(type_id):
        definition = well_known_by_id(type_id)
        assert definition is not None and definition.python_type is not None
        return definition.python_type
    return RECORDS[type_id]


def head_of(value: dict[str, Any]) -> TensorHead:
    if "offsets" in value:
        # The head of a ragged value: its values tensor, with its descriptor and offsets
        # (docs/tensor-ragged.md, "Leases").
        descriptor = TruRagged(DTYPES[value["dtype"]], tuple(value["shape"]))
        offsets = [
            Tensor.from_values(TruIdentifier.UINT32, (len(listed),), listed)
            for listed in value["offsets"]
        ]
        last = max(descriptor.ragged_dimensions)
        values_shape = (value["offsets"][-1][-1], *value["shape"][last + 1 :])
        return TensorHead(descriptor.element, values_shape, RaggedHead(descriptor, offsets))
    return TensorHead(DTYPES[value["dtype"]], value["shape"])


def head_fields(head: TensorHead) -> dict[str, Any]:
    """A head as the lease sections write it: the value's dtype and shape, and the offsets of a
    ragged head."""
    if head.ragged is None:
        return {"dtype": DTYPE_NAMES[head.element], "shape": list(head.shape)}
    return {
        "dtype": DTYPE_NAMES[head.element],
        "shape": list(head.ragged.descriptor.sizes or ()),
        "offsets": [
            list(head.ragged.offset_values(i))
            for i in range(len(head.ragged.descriptor.ragged_dimensions))
        ],
    }


def argument(value: dict[str, Any]) -> Any:
    """A value of the lease sections as a sender passes it."""
    if "lease" in value:
        return LeaseRef(value["lease"], head_of(value["head"]))
    if "record" in value:
        record = value["record"]
        return record_class(record["typeDefId"])(*(argument(field) for field in record["fields"]))
    # The other fields of a QuantizedTensor: a plain int, written as its declared UInt8 or
    # UInt32 by the composer, the plain list of `Blocks`, written as its declared
    # TypedList<UInt32>, and Null.
    if "null" in value:
        return None
    if "uint8" in value:
        return value["uint8"]
    if "uint32" in value:
        return value["uint32"]
    if "uint32List" in value:
        return list(value["uint32List"])
    if "tuple" in value:
        types = [Tru.parse(bytes.fromhex(declared))[0] for declared in value["tuple"]["types"]]
        return TypedTuple(types, [argument(element) for element in value["tuple"]["elements"]])
    if "tensor" in value:
        tensor = value["tensor"]
        return Tensor(DTYPES[tensor["dtype"]], tensor["shape"], bytes.fromhex(tensor["data"]))
    if "int32List" in value:
        return TypedList(t.i32, value["int32List"])
    assert set(value) == {"text"}, value
    return value["text"]


def describe(value: Any) -> Any:
    """A value a receiver read, as the lease sections write it; a tuple by its elements alone."""
    if isinstance(value, LeaseRef):
        return {"lease": value.lease_id, "head": head_fields(value.head)}
    built_in = well_known_definition_of(value)
    if built_in is not None:
        fields = [
            describe_field(prop.value_type, getattr(value, prop.name))
            for prop in built_in.properties
        ]
        return {"record": {"typeDefId": str(built_in.id), "fields": fields}}
    for type_def_id, record_type in RECORDS.items():
        if isinstance(value, record_type):
            fields = [describe(getattr(value, field)) for field in vars(value)]
            return {"record": {"typeDefId": str(type_def_id), "fields": fields}}
    if value is None:
        return {"null": True}
    if isinstance(value, tuple):
        return {"tuple": [describe(element) for element in value]}
    if isinstance(value, str):
        return {"text": value}
    if isinstance(value, list) and all(type(item) is int for item in value):
        return {"int32List": value}
    tensor = as_tensor(value)
    assert tensor is not None, value
    return {
        "tensor": {
            "dtype": DTYPE_NAMES[tensor.element],
            "shape": list(tensor.shape),
            "data": bytes(tensor.to_bytes()).hex(),
        }
    }


def describe_field(declared: Tru | None, value: Any) -> Any:
    """A field of a record a receiver read: a number by the width its declaration gives it, as
    the lease sections write the fields of a QuantizedTensor; anything else as :func:`describe`
    does."""
    if type(value) is int and declared is not None:
        if declared.identifier == TruIdentifier.UINT8:
            return {"uint8": value}
        if declared.identifier == TruIdentifier.UINT32:
            return {"uint32": value}
    if (
        isinstance(value, list)
        and declared is not None
        and declared.identifier == TruIdentifier.TYPED_LIST
    ):
        assert all(type(item) is int for item in value), value
        return {"uint32List": value}
    return describe(value)


def comparable(value: dict[str, Any]) -> Any:
    """A value of the lease sections as :func:`describe` writes it."""
    if "tuple" in value:
        return {"tuple": [comparable(element) for element in value["tuple"]["elements"]]}
    if "record" in value:
        record = value["record"]
        fields = [comparable(field) for field in record["fields"]]
        return {"record": {"typeDefId": record["typeDefId"], "fields": fields}}
    return value


def describe_lease(lease: LeaseRef) -> dict[str, Any]:
    return {
        "leaseId": lease.lease_id,
        "argument": lease.position.argument,
        "member": lease.position.member,
        "returned": lease.returned,
        **head_fields(lease.head),
    }


def call_target(entry: dict[str, Any]) -> list[Any]:
    target = entry["target"]
    if entry["request"] == "InvokeFunction":
        return [UInt32(target["resourceId"]), UInt16(target["index"])]
    if entry["request"] == "StaticCall":
        return [UInt64(int(target["typeId"])), UInt16(target["index"])]
    return [target["procedure"]]


def request_of(name: str) -> EpPacketRequest:
    return EpPacketRequest[re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()]


def expect_packet(
    data: bytes, method: EpPacketMethod, action: int, callback_id: int | None = None
) -> EpPacket:
    """The header of a whole packet."""
    packet = EpPacket()
    assert packet.parse(data) == len(data)
    assert packet.method == method
    assert packet.action == action
    if callback_id is not None:
        assert packet.callback_id == callback_id
    return packet


def sender_parity(opened: bool) -> int:
    return lease_parity(opened)


# ---- the fixture ---------------------------------------------------------------------------------


def test_the_fixture_covers_every_case_of_leases() -> None:
    sections = (
        "leasedCalls",
        "leasedReplies",
        "leaseReads",
        "leaseChoices",
        "leaseRejects",
        "leaseScripts",
        "chunkPlans",
    )
    for section in sections:
        names = [entry["name"] for entry in FIXTURE[section]]
        assert len(set(names)) == len(names), section

    calls = FIXTURE["leasedCalls"]
    assert any(d["form"] == "list" and len(d["heads"]) == 1 for d in calls)
    assert any(d["form"] == "map" and any(h["argument"] == 1 for h in d["heads"]) for d in calls)
    assert any(len(d["heads"]) == 2 and len(d["arguments"]) == 3 for d in calls)
    assert any(d["records"] and any(h["member"] is not None for h in d["heads"]) for d in calls)
    assert any(
        any("tuple" in a["value"] for a in d["arguments"])
        and any(h["member"] == 0 for h in d["heads"])
        for d in calls
    )
    assert {d["request"] for d in calls} == {"InvokeFunction", "StaticCall", "ProcedureCall"}
    assert any(any(h["returned"] for h in d["heads"]) for d in calls)
    assert any(len(d["leases"]) == 2 and d["leases"][0] == d["leases"][1] for d in calls)
    assert any(not d["leases"] and d["arguments"] for d in calls)
    assert any(not d["opened"] for d in calls)
    # Three or more arguments of one type chain as continuations, in both forms, and a head
    # breaks the run; test_leased_calls composes each of these byte for byte.
    names = {d["name"] for d in calls}
    for name in (
        "continuations-three-int32-lists",
        "continuations-three-tensors-then-a-head",
        "continuations-head-between-two-pairs",
    ):
        assert {name, name + "-map"} <= names, name
    assert any(any("int32List" in a["value"] for a in d["arguments"]) for d in calls)

    replies = FIXTURE["leasedReplies"]
    assert any("record" in d["value"] and len(d["heads"]) == 2 for d in replies)
    assert any("tuple" in d["value"] for d in replies)
    # Equal tuple elements are each written in full; no library chains them.
    assert any(d["name"] == "tuple-three-equal-inline-tensors-and-a-head" for d in replies)

    ended = [d for d in FIXTURE["leaseReads"] if d["kind"] == "ended"]
    assert any(d["from"] == "owner" and d["code"] is not None for d in ended)
    assert any(d["from"] == "holder" and d["code"] is None for d in ended)
    assert sum(d["kind"] == "read" for d in FIXTURE["leaseReads"]) >= 5

    choices = FIXTURE["leaseChoices"]
    assert any(sum(d["leased"]) > 1 for d in choices)
    assert any(d["limits"]["inlineTensorLimit"] > 0 for d in choices)

    rejects = FIXTURE["leaseRejects"]
    moved = next(d for d in rejects if d["name"] == "head-with-leases-null")
    assert moved["packet"] == "60050000004a14080708004a0d880b490a02020000000300000000"
    assert moved["error"] == LeaseErrors.leases_null(1)
    for message in ("InvokeFunction", "Completed", "Chunk", "EventOccurred", "Leased"):
        assert any(d["message"] == message for d in rejects)
    assert any(d["message"] == "Leased" and d["answers"] == "GetPropertyRegion" for d in rejects)
    assert any(d["answers"] == "GetLeaseRegion" for d in rejects)

    outcomes = [d["expect"] for d in FIXTURE["leaseScripts"]]
    for code in (
        ExceptionCode.LEASE_NOT_FOUND,
        ExceptionCode.TRANSFER_FAILED,
        ExceptionCode.PARSER_LIMIT_EXCEEDED,
    ):
        assert any(o["kind"] == "error" and o["code"] == code for o in outcomes)
    for kind in ("reply", "ownTensor", "ignored"):
        assert any(o["kind"] == kind for o in outcomes)
    assert len(outcomes) >= 10

    plans = FIXTURE["chunkPlans"]
    assert any(len(d["chunks"]) == 1 for d in plans)
    assert any(not d["chunks"] for d in plans)
    assert any(d["elementSize"] > d["maximumBytes"] for d in plans)
    assert any(any(start > 0 for start in d["offset"]) for d in plans)
    assert sum(d["limits"] is not None for d in plans) >= 5
    encrypted = [d for d in plans if d["limits"] and d["limits"]["encrypted"]]
    assert any(d["limits"]["localEncryptedRecord"] // 2 == d["maximumBytes"] for d in encrypted)
    assert any(d["limits"]["remoteEncryptedRecord"] // 2 == d["maximumBytes"] for d in encrypted)
    assert any(
        d["limits"] and not d["limits"]["encrypted"] and d["limits"]["localEncryptedRecord"] > 0
        for d in plans
    )


def test_the_fixture_holds_the_examples_of_the_document() -> None:
    def entry(section: str, name: str) -> dict[str, Any]:
        return next(d for d in FIXTURE[section] if d["name"] == name)

    assert entry("leasedCalls", "doc-example")["packet"] == (
        "6005000000" "4a18" "0807" "0800" "4a0d" "880b490a02" "0008000000040000" "8803480802"
    )
    assert entry("leasedCalls", "inline-argument")["packet"].endswith("00")
    assert entry("leasedReplies", "doc-example")["packet"] == (
        "a305000000" "4a12" "880b490a02" "0010000000040000" "8803480801"
    )
    read = entry("leaseReads", "doc-float32-whole")
    assert read["request"] == "6709000000" "4a0c" "0801" "880448080000" "c8020203"
    assert read["reply"].startswith("a0090000004a2708008823490a020200000003000000")
    chunk = entry("leaseReads", "doc-first-chunk")
    assert chunk["request"] == "6709000000" "4a0f" "0801" "880448080000" "c805850001" "0004"
    assert entry("leaseReads", "doc-released-by-the-holder")["packet"] == "2c4a06880348080100"
    assert entry("leaseReads", "doc-ended-by-the-owner")["packet"] == "2c4a0788034808010825"


def test_the_record_types_are_registered_as_the_fixture_names_them() -> None:
    records = [r for d in FIXTURE["leasedCalls"] + FIXTURE["leasedReplies"] for r in d["records"]]
    assert records
    for record in records:
        definition = TYPES.by_id(int(record["typeDefId"]))
        assert str(definition.id) == record["typeDefId"]
        assert definition.name == record["name"]
        assert definition.python_type is RECORDS[int(record["typeDefId"])]
        fields = [
            {"name": p.name, "type": p.value_type.compose().hex() if p.value_type else None}
            for p in definition.properties
        ]
        assert fields == record["fields"]


@pytest.mark.parametrize("entry", named("leasedCalls"))
def test_leased_calls(entry: dict[str, Any]) -> None:
    request = request_of(entry["request"])
    parity = sender_parity(entry["opened"])
    args: Any = (
        [argument(a["value"]) for a in entry["arguments"]]
        if entry["form"] == "list"
        else {a["index"]: argument(a["value"]) for a in entry["arguments"]}
    )
    composed = compose_call_request(call_target(entry), args, types=TYPES, sender_parity=parity)
    assert EpPacket.compose_request(request, entry["callbackId"], composed.value).hex() == (
        entry["packet"]
    )
    assert list(composed.leases) == entry["leases"]

    data = bytes.fromhex(entry["packet"])
    expect_packet(data, EpPacketMethod.REQUEST, request, entry["callbackId"])
    read = read_call_request(
        data, 5, call_target_count(request), sender_parity=parity, types=TYPES
    )
    assert read.target == [getattr(item, "value", item) for item in call_target(entry)]
    assert read.form == entry["form"]
    pairs = enumerate(read.arguments) if isinstance(read.arguments, list) else read.arguments.items()
    assert [{"index": index, "value": describe(value)} for index, value in pairs] == [
        {"index": a["index"], "value": comparable(a["value"])} for a in entry["arguments"]
    ]
    assert [describe_lease(lease) for lease in read.leases] == entry["heads"]


@pytest.mark.parametrize("entry", named("leasedReplies"))
def test_leased_replies(entry: dict[str, Any]) -> None:
    parity = sender_parity(entry["opened"])
    composed = compose_leased_reply(argument(entry["value"]), types=TYPES, sender_parity=parity)
    assert EpPacket.compose_reply(EpPacketReply.LEASED, entry["callbackId"], composed.value).hex() == (
        entry["packet"]
    )
    assert list(composed.leases) == entry["leases"]

    data = bytes.fromhex(entry["packet"])
    expect_packet(data, EpPacketMethod.REPLY, EpPacketReply.LEASED, entry["callbackId"])
    read = read_leased_reply(data, 5, sender_parity=parity, types=TYPES)
    assert describe(read.value) == comparable(entry["value"])
    assert [describe_lease(lease) for lease in read.leases] == entry["heads"]


# ---- QuantizedTensor in the lease positions (docs/tensor-quantized.md) ----------------------------


def _is_quantized(value: dict[str, Any]) -> bool:
    return "record" in value and is_well_known_id(int(value["record"]["typeDefId"]))


QUANTIZED_CASES = [
    pytest.param(entry, argument["index"], id=f"leasedCalls/{entry['name']}")
    for entry in FIXTURE["leasedCalls"]
    for argument in entry["arguments"]
    if _is_quantized(argument["value"])
] + [
    pytest.param(entry, None, id=f"leasedReplies/{entry['name']}")
    for entry in FIXTURE["leasedReplies"]
    if _is_quantized(entry["value"])
]


def test_the_lease_sections_hold_quantized_records() -> None:
    names = [case.id for case in QUANTIZED_CASES]
    assert "leasedCalls/quantized-values-leased" in names
    assert "leasedReplies/quantized-values-leased" in names
    for section in ("leasedCalls", "leasedReplies"):
        # A record whose Scale, not only its Values, is a head.
        assert any(
            case.id.startswith(section)
            and {head["member"] for head in case.values[0]["heads"]} >= {2, 3}
            for case in QUANTIZED_CASES
        ), section
    kinds = set()
    for case in QUANTIZED_CASES:
        entry, index = case.values
        # The definition is built in, so the fixture names no record type for it.
        assert entry["records"] == []
        value = entry["value"] if index is None else entry["arguments"][index]["value"]
        kinds |= {next(iter(field)) for field in value["record"]["fields"]}
    assert kinds >= {"null", "uint8", "uint32", "uint32List", "tensor", "lease"}


def _read_quantized(entry: dict[str, Any], index: int | None) -> Any:
    """The record of a quantized case as a receiver with no registry reads it."""
    data = bytes.fromhex(entry["packet"])
    parity = sender_parity(entry["opened"])
    if index is None:
        return read_leased_reply(data, 5, sender_parity=parity, types=None).value
    request = request_of(entry["request"])
    read = read_call_request(data, 5, call_target_count(request), sender_parity=parity, types=None)
    return read.arguments[index]


class _ServedLease:
    """A stand-in for a ``TensorLease`` handle: its head, and a load that counts."""

    def __init__(self, ref: LeaseRef, tensor: Tensor, loads: list[str], name: str) -> None:
        self.lease_id = ref.lease_id
        self.head = ref.head
        self._tensor = tensor
        self._loads = loads
        self._name = name

    async def load(self) -> Tensor:
        self._loads.append(self._name)
        await asyncio.sleep(0)
        return self._tensor


@pytest.mark.parametrize(("entry", "index"), QUANTIZED_CASES)
def test_quantized_records_are_read_without_a_registry(
    entry: dict[str, Any], index: int | None
) -> None:
    # The same record as the packet, read with no registry of any kind.
    value = _read_quantized(entry, index)
    assert isinstance(value, QuantizedTensor)
    expected = entry["value"] if index is None else entry["arguments"][index]["value"]
    assert describe(value) == comparable(expected)
    # And composed with none.
    request = None if index is None else request_of(entry["request"])
    parity = sender_parity(entry["opened"])
    if request is None:
        composed = compose_leased_reply(argument(expected), sender_parity=parity)
        packet = EpPacket.compose_reply(EpPacketReply.LEASED, entry["callbackId"], composed.value)
    else:
        args = [argument(a["value"]) for a in entry["arguments"]]
        composed = compose_call_request(call_target(entry), args, sender_parity=parity)
        packet = EpPacket.compose_request(request, entry["callbackId"], composed.value)
    assert packet.hex() == entry["packet"]
    assert list(composed.leases) == entry["leases"]


@pytest.mark.parametrize(("entry", "index"), QUANTIZED_CASES)
def test_quantized_records_are_made_whole_by_from_leased(
    entry: dict[str, Any], index: int | None
) -> None:
    record = _read_quantized(entry, index)
    assert isinstance(record, QuantizedTensor)
    inline = {name: getattr(record, name) for name in ("Scale", "Values", "ZeroPoint")}

    # The handle API leaves a handle in each field that was a head; each is served here from a
    # tensor of the head's element and shape, and counted as it loads.
    served: dict[str, Tensor] = {}
    loads: list[str] = []
    for name in ("Scale", "Values", "ZeroPoint"):
        ref = getattr(record, name)
        if not isinstance(ref, LeaseRef):
            continue
        # (i * 7 + 3) & 0xFF, which repeats every 256 bytes.
        length = ref.head.byte_length
        content = (bytes((i * 7 + 3) & 0xFF for i in range(256)) * (length // 256 + 1))[:length]
        served[name] = Tensor(ref.head.element, ref.head.shape, content)
        setattr(record, name, _ServedLease(ref, served[name], loads, name))
    assert len(served) == len(entry["heads"])

    # Validated against the heads' descriptors, before anything is loaded.
    record.validate()
    assert loads == []
    whole = asyncio.run(QuantizedTensor.from_leased(record))
    assert sorted(loads) == sorted(served)
    assert isinstance(whole, QuantizedTensor) and whole is not record
    for name in ("Scale", "Values", "ZeroPoint"):
        if name in served:
            assert getattr(whole, name) is served[name]
        else:
            assert getattr(whole, name) is inline[name]
    for name in ("Blocks", "Packing", "Width"):
        assert getattr(whole, name) == getattr(record, name)
    whole.validate()

    # A record that fails its rules loads nothing.
    loads.clear()
    record.Width = 3
    with pytest.raises(QuantizedTensorError, match="`Width` must be 0 without a packing, not 3."):
        asyncio.run(QuantizedTensor.from_leased(record))
    assert loads == []

    # A lease reference with no handle cannot be loaded, and a lease is not dequantized.
    unloaded = _read_quantized(entry, index)
    with pytest.raises(TypeError, match="is a lease reference with no handle to load it from."):
        asyncio.run(QuantizedTensor.from_leased(unloaded))
    with pytest.raises(ValueError, match="is a lease; load the record with from_leased first."):
        unloaded.dequantize()


@pytest.mark.parametrize("entry", named("leaseReads"))
def test_lease_reads_and_ends(entry: dict[str, Any]) -> None:
    if entry["kind"] == "ended":
        value = compose_lease_ended(entry["leases"], entry["code"])
        packet = EpPacket.compose_notification(EpPacketNotification.LEASE_ENDED, value)
        assert packet.hex() == entry["packet"]
        data = bytes.fromhex(entry["packet"])
        expect_packet(data, EpPacketMethod.NOTIFICATION, EpPacketNotification.LEASE_ENDED)
        assert read_lease_ended(data, 1) == LeaseEndedValue(tuple(entry["leases"]), entry["code"])
        return

    value = compose_lease_region_request(entry["leaseId"], entry["offset"], entry["size"])
    packet = EpPacket.compose_request(EpPacketRequest.GET_LEASE_REGION, entry["callbackId"], value)
    assert packet.hex() == entry["request"]
    data = bytes.fromhex(entry["request"])
    expect_packet(data, EpPacketMethod.REQUEST, EpPacketRequest.GET_LEASE_REGION, entry["callbackId"])
    assert read_lease_region_request(data, 5) == LeaseRegionRequest(
        entry["leaseId"], tuple(entry["offset"]), tuple(entry["size"])
    )
    if entry["reply"] is None:
        return

    whole: Tensor | RaggedTensor = (
        # A lease of a ragged value is read as regions of its values tensor.
        RaggedTensor.from_bytes(
            DTYPES[entry["dtype"]], entry["shape"], entry["offsets"], bytes.fromhex(entry["whole"])
        )
        if "offsets" in entry
        else Tensor(DTYPES[entry["dtype"]], entry["shape"], bytes.fromhex(entry["whole"]))
    )
    region = whole.copy_region(entry["offset"], entry["size"])
    reply = EpPacket.compose_reply(
        EpPacketReply.COMPLETED, entry["callbackId"], compose_region_reply(0, region)
    )
    assert reply.hex() == entry["reply"]
    answered = read_region_reply(parse(bytes.fromhex(entry["reply"]), 5))
    assert answered.age == 0
    assert answered.value.element == DTYPES[entry["dtype"]]
    assert list(answered.value.shape) == entry["size"]
    assert bytes(answered.value.to_bytes()).hex() == entry["region"]


@pytest.mark.parametrize("entry", named("leaseChoices"))
def test_lease_choices(entry: dict[str, Any]) -> None:
    limits = entry["limits"]
    # The rule with ragged values (docs/tensor-ragged.md, "Leases"): their offset bytes, and
    # rule 6's refusal.
    plan = plan_leases(
        entry["byteLengths"],
        entry.get("offsetBytes"),
        maximum_allocation_size=limits["maximumAllocationSize"],
        maximum_packet_size=limits["maximumPacketSize"],
        inline_tensor_limit=limits["inlineTensorLimit"],
        already_inline=limits["alreadyInline"],
    )
    assert plan.refused == entry.get("refused", False)
    if not plan.refused or "refused" not in entry:
        assert plan.leased == entry["leased"]
    if "offsetBytes" in entry:
        return
    assert (
        choose_leases(
            entry["byteLengths"],
            maximum_allocation_size=limits["maximumAllocationSize"],
            maximum_packet_size=limits["maximumPacketSize"],
            inline_tensor_limit=limits["inlineTensorLimit"],
            already_inline=limits["alreadyInline"],
        )
        == entry["leased"]
    )


@pytest.mark.parametrize("entry", named("leaseRejects"))
def test_lease_rejects(entry: dict[str, Any]) -> None:
    data = bytes.fromhex(entry["packet"])
    parity = sender_parity(entry["opened"])
    message = entry["message"]
    answers = None if entry["answers"] is None else request_of(entry["answers"])
    if (
        message == "Leased"
        and entry["error"] is None
        and answers is not None
        and not is_leased_answerable(answers)
    ):
        # The value reads; what is refused is the reply itself, which answers no call.
        assert read_leased_reply(data, 5, sender_parity=parity, types=TYPES).leases
        return

    def refusal() -> Any:
        if message in ("InvokeFunction", "StaticCall", "ProcedureCall"):
            request = request_of(message)
            expect_packet(data, EpPacketMethod.REQUEST, request)
            return read_call_request(
                data, 5, call_target_count(request), sender_parity=parity, types=TYPES
            )
        if message == "Leased":
            expect_packet(data, EpPacketMethod.REPLY, EpPacketReply.LEASED)
            return read_leased_reply(data, 5, sender_parity=parity, types=TYPES)
        if message == "EventOccurred":
            expect_packet(data, EpPacketMethod.NOTIFICATION, EpPacketNotification.EVENT_OCCURRED)
            return parse(data, 1, types=TYPES)
        expect_packet(data, EpPacketMethod.REPLY, EpPacketReply[message.upper()])
        return parse(data, 5, types=TYPES)

    with pytest.raises(ParserError) as refused:
        refusal()
    # Every refusal is a parse error, never a parser limit.
    assert not isinstance(refused.value, ParserLimitError)
    if entry["error"] is not None:
        assert isinstance(refused.value, CallValueError)
        assert str(refused.value) == entry["error"]
    else:
        assert re.search(OWN_REFUSALS.get(entry["name"], HEAD_WITHOUT_CONTENT), str(refused.value))


@pytest.mark.parametrize("entry", named("leaseScripts"))
def test_lease_scripts_read(entry: dict[str, Any]) -> None:
    """The packets of each script read; what the connection does with them is replayed by the
    connection tests."""
    own = sender_parity(entry["opened"])
    peer = 1 - own
    leased: list[LeaseRef] = []
    for step in entry["steps"]:
        data = bytes.fromhex(step["packet"])
        packet = EpPacket()
        assert packet.parse(data) == len(data)
        parity = own if step["from"] == "self" else peer
        if packet.method == EpPacketMethod.NOTIFICATION:
            assert packet.action == EpPacketNotification.LEASE_ENDED
            read_lease_ended(data, 1)
        elif packet.method == EpPacketMethod.REQUEST:
            if packet.action == EpPacketRequest.GET_LEASE_REGION:
                read_lease_region_request(data, 5)
            else:
                read_call_request(
                    data, 5, call_target_count(packet.action), sender_parity=parity, types=TYPES
                )
        elif packet.action == EpPacketReply.LEASED:
            leased += read_leased_reply(data, 5, sender_parity=parity, types=TYPES).leases
        else:
            assert packet.action == EpPacketReply.COMPLETED
            parse(data, 5)

    outcome = entry["expect"]
    last = bytes.fromhex(entry["steps"][-1]["packet"])
    if outcome["kind"] == "error" and outcome["code"] == ExceptionCode.LEASE_NOT_FOUND:
        read = read_lease_region_request(last, 5)
        assert outcome["message"] == LeaseErrors.lease_not_found(read.lease_id)
    if outcome["kind"] == "error" and outcome["code"] == ExceptionCode.RUNTIME_EXCEPTION:
        read = read_lease_region_request(last, 5)
        (lease,) = (d for d in entry["leases"] if d["leaseId"] == read.lease_id)
        assert outcome["message"] == LeaseErrors.lease_region(
            read.lease_id, head_of(lease), read.offset, read.size
        )
    if outcome["kind"] == "reply":
        data = bytes.fromhex(outcome["packet"])
        expect_packet(data, EpPacketMethod.REPLY, EpPacketReply.COMPLETED)
        assert read_region_reply(parse(data, 5)).age == 0
    if outcome["kind"] == "ownTensor":
        # The Leased reply names a lease of the caller's own: its tensor comes back.
        (lease,) = (lease for lease in leased if lease.lease_id == outcome["leaseId"])
        assert lease.returned


@pytest.mark.parametrize("entry", named("chunkPlans"))
def test_chunk_plans(entry: dict[str, Any]) -> None:
    def plain(chunks: Any) -> list[dict[str, list[int]]]:
        return [{"offset": list(offset), "size": list(size)} for offset, size in chunks]

    offset, size = entry["offset"], entry["size"]
    element_size, maximum_bytes = entry["elementSize"], entry["maximumBytes"]
    assert plain(plan_box_chunks(offset, size, element_size, maximum_bytes)) == entry["chunks"]
    # Cut one at a time, and counted without cutting: the same chunks, and as many.
    assert plain(iter_box_chunks(offset, size, element_size, maximum_bytes)) == entry["chunks"]
    assert count_box_chunks(size, element_size, maximum_bytes) == len(entry["chunks"])
    if not any(offset):
        assert plain(plan_chunks(size, element_size, maximum_bytes)) == entry["chunks"]

    # The chunks are the box, in row-major order, and none of them is larger than the bound.
    def count(shape: list[int]) -> int:
        total = 1
        for extent in shape:
            total *= extent
        return total

    most = max(1, maximum_bytes // element_size)
    assert all(count(chunk["size"]) <= most for chunk in entry["chunks"])
    assert sum(count(chunk["size"]) for chunk in entry["chunks"]) == count(size)

    limits = entry["limits"]
    if limits is None:
        return
    assert (
        chunk_bytes(
            limits["chunkSize"],
            local_allocation=limits["localAllocation"],
            local_packet=limits["localPacket"],
            remote_allocation=limits["remoteAllocation"],
            remote_packet=limits["remotePacket"],
            encrypted=limits["encrypted"],
            local_encrypted_record=limits["localEncryptedRecord"],
            remote_encrypted_record=limits["remoteEncryptedRecord"],
        )
        == maximum_bytes
    )
    # The bound a connection with these limits takes for its chunks.
    connection = EpConnection(
        parser=ParserConfiguration(
            maximum_allocation_size=limits["localAllocation"],
            maximum_packet_size=limits["localPacket"],
            maximum_encrypted_record_size=limits["localEncryptedRecord"],
        ),
        tensor_chunk_size=limits["chunkSize"],
    )
    connection._remote_headers.update(
        {
            EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE: limits["remoteAllocation"],
            EpAuthPacketHeader.MAXIMUM_PACKET_SIZE: limits["remotePacket"],
            EpAuthPacketHeader.MAXIMUM_ENCRYPTED_RECORD_SIZE: limits["remoteEncryptedRecord"],
        }
    )
    connection._encryption_active = limits["encrypted"]
    assert connection.chunk_bytes == maximum_bytes


def test_chunks_are_counted_and_cut_one_at_a_time_however_many_there_are() -> None:
    # 2^26 chunks of one element: counted at once, and the first ones cut without the rest.
    size, element_size = (8192, 8192), 4
    assert count_box_chunks(size, element_size, 4) == 8192 * 8192
    chunks = iter_box_chunks((0, 0), size, element_size, 4)
    assert [next(chunks) for _ in range(3)] == [
        ((0, 0), (1, 1)),
        ((0, 1), (1, 1)),
        ((0, 2), (1, 1)),
    ]
    # Every shape and bound, against an eager reference that shares no code with the iterator,
    # and checked to tile the box in row-major order within the bound.
    for shape in ((), (0, 3), (5,), (3, 5), (2, 3, 5), (4, 1, 7)):
        for bound in (0, 1, 3, 4, 8, 12, 20, 60, 1000):
            for width in (1, 2, 4, 8):
                for offset in ((0,) * len(shape), (1,) * len(shape)):
                    _check_box_chunks(offset, shape, width, bound)
    # And random boxes: zero extents, rank 0 to 4, bounds below one element and above the box.
    rng = random.Random(20261209)
    for _ in range(2000):
        rank = rng.randint(0, 4)
        shape = tuple(rng.randint(0, 6) for _ in range(rank))
        offset = tuple(rng.randint(0, 3) for _ in range(rank))
        _check_box_chunks(offset, shape, rng.randint(1, 8), rng.randint(0, 300))


def _reference_box_chunks(
    offset: tuple[int, ...], size: tuple[int, ...], width: int, bound: int
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """The chunks of a box as the libraries cut them, built eagerly: whole rows along the first
    dimension, a row too large cut along the next. It shares no code with iter_box_chunks."""
    if any(extent <= 0 for extent in size):
        return []
    most = max(1, bound // width)
    chunks: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def split(start: list[int], extents: list[int], dimension: int) -> None:
        if math.prod(extents) <= most or dimension == len(extents):
            chunks.append((tuple(start), tuple(extents)))
            return
        row = math.prod(extents[dimension + 1 :])
        if row <= most:
            rows = min(most // row, extents[dimension])
            for done in range(0, extents[dimension], rows):
                here, there = list(start), list(extents)
                here[dimension] += done
                there[dimension] = min(rows, extents[dimension] - done)
                chunks.append((tuple(here), tuple(there)))
            return
        for i in range(extents[dimension]):
            here, there = list(start), list(extents)
            here[dimension] += i
            there[dimension] = 1
            split(here, there, dimension + 1)

    split(list(offset), list(size), 0)
    return chunks


def _row_major(offset: tuple[int, ...], size: tuple[int, ...]) -> list[tuple[int, ...]]:
    return list(itertools.product(*(range(o, o + s) for o, s in zip(offset, size, strict=True))))


def _check_box_chunks(offset: tuple[int, ...], size: tuple[int, ...], width: int, bound: int) -> None:
    chunks = list(iter_box_chunks(offset, size, width, bound))
    case = (offset, size, width, bound)
    assert chunks == _reference_box_chunks(offset, size, width, bound), case
    assert count_box_chunks(size, width, bound) == len(chunks), case
    # The chunks, each walked in row-major order one after the other, are the box's elements in
    # row-major order: they tile it exactly, with no gap or overlap, and in order.
    if any(extent <= 0 for extent in size):
        assert chunks == [], case
    else:
        walked = [point for start, extents in chunks for point in _row_major(start, extents)]
        assert walked == _row_major(offset, size), case
    most = max(1, bound // width)
    for start, extents in chunks:
        assert len(start) == len(extents) == len(size), case
        assert math.prod(extents) <= most, case


# ---- ids, codes and leases -----------------------------------------------------------------------

HEAD = TensorHead(t.f32, (2048, 1024))
TARGET = [UInt32(7), UInt16(0)]


def test_the_parity_of_an_id_names_the_side_that_allocated_it() -> None:
    assert lease_parity(True) == 0
    assert lease_parity(False) == 1
    assert [parity_of(lease_id) for lease_id in (1, 2, 3, 0xFFFF_FFFE, 0xFFFF_FFFF)] == [
        1, 0, 1, 0, 1,
    ]


def test_the_codes_of_leases() -> None:
    assert EpPacketRequest.GET_LEASE_REGION == 0x7
    assert EpPacketReply.LEASED == 0x3
    assert EpPacketNotification.LEASE_ENDED == 0xC
    assert ExceptionCode.LEASE_NOT_FOUND == 48
    assert ExceptionCode.TRANSFER_FAILED == 49
    assert call_target_count(EpPacketRequest.INVOKE_FUNCTION) == 2
    assert call_target_count(EpPacketRequest.STATIC_CALL) == 2
    assert call_target_count(EpPacketRequest.PROCEDURE_CALL) == 1
    assert is_leased_answerable(EpPacketRequest.INVOKE_FUNCTION)
    assert is_leased_answerable(EpPacketRequest.STATIC_CALL)
    assert is_leased_answerable(EpPacketRequest.PROCEDURE_CALL)
    assert not is_leased_answerable(EpPacketRequest.GET_PROPERTY_REGION)
    assert not is_leased_answerable(EpPacketRequest.GET_LEASE_REGION)


def test_a_lease_is_a_non_zero_uint32_and_a_head() -> None:
    lease = LeaseRef(2, HEAD)
    assert (lease.lease_id, lease.head, lease.position, lease.returned) == (
        2, HEAD, LeasePosition(None, None), False,
    )
    assert str(lease) == f"Lease 2: {HEAD}"
    for wrong in (0, -1, 1 << 32, True, 1.0):
        with pytest.raises(ValueError, match="non-zero UInt32"):
            LeaseRef(wrong, HEAD)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tensor head"):
        LeaseRef(2, Tensor.from_values(t.f32, (1,), [1]))  # type: ignore[arg-type]


def test_a_lease_is_composed_only_in_a_call_or_a_leased_reply() -> None:
    with pytest.raises(TypeError, match="only as an argument of a call"):
        compose(LeaseRef(2, HEAD))
    with pytest.raises(TypeError, match="only as an argument of a call"):
        compose([LeaseRef(2, HEAD)])


def test_a_head_without_a_lease_is_no_argument() -> None:
    with pytest.raises(TypeError, match="no lease serves"):
        compose_call_request(TARGET, [HEAD])
    with pytest.raises(TypeError, match="no lease serves"):
        compose_leased_reply(HEAD)


@pytest.mark.parametrize(
    "args",
    [
        [[LeaseRef(2, HEAD)]],
        [{"a": LeaseRef(2, HEAD)}],
        [LeasedOuter(LeasedLayer(LeaseRef(2, HEAD)), "deep")],
    ],
    ids=["in-a-list", "in-a-map", "two-records-deep"],
)
def test_a_lease_deeper_than_a_field_of_an_argument_is_refused(args: list[Any]) -> None:
    with pytest.raises(ValueError, match="it cannot be inside anything else"):
        compose_call_request(TARGET, args, types=TYPES)


def test_an_id_of_the_sender_named_twice_is_refused_and_a_returned_one_is_not() -> None:
    twice = [LeaseRef(2, HEAD), LeaseRef(2, HEAD)]
    with pytest.raises(ValueError, match=re.escape(LeaseErrors.lease_repeated(2))):
        compose_call_request(TARGET, twice, sender_parity=0)
    # Without the parity nothing is checked; the reader refuses it.
    composed = compose_call_request(TARGET, twice)
    value = EpPacket.compose_request(EpPacketRequest.INVOKE_FUNCTION, 1, composed.value)
    with pytest.raises(CallValueError, match=re.escape(LeaseErrors.lease_repeated(2))):
        read_call_request(value, 5, 2, sender_parity=0)
    # An id of the receiver goes back to it, as often as it is passed.
    returned = compose_call_request(TARGET, [LeaseRef(1, HEAD)] * 2, sender_parity=0)
    assert returned.leases == (1, 1)
    value = EpPacket.compose_request(EpPacketRequest.INVOKE_FUNCTION, 1, returned.value)
    read = read_call_request(value, 5, 2, sender_parity=0)
    assert [(lease.lease_id, lease.returned) for lease in read.leases] == [(1, True), (1, True)]


def test_consecutive_heads_are_each_written_whole() -> None:
    descriptor = compose_call_request(TARGET, [LeaseRef(2, HEAD)]).value[-18:-5]
    assert descriptor.hex() == "880b490a020008000000040000"
    composed = compose_call_request(TARGET, [LeaseRef(2, HEAD), LeaseRef(4, HEAD)])
    assert composed.value.count(descriptor) == 2
    # The same in a tuple, and a value of the same type after a head is not its continuation.
    small = TensorHead(t.f32, (2, 3))
    element = small.descriptor
    value = TypedTuple(
        [element, element, element],
        [LeaseRef(2, small), LeaseRef(4, small), Tensor.from_values(t.f32, (2, 3), range(6))],
    )
    composed = compose_leased_reply(value)
    assert composed.value.count(bytes.fromhex("880b490a020200000003000000")) == 2
    assert composed.value.endswith(bytes.fromhex("880448080204"))
    read = read_leased_reply(
        EpPacket.compose_reply(EpPacketReply.LEASED, 1, composed.value), 5, sender_parity=0
    )
    assert [lease.position.member for lease in read.leases] == [0, 1]
    assert as_tensor(read.value[2]).values() == [0, 1, 2, 3, 4, 5]  # type: ignore[union-attr]


def test_leases_is_null_without_heads_and_a_leased_reply_needs_one() -> None:
    composed = compose_call_request(TARGET, ["x"])
    assert composed.leases == ()
    assert composed.value.endswith(b"\x00")
    assert parse(composed.value) == [7, 0, ["x"], None]
    with pytest.raises(ValueError, match=re.escape(LeaseErrors.NO_HEAD)):
        compose_leased_reply("x")
    with pytest.raises(ValueError, match=re.escape(LeaseErrors.NO_HEAD)):
        compose_leased_reply(LeasedLayer(label="no head"), types=TYPES)


def test_the_indexed_form_names_its_arguments() -> None:
    composed = compose_call_request(TARGET, {3: "late", 0: LeaseRef(2, HEAD)}, sender_parity=0)
    value = EpPacket.compose_request(EpPacketRequest.INVOKE_FUNCTION, 1, composed.value)
    read = read_call_request(value, 5, 2, sender_parity=0)
    assert read.form == "map"
    assert isinstance(read.arguments, dict) and read.arguments[3] == "late"
    assert [lease.position for lease in read.leases] == [LeasePosition(0, None)]
    with pytest.raises(ValueError, match="0 to 255"):
        compose_call_request(TARGET, {256: "x"})
    with pytest.raises(TypeError, match="sequence, or a mapping"):
        compose_call_request(TARGET, "xy")


def test_the_peers_limits_bound_what_is_inline() -> None:
    tensor = Tensor.from_values(t.f32, (64,), [0] * 64)
    with pytest.raises(ParserLimitError, match="advertised 100-byte limit"):
        compose_call_request(TARGET, [tensor], maximum_allocation_size=100)
    with pytest.raises(ParserLimitError, match="advertised 100-byte limit"):
        compose_call_request(TARGET, [tensor], maximum_packet_size=100)
    # A head is no allocation.
    assert compose_call_request(TARGET, [LeaseRef(2, HEAD)], maximum_allocation_size=100).leases


def test_a_lease_region_request_and_lease_ended_refuse_what_they_are_not() -> None:
    # Id 0 is composed (a peer is answered LeaseNotFound for it), an id beyond a UInt32 is not.
    assert read_lease_region_request(compose_lease_region_request(0, (0,), (1,))).lease_id == 0
    with pytest.raises(ValueError, match="UInt32"):
        compose_lease_region_request(1 << 32, (0,), (1,))
    with pytest.raises(ValueError, match="UInt16"):
        compose_lease_ended([1], 0x10000)
    with pytest.raises(CallValueError):
        read_lease_region_request(compose([UInt32(1), [0]]))
    with pytest.raises(CallValueError):
        read_lease_ended(compose(["x", None]))
    with pytest.raises(CallValueError):
        read_region_reply([0, "not a tensor"])


# ---- over a connection ---------------------------------------------------------------------------


class Trainer(Resource):
    @function(t.string, [t.dynamic, t.string])
    def fit(self, data: Any, label: str = "none") -> str:
        tensor = as_tensor(data)
        shape = "x".join(str(extent) for extent in tensor.shape) if tensor is not None else data
        return f"{shape}:{label}"


class Node:
    """A node serving one :class:`Trainer` and a client connected to it in memory."""

    def __init__(self) -> None:
        self.warehouse = Warehouse()
        self.trainer = Trainer()
        self.client: EpConnection = None  # type: ignore[assignment]
        self.server: EpConnection = None  # type: ignore[assignment]
        self.socket: MemorySocket = None  # type: ignore[assignment]

    @classmethod
    async def start(cls, *, allocation: int | None = None) -> Node:
        self = cls()
        self.warehouse.register_permissions(AllowAll())
        await self.warehouse.put("sys", MemoryStore())
        await self.warehouse.put("sys/trainer", self.trainer)
        await self.warehouse.open()
        parser = ParserConfiguration()
        if allocation is not None:
            parser.maximum_allocation_size = allocation
        self.client = EpConnection()
        self.server = EpConnection(warehouse=self.warehouse, parser=parser)
        self.socket, b = MemorySocket.pair()
        self.server.start_responder_handshake()
        self.server.assign(b)
        self.client.start_initiator_handshake("example.test")
        self.client.assign(self.socket)
        await self.client.when_ready()
        return self

    @property
    def instance_id(self) -> int:
        assert self.trainer.instance is not None
        return self.trainer.instance.id

    def call(self, arguments: Any) -> Any:
        return self.client.send_call(
            EpPacketRequest.INVOKE_FUNCTION, (UInt32(self.instance_id), UInt16(0)), arguments
        )

    async def close(self) -> None:
        self.client.close()
        await self.client.wait_closed()
        await self.warehouse.close()


async def refused(call: Any) -> AsyncException:
    with pytest.raises(AsyncException) as error:
        await call
    return error.value


async def test_the_sides_allocate_ids_of_their_own_parity() -> None:
    node = await Node.start()
    try:
        assert (node.client.lease_parity, node.client.peer_lease_parity) == (0, 1)
        assert (node.server.lease_parity, node.server.peer_lease_parity) == (1, 0)
    finally:
        await node.close()


async def test_a_call_sends_its_arguments_and_leases() -> None:
    node = await Node.start()
    try:
        sent = len(node.socket.sent)
        assert await node.call([Tensor.from_values(t.f32, (2, 3), range(6)), "adam"]) == "2x3:adam"
        call = node.socket.sent[sent]
        read = read_call_request(call, 5, 2, sender_parity=0)
        assert read.form == "list" and read.leases == []
        assert call.endswith(b"\x00")  # Leases is Null
        assert await node.client.invoke(node.instance_id, 0, "plain", "sgd") == "plain:sgd"
    finally:
        await node.close()


async def test_the_node_reads_the_indexed_form_and_defaults_what_it_leaves_out() -> None:
    node = await Node.start()
    try:
        assert await node.call({0: "plain"}) == "plain:none"
        assert await node.call({1: "late", 0: "plain"}) == "plain:late"
    finally:
        await node.close()


async def test_the_caller_leases_an_argument_above_the_peers_allocation() -> None:
    node = await Node.start(allocation=1024)
    try:
        assert node.client.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE) == 1024
        sent = len(node.socket.sent)
        tensor = Tensor.from_values(t.f32, (512,), [0] * 512)
        assert await node.call([tensor]) == "512:none"  # sender rule 1: leased, then loaded
        read = read_call_request(node.socket.sent[sent], 5, 2, sender_parity=0)
        assert [lease.position for lease in read.leases] == [LeasePosition(0, None)]
        assert node.client.leases.owned_count == 0  # ended with the reply
    finally:
        await node.close()


async def test_the_caller_refuses_an_inline_tensor_it_cannot_lease() -> None:
    node = await Node.start(allocation=1024)
    try:
        sent = len(node.socket.sent)
        # Two levels down is no lease position: the tensor would go inline, above the limit.
        nested = [[Tensor.from_values(t.f32, (512,), [0] * 512)]]
        error = await refused(node.call(nested))
        assert (error.type, error.code) == (
            ErrorType.MANAGEMENT, ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
        assert len(node.socket.sent) == sent  # nothing went out
        assert node.client.leases.owned_count == 0
    finally:
        await node.close()


async def test_the_node_answers_an_inline_argument_above_its_allocation_limit() -> None:
    node = await Node.start(allocation=1024)
    try:
        # A caller that does not keep to the limit the node advertised.
        del node.client._remote_headers[EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE]
        error = await refused(node.call([Tensor.from_values(t.f32, (512,), [0] * 512)]))
        assert (error.type, error.code) == (
            ErrorType.MANAGEMENT, ExceptionCode.PARSER_LIMIT_EXCEEDED,
        )
        assert await node.call(["still", "serving"]) == "still:serving"
    finally:
        await node.close()


async def test_the_node_answers_a_return_of_a_lease_it_does_not_hold() -> None:
    node = await Node.start()
    try:
        # An id of the node's parity: a lease of its own, coming back.
        error = await refused(node.call([LeaseRef(1, HEAD)]))
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT,
            ExceptionCode.TRANSFER_FAILED,
            LeaseErrors.lease_not_found(1),
        )
    finally:
        await node.close()


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (["bare", None], LeaseErrors.ARGUMENTS),
        ([["x"]], LeaseErrors.call_items(3, 4)),
        ([[], TypedList(t.u32, [])], LeaseErrors.LEASES_EMPTY),
    ],
    ids=["bare-arguments", "no-leases", "empty-leases"],
)
async def test_the_node_answers_a_call_value_that_breaks_a_rule(
    values: list[Any], message: str
) -> None:
    node = await Node.start()
    try:
        error = await refused(
            node.client.send_request(
                EpPacketRequest.INVOKE_FUNCTION, UInt32(node.instance_id), UInt16(0), *values
            )
        )
        assert (error.type, error.code, error.message) == (
            ErrorType.MANAGEMENT, ExceptionCode.PARSE_ERROR, message,
        )
    finally:
        await node.close()


# ---- a head where none may be -------------------------------------------------------------------


async def pair() -> tuple[EpConnection, EpConnection]:
    """A client and a pure peer (no warehouse) connected in memory."""
    client, server = EpConnection(), EpConnection()
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    return client, server


#: A head far above every limit: it allocates nothing, so it is never refused as too large.
LARGE_HEAD = TensorHead(t.f32, (4096, 1024))
SMALL_HEAD = TensorHead(t.f32, (2, 3))


def answer_with(*replies: tuple[EpPacketReply, bytes | None]) -> Any:
    """A request handler of a pure peer that answers every request with ``replies``."""

    def handle(conn: EpConnection, action: int, cb: int, tdu: Any) -> None:
        for reply, value in replies:
            conn.send(EpPacket.compose_reply(reply, cb, value))

    return handle


@pytest.mark.parametrize("head", [SMALL_HEAD, LARGE_HEAD], ids=["small", "large"])
@pytest.mark.parametrize(
    "replies",
    [
        lambda head: [(EpPacketReply.COMPLETED, compose(head))],
        # A Leased value, but in Completed: the reader of Completed reads no head.
        lambda head: [(EpPacketReply.COMPLETED, compose_leased_reply(LeaseRef(1, head)).value)],
        lambda head: [
            (EpPacketReply.STREAM, None),
            (EpPacketReply.CHUNK, compose(head)),
            (EpPacketReply.COMPLETED, None),
        ],
    ],
    ids=["completed", "completed-leased-value", "chunk"],
)
async def test_a_head_in_a_reply_fails_its_request_with_a_parse_error(
    head: TensorHead, replies: Any
) -> None:
    client, server = await pair()
    try:
        server.on_request = answer_with(*replies(head))
        chunks: list[Any] = []
        error = await refused(
            asyncio.wait_for(
                client.send_request(EpPacketRequest.QUERY, "x", on_chunk=chunks.append), 2
            )
        )
        # A parse error, never a parser limit, and the connection stays.
        assert (error.type, error.code) == (ErrorType.MANAGEMENT, ExceptionCode.PARSE_ERROR)
        assert chunks == [] and client._requests == {}
        server.on_request = answer_with((EpPacketReply.COMPLETED, compose("fine")))
        assert await asyncio.wait_for(client.send_request(EpPacketRequest.QUERY, "x"), 2) == "fine"
        assert client.is_connected
    finally:
        client.close()
        await client.wait_closed()


@pytest.mark.parametrize("head", [SMALL_HEAD, LARGE_HEAD], ids=["small", "large"])
def test_a_head_in_an_event_is_a_value_that_cannot_be_decoded(head: TensorHead) -> None:
    # The notification is dropped, not refused as too large (which would close the connection).
    heading = [UInt32(7), b"\x00" * 16, UInt64(3), "2026-01-01", UInt16(1)]
    values = compose([*heading, head])
    decoded = parse_notification(values, value_index=5, maximum_allocation_size=1024)
    assert isinstance(decoded[5], UndecodableValue)
    assert re.search(HEAD_WITHOUT_CONTENT, str(decoded[5].error))
    # The fixture's EventOccurred with a head, likewise.
    (entry,) = (d for d in FIXTURE["leaseRejects"] if d["message"] == "EventOccurred")
    decoded = parse_notification(bytes.fromhex(entry["packet"]), 1, value_index=5, types=TYPES)
    assert isinstance(decoded[5], UndecodableValue)


async def test_a_lease_read_a_pure_client_cannot_serve_is_answered() -> None:
    # A side that serves no lease under the id still answers the read, with a Management error,
    # and the connection stays.
    client, server = await pair()
    try:
        value = compose_lease_region_request(2, (0, 0), (1, 1))
        error = await refused(
            asyncio.wait_for(
                server._request(EpPacketRequest.GET_LEASE_REGION, lambda: value), 2
            )
        )
        assert error.type == ErrorType.MANAGEMENT
        assert client.is_connected
    finally:
        client.close()
        await client.wait_closed()
