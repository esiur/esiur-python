"""Ragged tensors (esiur-dotnet ``docs/tensor-ragged.md``): the Python class and its conversions,
and ragged values over a connection between a Python node and a Python proxy: properties read
whole, as heads, loaded and updated by regions of their values tensor; rows read and written by
number; ragged arguments and results, inline and leased.

The fixture vectors are checked in ``test_tensor_fixture.py``; a live exchange with esiur-ts is in
``test_interop_ragged.py``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import re
import sys
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
import pytest_asyncio
from memory_socket import MemorySocket

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    RAGGED,
    RaggedTensor,
    Tensor,
    TensorDeclarationError,
    TensorHead,
    TensorRegion,
    TruRagged,
    TypedList,
    UInt16,
    UInt32,
    as_tensor,
    compose,
    parse,
    set_numpy_mapping,
    t,
)
from esiur.data.ragged import ragged_from_list
from esiur.net import EpConnection, ParserConfiguration, TensorLease
from esiur.net.ep_resource import TensorState
from esiur.net.packets import EpAuthPacketHeader, EpPacketRequest
from esiur.resource import MemoryStore, Property, Resource, Warehouse, function
from esiur.security import AllowAll

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


def tokens(*rows: list[int]) -> RaggedTensor:
    return RaggedTensor.from_rows([list(row) for row in rows], t.i32)


def plain_rows(value: RaggedTensor) -> list[list[Any]]:
    """The rows of a value with one ragged dimension, as lists of numbers."""
    out = []
    for row in value.rows():
        tensor = as_tensor(row)
        assert tensor is not None
        out.append(tensor.values())
    return out


@pytest.fixture(params=["tensor", "numpy"])
def mapping(request: pytest.FixtureRequest) -> Any:
    if request.param == "numpy":
        pytest.importorskip("numpy")
    set_numpy_mapping(request.param == "numpy")
    yield request.param
    set_numpy_mapping(None)


# ---- the class -------------------------------------------------------------------------------


def test_a_ragged_value_and_its_parts(mapping: str) -> None:
    value = tokens([101, 7592, 102], [101, 102])
    assert str(value) == "Ragged<Int32>[2,~]"
    assert value.shape == (2, RAGGED)
    assert value.descriptor == t.ragged(t.i32, (2, RAGGED))
    assert value.offset_bytes == 12
    assert value.content_length == 12 + 20
    assert value.describe_with_values() == "Ragged<Int32>[2,~] with values Tensor<Int32>[5]"
    assert plain_rows(value) == [[101, 7592, 102], [101, 102]]
    if mapping == "numpy":
        import numpy

        (offsets,) = value.offsets
        assert isinstance(offsets, numpy.ndarray)
        assert offsets.dtype == numpy.dtype("<u4") and not offsets.flags.writeable
        assert isinstance(value.values, numpy.ndarray)
    else:
        assert isinstance(value.offsets[0], Tensor) and isinstance(value.values, Tensor)
    back = parse(compose(value))
    assert back == value
    # A received value is a view over the packet: nothing is copied.
    assert back.values_tensor.data.readonly


def test_the_declaration_and_its_text() -> None:
    declared = t.ragged(t.i32, (None, RAGGED, 768))
    assert str(declared) == "Ragged<Int32>[*,~,768]"
    assert str(t.ragged(t.i32)) == "Ragged<Int32>"
    assert str(t.nullable(declared)) == "Ragged<Int32>[*,~,768]?"
    assert declared.accepts(TruRagged(t.i32, (3, RAGGED, 768)))
    assert not declared.accepts(TruRagged(t.i32, (3, RAGGED, 767)))
    assert not t.tensor(t.i32).accepts(TruRagged(t.i32, (3, RAGGED)))
    for shape, message in (
        ((RAGGED, 2), "Dimension 0 of a ragged tensor cannot be ragged."),
        ((2, 3), "A ragged tensor has at least one ragged dimension."),
        ((2,), "Ragged tensor rank 1 is outside 2 to 8."),
    ):
        with pytest.raises(ValueError) as refused:
            t.ragged(t.i32, shape)
        assert str(refused.value) == message


def test_parts_that_do_not_make_a_value_are_refused() -> None:
    with pytest.raises(ValueError, match="start at 1, not 0"):
        RaggedTensor(t.i32, (2, RAGGED), [[1, 2, 3]], Tensor(t.i32, (2,), bytes(8)))
    with pytest.raises(ValueError, match="decrease at entry 2: 1 after 3"):
        RaggedTensor(t.i32, (2, RAGGED), [[0, 3, 1]], Tensor(t.i32, (1,), bytes(4)))
    with pytest.raises(ValueError, match="needs 3 offsets for dimension 1; 2 are given"):
        RaggedTensor(t.i32, (2, RAGGED), [[0, 3]], Tensor(t.i32, (3,), bytes(12)))
    with pytest.raises(ValueError, match="has the values Tensor<Int32>\\[3\\]"):
        RaggedTensor(t.i32, (2, RAGGED), [[0, 1, 3]], Tensor(t.i32, (4,), bytes(16)))
    with pytest.raises(ValueError, match="cannot have a free size"):
        RaggedTensor(t.i32, (None, RAGGED), [[0, 1, 3]], Tensor(t.i32, (3,), bytes(12)))  # type: ignore[arg-type]


def test_stored_form() -> None:
    value = tokens([1, 2], [], [3])
    assert RaggedTensor.parse(value.compose()) == value
    for wrong in (b"", compose(Tensor(t.i32, (1,), bytes(4))), value.compose() + b"\x00"):
        with pytest.raises(ValueError) as refused:
            RaggedTensor.parse(wrong)
        assert str(refused.value) == "The bytes are not a stored ragged tensor."


def test_rows_of_nested_values_and_slices() -> None:
    nested = RaggedTensor.from_rows(
        [[[1, 2], [3]], [[4, 5, 6]], []], t.i32, (None, RAGGED, RAGGED)
    )
    assert str(nested) == "Ragged<Int32>[3,~,~]"
    rows = nested.rows()
    assert [[as_tensor(s).values() for s in row] for row in rows] == [  # type: ignore[union-attr]
        [[1, 2], [3]],
        [[4, 5, 6]],
        [],
    ]
    part = nested.slice_rows(1, 2)
    assert str(part) == "Ragged<Int32>[2,~,~]"
    assert [list(part.offset_values(i)) for i in range(2)] == [[0, 1, 1], [0, 3]]
    with pytest.raises(ValueError):
        nested.slice_rows(2, 2)


def test_from_rows() -> None:
    empty = RaggedTensor.from_rows([], t.f32)
    assert str(empty) == "Ragged<Float32>[0,~]"
    with pytest.raises(ValueError) as refused:
        RaggedTensor.from_rows([])
    assert str(refused.value) == "from_rows needs an element when there are no rows."
    with pytest.raises(ValueError) as free:
        RaggedTensor.from_rows([], t.f32, (None, RAGGED, None))
    assert str(free.value) == "dimension 2 has no item to take its size from"
    with pytest.raises(ValueError) as unequal:
        RaggedTensor.from_rows([[[1, 2]], [[3]]], t.i32, (None, RAGGED, None))
    assert str(unequal.value) == "item [1,0] has 1 entries where dimension 2 is 2"
    with pytest.raises(ValueError) as nested:
        RaggedTensor.from_rows([[1, [2]]], t.i32)
    assert str(nested.value) == "item [0,1] does not convert to Int32"
    assert str(RaggedTensor.from_rows([[1], None or []], t.i8)) == "Ragged<Int8>[2,~]"


def test_rows_of_arrays() -> None:
    numpy = pytest.importorskip("numpy")
    rows = [numpy.arange(6, dtype=numpy.float32).reshape(3, 2), numpy.zeros((0, 2), numpy.float32)]
    value = RaggedTensor.from_rows(rows)
    assert str(value) == "Ragged<Float32>[2,~,2]"
    back = value.rows()
    assert back[0].shape == (3, 2) and back[1].shape == (0, 2)
    assert (back[0] == rows[0]).all()
    # A row is a view of the values, not a copy.
    assert numpy.shares_memory(back[0], value.values)
    with pytest.raises(ValueError) as refused:
        RaggedTensor.from_rows(
            [rows[0], numpy.zeros((1, 3), numpy.float32)], t.f32, (None, RAGGED, 2)
        )
    assert str(refused.value) == (
        "item [1] is Tensor<Float32>[1,3] where Tensor<Float32>[*,2] is needed"
    )
    with pytest.raises(ValueError) as element:
        RaggedTensor.from_rows(rows, t.i32, (None, RAGGED, 2))
    assert str(element.value) == (
        "item [0] is Tensor<Float32>[3,2] where Tensor<Int32>[*,2] is needed"
    )
    # A free size is taken from the first row; a later row that breaks it is a length.
    with pytest.raises(ValueError) as length:
        RaggedTensor.from_rows([rows[0], numpy.zeros((1, 3), numpy.float32)])
    assert str(length.value) == "item [1,0] has 3 entries where dimension 2 is 2"


def test_padded_refusals() -> None:
    numpy = pytest.importorskip("numpy")
    array = numpy.zeros((4, 8), numpy.int32)
    for kwargs, message in (
        ({"mask": numpy.ones((4, 8)), "lengths": [1] * 4}, "from_padded takes a mask or lengths, not both."),
        ({}, "from_padded needs a mask or lengths."),
        ({"mask": numpy.ones((4, 7))}, "The mask has shape (4, 7); the array needs (4, 8)."),
        ({"lengths": [1, 2, 3]}, "from_padded has 3 lengths for 4 rows."),
        ({"lengths": [1, 2, 9, 3]}, "Length 9 of row 2 is outside 0 to 8."),
        ({"lengths": [1] * 4, "side": "top"}, 'side is "right" or "left", not "top".'),
    ):
        with pytest.raises(ValueError) as refused:
            RaggedTensor.from_padded(array, **kwargs)
        assert str(refused.value) == message
    mask = numpy.ones((4, 8), numpy.int64)
    mask[2, 3] = 0
    with pytest.raises(ValueError) as holes:
        RaggedTensor.from_padded(array, mask=mask)
    assert str(holes.value) == "Row 2 of the mask is not padded on the right."
    with pytest.raises(ValueError) as left:
        RaggedTensor.from_padded(array, mask=numpy.tril(numpy.ones((4, 8))), side="left")
    assert str(left.value) == "Row 0 of the mask is not padded on the left."


def test_torch_nested_refusals_that_need_no_torch() -> None:
    nested = RaggedTensor.from_rows([[[1]]], t.i32, (None, RAGGED, RAGGED))
    with pytest.raises(ValueError) as two:
        nested.to_torch_nested()
    assert str(two.value) == (
        "Ragged<Int32>[1,~,~] has 2 ragged dimensions; torch.nested holds one, at dimension 1."
    )
    with pytest.raises(ValueError) as empty:
        RaggedTensor.from_rows([], t.i32).to_torch_nested()
    assert str(empty.value) == "Ragged<Int32>[0,~] has no rows; torch.nested needs at least one."


def test_a_continuation_is_never_a_head() -> None:
    """A head is recognized only in its complete typed form: a TypeContinuation with no content
    after a tensor is that tensor's type with its elements missing, not a head of it."""
    from esiur.data.codec import UndecodableValue, parse_notification, parse_with_state

    body = compose(Tensor.from_values(t.i32, (2,), [1, 2])) + bytes([0xC8, 0x00])
    data = bytes([0x4A, len(body)]) + body
    message = "Tensor<Int32>[2] requires 8 content bytes; none follow the descriptor."
    _, value = parse_notification(data, value_index=1, allow_head=True, allow_ragged=True)
    assert isinstance(value, UndecodableValue) and str(value.error) == message
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_with_state(data, state_index=1)


def test_a_strided_nested_tensor_with_no_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """A strided nested tensor gives its element even with no rows to take it from. torch is
    stood in for: only the layout, the dtype and the rows are read."""
    from types import SimpleNamespace

    strided = object()
    fake = SimpleNamespace(
        strided=strided, nested=SimpleNamespace(nested_tensor_from_jagged=None)
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    nested = SimpleNamespace(layout=strided, dtype="torch.float32", unbind=lambda: ())
    empty = RaggedTensor.from_torch_nested(nested)
    assert str(empty) == "Ragged<Float32>[0,~]"
    nested.dtype = "torch.complex64"
    with pytest.raises(TypeError) as refused:
        RaggedTensor.from_torch_nested(nested)
    assert str(refused.value) == "from_torch_nested: complex64 is not an element type."


@pytest.mark.skipif(not HAS_NUMPY, reason="needs numpy")
def test_offsets_of_numpy_integers() -> None:
    import numpy

    values = Tensor.from_values(t.i32, (3,), [1, 2, 3])
    for offsets in (
        [numpy.int64(0), numpy.uint32(1), numpy.int32(3)],
        (numpy.uint8(0), 1, numpy.int16(3)),
    ):
        value = RaggedTensor(t.i32, (2, RAGGED), [offsets], values)
        assert [list(value.offset_values(0))] == [[0, 1, 3]]
    for bad in (numpy.int64(-1), numpy.float32(1.0), True, numpy.bool_(True), 1.0):
        with pytest.raises(ValueError) as refused:
            RaggedTensor(t.i32, (2, RAGGED), [[0, bad, 3]], values)
        assert str(refused.value) == f"The offset {bad!r} is not an unsigned 32-bit integer."


@pytest.mark.skipif(HAS_TORCH, reason="checks the message without torch")
def test_torch_nested_without_torch() -> None:
    with pytest.raises(ImportError, match="esiur\\[torch\\]"):
        tokens([1, 2], [3]).to_torch_nested()


def test_torch_nested_both_ways() -> None:
    torch = pytest.importorskip("torch")
    value = tokens([1, 2, 3], [], [4])
    nested = value.to_torch_nested()
    assert nested.is_nested
    assert RaggedTensor.from_torch_nested(nested) == value
    strided = torch.nested.nested_tensor([torch.tensor([1, 2]), torch.tensor([3])])
    assert plain_rows(RaggedTensor.from_torch_nested(strided)) == [[1, 2], [3]]


def test_rule_2r_reasons() -> None:
    declared = t.ragged(t.i32, (None, RAGGED, 2))
    for items, reason in (
        ([[[1, 2]], None], "item [1] is null"),
        ([[[1, 2]], 5], "item [1] is not a list"),
        ([[[1, 2, 3]]], "item [0,0] has 3 entries where dimension 2 is 2"),
        ([[[1, "x"]]], "item [0,0,1] does not convert to Int32"),
    ):
        with pytest.raises(ValueError) as refused:
            ragged_from_list(declared, items)
        assert str(refused.value) == reason


# ---- over a connection -------------------------------------------------------------------------


def batch(*rows: list[int]) -> RaggedTensor:
    return RaggedTensor.from_rows([list(row) for row in rows], t.i32)


class Tokenizer(Resource):
    tokens = Property(
        t.ragged(t.i32, (None, RAGGED)),
        default_factory=lambda: batch([1, 2], [3, 4, 5], [6]),
        region_writable=True,
    )
    plain = Property(t.tensor(t.i32, (None,)), default_factory=lambda: Tensor(t.i32, (2,), bytes(8)))

    @function(t.ragged(t.f32, (None, RAGGED, 4)), [t.ragged(t.i32, (None, RAGGED))])
    def embed(self, ids: Any) -> RaggedTensor:
        """Each token's id in all four places."""
        assert isinstance(ids, RaggedTensor)
        values = ids.values_tensor.values()
        elements = Tensor.from_values(
            t.f32, (len(values), 4), [float(v) for v in values for _ in range(4)]
        )
        return RaggedTensor(t.f32, (ids.row_count, RAGGED, 4), [list(ids.offset_values(0))], elements)

    @function(t.ragged(t.i32, (None, RAGGED)), [t.ragged(t.i32, (None, RAGGED))])
    def pass_back(self, ids: TensorLease) -> TensorLease:
        return ids

    @function(t.i32, [t.tensor(t.i32)])
    def count(self, x: Any) -> int:
        tensor = as_tensor(x)
        assert tensor is not None
        return tensor.shape[0]


class Pair:
    def __init__(self, node: Tokenizer, client: EpConnection, server: EpConnection, warehouse: Warehouse) -> None:
        self.node = node
        self.client = client
        self.server = server
        self.warehouse = warehouse


async def eventually(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "the condition never became true"
        await asyncio.sleep(0.002)


async def start(*, inline_tensor_limit: int = 0, **client_settings: Any) -> Pair:
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    node = Tokenizer()
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/tokens", node)
    await warehouse.open()
    client = EpConnection(parser=ParserConfiguration(), **client_settings)
    server = EpConnection(warehouse=warehouse, inline_tensor_limit=inline_tensor_limit)
    a, b = MemorySocket.pair()
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    await client.when_ready()
    return Pair(node, client, server, warehouse)


@pytest_asyncio.fixture
async def inline() -> AsyncIterator[Pair]:
    pair = await start()
    try:
        yield pair
    finally:
        pair.client.close()
        await pair.client.wait_closed()
        await pair.warehouse.close()


@pytest_asyncio.fixture
async def heads() -> AsyncIterator[Pair]:
    """The node sends a value above 8 bytes as a head."""
    pair = await start(inline_tensor_limit=8)
    try:
        yield pair
    finally:
        pair.client.close()
        await pair.client.wait_closed()
        await pair.warehouse.close()


async def test_a_ragged_property_read_whole_and_replaced(inline: Pair) -> None:
    remote = await inline.client.get("sys/tokens")
    assert remote.tokens == batch([1, 2], [3, 4, 5], [6])
    assert remote.tensor_state("tokens") == TensorState.LOADED
    inline.node.tokens = batch([7], [8, 9])
    await eventually(lambda: remote.tokens == batch([7], [8, 9]))
    # A region of the values tensor: the offsets stay.
    values = inline.node.tokens.values_tensor
    values.assign_region(TensorRegion((1,), Tensor.from_values(t.i32, (2,), [80, 90])))
    assert inline.node.instance is not None
    inline.node.instance.modified_region("tokens", (1,), (2,))
    await eventually(lambda: plain_rows(remote.tokens) == [[7], [80, 90]])


async def test_regions_and_their_messages(inline: Pair) -> None:
    remote = await inline.client.get("sys/tokens")
    region = await remote.get_region("tokens", (1,), (3,))
    assert as_tensor(region).values() == [2, 3, 4]  # type: ignore[union-attr]
    with pytest.raises(ValueError) as outside:
        await remote.get_region("tokens", (0,), (7,))
    assert str(outside.value) == (
        "Property `tokens` is Ragged<Int32>[3,~] with values Tensor<Int32>[6] and has no region "
        "of size [7] at offset [0]."
    )
    with pytest.raises(ValueError) as element:
        await remote.set_region("tokens", (0,), Tensor(t.f32, (1,), bytes(4)))
    assert str(element.value) == (
        "Property `tokens` is Ragged<Int32>[3,~] with values Tensor<Int32>[6] and cannot take a "
        "region of Tensor<Float32>."
    )
    await remote.set_region("tokens", (5,), Tensor.from_values(t.i32, (1,), [60]))
    await eventually(lambda: plain_rows(remote.tokens) == [[1, 2], [3, 4, 5], [60]])
    assert plain_rows(inline.node.tokens) == [[1, 2], [3, 4, 5], [60]]


async def test_a_ragged_value_as_the_value_of_a_region_write_is_a_parse_error(inline: Pair) -> None:
    remote = await inline.client.get("sys/tokens")
    index = remote.typedef.find_property("tokens").index  # type: ignore[union-attr]
    with pytest.raises(AsyncException) as refused:
        await inline.client.send_request(
            EpPacketRequest.SET_PROPERTY_REGION,
            UInt32(remote.instance_id),
            UInt16(index),
            None,
            TypedList(t.u32, [0]),
            batch([1]),
        )
    assert refused.value.type == ErrorType.MANAGEMENT
    assert refused.value.code == ExceptionCode.PARSE_ERROR
    assert refused.value.message == "The value of a region is a tensor, not Ragged<Int32>[1,~]."


async def test_a_ragged_head_loaded(heads: Pair) -> None:
    remote = await heads.client.get("sys/tokens")
    assert remote.tokens is None
    head = remote.get_tensor_head("tokens")
    assert isinstance(head, TensorHead) and head.ragged is not None
    assert str(head) == "Ragged<Int32>[3,~]"
    assert head.describe_with_values() == "Ragged<Int32>[3,~] with values Tensor<Int32>[6]"
    assert [list(head.ragged.offset_values(0))] == [[0, 2, 5, 6]]
    loaded = await remote.load_tensor("tokens")
    assert loaded == batch([1, 2], [3, 4, 5], [6])
    assert remote.tokens is loaded
    # A region update of a loaded copy keeps the offsets.
    values = heads.node.tokens.values_tensor
    values.assign_region(TensorRegion((0,), Tensor.from_values(t.i32, (1,), [10])))
    assert heads.node.instance is not None
    heads.node.instance.modified_region("tokens", (0,), (1,))
    await eventually(lambda: plain_rows(remote.tokens) == [[10, 2], [3, 4, 5], [6]])
    remote.unload_tensor("tokens")
    assert remote.tokens is None
    assert remote.get_tensor_head("tokens") is not None


async def test_rows_read_and_written(heads: Pair) -> None:
    remote = await heads.client.get("sys/tokens")
    rows = await remote.get_rows("tokens", 1, 2)
    assert rows == batch([3, 4, 5], [6])
    assert str(await remote.get_rows("tokens", 3, 0)) == "Ragged<Int32>[0,~]"
    with pytest.raises(ValueError) as outside:
        await remote.get_rows("tokens", 1, 3)
    assert str(outside.value) == "Property `tokens` has 3 rows; GetRows cannot read 3 rows from row 1."
    with pytest.raises(TypeError) as plain:
        await remote.get_rows("plain", 0, 1)
    assert str(plain.value) == "Property `plain` is Tensor<Int32>[2] and has no rows."

    revision = await remote.set_rows("tokens", 1, [[30, 40, 50], [60]])
    assert revision == remote.age("tokens") or revision > 0
    assert plain_rows(heads.node.tokens) == [[1, 2], [30, 40, 50], [60]]
    with pytest.raises(ValueError) as lengths:
        await remote.set_rows("tokens", 0, [[1, 2], [3, 4]])
    assert str(lengths.value) == (
        "Item [1] has 2 entries where the offsets of `tokens` give 3; SetRows keeps the row "
        "lengths."
    )
    with pytest.raises(ValueError) as beyond:
        await remote.set_rows("tokens", 2, [[1], [2]])
    assert str(beyond.value) == (
        "Property `tokens` has 3 rows; SetRows cannot write 2 rows from row 2."
    )
    # Loaded: answered from the copy.
    await remote.load_tensor("tokens")
    await eventually(lambda: remote.tokens is not None and plain_rows(remote.tokens)[1] == [30, 40, 50])
    assert await remote.get_rows("tokens", 0, 1) == batch([1, 2])


async def test_get_rows_reads_again_when_the_offsets_change(heads: Pair) -> None:
    remote = await heads.client.get("sys/tokens")
    original = remote.connection.get_property_region
    calls = 0

    def replaced_first(*args: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            # The same values tensor split into rows differently, before the read is served.
            heads.node.tokens = RaggedTensor(
                t.i32, (3, RAGGED), [[0, 1, 2, 6]], Tensor.from_values(t.i32, (6,), [1, 2, 3, 4, 5, 6])
            )
        original(*args)

    remote.connection.get_property_region = replaced_first  # type: ignore[method-assign]
    assert await remote.get_rows("tokens", 2, 1) == batch([3, 4, 5, 6])
    assert calls == 2


async def test_get_rows_gives_up_after_three_reads(heads: Pair) -> None:
    remote = await heads.client.get("sys/tokens")
    original = remote.connection.get_property_region

    def always_replaced(*args: Any) -> None:
        heads.node.tokens = batch([1, 2], [3, 4, 5], [6])
        original(*args)

    remote.connection.get_property_region = always_replaced  # type: ignore[method-assign]
    with pytest.raises(RuntimeError) as changed:
        await remote.get_rows("tokens", 0, 1)
    assert str(changed.value) == "The rows of `tokens` changed 3 times while they were read."


async def test_get_rows_fetches_the_whole_state_for_a_missed_revision(heads: Pair) -> None:
    remote = await heads.client.get("sys/tokens")
    index = remote.typedef.find_property("tokens").index  # type: ignore[union-attr]
    # As if a whole value had been lost: the proxy holds another revision.
    remote._ages[index] -= 1
    assert await remote.get_rows("tokens", 0, 2) == batch([1, 2], [3, 4, 5])


async def test_ragged_arguments_and_results(inline: Pair, mapping: str) -> None:
    remote = await inline.client.get("sys/tokens")
    for given in (RaggedTensor.from_rows([], t.i32), batch([1], [], [2, 3])):
        result = await remote.embed(given)
        assert isinstance(result, RaggedTensor)
        assert str(result) == f"Ragged<Float32>[{given.row_count},~,4]"
        assert [list(result.offset_values(0))] == [list(given.offset_values(0))]
        assert result.values_tensor.values() == [
            float(v) for v in given.values_tensor.values() for _ in range(4)
        ]
    with pytest.raises(TensorDeclarationError) as refused:
        remote.count(batch([1]))
    assert str(refused.value) == (
        "Argument `x` of `count` is declared Tensor<Int32> and cannot hold Ragged<Int32>[1,~]."
    )


async def test_ragged_arguments_and_results_leased() -> None:
    pair = await start(inline_tensor_limit=16)
    pair.client.inline_tensor_limit = 16
    try:
        remote = await pair.client.get("sys/tokens")
        big = batch(list(range(40)), [], list(range(10)))
        result = await remote.embed(big)
        assert isinstance(result, RaggedTensor)
        assert str(result) == "Ragged<Float32>[3,~,4]"
        assert result.values_tensor.values()[:8] == [0.0] * 4 + [1.0] * 4
        # A handle returned to its owner gives back the caller's own value.
        assert await remote.pass_back(big) is big
        handle = (await remote.call_leased("embed", big))
        assert isinstance(handle, TensorLease)
        assert handle.head.ragged is not None
        assert str(handle.head) == "Ragged<Float32>[3,~,4]"
        region = await handle.get_region((40, 0), (1, 4))
        assert as_tensor(region).values() == [0.0] * 4  # type: ignore[union-attr]
        loaded = await handle.load()
        assert loaded == result
        handle.release()
    finally:
        pair.client.close()
        await pair.client.wait_closed()
        await pair.warehouse.close()


async def test_offsets_that_no_packet_carries_are_refused() -> None:
    """Sender rule 6 (docs/tensor-ragged.md, "Leases"): offsets that pass the peer's limits
    whatever is leased fail the call locally, and nothing is sent."""
    pair = await start(inline_tensor_limit=16)
    try:
        remote = await pair.client.get("sys/tokens")
        rows = RaggedTensor.from_rows([[]] * 1000 + [[1]], t.i32)
        allocation = EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE
        pair.client._remote_headers[allocation] = rows.offset_bytes - 4
        with pytest.raises(AsyncException) as refused:
            await remote.embed(rows)
        assert refused.value.type == ErrorType.MANAGEMENT
        assert refused.value.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
        assert refused.value.message == (
            "The offsets of the ragged values of the message pass the peer's limits, whatever "
            "is leased."
        )
    finally:
        pair.client.close()
        await pair.client.wait_closed()
        await pair.warehouse.close()


def make_unfit(pair: Pair) -> RaggedTensor:
    """Lower the allocation limit the node believes the proxy advertised, and assign a value
    whose offsets pass it: the property is unfit on that connection."""
    rows = RaggedTensor.from_rows([[n] for n in range(100)], t.i32)
    pair.server._remote_headers[EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE] = rows.offset_bytes - 4
    pair.node.tokens = rows
    return rows


async def test_an_unfit_property_skips_its_regions_and_keeps_the_resource(inline: Pair) -> None:
    """docs/tensor-type.md, "Slow subscribers": a whole value the peer's limits refuse leaves the
    property unfit, its regions are not sent, and the next whole value is tried again. The
    resource stays attached and its other properties keep updating."""
    remote = await inline.client.get("sys/tokens")
    held = remote.age("tokens")
    rows = make_unfit(inline)
    assert inline.node.instance is not None
    rows.values_tensor.assign_region(TensorRegion((0,), Tensor.from_values(t.i32, (1,), [70])))
    inline.node.instance.modified_region("tokens", (0,), (1,))
    inline.node.plain = Tensor.from_values(t.i32, (2,), [5, 6])
    await eventually(lambda: as_tensor(remote.plain).values() == [5, 6])  # type: ignore[union-attr]
    # No region reached a copy that is behind, so nothing was resynchronized.
    assert remote.age("tokens") == held
    assert not remote._unsynchronized and not remote._resynchronizing
    assert remote.attached
    # The next whole value that fits is sent, and the regions after it too.
    inline.node.tokens = batch([1], [2, 3])
    await eventually(lambda: remote.tokens == batch([1], [2, 3]))
    inline.node.tokens.values_tensor.assign_region(
        TensorRegion((2,), Tensor.from_values(t.i32, (1,), [30]))
    )
    inline.node.instance.modified_region("tokens", (2,), (1,))
    await eventually(lambda: plain_rows(remote.tokens) == [[1], [2, 30]])
    inline.node.plain = Tensor.from_values(t.i32, (2,), [7, 8])
    await eventually(lambda: as_tensor(remote.plain).values() == [7, 8])  # type: ignore[union-attr]


async def test_get_rows_of_an_unfit_property_fails(heads: Pair) -> None:
    """GetRows of a property whose whole value the proxy's limits refused: the node has a
    revision the proxy cannot have, and the whole state cannot be sent either (the attach fails
    by rule 6). The failure is the pinned one, and the lost attachment is reported."""
    remote = await heads.client.get("sys/tokens")
    held = remote.age("tokens")
    lost: list[tuple[Any, Exception]] = []
    heads.client.on_resource_lost = lambda resource, error: lost.append((resource, error))
    make_unfit(heads)
    assert heads.node.instance is not None
    age = heads.node.instance.age_of(remote.typedef.find_property("tokens").index)  # type: ignore[union-attr]
    with pytest.raises(RuntimeError) as unread:
        await remote.get_rows("tokens", 0, 1)
    assert str(unread.value) == (
        f"The rows of `tokens` cannot be read: the node has revision {age} of the property and "
        f"this proxy holds revision {held}."
    )
    # The node gave up the attachment for the whole state and refused to attach again: the
    # proxy says so, and a new attach is not answered with it.
    assert not remote.attached
    assert len(lost) == 1 and lost[0][0] is remote
    assert isinstance(lost[0][1], AsyncException)
    assert lost[0][1].code == ExceptionCode.PARSER_LIMIT_EXCEEDED
    assert heads.client._attached.get(remote.instance_id) is None
