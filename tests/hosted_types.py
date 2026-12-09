"""Resource classes the hosting tests serve: the same surface as the esiur-ts test server's
``Greeter``, so a client written for either side reads the same."""

from __future__ import annotations

import asyncio
import math
import struct
from array import array
from typing import Any

from esiur.data import (
    RAGGED,
    QuantizedTensor,
    RaggedTensor,
    Tensor,
    TensorRegion,
    as_tensor,
    bfloat16_bits,
    bfloat16_value,
    t,
)
from esiur.net import TensorLease
from esiur.resource import Event, Property, Resource, function


class Greeter(Resource):
    """A resource with every kind of member."""

    visits = Property(t.i32, default=0)
    label = Property(t.string, default="hello")
    partner = Property(t.resource.to_nullable(), default=None)
    serial = Property(t.string, default="S-1", read_only=True)
    ping = Event(t.string)
    tick = Event(t.string, auto_delivered=True)

    @function(t.string, [t.string])
    def greet(self, name: str) -> str:
        self.visits += 1
        return "Hi " + name

    @function(t.void, [t.string])
    def fire_ping(self, message: str) -> None:
        self.ping.emit(message)

    @function(t.void, [t.string])
    def fire_tick(self, message: str) -> None:
        self.tick.emit(message)

    @function(t.list(t.i32), [t.i32])
    def range(self, count: int) -> list[int]:
        return list(range(count))

    @function(t.resource, [t.resource])
    def echo(self, resource: Resource) -> Resource:
        return resource

    @function(t.i32, [t.i32, t.i32])
    def add(self, a: int, b: int) -> int:
        return a + b

    @function(t.void)
    def fail(self) -> None:
        raise RuntimeError("boom")

    @function(t.string, [t.string])
    async def slow(self, text: str) -> str:
        await asyncio.sleep(0.01)
        return text.upper()

    @function(t.string, static=True)
    def version() -> str:  # type: ignore[misc]
        return "1.0"


def initial_weights() -> Tensor:
    return Tensor.from_values(t.f32, (2, 3), [0.5, 0.25, 1, 2, 3, 4])


def twice(input: Any) -> Tensor:
    """A ``BFloat16`` tensor with each element doubled through float; a NaN is passed back as the
    bits it came with (as ``TensorProbe.Twice`` of the esiur-ts interop suite)."""
    tensor = as_tensor(input)
    assert tensor is not None and tensor.element == t.bf16.identifier
    count = len(tensor.data) // 2
    doubled = [
        bits if math.isnan(bfloat16_value(bits)) else bfloat16_bits(2 * bfloat16_value(bits))
        for bits in struct.unpack(f"<{count}H", tensor.data)
    ]
    return Tensor(t.bf16, tensor.shape, struct.pack(f"<{count}H", *doubled))


class Model(Resource):
    """A resource with tensor members: one replaced whole and changed in part, one with a free
    size, a float list, and tensors as argument, result and event."""

    weights = Property(t.tensor(t.f32, (2, 3)), default_factory=initial_weights)
    batch = Property(t.tensor(t.f32, (None, 4)))
    label = Property(t.string, default="model")
    levels = Property(t.list(t.f32), default_factory=lambda: [1.5, 2.5])
    sample = Event(t.tensor(t.i16))

    @function(t.void, [t.i32, t.f32])
    def fill_row(self, row: int, value: float) -> None:
        """Change one row in place and publish only that row."""
        tensor = as_tensor(self.weights)
        assert tensor is not None and self.instance is not None
        tensor.assign_region(
            TensorRegion((row, 0), Tensor.from_values(t.f32, (1, 3), [value] * 3))
        )
        self.instance.modified_region("weights", (row, 0), (1, 3))

    @function(t.void)
    def replace(self) -> None:
        self.weights = Tensor.from_values(t.f32, (2, 3), [9, 8, 7, 6, 5, 4])

    @function(t.tensor(t.f32, (None, 4)), [t.tensor(t.f32, (None, 4))])
    def scale(self, input: Any) -> Any:
        values = as_tensor(input)
        assert values is not None
        return Tensor.from_values(t.f32, values.shape, [v * 2 for v in values.values()])

    @function(t.tensor(t.bf16), [t.tensor(t.bf16)])
    def twice(self, input: Any) -> Any:
        return twice(input)

    @function(t.tensor(t.f32, (None, 4)))
    def broken(self) -> Any:
        return Tensor.from_values(t.f32, (2, 3), [0] * 6)

    @function(t.void, [t.i32])
    def emit_sample(self, count: int) -> None:
        self.sample.emit(Tensor.from_values(t.i16, (count,), range(count)))


def total(value: Any) -> float:
    """The sum of the elements of a Float32 tensor."""
    tensor = as_tensor(value)
    assert tensor is not None
    return float(sum(array("f", bytes(tensor.to_bytes()))))


class Waiter(Resource):
    """A function that takes its time, for calls with a deadline (esiur-dotnet
    ``docs/call-deadline.md``): the same surface as ``sys/waiter`` of the esiur-ts test server.
    ``state`` is how many calls of it have started, and how many were told to stop."""

    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0

    @function(t.i32, [t.i32])
    async def wait(self, milliseconds: int) -> int:
        self.started += 1
        try:
            await asyncio.sleep(milliseconds / 1000)
        except asyncio.CancelledError:
            self.stopped += 1
            raise
        return milliseconds

    @function(t.list(t.i32))
    def state(self) -> list[int]:
        return [self.started, self.stopped]


class Calls(Resource):
    """Tensors above the limits as arguments and results (esiur-dotnet
    ``docs/tensor-arguments.md``): the same surface as ``sys/calls`` of the esiur-ts test server.
    Element ``i`` of a made tensor is ``i``; ``corner`` and ``pass_back`` take the handle of a
    leased argument; ``bounded`` declares its argument at most 1024 bytes."""

    def __init__(self) -> None:
        self.calls = 0

    @function(t.f64, [t.tensor(t.f32)])
    def sum(self, x: Tensor) -> float:
        self.calls += 1
        return total(x)

    @function(t.tensor(t.f32), [t.i32, t.i32])
    def make(self, rows: int, columns: int) -> Tensor:
        self.calls += 1
        return Tensor(t.f32, (rows, columns), array("f", range(rows * columns)).tobytes())

    @function(t.tensor(t.f32), [t.tensor(t.f32)])
    def echo(self, x: Tensor) -> Tensor:
        self.calls += 1
        return x

    @function(t.f64, [t.tensor(t.f32), t.tensor(t.f32), t.tensor(t.f32)])
    def three(self, a: Tensor, b: Tensor, c: Tensor) -> float:
        self.calls += 1
        return total(a) + 1000 * total(b) + 1_000_000 * total(c)

    @function(t.f64, [t.tensor(t.f32)])
    async def corner(self, x: TensorLease) -> float:
        self.calls += 1
        region = as_tensor(await x.get_region((1, 1), (1, 2)))
        assert region is not None
        first, second = array("f", bytes(region.to_bytes()))
        return float(first + second)

    @function(t.tensor(t.f32), [t.tensor(t.f32)])
    def pass_back(self, x: TensorLease) -> TensorLease:
        self.calls += 1
        return x

    @function(t.f64, [t.tensor(t.f32, (None, 4))])
    def shaped(self, x: Tensor) -> float:
        self.calls += 1
        return total(x)

    @function(t.f64, [t.tensor(t.f32)], maximum_bytes={"x": 1024})
    def bounded(self, x: Tensor) -> float:
        self.calls += 1
        return total(x)


#: 1, NaN, -0, the largest finite value and the smallest subnormal of each FP8 type.
E4M3_VALUES = [0x38, 0x7F, 0x80, 0x7E, 0x01]
E5M2_VALUES = [0x3C, 0x7E, 0x80, 0x7B, 0x01]
#: The message of the record :meth:`Quantizer.broken` gives: rule 2 of
#: docs/tensor-quantized.md ("Validation").
BROKEN = "QuantizedTensor `Width` must be 0 without a packing, not 3."


def fp8_record(element: Any, values: list[int]) -> QuantizedTensor:
    """A per-tensor record of FP8 values given as their bits, scale 0.5."""
    return QuantizedTensor(
        Scale=Tensor.from_values(t.f32, (), [0.5]),
        Values=Tensor(element, (len(values),), bytes(values)),
    )


def per_channel(rows: int, columns: int) -> QuantizedTensor:
    """Per-channel ``Int8`` values of shape ``[rows, columns]`` on axis 0, scale 1/(row+1)."""
    return QuantizedTensor(
        Axis=0,
        Scale=Tensor.from_values(t.f32, (rows,), [1 / (row + 1) for row in range(rows)]),
        Values=Tensor(t.i8, (rows, columns), bytes(((i % 251) - 125) & 0xFF for i in range(rows * columns))),
    )


def unchecked(record: QuantizedTensor) -> QuantizedTensor:
    """A record its own side no longer checks, as one changed in place after it passed: it is
    sent as it is, and the receiver refuses it."""
    record.validate = lambda: None  # type: ignore[method-assign]
    return record


def broken() -> QuantizedTensor:
    """A record that breaks rule 2: a width without a packing (:data:`BROKEN`)."""
    return QuantizedTensor(
        Scale=Tensor.from_values(t.f32, (), [1]),
        Values=Tensor(t.i8, (3,), bytes([1, 2, 3])),
        Width=3,
    )


class Quantizer(Resource):
    """FP8 tensors and ``Esiur.QuantizedTensor`` (esiur-dotnet ``docs/tensor-quantized.md``,
    "Live exchange"): the same surface as ``sys/quantizer`` of the esiur-ts test server."""

    activations = Property(
        t.tensor(t.f8e4m3),
        default_factory=lambda: Tensor(t.f8e4m3, (2, 2), bytes([0x38, 0xC0, 0x30, 0x7E])),
    )
    gradients = Property(
        t.tensor(t.f8e5m2),
        default_factory=lambda: Tensor(t.f8e5m2, (3,), bytes([0x3C, 0x7C, 0x7E])),
    )
    weights = Property(
        t.nullable(t.quantized_tensor), default_factory=lambda: fp8_record(t.f8e4m3, E4M3_VALUES)
    )

    def __init__(self) -> None:
        self.received: list[Any] = []

    @function(t.quantized_tensor, [t.quantized_tensor])
    def negate(self, record: QuantizedTensor) -> QuantizedTensor:
        """Every FP8 value with its sign changed, which is exact, and the scale doubled; other
        values are given back as they came."""
        self.received.append(record)
        values = as_tensor(record.Values)
        scale = as_tensor(record.Scale)
        assert values is not None and scale is not None
        fp8 = values.element in (t.f8e4m3.identifier, t.f8e5m2.identifier)
        return QuantizedTensor(
            Axis=record.Axis,
            BlockSize=record.BlockSize,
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
        """A record that breaks a rule, sent unchecked: the caller refuses it on receipt."""
        return unchecked(broken())


def token_batch() -> RaggedTensor:
    """What ``reset`` of a :class:`Tokenizer` puts in ``tokens``."""
    return RaggedTensor(t.i32, (3, RAGGED), [[0, 2, 5, 6]], Tensor.from_values(t.i32, (6,), range(1, 7)))


def long_batch() -> RaggedTensor:
    """What ``reset`` of a :class:`Tokenizer` puts in ``long``: 8000 bytes of values."""
    values = Tensor.from_values(t.f32, (2000,), [float(i) for i in range(2000)])
    return RaggedTensor(t.f32, (3, RAGGED), [[0, 1000, 1000, 2000]], values)


class Tokenizer(Resource):
    """Ragged tensors (esiur-dotnet ``docs/tensor-ragged.md``): the same surface as
    ``sys/tokenizer`` of the esiur-ts test server. ``tokens`` travels inline; ``long`` has 8000
    bytes of values, above an ``inline_tensor_limit`` of 4096, and reaches a client as a ragged
    head. ``embed`` gives each token's id four times as Float32; ``make`` builds ``rows`` rows of
    ``length`` elements, element ``i`` being ``i``."""

    tokens = Property(
        t.ragged(t.i32, (None, RAGGED)), default_factory=token_batch, region_writable=True
    )
    long = Property(
        t.ragged(t.f32, (None, RAGGED)), default_factory=long_batch, region_writable=True
    )

    @function(t.void)
    def reset(self) -> None:
        self.tokens = token_batch()
        self.long = long_batch()

    @function(t.void, [t.i32, t.i32], name="setToken")
    def set_token(self, index: int, value: int) -> None:
        assert self.instance is not None
        self.tokens.values_tensor.assign_region(
            TensorRegion((index,), Tensor.from_values(t.i32, (1,), [value]))
        )
        self.instance.modified_region("tokens", (index,), (1,))

    @function(t.ragged(t.f32, (None, RAGGED, 4)), [t.ragged(t.i32, (None, RAGGED))])
    def embed(self, ids: RaggedTensor) -> RaggedTensor:
        ints = ids.values_tensor.values()
        values = Tensor.from_values(t.f32, (len(ints), 4), [float(v) for v in ints for _ in range(4)])
        offsets = [list(ids.offset_values(0))]
        return RaggedTensor(t.f32, (ids.row_count, RAGGED, 4), offsets, values)

    @function(t.f64, [t.ragged(t.f32, (None, RAGGED))])
    def total(self, x: RaggedTensor) -> float:
        return float(sum(x.values_tensor.values()))

    @function(t.ragged(t.f32, (None, RAGGED)), [t.i32, t.i32])
    def make(self, rows: int, length: int) -> RaggedTensor:
        values = Tensor.from_values(t.f32, (rows * length,), [float(i) for i in range(rows * length)])
        return RaggedTensor(t.f32, (rows, RAGGED), [[i * length for i in range(rows + 1)]], values)

    @function(t.ragged(t.i32, (None, RAGGED)), [t.ragged(t.i32, (None, RAGGED))])
    def echo(self, x: RaggedTensor) -> RaggedTensor:
        return x

    @function(t.string, [t.ragged(t.i32)])
    def describe(self, x: RaggedTensor) -> str:
        lists = [",".join(str(v) for v in x.offset_values(i)) for i in range(len(x.offset_lists))]
        return f"{x} {';'.join(lists)}"
