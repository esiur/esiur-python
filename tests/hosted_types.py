"""Resource classes the hosting tests serve: the same surface as the esiur-ts test server's
``Greeter``, so a client written for either side reads the same."""

from __future__ import annotations

import asyncio
import math
import struct
from array import array
from typing import Any

from esiur.data import Tensor, TensorRegion, as_tensor, bfloat16_bits, bfloat16_value, t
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
