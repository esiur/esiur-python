"""Joining the tensors of several calls into one batch, and cutting the result back
(esiur-dotnet ``docs/serving.md``, "Two forms"; ``TensorBatch`` in .NET).

A tensor is a :class:`~esiur.data.Tensor` or a ``numpy.ndarray``. When every input is an
``ndarray``, as a function receives them under the NumPy mapping, the outputs are too; otherwise
they are :class:`~esiur.data.Tensor`. NumPy is not needed for the second.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

from esiur.data import RAGGED, RaggedTensor, Tensor, TruIdentifier, TruTensor, as_tensor
from esiur.data.tensor import tensor_descriptor


def describe(value: Any) -> TruTensor:
    """The descriptor of a tensor that has a dimension to join along. ``TypeError`` for anything
    that is no tensor, and ``ValueError`` for a tensor of rank 0."""
    descriptor = tensor_descriptor(value)
    if descriptor is None:
        raise TypeError(f"A batch of tensors takes a tensor; received {type(value).__name__}.")
    if not descriptor.sizes:
        raise ValueError("A tensor of rank 0 has no dimension to join along.")
    return descriptor


def rows_of(value: Any) -> int:
    """The rows of a tensor: its first size."""
    sizes = describe(value).sizes
    assert sizes is not None
    return int(sizes[0])  # type: ignore[arg-type]


def _all_arrays(values: Sequence[Any]) -> bool:
    numpy = sys.modules.get("numpy")
    return numpy is not None and all(isinstance(value, numpy.ndarray) for value in values)


def _same_kind(descriptors: list[TruTensor], rank_one: bool) -> TruTensor:
    first = descriptors[0]
    for position, descriptor in enumerate(descriptors):
        if rank_one and len(descriptor.sizes or ()) != 1:
            raise ValueError(f"Tensor {position}, {descriptor}, is not a sequence [n].")
        if descriptor.element != first.element or (descriptor.sizes or ())[1:] != (
            first.sizes or ()
        )[1:]:
            raise ValueError(
                f"Tensor {position}, {descriptor}, does not join {first}: the tensors agree on "
                "every size but the first."
            )
    return first


def join(tensors: Sequence[Any]) -> Any:
    """One tensor of all the rows of ``tensors``, in order: the tensors agree on the element type
    and every size but the first. Raises ``ValueError`` for none, or for tensors that do not
    agree."""
    if not tensors:
        raise ValueError("There are no tensors to join.")
    first = _same_kind([describe(tensor) for tensor in tensors], rank_one=False)
    if _all_arrays(tensors):
        numpy = sys.modules["numpy"]
        return numpy.concatenate(list(tensors), axis=0)
    parts = [as_tensor(tensor) for tensor in tensors]
    total = sum(len(part.data) for part in parts if part is not None)
    data = bytearray(total)
    start = 0
    rows = 0
    for part in parts:
        assert part is not None
        data[start : start + len(part.data)] = part.data
        start += len(part.data)
        rows += part.shape[0]
    trailing = tuple(int(size) for size in (first.sizes or ())[1:])  # type: ignore[arg-type]
    return Tensor(first.element, (rows, *trailing), data)


def split(tensor: Any, rows: Sequence[int]) -> list[Any]:
    """One tensor per call, ``rows[i]`` rows each, in order: the first size of ``tensor`` has to
    be the sum of ``rows``. Each part is a copy, so a part does not keep the rows of the others
    alive."""
    descriptor = describe(tensor)
    sizes = tuple(int(size) for size in descriptor.sizes or ())  # type: ignore[arg-type]
    counts = [int(count) for count in rows]
    if any(count < 0 for count in counts):
        raise ValueError("A count of rows cannot be negative.")
    if sum(counts) != sizes[0]:
        raise ValueError(f"{descriptor} has {sizes[0]} rows; the calls have {sum(counts)}.")
    numpy = sys.modules.get("numpy")
    parts: list[Any] = []
    start = 0
    if numpy is not None and isinstance(tensor, numpy.ndarray):
        for count in counts:
            parts.append(tensor[start : start + count].copy())
            start += count
        return parts
    whole = as_tensor(tensor)
    assert whole is not None
    width = whole.element_size
    for size in sizes[1:]:
        width *= size
    for count in counts:
        piece = bytearray(whole.data[start * width : (start + count) * width])
        parts.append(Tensor(whole.element, (count, *sizes[1:]), piece))
        start += count
    return parts


def pad(
    tensors: Sequence[Any], value: Any = 0, *, element: int = TruIdentifier.FLOAT32
) -> tuple[Any, Any]:
    """Sequences ``[n]`` of different length as one tensor ``[calls, longest]``, each row filled
    after its end with ``value``, and a ``Bool`` mask of the same shape, true where there is a
    value of the sequence. No sequence gives two :class:`~esiur.data.Tensor` ``[0,0]``, of
    ``element`` (Float32 unless given; it is not used otherwise)."""
    if not tensors:
        return (
            Tensor(element, (0, 0), bytearray()),
            Tensor(TruIdentifier.BOOL, (0, 0), bytearray()),
        )
    first = _same_kind([describe(tensor) for tensor in tensors], rank_one=True)
    lengths = [rows_of(tensor) for tensor in tensors]
    longest = max(lengths)
    calls = len(tensors)
    if _all_arrays(tensors):
        numpy = sys.modules["numpy"]
        padded = numpy.full((calls, longest), value, dtype=tensors[0].dtype)
        mask = numpy.zeros((calls, longest), dtype=bool)
        for row, (tensor, length) in enumerate(zip(tensors, lengths, strict=True)):
            padded[row, :length] = tensor
            mask[row, :length] = True
        return padded, mask
    element = first.element
    filler = bytes(Tensor.from_values(element, (1,), [value]).to_bytes())
    width = len(filler)
    data = bytearray(filler * (calls * longest))
    flags = bytearray(calls * longest)
    for row, (tensor, length) in enumerate(zip(tensors, lengths, strict=True)):
        part = as_tensor(tensor)
        assert part is not None
        start = row * longest
        data[start * width : (start + length) * width] = part.data
        flags[start : start + length] = b"\x01" * length
    return (
        Tensor(element, (calls, longest), data),
        Tensor(TruIdentifier.BOOL, (calls, longest), flags),
    )


def to_ragged(tensors: Sequence[Any], *, element: int = TruIdentifier.FLOAT32) -> RaggedTensor:
    """Sequences ``[n]`` of different length as one ragged value ``[calls, ~]``
    (``docs/tensor-ragged.md``): row ``i`` is sequence ``i``. No sequence gives an empty value
    ``[0, ~]`` of ``element`` (Float32 unless given; it is not used otherwise)."""
    if not tensors:
        return RaggedTensor(element, (0, RAGGED), [[0]], Tensor(element, (0,), bytearray()))
    first = _same_kind([describe(tensor) for tensor in tensors], rank_one=True)
    offsets = [0]
    for tensor in tensors:
        offsets.append(offsets[-1] + rows_of(tensor))
    return RaggedTensor(first.element, (len(tensors), RAGGED), [offsets], join(tensors))


__all__ = ["describe", "join", "pad", "rows_of", "split", "to_ragged"]
