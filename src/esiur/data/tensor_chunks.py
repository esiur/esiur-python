"""Cuts a box of a tensor into the chunks a proxy asks for while it loads the tensor. Every
library produces the same chunks for the same box.

The box is cut along its first dimension into slabs of whole rows. A single row that is still
too large is cut along the next dimension, and so on. Chunks are in row-major order.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

Chunk = tuple[tuple[int, ...], tuple[int, ...]]


def chunk_bytes(
    chunk_size: int,
    *,
    local_allocation: int = 0,
    local_packet: int = 0,
    remote_allocation: int = 0,
    remote_packet: int = 0,
    encrypted: bool = False,
    local_encrypted_record: int = 0,
    remote_encrypted_record: int = 0,
) -> int:
    """The size of a chunk on a connection with these limits (docs/tensor-large.md, "Chunks";
    docs/tensor-arguments.md, "Holder: loading a lease"): the target ``chunk_size``, and never
    more than either side's allocation limit, half of either side's packet limit or, on an
    encrypted session, half of either side's encrypted record limit, since a packet above the
    record limit fails after it is composed. A limit of 0 is no limit. At least one byte. The
    same bound serves property loads and lease loads."""
    size = max(int(chunk_size), 1)
    bounds = [
        (local_allocation, 1),
        (local_packet, 2),
        (remote_allocation, 1),
        (remote_packet, 2),
    ]
    if encrypted:
        bounds += [(local_encrypted_record, 2), (remote_encrypted_record, 2)]
    for limit, divisor in bounds:
        if limit > 0 and limit // divisor < size:
            size = limit // divisor
    return max(size, 1)


def plan_chunks(shape: Sequence[int], element_size: int, maximum_bytes: int) -> list[Chunk]:
    """The chunks of a whole tensor of ``shape`` as ``(offset, size)`` pairs, each of at most
    ``maximum_bytes`` (and of one element when an element is larger)."""
    return plan_box_chunks([0] * len(shape), shape, element_size, maximum_bytes)


def plan_box_chunks(
    offset: Sequence[int], size: Sequence[int], element_size: int, maximum_bytes: int
) -> list[Chunk]:
    """The chunks of the box of ``size`` at ``offset``."""
    return list(iter_box_chunks(offset, size, element_size, maximum_bytes))


def iter_box_chunks(
    offset: Sequence[int], size: Sequence[int], element_size: int, maximum_bytes: int
) -> Iterator[Chunk]:
    """The chunks of :func:`plan_box_chunks`, one at a time: a reader that sends them as its
    window lets it holds none of the chunks it has not reached."""
    if len(offset) != len(size):
        raise ValueError("Offset and size differ in rank.")
    if element_size <= 0:
        raise ValueError("The element size must be positive.")
    if any(extent <= 0 for extent in size):
        return iter(())
    maximum_elements = max(1, maximum_bytes // element_size)
    return _split(list(offset), list(size), 0, maximum_elements)


def count_box_chunks(size: Sequence[int], element_size: int, maximum_bytes: int) -> int:
    """How many chunks :func:`plan_box_chunks` cuts a box of ``size`` into, without cutting it:
    the work is one step per dimension, however many chunks there are."""
    if element_size <= 0:
        raise ValueError("The element size must be positive.")
    if any(extent <= 0 for extent in size):
        return 0
    maximum_elements = max(1, maximum_bytes // element_size)
    count = 1
    for dimension in range(len(size)):
        # Every dimension before this one is a single row by now.
        elements = math.prod(size[dimension:])
        if elements <= maximum_elements:
            return count
        row = math.prod(size[dimension + 1 :])
        extent = size[dimension]
        if row <= maximum_elements:
            rows = min(maximum_elements // row, extent)
            return count * -(-extent // rows)
        count *= extent
    return count


def _split(
    offset: list[int], size: list[int], dimension: int, maximum_elements: int
) -> Iterator[Chunk]:
    elements = 1
    for extent in size:
        elements *= extent
    if elements <= maximum_elements or dimension == len(size):
        yield (tuple(offset), tuple(size))
        return

    row = 1
    for extent in size[dimension + 1 :]:
        row *= extent
    start = offset[dimension]
    extent_here = size[dimension]

    try:
        if row <= maximum_elements:
            rows = min(maximum_elements // row, extent_here)
            for done in range(0, extent_here, rows):
                offset[dimension] = start + done
                size[dimension] = min(rows, extent_here - done)
                yield (tuple(offset), tuple(size))
        else:
            size[dimension] = 1
            for i in range(extent_here):
                offset[dimension] = start + i
                yield from _split(offset, size, dimension + 1, maximum_elements)
    finally:
        offset[dimension] = start
        size[dimension] = extent_here


__all__ = [
    "Chunk",
    "chunk_bytes",
    "count_box_chunks",
    "iter_box_chunks",
    "plan_box_chunks",
    "plan_chunks",
]
