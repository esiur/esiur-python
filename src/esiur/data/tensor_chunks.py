"""Cuts a box of a tensor into the chunks a proxy asks for while it loads the tensor. Every
library produces the same chunks for the same box.

The box is cut along its first dimension into slabs of whole rows. A single row that is still
too large is cut along the next dimension, and so on. Chunks are in row-major order.
"""

from __future__ import annotations

from collections.abc import Sequence

Chunk = tuple[tuple[int, ...], tuple[int, ...]]


def plan_chunks(shape: Sequence[int], element_size: int, maximum_bytes: int) -> list[Chunk]:
    """The chunks of a whole tensor of ``shape`` as ``(offset, size)`` pairs, each of at most
    ``maximum_bytes`` (and of one element when an element is larger)."""
    return plan_box_chunks([0] * len(shape), shape, element_size, maximum_bytes)


def plan_box_chunks(
    offset: Sequence[int], size: Sequence[int], element_size: int, maximum_bytes: int
) -> list[Chunk]:
    """The chunks of the box of ``size`` at ``offset``."""
    if len(offset) != len(size):
        raise ValueError("Offset and size differ in rank.")
    if element_size <= 0:
        raise ValueError("The element size must be positive.")
    chunks: list[Chunk] = []
    if any(extent <= 0 for extent in size):
        return chunks
    maximum_elements = max(1, maximum_bytes // element_size)
    _split(list(offset), list(size), 0, maximum_elements, chunks)
    return chunks


def _split(
    offset: list[int], size: list[int], dimension: int, maximum_elements: int, chunks: list[Chunk]
) -> None:
    elements = 1
    for extent in size:
        elements *= extent
    if elements <= maximum_elements or dimension == len(size):
        chunks.append((tuple(offset), tuple(size)))
        return

    row = 1
    for extent in size[dimension + 1 :]:
        row *= extent
    start = offset[dimension]
    extent_here = size[dimension]

    if row <= maximum_elements:
        rows = min(maximum_elements // row, extent_here)
        for done in range(0, extent_here, rows):
            offset[dimension] = start + done
            size[dimension] = min(rows, extent_here - done)
            chunks.append((tuple(offset), tuple(size)))
    else:
        size[dimension] = 1
        for i in range(extent_here):
            offset[dimension] = start + i
            _split(offset, size, dimension + 1, maximum_elements, chunks)

    offset[dimension] = start
    size[dimension] = extent_here


__all__ = ["Chunk", "plan_box_chunks", "plan_chunks"]
