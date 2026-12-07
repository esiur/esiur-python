"""A tensor without its elements: the element type and the shape.

A node sends a head in place of a tensor that does not fit the limits of its peer, and the peer
reads the elements it wants with ``GetPropertyRegion``. On the wire a head is a tensor whose
content is empty although its shape is not. It is valid only as the state of a property: a
property value of an attach reply, and the value of a ``PropertyModified`` or a
``PropertyRegionModified``. Anywhere else the same bytes are the parse error of a tensor whose
content disagrees with its shape.
"""

from __future__ import annotations

from collections.abc import Iterable

from .guard import ParserLimitError
from .tdu import ParsedTdu, TduIdentifier, framed_header
from .tensor import Tensor, as_tensor
from .tru import Tru, TruTensor, tensor_element_size

_MAXIMUM_SIZE = 0x7FFF_FFFF
_MAXIMUM_BYTES = (1 << 63) - 1


class TensorHead:
    """The element type and the shape of a tensor whose elements are somewhere else."""

    __slots__ = ("element", "shape")

    def __init__(self, element: int | Tru, shape: Iterable[int]) -> None:
        # TruTensor validates the element type and the shape (rank and size range).
        descriptor = TruTensor(element, tuple(shape))  # type: ignore[arg-type]
        if not descriptor.is_fixed:
            raise ValueError("The shape of a tensor head cannot have a free size.")
        if descriptor.content_length == 0:
            raise ValueError("A tensor without elements has no head.")
        #: The element type, a :class:`TruIdentifier`.
        self.element: int = descriptor.element
        #: The size of each dimension.
        self.shape: tuple[int, ...] = tuple(descriptor.sizes or ())  # type: ignore[arg-type]

    @classmethod
    def of(cls, tensor: object) -> TensorHead:
        """The head of a tensor (a :class:`Tensor` or a ``numpy.ndarray``)."""
        value = as_tensor(tensor)
        if value is None:
            raise TypeError("A head is taken of a tensor.")
        return cls(value.element, value.shape)

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def element_size(self) -> int:
        return tensor_element_size(self.element)

    @property
    def length(self) -> int:
        """Number of elements."""
        total = 1
        for size in self.shape:
            total *= size
        return total

    @property
    def byte_length(self) -> int:
        """Bytes of the elements."""
        return self.length * self.element_size

    @property
    def descriptor(self) -> TruTensor:
        return TruTensor(self.element, self.shape)

    def compose(self) -> bytes:
        """The head as it is sent: the descriptor of the tensor and no elements."""
        meta = self.descriptor.compose()
        return framed_header(TduIdentifier.TYPED, len(meta)) + meta

    def __str__(self) -> str:
        return str(self.descriptor)

    def __repr__(self) -> str:
        return f"<head of {self.descriptor}>"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TensorHead):
            return NotImplemented
        return self.element == other.element and self.shape == other.shape

    def __hash__(self) -> int:
        return hash((self.element, self.shape))


def try_read_head(tdu: ParsedTdu) -> TensorHead | None:
    """Read a head from a measured TDU: a tensor with every size fixed and at least one
    element, and no content. ``None`` for anything else. The caller decides whether the
    position allows a head."""
    tru = tdu.metadata
    if tdu.payload_length != 0 or not isinstance(tru, TruTensor) or not tru.is_fixed:
        return None
    length = tru.content_length
    if length == 0:
        return None
    for size in tru.sizes or ():
        assert size is not None
        if size > _MAXIMUM_SIZE:
            raise ParserLimitError(f"Tensor dimension of {size} elements is not supported.")
    if length > _MAXIMUM_BYTES:
        raise ParserLimitError(f"{tru} is larger than this library can address.")
    return TensorHead(tru.element, tru.sizes or ())  # type: ignore[arg-type]


def describe_head_mismatch(declared: Tru | None, head: TensorHead) -> str | None:
    """Why a declared type does not accept the tensor a head stands for, as the end of a
    sentence that starts with the member; ``None`` when it is accepted."""
    if not isinstance(declared, TruTensor) or declared.accepts(head.descriptor):
        return None
    text = str(declared)
    if declared.nullable:
        text = text[:-1]
    return f"is declared {text} and cannot hold {head}"


def tensor_byte_length(value: object) -> int:
    """Bytes of the elements of a tensor; 0 for a value that is no tensor."""
    if isinstance(value, Tensor):
        return len(value.data)
    tensor = as_tensor(value)
    return len(tensor.data) if tensor is not None else 0


__all__ = [
    "TensorHead",
    "describe_head_mismatch",
    "tensor_byte_length",
    "try_read_head",
]
