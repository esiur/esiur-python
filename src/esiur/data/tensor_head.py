"""A tensor without its elements: the element type and the shape.

A node sends a head in place of a tensor that does not fit the limits of its peer, and the peer
reads the elements it wants with ``GetPropertyRegion``. On the wire a head is a tensor whose
content is empty although its shape is not. It is valid only as the state of a property: a
property value of an attach reply, and the value of a ``PropertyModified`` or a
``PropertyRegionModified``. Anywhere else the same bytes are the parse error of a tensor whose
content disagrees with its shape.

The head of a ragged value (docs/tensor-ragged.md, "Heads") is the head of its values tensor,
whose :attr:`TensorHead.ragged` holds the ragged descriptor and the offsets; its content is the
offsets. It is valid in seven positions: a property value of an attach or reattach reply, the
value of a ``PropertyModified``, and a value in lease positions 5 to 8; not as the value of a
``PropertyRegionModified`` or of a region reply.
"""

from __future__ import annotations

from collections.abc import Iterable

from .guard import ParserLimitError, ensure_allocation
from .ragged import RaggedHead, RaggedTensor, read_ragged_head
from .tdu import ParsedTdu, TduIdentifier, framed_header
from .tensor import Tensor, as_tensor
from .tru import Tru, TruRagged, TruTensor, tensor_element_size

_MAXIMUM_SIZE = 0x7FFF_FFFF
_MAXIMUM_BYTES = (1 << 63) - 1


class TensorHead:
    """The element type and the shape of a tensor whose elements are somewhere else.

    The head of a ragged value is the head of its values tensor: :attr:`element`,
    :attr:`shape`, :attr:`byte_length` and :attr:`descriptor` describe the values tensor, and
    :attr:`ragged` holds the ragged descriptor and the offsets. ``str()`` and :meth:`compose`
    write the ragged descriptor and the offsets."""

    __slots__ = ("element", "ragged", "shape")

    def __init__(
        self, element: int | Tru, shape: Iterable[int], ragged: RaggedHead | None = None
    ) -> None:
        # TruTensor validates the element type and the shape (rank and size range).
        descriptor = TruTensor(element, tuple(shape))  # type: ignore[arg-type]
        if not descriptor.is_fixed:
            raise ValueError("The shape of a tensor head cannot have a free size.")
        if descriptor.content_length == 0:
            raise ValueError("A tensor without elements has no head.")
        #: The element type, a :class:`TruIdentifier`.
        self.element: int = descriptor.element
        #: The size of each dimension; of the values tensor for a ragged head.
        self.shape: tuple[int, ...] = tuple(descriptor.sizes or ())  # type: ignore[arg-type]
        if ragged is not None and ragged.descriptor.element != descriptor.element:
            raise ValueError(f"{ragged.descriptor} has no values {descriptor}.")
        #: The ragged descriptor and the offsets of a ragged head; ``None`` for a tensor's.
        self.ragged: RaggedHead | None = ragged

    @classmethod
    def of(cls, tensor: object) -> TensorHead:
        """The head of a tensor (a :class:`Tensor` or a ``numpy.ndarray``), or of a
        :class:`~esiur.data.RaggedTensor`: the head of its values tensor with its offsets."""
        if isinstance(tensor, RaggedTensor):
            values = tensor.values_tensor
            return cls(
                values.element, values.shape, RaggedHead(tensor.descriptor, tensor.offset_lists)
            )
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
        """The descriptor of the tensor; of the values tensor for a ragged head."""
        return TruTensor(self.element, self.shape)

    @property
    def value_descriptor(self) -> TruTensor | TruRagged:
        """The descriptor of the value the head stands for: the ragged descriptor of a ragged
        head, the tensor's otherwise. What a declaration is checked against."""
        return self.ragged.descriptor if self.ragged is not None else self.descriptor

    def describe_with_values(self) -> str:
        """How a region message names the value: ``Tensor<Float32>[2,3]``, or for a ragged head
        ``Ragged<Float32>[2,~,1024] with values Tensor<Float32>[4000,1024]``."""
        if self.ragged is None:
            return str(self)
        return f"{self} with values {self.descriptor}"

    def compose(self) -> bytes:
        """The head as it is sent: the descriptor and no elements; for a ragged head, its
        offsets."""
        if self.ragged is not None:
            meta = self.ragged.descriptor.compose()
            content = self.ragged.content_bytes()
            return framed_header(TduIdentifier.TYPED, len(meta) + len(content)) + meta + content
        meta = self.descriptor.compose()
        return framed_header(TduIdentifier.TYPED, len(meta)) + meta

    def __str__(self) -> str:
        """``Tensor<Float32>[2,3]``, or ``Ragged<Float32>[2,~,1024]``: the value's descriptor."""
        return str(self.value_descriptor)

    def __repr__(self) -> str:
        return f"<head of {self.value_descriptor}>"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TensorHead):
            return NotImplemented
        return (
            self.element == other.element
            and self.shape == other.shape
            and self.ragged == other.ragged
        )

    def __hash__(self) -> int:
        return hash((self.element, self.shape, self.ragged))


def try_read_head(
    tdu: ParsedTdu, allow_ragged: bool = False, maximum_allocation_size: int = 0
) -> TensorHead | None:
    """Read a head from a measured TDU: a tensor with every size fixed and at least one
    element, and no content; or, where ``allow_ragged`` is true, a ragged value with a fixed
    descriptor whose content is its offsets and nothing else, and at least one element.
    ``None`` for anything else. The caller decides whether the position allows a head:
    ``allow_ragged`` is true in the seven positions of docs/tensor-ragged.md ("Heads") and false
    for the ``Value`` of a region notification and of a region reply.

    Raises :class:`~esiur.data.ParserLimitError` for a ragged content above
    ``maximum_allocation_size``, head or not: it is checked before an offset is read."""
    if tdu.identifier != TduIdentifier.TYPED:
        return None
    tru = tdu.metadata
    if isinstance(tru, TruRagged):
        if not allow_ragged or tdu.payload_length == 0 or not tru.is_fixed:
            return None
        ensure_allocation(tdu.payload_length, maximum_allocation_size, "ragged tensor head")
        ragged = read_ragged_head(tru, tdu.data, tdu.payload_offset, tdu.payload_length)
        if ragged is None:
            return None
        try:
            return TensorHead(tru.element, ragged_values_shape(ragged), ragged)
        except ValueError:
            raise ParserLimitError(f"{tru} is larger than this library can address.") from None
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
    """Why a declared type does not accept the tensor or ragged value a head stands for, as the
    end of a sentence that starts with the member; ``None`` when it is accepted."""
    if not isinstance(declared, TruTensor | TruRagged) or declared.accepts(head.value_descriptor):
        return None
    text = str(declared)
    if declared.nullable:
        text = text[:-1]
    return f"is declared {text} and cannot hold {head}"


def ragged_values_shape(ragged: RaggedHead) -> tuple[int, ...]:
    """The shape of the values tensor of a ragged head: the last offset of its last ragged
    dimension, then the sizes after it."""
    descriptor = ragged.descriptor
    sizes = descriptor.sizes or ()
    last = max(descriptor.ragged_dimensions)
    entries = ragged.offset_values(len(descriptor.ragged_dimensions) - 1)
    return (int(entries[-1]), *(int(size) for size in sizes[last + 1 :]))  # type: ignore[arg-type]


def tensor_byte_length(value: object) -> int:
    """Bytes of the elements of a tensor; 0 for a value that is no tensor. For a ragged value,
    the bytes of its values tensor."""
    if isinstance(value, Tensor):
        return len(value.data)
    if isinstance(value, RaggedTensor):
        return len(value.values_tensor.data)
    tensor = as_tensor(value)
    return len(tensor.data) if tensor is not None else 0


__all__ = [
    "RaggedHead",
    "TensorHead",
    "describe_head_mismatch",
    "tensor_byte_length",
    "try_read_head",
]
