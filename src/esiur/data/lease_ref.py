"""A tensor that travels as a head and is served by a lease (esiur-dotnet
``docs/tensor-arguments.md``, "Concepts"); port of esiur-ts ``LeaseRef``.

A composer is given a :class:`LeaseRef` in place of a tensor it is to lease
(:func:`~esiur.data.leases.compose_call_request`,
:func:`~esiur.data.leases.compose_leased_reply`) and writes its head, collecting the ids in byte
order. A reader puts one where it found a head, with its position and whether the id is a return
to owner (an id of the receiver's own parity); later layers turn it into a handle or a loaded
tensor. Nothing else composes or reads one: anywhere else a head is a value that cannot be
decoded.
"""

from __future__ import annotations

from typing import NamedTuple

from .tensor_head import TensorHead

_MAXIMUM_LEASE_ID = 0xFFFF_FFFF


class LeasePosition(NamedTuple):
    """Where a leased value stands in its message ("Where a head is valid"). ``argument`` is the
    index of the argument (its place in the ``Arguments`` list, or its key in the indexed map),
    ``None`` for the value of a ``Leased`` reply; ``member`` is the field of the record or the
    element of the tuple that holds the head, ``None`` when the head is the argument or the value
    itself."""

    argument: int | None = None
    member: int | None = None


#: The position of a value that is not inside anything: the value of a ``Leased`` reply.
NOWHERE = LeasePosition()


class LeaseRef:
    """The lease id the owner allocated, and the head (element type and shape) of the tensor
    the lease serves."""

    __slots__ = ("head", "lease_id", "position", "returned")

    def __init__(
        self,
        lease_id: int,
        head: TensorHead,
        position: LeasePosition = NOWHERE,
        returned: bool = False,
    ) -> None:
        if (
            isinstance(lease_id, bool)
            or not isinstance(lease_id, int)
            or not 1 <= lease_id <= _MAXIMUM_LEASE_ID
        ):
            raise ValueError(f"A lease id is a non-zero UInt32; {lease_id!r} is not one.")
        if not isinstance(head, TensorHead):
            raise TypeError("A lease stands for a tensor head.")
        #: A non-zero ``UInt32``; its low bit names the side that allocated it.
        self.lease_id: int = lease_id
        #: The element type and the shape of the leased tensor.
        self.head: TensorHead = head
        #: Where the head stands in the message that carried it; nothing for one being composed.
        self.position: LeasePosition = position
        #: True when the id is of the receiver's parity: the receiver's own lease, sent back (a
        #: return to owner). Always false for a value being composed.
        self.returned: bool = returned

    def __str__(self) -> str:
        """``Lease 2: Tensor<Float32>[2048,1024]``."""
        return f"Lease {self.lease_id}: {self.head}"

    def __repr__(self) -> str:
        return f"<{self}>"


__all__ = ["NOWHERE", "LeasePosition", "LeaseRef"]
