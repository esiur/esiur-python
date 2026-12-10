"""Tensors above the limits as arguments and return values (esiur-dotnet
``docs/tensor-arguments.md``; port of esiur-ts ``data/Leases.ts``).

The values of call requests and of ``Leased`` replies, with their ``Leases``; the bodies of
``GetLeaseRegion`` and ``LeaseEnded``; and the rule that decides which tensors of a message are
leased. This module reads and writes; the lease tables, serving and loading are the
connection's.

A call request's value is ``[target..., Arguments, Leases]``: ``Arguments`` is the positional
``List`` or a ``TypedMap<UInt8, Dynamic>`` by argument index, and ``Leases`` is a
``TypedList<UInt32>`` with one lease id per head in ``Arguments``, in byte order, or ``Null``
when there is none. A ``Leased`` reply's value is ``[Value, Leases]``. A head may be an argument
(or the value), or a field of a record or an element of a tuple that is one; anywhere else it is
a value that cannot be decoded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

from .codec import (
    HeadReader,
    _compose_tdu,
    _composing,
    _inherit,
    _join,
    _leased_scope,
    _Limits,
    _limits,
    _make,
    _parse_child,
    _parse_leased_item,
    _parse_tdu,
    _parse_typed_array,
    _Tdu,
    compose,
    parse,
)
from .guard import ParserError, RemoteParserLimitError, ensure_collection_count
from .lease_ref import NOWHERE, LeasePosition, LeaseRef
from .ragged import RaggedTensor, ragged_region_value_message
from .registry import TypeRegistry
from .tdu import ParsedTdu, TduClass
from .tdu import TduIdentifier as Id
from .tensor import Tensor, as_tensor, describe_missing_region
from .tensor_head import TensorHead
from .tru import TruComposite, TruIdentifier
from .typed import TypedList, t
from .wellknown import well_known_records_decoded
from .widths import UInt16, UInt32, UInt64

#: The low bit of the lease ids a side allocates ("Lease ids"): 0 for the side that opened the
#: connection, 1 for the side that accepted it.
LeaseParity = Literal[0, 1]

_MAXIMUM_UINT32 = 0xFFFF_FFFF
_MAXIMUM_INDEX = 0x7FFF_FFFF

#: The largest ``Deadline`` of a call request, in milliseconds (docs/call-deadline.md, "Wire").
MAXIMUM_CALL_DEADLINE = 0x7FFF_FFFF

# The call requests (EpPacketRequest), by code: this module is below the packet layer.
_INVOKE_FUNCTION = 0x00
_PROCEDURE_CALL = 0x19
_STATIC_CALL = 0x1A
_INDIRECT_CALL = 0x1B


def lease_parity(opened_connection: bool) -> LeaseParity:
    """The parity of the ids a side allocates, from whether it opened the connection."""
    return 0 if opened_connection else 1


def parity_of(lease_id: int) -> LeaseParity:
    """The parity of an id: that of the side that allocated it."""
    return 1 if lease_id & 1 else 0


class CallValueError(ParserError):
    """The value of a call request or of a ``Leased`` reply breaks a rule of
    docs/tensor-arguments.md ("Call requests", "Where a head is valid"). The message is answered
    with the Management error ``ParseError``, or its request fails with it."""


def _plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


class LeaseErrors:
    """The texts of the errors of this module, the same in every library."""

    #: The ``Arguments`` of a call are neither a ``List`` nor a ``TypedMap<UInt8, Dynamic>``.
    ARGUMENTS = "The arguments must be a list or an indexed map."
    #: The ``Leases`` item is neither ``Null`` nor a ``TypedList<UInt32>``.
    LEASES_TYPE = "Leases must be a TypedList<UInt32> or null."
    #: The ``Leases`` item is a list without ids.
    LEASES_EMPTY = "Leases is an empty list; it is null when there is no head."
    #: An id of 0.
    LEASE_ZERO = "0 is not a lease id."
    #: A ``Leased`` reply whose value has no head.
    NO_HEAD = "A Leased reply holds no head; a result without one is Completed."
    #: The value of a call request or a ``Leased`` reply that is not a list.
    NOT_A_LIST = "The value of a call request or of a Leased reply is a list."

    #: The ``Deadline`` of a call request is no integer in its range (docs/call-deadline.md).
    DEADLINE = "The deadline must be an integer from 0 to 2147483647."

    #: A call its caller cancelled (docs/call-deadline.md, "Cancel").
    CANCELLED = "The call was cancelled."

    @staticmethod
    def deadline_exceeded(milliseconds: int) -> str:
        """A call whose deadline passed, by the ``Deadline`` its request carried."""
        return f"The deadline of {milliseconds} ms passed."

    @staticmethod
    def lease_repeated(lease_id: int) -> str:
        """An id of the sender's parity named twice."""
        return f"Lease {lease_id} is named twice."

    @staticmethod
    def leases_null(heads: int) -> str:
        """Heads, and ``Leases`` is ``Null``."""
        return f"Leases is null beside {_plural(heads, 'head', 'heads')}."

    @staticmethod
    def leases_count(ids: int, heads: int) -> str:
        """As many ids as heads, but not."""
        return f"Leases names {_plural(ids, 'id', 'ids')} for {_plural(heads, 'head', 'heads')}."

    @staticmethod
    def call_items(items: int, needed: int) -> str:
        """A request with fewer items than a call has."""
        return f"A call request has {needed} items; this one has {items}."

    @staticmethod
    def map_counts(keys: int, values: int) -> str:
        """An indexed map whose keys and values differ in number."""
        return (
            f"The arguments map has {_plural(keys, 'key', 'keys')} and "
            f"{_plural(values, 'value', 'values')}."
        )

    @staticmethod
    def argument_repeated(index: int) -> str:
        """An indexed map that names an argument twice."""
        return f"Argument {index} is given twice."

    @staticmethod
    def lease_not_found(lease_id: int) -> str:
        """``GetLeaseRegion`` with an id that is no live lease of the receiver on the
        connection."""
        return f"Lease {lease_id} is not held on this connection."

    @staticmethod
    def lease_region(lease_id: int, head: TensorHead, offset: Any, size: Any) -> str:
        """``GetLeaseRegion`` with a region the leased tensor does not have; a leased ragged
        value is named with its values tensor, whose regions are read
        (docs/tensor-ragged.md, "Leases")."""
        return (
            f"Lease {lease_id} is {head.describe_with_values()} and "
            f"{describe_missing_region(offset, size)}."
        )


@dataclass(slots=True)
class CallRequestRead:
    """A call request as :func:`read_call_request` reads it."""

    #: The items before ``Arguments``: ``ResourceId`` and ``Index``, ``TypeId`` and ``Index``,
    #: or ``Name``.
    target: list[Any]
    #: ``"list"``: the positional ``List``; ``"map"``: the ``TypedMap<UInt8, Dynamic>`` by
    #: argument index.
    form: Literal["list", "map"]
    #: The arguments, a :class:`LeaseRef` where a head was (an argument, or a field or element
    #: of one): a list, or a dict of argument index to value in the order of the map.
    arguments: list[Any] | dict[int, Any]
    #: The leased values in the order of their heads in the bytes; ``leases[i].lease_id`` is
    #: ``Leases[i]``.
    leases: list[LeaseRef]
    #: ``Deadline``: the milliseconds from the arrival of the request; ``None`` for none.
    deadline: int | None = None
    #: The parser's note: it decoded a well-known record while the request was read, so the
    #: arguments may hold one at any depth (docs/tensor-quantized.md, "Validation").
    well_known: bool = False


@dataclass(slots=True)
class LeasedReplyRead:
    """A ``Leased`` reply as :func:`read_leased_reply` reads it."""

    #: The result, a :class:`LeaseRef` where a head was (the value, or a field or element of it).
    value: Any
    #: The leased values in the order of their heads in the bytes; at least one.
    leases: list[LeaseRef]
    #: The parser's note: it decoded a well-known record while the reply was read.
    well_known: bool = False


def call_target_count(request: int) -> int:
    """The items before ``Arguments`` in a call request ("Call requests"): ``ResourceId`` and
    ``Index`` of ``InvokeFunction``, ``TypeId`` and ``Index`` of ``StaticCall``, ``Name`` of
    ``ProcedureCall``."""
    if request in (_INVOKE_FUNCTION, _STATIC_CALL):
        return 2
    if request == _PROCEDURE_CALL:
        return 1
    raise ValueError(f"Request 0x{request:x} is not a call with a target this library reads.")


def is_leased_answerable(request: int) -> bool:
    """Whether ``Leased`` may answer ``request``: a call ("Reply: Leased")."""
    return request in (_INVOKE_FUNCTION, _STATIC_CALL, _PROCEDURE_CALL, _INDIRECT_CALL)


# ---- reading ----------------------------------------------------------------------------------


def _list_items(data: bytes | memoryview, offset: int, lim: _Limits) -> list[ParsedTdu]:
    """The item TDUs of the list at ``offset``, their values not read."""
    tdu = ParsedTdu.parse(data, offset, len(data), lim.payload, lim.metadata_depth)
    if not tdu.valid:
        raise ParserError("Incomplete value.")
    if tdu.tdu_class != TduClass.DYNAMIC or tdu.identifier != Id.LIST:
        raise CallValueError(LeaseErrors.NOT_A_LIST)
    items: list[ParsedTdu] = []
    at = tdu.payload_offset
    ends = at + tdu.payload_length
    while at < ends:
        current = _parse_child(tdu.data, at, ends, lim)
        items.append(current)
        ensure_collection_count(len(items), lim.items)
        at += current.total_length
    return items


def _is_uint32_list(tdu: ParsedTdu) -> bool:
    tru = tdu.metadata
    return (
        tdu.tdu_class == TduClass.TYPED
        and tdu.identifier == Id.TYPED
        and isinstance(tru, TruComposite)
        and tru.identifier == TruIdentifier.TYPED_LIST
        and len(tru.sub_types) == 1
        and tru.sub_types[0].identifier == TruIdentifier.UINT32
        and not tru.sub_types[0].nullable
    )


def _read_leases_item(
    item: ParsedTdu, previous: ParsedTdu | None, sender_parity: int, lim: _Limits
) -> list[int] | None:
    """The ids of a ``Leases`` item, ``None`` for ``Null``, checked against every rule that
    needs no heads: its type, an empty list, the id 0, and an id of the sender's parity named
    twice."""
    if item.identifier == Id.TYPE_CONTINUATION and previous is not None:
        _inherit(item, previous)
    if item.tdu_class == TduClass.FIXED and item.identifier == Id.NULL:
        return None
    if not _is_uint32_list(item):
        raise CallValueError(LeaseErrors.LEASES_TYPE)
    ids = [int(value) for value in _parse_tdu(item, 1, lim)]
    if not ids:
        raise CallValueError(LeaseErrors.LEASES_EMPTY)
    own: set[int] = set()
    for lease_id in ids:
        if lease_id == 0:
            raise CallValueError(LeaseErrors.LEASE_ZERO)
        if parity_of(lease_id) != sender_parity:
            continue  # a return to owner may repeat
        if lease_id in own:
            raise CallValueError(LeaseErrors.lease_repeated(lease_id))
        own.add(lease_id)
    return ids


#: The TDUs a ``Deadline`` is read from: an integer of any width, never a float of its value.
_INTEGER_TDUS = frozenset(
    {
        Id.UINT8,
        Id.INT8,
        Id.UINT16,
        Id.INT16,
        Id.UINT32,
        Id.INT32,
        Id.UINT64,
        Id.INT64,
        Id.UINT128,
        Id.INT128,
    }
)


def is_call_deadline(value: Any) -> bool:
    """Whether ``value`` is a ``Deadline`` a request can carry."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= MAXIMUM_CALL_DEADLINE
    )


def _read_deadline_item(item: ParsedTdu, lim: _Limits) -> int | None:
    """The value of a ``Deadline`` item, ``None`` for ``Null`` (docs/call-deadline.md,
    "Wire")."""
    if item.identifier == Id.NULL:
        return None
    if item.identifier not in _INTEGER_TDUS:
        raise CallValueError(LeaseErrors.DEADLINE)
    value = int(_parse_tdu(item, 1, lim))
    if not is_call_deadline(value):
        raise CallValueError(LeaseErrors.DEADLINE)
    return value


class _HeadCounter:
    """Pairs the heads of one message with its ids, in byte order."""

    __slots__ = ("count", "ids", "leases", "sender_parity")

    def __init__(self, ids: list[int] | None, sender_parity: int) -> None:
        self.ids = ids
        self.sender_parity = sender_parity
        self.leases: list[LeaseRef] = []
        self.count = 0

    def reader(self, argument: int | None) -> HeadReader:
        def take(head: TensorHead, member: int | None) -> LeaseRef | None:
            return self.take(head, LeasePosition(argument, member))

        return take

    def take(self, head: TensorHead, position: LeasePosition) -> LeaseRef | None:
        """What stands where the head was: its lease, or nothing when the ids ran out (an
        error later)."""
        at = self.count
        self.count += 1
        if self.ids is None or at >= len(self.ids):
            return None
        lease_id = self.ids[at]
        lease = LeaseRef(lease_id, head, position, parity_of(lease_id) != self.sender_parity)
        self.leases.append(lease)
        return lease

    def check(self) -> None:
        """The rules between the heads and the ids ("Rules for positions 5-8")."""
        if self.ids is None:
            if self.count > 0:
                raise CallValueError(LeaseErrors.leases_null(self.count))
        elif len(self.ids) != self.count:
            raise CallValueError(LeaseErrors.leases_count(len(self.ids), self.count))


def _is_indexed_map(tdu: ParsedTdu) -> bool:
    tru = tdu.metadata
    return (
        tdu.tdu_class == TduClass.TYPED
        and tdu.identifier == Id.TYPED
        and isinstance(tru, TruComposite)
        and tru.identifier == TruIdentifier.TYPED_MAP
        and len(tru.sub_types) == 2
        and tru.sub_types[0].identifier == TruIdentifier.UINT8
        and tru.sub_types[1].identifier == TruIdentifier.DYNAMIC
    )


def _read_items(
    tdu: ParsedTdu, lim: _Limits, read: Callable[[ParsedTdu, ParsedTdu | None, int], Any]
) -> list[Any]:
    """The items of a list or of a typed array's block, each where a leased value may be."""
    values: list[Any] = []
    previous: ParsedTdu | None = None
    at = tdu.payload_offset
    ends = at + tdu.payload_length
    while at < ends:
        current = _parse_child(tdu.data, at, ends, lim)
        values.append(read(current, previous, len(values)))
        ensure_collection_count(len(values), lim.items)
        at += current.total_length
        previous = current
    return values


def _read_arguments(
    item: ParsedTdu, counter: _HeadCounter, lim: _Limits
) -> tuple[Literal["list", "map"], list[Any] | dict[int, Any]]:
    """``Arguments``: a positional ``List`` or a ``TypedMap<UInt8, Dynamic>``, heads in
    positions 5 and 6."""

    def read_item(argument: int, current: ParsedTdu, previous: ParsedTdu | None) -> Any:
        return _parse_leased_item(current, previous, 2, lim, counter.reader(argument))

    if item.tdu_class == TduClass.DYNAMIC and item.identifier == Id.LIST:
        return "list", _read_items(
            item, lim, lambda current, previous, at: read_item(at, current, previous)
        )

    if not _is_indexed_map(item):
        raise CallValueError(LeaseErrors.ARGUMENTS)

    tru = item.metadata
    assert isinstance(tru, TruComposite)
    ends = item.payload_offset + item.payload_length
    keys_tdu = _parse_child(item.data, item.payload_offset, ends, lim)
    values_start = keys_tdu.payload_offset + keys_tdu.payload_length
    values_tdu = _parse_child(item.data, values_start, ends, lim)
    if keys_tdu.identifier != Id.TYPE_OF_TARGET or values_tdu.identifier != Id.TYPE_OF_TARGET:
        raise ParserError("A typed map holds a keys array followed by a values array.")
    keys = [int(key) for key in _parse_typed_array(keys_tdu, tru.sub_types[0], 2, lim)]
    seen: set[int] = set()
    for key in keys:
        if key in seen:
            raise CallValueError(LeaseErrors.argument_repeated(key))
        seen.add(key)

    def read_value(current: ParsedTdu, previous: ParsedTdu | None, at: int) -> Any:
        # A value without its key: the counts disagree.
        if at >= len(keys):
            raise CallValueError(LeaseErrors.map_counts(len(keys), at + 1))
        return read_item(keys[at], current, previous)

    values = _read_items(values_tdu, lim, read_value)
    if len(values) != len(keys):
        raise CallValueError(LeaseErrors.map_counts(len(keys), len(values)))
    ensure_collection_count(len(keys), lim.items)
    return "map", dict(zip(keys, values, strict=True))


def read_call_request(
    data: bytes | memoryview,
    offset: int,
    target_count: int,
    *,
    sender_parity: int,
    types: TypeRegistry | None = None,
    on_deadline: Callable[[int], None] | None = None,
    **limits: int,
) -> CallRequestRead:
    """Read the value of a call request ("Call requests"): the list
    ``[target..., Arguments, Leases]`` at ``offset``, then optionally ``Deadline``
    (docs/call-deadline.md, "Wire"), items after it ignored. ``Arguments`` is the positional ``List`` or the ``TypedMap<UInt8, Dynamic>``; each argument
    may be a head, and so may each field of a record or element of a tuple that is an argument,
    nothing deeper. Every head becomes a :class:`LeaseRef` with the id ``Leases`` names for it in
    byte order.

    ``target_count`` is the number of items before ``Arguments`` (:func:`call_target_count`),
    ``sender_parity`` the parity of the ids the sender of the message allocates
    (:func:`lease_parity`), ``types`` and ``limits`` as :func:`~esiur.data.parse` takes them.
    ``on_deadline`` is called with the ``Deadline`` of a request that has one, before the
    arguments are read: reading them may take long, and that time counts.

    Raises :class:`CallValueError` when a rule of the value, of ``Leases`` or of ``Deadline`` is
    broken, and another :class:`~esiur.data.ParserError` when an item cannot be decoded (a head where none may
    be among them). Both are parse errors; a :class:`~esiur.data.ParserLimitError` is an inline
    value above a limit."""
    lim = _limits(types, limits)
    decoded_before = well_known_records_decoded()
    items = _list_items(data, offset, lim)
    if len(items) < target_count + 2:
        raise CallValueError(LeaseErrors.call_items(len(items), target_count + 2))

    # The ids first: they are paired with the heads as the heads are read.
    ids = _read_leases_item(items[target_count + 1], items[target_count], sender_parity, lim)
    counter = _HeadCounter(ids, sender_parity)

    deadline = None
    if len(items) > target_count + 2:
        deadline = _read_deadline_item(items[target_count + 2], lim)
    if deadline is not None and on_deadline is not None:
        on_deadline(deadline)

    target: list[Any] = []
    for i in range(target_count):
        current = items[i]
        if current.identifier == Id.TYPE_CONTINUATION and i > 0:
            _inherit(current, items[i - 1])
        target.append(_parse_tdu(current, 1, lim))

    form, arguments = _read_arguments(items[target_count], counter, lim)
    counter.check()
    return CallRequestRead(
        target,
        form,
        arguments,
        counter.leases,
        deadline,
        well_known_records_decoded() != decoded_before,
    )


def read_leased_reply(
    data: bytes | memoryview,
    offset: int,
    *,
    sender_parity: int,
    types: TypeRegistry | None = None,
    **limits: int,
) -> LeasedReplyRead:
    """Read the value of a ``Leased`` reply ("Reply: Leased"): the list ``[Value, Leases]`` at
    ``offset``, items after ``Leases`` ignored. The value may be a head, or a record or tuple
    with heads as fields or elements; it has at least one.

    Raises :class:`CallValueError` when a rule of the value or of ``Leases`` is broken, and
    another :class:`~esiur.data.ParserError` when the value cannot be decoded."""
    lim = _limits(types, limits)
    decoded_before = well_known_records_decoded()
    items = _list_items(data, offset, lim)
    if len(items) < 2:
        raise CallValueError(LeaseErrors.call_items(len(items), 2))
    ids = _read_leases_item(items[1], items[0], sender_parity, lim)
    counter = _HeadCounter(ids, sender_parity)
    value = _parse_leased_item(items[0], None, 1, lim, counter.reader(None))
    if counter.count == 0:
        raise CallValueError(LeaseErrors.NO_HEAD)
    counter.check()
    return LeasedReplyRead(
        value, counter.leases, well_known_records_decoded() != decoded_before
    )


# ---- composing --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ComposedLeases:
    """A composed call request or ``Leased`` reply, and the lease ids of its heads."""

    #: The value of the message: the bytes after its header and callback id.
    value: bytes
    #: ``Leases``: the id of every head, in the order of the heads in ``value``. Empty without
    #: heads.
    leases: tuple[int, ...]


def _check_composed_ids(leases: Sequence[int], sender_parity: int | None) -> None:
    if sender_parity is None:
        return
    own: set[int] = set()
    for lease_id in leases:
        if parity_of(lease_id) != sender_parity:
            continue
        if lease_id in own:
            raise ValueError(LeaseErrors.lease_repeated(lease_id))
        own.add(lease_id)


def _leases_item(leases: Sequence[int]) -> _Tdu:
    """``Leases``: ``Null`` without heads, never an empty list."""
    return _compose_tdu(TypedList(t.u32, list(leases)) if leases else None, 1)


def _ensure_remote_packet(value: bytes, maximum_packet_size: int) -> None:
    if maximum_packet_size > 0:
        size = ParsedTdu.measure(value, 0, len(value), 0).payload_length
        if size > maximum_packet_size:
            raise RemoteParserLimitError(
                f"Composed packet payload of {size} bytes exceeds the peer's advertised "
                f"{maximum_packet_size}-byte limit."
            )


def _compose_arguments(args: Sequence[Any] | Mapping[int, Any]) -> _Tdu:
    """The ``Arguments`` of a call, its heads where they may be. Run inside the lease scope."""
    if isinstance(args, Mapping):
        # TypedMap<UInt8, Dynamic>, as TypedMap(t.u8, t.dynamic, ...) composes it, the values
        # being where a head may be.
        keys: list[_Tdu] = []
        values: list[_Tdu] = []
        for key, value in args.items():
            if isinstance(key, bool) or not isinstance(key, int) or not 0 <= key <= 0xFF:
                raise ValueError(f"An argument index is 0 to 255; {key!r} is not one.")
            keys.append(_make(Id.UINT8, bytes([key])))
            values.append(_compose_tdu(value, 1))
        payload = _compose_block(_join(keys, t.u8)) + _compose_block(_join(values, t.dynamic))
        return _make(Id.TYPED, payload, TruComposite(TruIdentifier.TYPED_MAP, (t.u8, t.dynamic)))
    if isinstance(args, (str, bytes)) or not isinstance(args, Sequence):
        raise TypeError(
            "The arguments of a call are a sequence, or a mapping of argument index to value."
        )
    return _make(Id.LIST, _join([_compose_tdu(arg, 1) for arg in args], None))


def _compose_block(content: bytes) -> bytes:
    return _make(Id.TYPE_OF_TARGET, content).composed


def compose_call_request(
    target: Sequence[Any],
    args: Sequence[Any] | Mapping[int, Any],
    *,
    types: TypeRegistry | None = None,
    resources: Any = None,
    sender_parity: int | None = None,
    maximum_allocation_size: int = 0,
    maximum_packet_size: int = 0,
    deadline: int | None = None,
) -> ComposedLeases:
    """Compose the value of a call request ("Call requests"): ``[target..., Arguments,
    Leases]``, and last ``Deadline``, in milliseconds, for a call that has one. ``args`` is a sequence (the positional ``List``) or a mapping of argument index to
    value (the indexed ``TypedMap<UInt8, Dynamic>``, never the dynamic ``Map``). An argument may
    be a :class:`LeaseRef`, and so may a field of a record or an element of a
    :class:`~esiur.data.TypedTuple` that is an argument; it is written as its head, in the
    complete typed form, and its id goes into ``Leases`` in byte order. ``Leases`` is ``Null``
    when there is no head.

    ``target`` is the items before ``Arguments``, e.g. ``[UInt32(resource_id), UInt16(index)]``.
    ``resources`` is the resource composer :func:`~esiur.data.compose` takes; the peer's
    ``maximum_allocation_size`` and ``maximum_packet_size`` bound what is inline (0 is no
    limit), and with ``sender_parity`` an id of the sender named twice is refused here.

    Raises ``ValueError`` for a ``LeaseRef`` deeper than a field or element of an argument, for
    an id of ``sender_parity`` named twice, or for a ``deadline`` out of range; ``TypeError`` for a
    :class:`~esiur.data.TensorHead` that is no lease; and
    :class:`~esiur.data.guard.RemoteParserLimitError` when the peer's limits refuse what is
    inline."""
    if deadline is not None and not is_call_deadline(deadline):
        raise ValueError(LeaseErrors.DEADLINE)
    with _composing(types, resources, maximum_allocation_size):
        items = [_compose_tdu(item, 1) for item in target]
        with _leased_scope() as leases:
            arguments = _compose_arguments(args)
        _check_composed_ids(leases, sender_parity)
        items += [arguments, _leases_item(leases)]
        if deadline is not None:
            items.append(_compose_tdu(UInt32(deadline), 1))
        value = _make(Id.LIST, _join(items, None)).composed
    _ensure_remote_packet(value, maximum_packet_size)
    return ComposedLeases(value, tuple(leases))


def compose_leased_reply(
    result: Any,
    *,
    types: TypeRegistry | None = None,
    resources: Any = None,
    sender_parity: int | None = None,
    maximum_allocation_size: int = 0,
    maximum_packet_size: int = 0,
) -> ComposedLeases:
    """Compose the value of a ``Leased`` reply ("Reply: Leased"): ``[Value, Leases]``. The result
    may be a :class:`LeaseRef`, or a record or :class:`~esiur.data.TypedTuple` with ``LeaseRef``
    fields or elements, and holds at least one.

    Raises ``ValueError`` when the result holds no lease (it is sent as ``Completed``), or holds
    one where a head may not be."""
    with _composing(types, resources, maximum_allocation_size):
        with _leased_scope() as leases:
            tdu = _compose_tdu(result, 1)
        if not leases:
            raise ValueError(LeaseErrors.NO_HEAD)
        _check_composed_ids(leases, sender_parity)
        value = _make(Id.LIST, _join([tdu, _leases_item(leases)], None)).composed
    _ensure_remote_packet(value, maximum_packet_size)
    return ComposedLeases(value, tuple(leases))


# ---- which tensors are leased -----------------------------------------------------------------


def choose_leases(
    byte_lengths: Sequence[int],
    *,
    maximum_allocation_size: int,
    maximum_packet_size: int,
    inline_tensor_limit: int,
    already_inline: int = 0,
) -> list[bool]:
    """Which of a message's tensors are leased ("Sender: head or inline", rules 1 to 3; the rule
    of docs/tensor-large.md, "Node: head or inline", applied to a message): one above the peer's
    ``maximum_allocation_size`` or above the ``inline_tensor_limit``; then, while the tensors
    left inline pass half of the peer's ``maximum_packet_size``, the largest, the earlier first
    among equals. A tensor without elements (0 bytes) is never leased. A limit of 0 is no limit;
    ``already_inline`` counts the bytes of tensor elements the message holds inline besides
    these tensors.

    ``byte_lengths`` are the bytes of the elements of each tensor, in byte order; the result
    says, for each, whether it is leased."""
    leased = [False] * len(byte_lengths)
    inline: list[tuple[int, int]] = []
    total = already_inline
    for index, size in enumerate(byte_lengths):
        if not size > 0:
            continue
        if (maximum_allocation_size > 0 and size > maximum_allocation_size) or (
            inline_tensor_limit > 0 and size > inline_tensor_limit
        ):
            leased[index] = True
            continue
        inline.append((index, size))
        total += size

    half = maximum_packet_size // 2
    if not inline or maximum_packet_size <= 0 or total <= half:
        return leased
    # Largest first; among equals the earlier, as a stable sort leaves them.
    for index, size in sorted(inline, key=lambda entry: -entry[1]):
        leased[index] = True
        total -= size
        if total <= half:
            break
    return leased


class LeasePlan(NamedTuple):
    """What :func:`plan_leases` decides for the values of a message."""

    #: For each value, whether it is leased.
    leased: list[bool]
    #: Whether the message cannot be sent: offsets of ragged values that no packet carries
    #: (rule 6 of docs/tensor-ragged.md, "Leases").
    refused: bool


def plan_leases(
    byte_lengths: Sequence[int],
    offset_bytes: Sequence[int] | None,
    *,
    maximum_allocation_size: int,
    maximum_packet_size: int,
    inline_tensor_limit: int,
    already_inline: int = 0,
) -> LeasePlan:
    """:func:`choose_leases` for a message that may hold ragged values
    (docs/tensor-ragged.md, "Leases"). ``offset_bytes`` gives the bytes of each value's
    offsets (0 for a tensor; ``None`` when every value is a tensor), which travel inline with
    its head when it is leased.

    Rules 1 to 3 count the elements and the offsets of a value together; a value without
    elements is never leased and its offsets count as inline. When rule 2 leases a value, its
    offsets stay in the message. Rule 6: the message is refused when the offsets of one value
    pass the peer's ``maximum_allocation_size`` or half its ``maximum_packet_size``, or when,
    every value with elements leased, the offsets still pass half the packet limit.
    ``already_inline`` takes part in rule 2 as in :func:`choose_leases`, not in rule 6."""
    allocation = maximum_allocation_size
    packet = maximum_packet_size
    half = packet // 2
    leased = [False] * len(byte_lengths)

    def offsets_of(index: int) -> int:
        return offset_bytes[index] if offset_bytes is not None else 0

    # Rule 6, its first half: offsets that no packet carries.
    offsets_total = 0
    for index in range(len(byte_lengths)):
        offsets = offsets_of(index)
        offsets_total += offsets
        if (allocation > 0 and offsets > allocation) or (packet > 0 and offsets > half):
            return LeasePlan(leased, True)

    inline: list[tuple[int, int]] = []
    total = already_inline
    for index, elements in enumerate(byte_lengths):
        offsets = offsets_of(index)
        if not elements > 0:
            total += offsets
            continue
        size = elements + offsets
        if (allocation > 0 and size > allocation) or (
            inline_tensor_limit > 0 and size > inline_tensor_limit
        ):
            leased[index] = True
            total += offsets
            continue
        inline.append((index, size))
        total += size

    if packet <= 0 or total <= half:
        return LeasePlan(leased, False)
    # Largest first; among equals the earlier, as a stable sort leaves them.
    for index, size in sorted(inline, key=lambda entry: -entry[1]):
        leased[index] = True
        total -= size - offsets_of(index)
        if total <= half:
            return LeasePlan(leased, False)
    # Rule 6, its second half: everything with elements is leased and the offsets still pass
    # half the packet.
    return LeasePlan(leased, offsets_total > half)


# ---- region reads: GetPropertyRegion and GetLeaseRegion ---------------------------------------


def region_request_tail(offset: Sequence[int], size: Sequence[int]) -> list[TypedList]:
    """``Offset`` and ``Size``, the tail ``GetPropertyRegion`` and ``GetLeaseRegion`` share
    ("Room for F, Q2 and I"): a ``TypedList<UInt32>`` each, ``Size`` written as a continuation
    of ``Offset`` by the list it is in."""
    return [TypedList(t.u32, list(offset)), TypedList(t.u32, list(size))]


def read_region_offset(value: Any) -> tuple[int, ...] | None:
    """The offset (or size) of a region as the receiver uses it, or ``None`` when it is not a
    list of numbers an index can hold."""
    if not isinstance(value, list | tuple):
        return None
    offset: list[int] = []
    for item in value:
        start = getattr(item, "value", item)
        if isinstance(start, bool) or not isinstance(start, int):
            return None
        if not 0 <= start <= _MAXIMUM_INDEX:
            return None
        offset.append(start)
    return tuple(offset)


class LeaseRegionRequest(NamedTuple):
    """The value of ``GetLeaseRegion`` ("Request: GetLeaseRegion")."""

    lease_id: int
    offset: tuple[int, ...]
    size: tuple[int, ...]


def _is_uint32(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _MAXIMUM_UINT32


def _check_lease_id(lease_id: int) -> None:
    if not _is_uint32(lease_id):
        raise ValueError(f"A lease id is a UInt32; {lease_id!r} is not one.")


def compose_lease_region_request(
    lease_id: int, offset: Sequence[int], size: Sequence[int]
) -> bytes:
    """Compose the value of ``GetLeaseRegion``: ``[LeaseId, Offset, Size]``, ``LeaseId``
    unsigned in the fewest bytes."""
    _check_lease_id(lease_id)
    return compose([UInt32(lease_id), *region_request_tail(offset, size)])


def read_lease_region_request(
    data: bytes | memoryview, offset: int = 0, **limits: int
) -> LeaseRegionRequest:
    """Read the value of ``GetLeaseRegion``. The id is not checked against anything here: an
    id the receiver holds no lease under, 0 included, is answered ``LeaseNotFound`` by the
    connection.

    Raises :class:`CallValueError` when an item is missing or not of its type (a
    ``ParseError``)."""
    value = parse(data, offset, types=None, **limits)
    if not isinstance(value, list) or len(value) < 3:
        raise CallValueError("GetLeaseRegion has three items: LeaseId, Offset and Size.")
    lease_id = value[0]
    if not _is_uint32(lease_id):
        raise CallValueError("The LeaseId of GetLeaseRegion is an unsigned integer.")
    region_offset = read_region_offset(value[1])
    region_size = read_region_offset(value[2])
    if region_offset is None or region_size is None:
        raise CallValueError("The Offset and Size of GetLeaseRegion are lists of indexes.")
    return LeaseRegionRequest(lease_id, region_offset, region_size)


class RegionReply(NamedTuple):
    """The reply of a region read: the age and the region."""

    age: int
    value: Tensor


def compose_region_reply(age: int, region: Any, *, maximum_allocation_size: int = 0) -> bytes:
    """Compose the reply of a region read, ``GetPropertyRegion`` or ``GetLeaseRegion``:
    ``[Age, Value]``, ``Age`` 0 for a lease, which has one revision."""
    return compose([UInt64(age), region], maximum_allocation_size=maximum_allocation_size)


def read_region_reply(value: Any) -> RegionReply:
    """Read the decoded reply of a region read. A head as the ``Value`` never gets here: the
    general parser refuses it ("Room for F, Q2 and I").

    Raises :class:`CallValueError` when it is not ``[Age, Tensor]``; a ragged value as the
    ``Value`` with ``The value of a region is a tensor, not Ragged<Int32>[2,~].``
    (docs/tensor-ragged.md, "Heads")."""
    if isinstance(value, list) and len(value) >= 2 and isinstance(value[1], RaggedTensor):
        raise CallValueError(ragged_region_value_message(value[1]))
    region = as_tensor(value[1]) if isinstance(value, list) and len(value) >= 2 else None
    if region is None:
        raise CallValueError("The reply to a region read carried no tensor.")
    age = value[0]
    if isinstance(age, bool) or not isinstance(age, int) or age < 0:
        raise CallValueError("The age of a region read is an unsigned integer.")
    return RegionReply(age, region)


# ---- LeaseEnded -------------------------------------------------------------------------------


class LeaseEndedValue(NamedTuple):
    """The value of ``LeaseEnded`` ("Notification: LeaseEnded")."""

    #: The ids that end.
    leases: tuple[int, ...]
    #: The exception code, kept as its number when this library does not know it; ``None`` for
    #: a release or a give-up.
    code: int | None


def compose_lease_ended(leases: Sequence[int], code: int | None) -> bytes:
    """Compose the value of ``LeaseEnded``: ``[Leases, Code]``, ``Code`` unsigned in the fewest
    bytes or ``Null``."""
    if code is not None and (
        isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 0xFFFF
    ):
        raise ValueError(f"An exception code is a UInt16; {code!r} is not one.")
    for lease_id in leases:
        _check_lease_id(lease_id)
    return compose([TypedList(t.u32, list(leases)), None if code is None else UInt16(code)])


def read_lease_ended(data: bytes | memoryview, offset: int = 0, **limits: int) -> LeaseEndedValue:
    """Read the value of ``LeaseEnded``. An id the receiver does not know is the connection's to
    ignore; a code it does not know is kept as its number.

    Raises :class:`CallValueError` when an item is missing or not of its type (the notification
    is dropped)."""
    lim = _limits(None, limits)
    tdu = ParsedTdu.parse(data, offset, len(data), lim.payload, lim.metadata_depth)
    if not tdu.valid:
        raise ParserError("Incomplete value.")
    if tdu.tdu_class != TduClass.DYNAMIC or tdu.identifier != Id.LIST:
        raise CallValueError("LeaseEnded is a list: Leases and Code.")
    ends = tdu.payload_offset + tdu.payload_length
    if tdu.payload_offset >= ends:
        raise CallValueError("The Leases of LeaseEnded is a TypedList<UInt32>.")
    first = _parse_child(tdu.data, tdu.payload_offset, ends, lim)
    if not _is_uint32_list(first):
        raise CallValueError("The Leases of LeaseEnded is a TypedList<UInt32>.")
    leases = tuple(int(lease_id) for lease_id in _parse_tdu(first, 1, lim))

    at = tdu.payload_offset + first.total_length
    if at >= ends:
        raise CallValueError("LeaseEnded has two items: Leases and Code.")
    code = _parse_tdu(_parse_child(tdu.data, at, ends, lim), 1, lim)
    if code is None:
        return LeaseEndedValue(leases, None)
    if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 0xFFFF:
        raise CallValueError("The Code of LeaseEnded is a UInt16 or null.")
    return LeaseEndedValue(leases, code)


__all__ = [
    "NOWHERE",
    "CallRequestRead",
    "CallValueError",
    "ComposedLeases",
    "LeaseEndedValue",
    "LeaseErrors",
    "LeaseParity",
    "LeasePlan",
    "LeasePosition",
    "LeaseRef",
    "LeaseRegionRequest",
    "LeasedReplyRead",
    "RegionReply",
    "call_target_count",
    "choose_leases",
    "compose_call_request",
    "compose_lease_ended",
    "compose_lease_region_request",
    "compose_leased_reply",
    "compose_region_reply",
    "is_leased_answerable",
    "lease_parity",
    "parity_of",
    "plan_leases",
    "read_call_request",
    "read_lease_ended",
    "read_lease_region_request",
    "read_leased_reply",
    "read_region_offset",
    "read_region_reply",
    "region_request_tail",
]
