"""What the record parser notes about the fields of a well-known record
(docs/tensor-quantized.md, rule 0 of "Validation").

Rule 0 goes by wire type: an integer field of a well-known record passes only when it was sent as
an integer type, and a list of integers only as a typed list of one. A decoded value does not
always say how it was sent: a ``Char8`` decodes to an ``int``, and a plain ``List`` of two
``UInt8`` to the same ``list`` as a ``TypedList<UInt32>``. So the parser notes, per record, each
such field that arrived as something else, with the value it decoded to and the bytes it arrived
in. The parser itself refuses nothing: ``validate`` of the record reads the note, and the record
composer writes a noted field again with the bytes it arrived in, so a relay passes on what the
node that binds the record has to judge.

A note holds while the field still holds the very value it was decoded to. A field set in code
since, and every field of a record built in code, has none and is judged by value.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

from .tdu import TduIdentifier
from .tru import Tru, TruComposite, TruIdentifier, TruPrimitive

#: The TDUs an integer travels in: ``Int8`` to ``UInt64``, ``Int128`` and ``UInt128``.
_INTEGER_TDUS = frozenset(
    {
        TduIdentifier.UINT8,
        TduIdentifier.INT8,
        TduIdentifier.UINT16,
        TduIdentifier.INT16,
        TduIdentifier.UINT32,
        TduIdentifier.INT32,
        TduIdentifier.UINT64,
        TduIdentifier.INT64,
        TduIdentifier.UINT128,
        TduIdentifier.INT128,
    }
)

_INTEGER_TRUS = frozenset(
    {
        TruIdentifier.UINT8,
        TruIdentifier.INT8,
        TruIdentifier.UINT16,
        TruIdentifier.INT16,
        TruIdentifier.UINT32,
        TruIdentifier.INT32,
        TruIdentifier.UINT64,
        TruIdentifier.INT64,
        TruIdentifier.UINT128,
        TruIdentifier.INT128,
    }
)


@dataclass(frozen=True, slots=True)
class WireFieldNote:
    """What the record parser noted for a field that did not arrive as an integer."""

    #: The value the field decoded to.
    value: Any
    #: The field's TDU as it arrived, or ``None`` when it was written in a short form
    #: (``TypeContinuation``), which cannot be written again on its own.
    data: bytes | None


_NOTES: weakref.WeakKeyDictionary[Any, dict[str, WireFieldNote]] = weakref.WeakKeyDictionary()


def _is_integer(tru: Tru | None) -> bool:
    return isinstance(tru, TruPrimitive) and tru.identifier in _INTEGER_TRUS


def _is_integer_list(tru: Tru | None) -> bool:
    return (
        isinstance(tru, TruComposite)
        and tru.identifier == TruIdentifier.TYPED_LIST
        and len(tru.sub_types) == 1
        and _is_integer(tru.sub_types[0])
    )


def arrived_outside_integer_declaration(
    declared: Tru | None, identifier: int, metadata: Tru | None
) -> bool:
    """Whether a field of a well-known record declared as ``declared`` arrived as something its
    declaration does not allow under rule 0: an integer field as anything but an integer TDU
    (``Int8`` to ``UInt64``, ``Int128``, ``UInt128``), a list of integers as anything but a typed
    list of an integer type. ``Null`` is not judged here: the value says it. A field declared as
    anything else is never noted.

    ``identifier`` is the TDU identifier of the field after a short form took its type, and
    ``metadata`` the type of a ``Typed`` TDU."""
    if identifier == TduIdentifier.NULL:
        return False
    if _is_integer(declared):
        return identifier not in _INTEGER_TDUS
    if _is_integer_list(declared):
        return not (identifier == TduIdentifier.TYPED and _is_integer_list(metadata))
    return False


def note_wire_field(record: Any, name: str, note: WireFieldNote) -> None:
    """Note a field of a decoded well-known record that did not arrive as an integer. A record
    that cannot be referenced weakly is not noted, and is judged by value."""
    try:
        notes = _NOTES.get(record)
        if notes is None:
            notes = _NOTES[record] = {}
    except TypeError:
        return
    notes[name] = note


def copy_wire_notes(record: Any, copy: Any) -> None:
    """Give ``copy`` the notes of ``record``: for the copy the library makes of a record to write
    it with heads in place of its leased tensors. A note still holds only while the field of the
    copy holds the decoded value."""
    try:
        notes = _NOTES.get(record)
        if notes:
            _NOTES[copy] = dict(notes)
    except TypeError:
        return


def wire_field_note(record: Any, name: str) -> WireFieldNote | None:
    """The note of a field of a decoded well-known record, while the field still holds the value
    it was decoded to; ``None`` for a field that arrived as an integer, that was set in code
    since, or of a record built in code."""
    try:
        notes = _NOTES.get(record)
    except TypeError:
        return None
    note = notes.get(name) if notes else None
    if note is None or getattr(record, name, None) is not note.value:
        return None
    return note


__all__ = [
    "WireFieldNote",
    "arrived_outside_integer_declaration",
    "copy_wire_notes",
    "note_wire_field",
    "wire_field_note",
]
