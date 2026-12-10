"""What a connection does for a peer that asks for the resources a warehouse hosts (the server
side of esiur-ts ``EpConnection``: ``epRequestAttachResource`` and its siblings).

A :class:`HostedSession` belongs to one connection. It answers the peer's requests (attach,
invoke, set, subscribe, TypeDefs ...), and keeps the peer informed of the changes of every
resource it attached to.

A tensor that does not fit the limits the peer advertised is sent as a head, the tensor
without its elements, in an attach reply and in a property notification; the peer reads the
elements with ``GetPropertyRegion``, and writes a part of a tensor with ``SetPropertyRegion``.

Not ported yet, and answered ``NOT_IMPLEMENTED``: reattach, TypeDef synchronization, queries,
creating, deleting and moving resources, streaming calls and journal queries.

A denied request is answered as docs/protocol-compatibility.md lists: an attach with the
Management error ``ATTACH_DENIED``, a call with the Management error ``INVOKE_DENIED``, and a
write of a property or of a part of it with the Exception ``SET_PROPERTY_DENIED``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import inspect
import logging
from collections.abc import Awaitable, Callable, Coroutine
from typing import TYPE_CHECKING, Any

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    ParsedTdu,
    ParserError,
    ParserLimitError,
    ResourceId,
    TensorDeclarationError,
    TensorHead,
    TensorRegion,
    TypedList,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    as_tensor,
    compose,
    t,
)
from esiur.data.guard import RemoteParserLimitError
from esiur.data.lease_ref import LeaseRef
from esiur.data.leases import (
    CallRequestRead,
    LeaseErrors,
    call_target_count,
    compose_leased_reply,
    plan_leases,
    read_call_request,
)
from esiur.data.quantized import (
    QuantizedTensorError,
    validate_quantized_arguments,
    validate_quantized_deep,
    validate_quantized_value,
)
from esiur.data.ragged import (
    RaggedTensor,
    decoded_value,
    ragged_region_value_message,
    region_target,
)
from esiur.data.tensor import describe_tensor_mismatch, region_fits
from esiur.data.tensor_head import describe_head_mismatch, tensor_byte_length
from esiur.data.tru import is_well_known_id
from esiur.data.wellknown import well_known_info, well_known_records_decoded
from esiur.resource import (
    EventOccurred,
    Function,
    Property,
    PropertyModified,
    Resource,
    Warehouse,
)
from esiur.security.permissions import ActionType

from .call_deadline import ServedDeadline
from .call_leases import declared_at, lease_positions, place_of_head, replace_lease_refs
from .invocation import _CURRENT_CALL, InvocationContext
from .leases import _MAXIMUM_LOADED_BYTES, LeaseAdmission, TensorLease, _current_task
from .packets import (
    EpAuthPacketHeader,
    EpPacket,
    EpPacketNotification,
    EpPacketReply,
    EpPacketRequest,
)

if TYPE_CHECKING:
    from .connection import EpConnection

logger = logging.getLogger("esiur.net")

Handler = Callable[[int, ParsedTdu | None], Awaitable[None]]
CallHandler = Callable[[int, ParsedTdu | None, ServedDeadline], Awaitable[None]]


class _Refusal(Exception):
    """A request the peer is answered with an error for."""

    def __init__(
        self, kind: ErrorType, code: ExceptionCode, message: str = ""
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.code = code
        self.message = message


def _refuse(code: ExceptionCode, message: str = "") -> _Refusal:
    return _Refusal(ErrorType.MANAGEMENT, code, message)


class _ServedCall:
    """A call this node serves (docs/tensor-arguments.md, "Node"): the lease session it arrived
    on, and what ends with it."""

    __slots__ = (
        "_admission",
        "_ended",
        "_handles",
        "_leases",
        "_release_named",
        "deadline",
        "session",
    )

    def __init__(
        self,
        session: object,
        leases: Any,
        release_named: Callable[[], None],
        deadline: ServedDeadline,
    ) -> None:
        #: The lease session the call arrived on: a call whose session ended is not answered,
        #: and its result is not leased.
        self.session = session
        #: The deadline of the call, which answers it when it passes.
        self.deadline = deadline
        self._leases = leases
        self._release_named = release_named
        self._handles: list[TensorLease] = []
        self._admission: LeaseAdmission | None = None
        self._ended = False

    def end(self) -> None:
        """Ends the argument handles and the admission of the call, after its ending reply."""
        if self._ended:
            return
        self._ended = True
        self._leases.end_handles(self._handles)
        if self._admission is not None:
            self._admission.release()
        self._release_named()


class HostedSession:
    """The server half of one :class:`~esiur.net.EpConnection`."""

    def __init__(self, connection: EpConnection, warehouse: Warehouse) -> None:
        self.connection = connection
        self.warehouse = warehouse
        #: Attached instance id -> stops the notifications for the peer.
        self._attached: dict[int, Callable[[], None]] = {}
        #: Instance id -> indexes of the events the peer subscribed to.
        self._events: dict[int, set[int]] = {}
        #: Instance id -> indexes of the properties that are unfit on this connection: a whole
        #: value the peer's limits refuse was not sent, so its copy is behind and no region may
        #: reach it until the next whole value is (docs/tensor-type.md, "Slow subscribers").
        self._unfit: dict[int, set[int]] = {}
        self._attaching: set[int] = set()
        self._handlers: dict[int, Handler] = {
            EpPacketRequest.ATTACH_RESOURCE: self._attach,
            EpPacketRequest.DETACH_RESOURCE: self._detach,
            EpPacketRequest.GET_RESOURCE_ID_BY_LINK: self._resource_id_by_link,
            EpPacketRequest.TYPEDEF_BY_ID: self._typedef_by_id,
            EpPacketRequest.TYPEDEF_BY_RESOURCE_ID: self._typedef_by_resource_id,
            EpPacketRequest.SET_PROPERTY: self._set_property,
            EpPacketRequest.SET_PROPERTY_REGION: self._set_property_region,
            EpPacketRequest.GET_PROPERTY_REGION: self._get_property_region,
            EpPacketRequest.SUBSCRIBE: self._subscribe,
            EpPacketRequest.UNSUBSCRIBE: self._unsubscribe,
            EpPacketRequest.TERMINATE_EXECUTION: self._terminate_execution,
        }
        #: The calls this node serves that are in progress, by callback id: from when their
        #: request is read until they are answered, or ended by their deadline or a cancel. What
        #: a ``TerminateExecution`` cancels (docs/call-deadline.md, "Cancel").
        self._served_calls: dict[int, ServedDeadline] = {}
        #: The requests that run a function, which may carry a deadline.
        self._call_handlers: dict[int, CallHandler] = {
            EpPacketRequest.INVOKE_FUNCTION: self._invoke,
            EpPacketRequest.STATIC_CALL: self._static_call,
        }

    # ---- entry points ---------------------------------------------------------------------

    def serve(
        self, action: int, callback_id: int, tdu: ParsedTdu | None
    ) -> Coroutine[Any, Any, None] | None:
        """What answers a request, to be spawned; ``None`` for one a warehouse does not answer.
        Called as the request is read off the connection, which starts the clock of a call's
        deadline (docs/call-deadline.md, "Node")."""
        call = self._call_handlers.get(action)
        if call is not None:
            session = self.connection.leases.session_token
            served = self._served_calls

            def done() -> None:
                if served.get(callback_id) is deadline:
                    del served[callback_id]

            # The call is in progress, and can be cancelled, until it is answered or ends.
            deadline = ServedDeadline(
                lambda _, ending: self._answer_ending(session, callback_id, ending), done
            )
            served[callback_id] = deadline
            return self._run_call(call, callback_id, tdu, deadline, session)
        handler = self._handlers.get(action)
        return None if handler is None else self._run(handler, callback_id, tdu)

    async def _run(self, handler: Handler, callback_id: int, tdu: ParsedTdu | None) -> None:
        """Run a handler and turn whatever goes wrong into the error reply it deserves."""
        session = self.connection.leases.session_token
        try:
            await handler(callback_id, tdu)
        except asyncio.CancelledError:
            if not self.connection.leases.is_session(session):
                raise  # the connection closed
            self._answer_cancelled(callback_id, "The request was cancelled.")
        except Exception as error:
            self._answer_failure(handler, callback_id, error)

    async def _run_call(
        self,
        handler: CallHandler,
        callback_id: int,
        tdu: ParsedTdu | None,
        deadline: ServedDeadline,
        session: object,
    ) -> None:
        """:meth:`_run` for a call, whose deadline or ``TerminateExecution`` cancels it: what
        it waits for, or the function it runs."""
        is_session = self.connection.leases.is_session
        task = asyncio.current_task()

        def stop() -> None:
            # A connection that closed has cancelled it. A call that finds its own deadline
            # passed, or that was cancelled before it started, returns by itself.
            if task is not None and task is not _current_task() and is_session(session):
                task.cancel()

        deadline.when_passed(stop)
        # What current_call() gives the function, and what it awaits in this task.
        token = _CURRENT_CALL.set(InvocationContext(self.connection, deadline))
        try:
            await handler(callback_id, tdu, deadline)
        except asyncio.CancelledError:
            # By the close of the connection; by the deadline or a cancel, which answered the
            # call; or by something else, such as work the function shared with a call that was
            # cancelled, and then the call is answered here, with a deadline or without.
            if not is_session(session):
                raise
            if not deadline.check():
                self._answer_cancelled(callback_id, "The function was cancelled.")
        except Exception as error:
            if not deadline.check():
                self._answer_failure(handler, callback_id, error)
        finally:
            deadline.clear()
            _CURRENT_CALL.reset(token)

    def _answer_ending(self, session: object, callback_id: int, error: AsyncException) -> None:
        """Answer a call its deadline or a cancel ended."""
        connection = self.connection
        if not connection.leases.is_session(session):
            return
        try:
            connection.send_error(error.type, callback_id, error.code, error.message)
        except Exception:
            logger.debug("EP could not answer a call", exc_info=True)

    def _answer_cancelled(self, callback_id: int, message: str) -> None:
        self.connection.send_error(
            ErrorType.EXCEPTION,
            callback_id,
            ExceptionCode.RUNTIME_EXCEPTION,
            f"CancelledError: {message}",
        )

    def _answer_failure(
        self, handler: Callable[..., Any], callback_id: int, error: Exception
    ) -> None:
        # Not raised again to be told apart: this frame, in its traceback, would hold it, and
        # the cycle would keep the arguments of the call until a garbage collection.
        if isinstance(error, _Refusal):
            self.connection.send_error(error.kind, callback_id, error.code, error.message)
        elif isinstance(error, AsyncException):
            self.connection.send_error(error.type, callback_id, error.code, error.message)
        elif isinstance(error, TensorDeclarationError):
            # A tensor the member's declaration does not accept: the message names the member.
            self.connection.send_error(
                ErrorType.EXCEPTION, callback_id, ExceptionCode.RUNTIME_EXCEPTION, str(error)
            )
        elif isinstance(error, ParserLimitError):
            # A value above this side's limits (an inline argument above the allocation limit,
            # for one), not one that cannot be decoded (docs/tensor-arguments.md, "Exception
            # codes").
            self.connection.send_error(
                ErrorType.MANAGEMENT, callback_id, ExceptionCode.PARSER_LIMIT_EXCEEDED, str(error)
            )
        elif isinstance(error, ParserError | NotImplementedError):
            self.connection.send_error(
                ErrorType.MANAGEMENT, callback_id, ExceptionCode.PARSE_ERROR, str(error)
            )
        else:
            logger.error("EP request %s failed", handler.__name__, exc_info=error)
            self.connection.send_error(
                ErrorType.EXCEPTION,
                callback_id,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"{type(error).__name__}: {error}",
            )

    def answered(self, callback_id: int) -> None:
        """An error was sent for ``callback_id``: a call of that id is answered, and can no
        longer be cancelled."""
        served = self._served_calls.get(callback_id)
        if served is not None:
            served.clear()

    def close(self) -> None:
        """The connection ended: stop watching every resource."""
        stops, self._attached = list(self._attached.values()), {}
        # The calls of the closed session end as a close ends them (docs/call-deadline.md, "A
        # closed connection"); a TerminateExecution of the next session does not reach them.
        self._served_calls.clear()
        self._events.clear()
        self._unfit.clear()
        for stop in stops:
            stop()

    # ---- helpers --------------------------------------------------------------------------

    def _values(self, tdu: ParsedTdu | None, minimum: int) -> list[Any]:
        if tdu is None:
            raise _refuse(ExceptionCode.PARSE_ERROR, "The request carries no value.")
        value = self.connection.decode(tdu)
        if minimum == 1 and not isinstance(value, list):
            return [value]
        if not isinstance(value, list) or len(value) < minimum:
            raise _refuse(ExceptionCode.PARSE_ERROR, f"The request needs {minimum} values.")
        return value

    @staticmethod
    def _integer(value: Any, what: str = "value") -> int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise _refuse(ExceptionCode.PARSE_ERROR, f"The {what} must be an integer.")

    def _resource(self, instance_id: Any) -> Resource:
        resource = self.warehouse.get_by_id(self._integer(instance_id, "resource id"))
        if resource is None or resource.instance is None:
            raise _refuse(ExceptionCode.RESOURCE_NOT_FOUND)
        return resource

    def _permit(
        self,
        resource: Resource | None,
        action: ActionType,
        member: Any,
        code: ExceptionCode,
        kind: ErrorType = ErrorType.MANAGEMENT,
    ) -> None:
        verdict = self.warehouse.evaluate(
            resource, getattr(self.connection, "session", None), action, member, self.connection
        )
        if not verdict.allowed:
            raise _Refusal(kind, code, verdict.reason or "")

    async def _materialize(self, value: Any) -> Any:
        """Replace the resource references of a decoded argument with the resources: the
        ones this node hosts, and proxies for the ones the peer hosts."""
        if isinstance(value, ResourceId):
            if value.local:
                resource = self.warehouse.get_by_id(value.id)
                if resource is None:
                    raise _refuse(ExceptionCode.RESOURCE_NOT_FOUND)
                return resource
            return await self.connection._resolve_resource(value.id)
        if isinstance(value, list) and _has_reference(value):
            return [await self._materialize(item) for item in value]
        if isinstance(value, tuple) and _has_reference(value):
            return tuple([await self._materialize(item) for item in value])
        if isinstance(value, dict) and _has_reference(value):
            return {key: await self._materialize(item) for key, item in value.items()}
        return value

    def _compose(self, value: Any) -> bytes:
        return self.connection.compose_value(value)

    # ---- attach and detach ----------------------------------------------------------------

    async def _attach(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        instance_id = self._integer(self._values(tdu, 1)[0], "resource id")
        if instance_id in self._attached or instance_id in self._attaching:
            raise _refuse(
                ExceptionCode.ALREADY_ATTACHED,
                f"Resource {instance_id} is already attached or being attached by this "
                "connection.",
            )
        self._attaching.add(instance_id)
        try:
            resource = self._resource(instance_id)
            self._permit(resource, ActionType.ATTACH, None, ExceptionCode.ATTACH_DENIED)
            instance = resource.instance
            assert instance is not None
            cursor = instance.cursor
            # A tensor the peer's limits refuse travels as a head, so that the resource
            # attaches whatever it holds.
            values = [instance.value_of(index) for index in range(len(instance.type.properties))]
            self._apply_heads(values)
            snapshot = b"".join(
                self._compose(part)
                for index, value in enumerate(values)
                for part in (
                    instance.age_of(index),
                    instance.modified_at(index),
                    value,
                )
            )
            self._watch(instance_id, resource)
            self.connection.send_reply(
                EpPacketReply.COMPLETED,
                callback_id,
                UInt64(instance.type.id),
                cursor.generation_bytes,
                UInt64(cursor.revision),
                instance.link or "",
                UInt8(0),  # hops
                snapshot,
            )
        finally:
            self._attaching.discard(instance_id)

    # ---- head or inline -------------------------------------------------------------------

    def _apply_heads(self, values: list[Any]) -> None:
        """Decide, for the property values of an attach reply, which tensors travel as heads:
        one that passes the peer's allocation limit or this node's inline limit, and then the
        largest ones until the tensors left inline are at most half of the peer's packet limit.

        A ragged value is sized by its content length and keeps its offsets inline as a head;
        a reply whose offsets do not fit, whatever is a head, fails to compose with
        :class:`~esiur.data.RemoteParserLimitError` (docs/tensor-ragged.md, "Properties, heads
        and loading")."""
        plan = plan_leases(
            [_element_bytes(value) for value in values],
            [_offset_bytes(value) for value in values],
            maximum_allocation_size=self.connection.remote_limit(
                EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE
            ),
            maximum_packet_size=self.connection.remote_limit(
                EpAuthPacketHeader.MAXIMUM_PACKET_SIZE
            ),
            inline_tensor_limit=self.connection.inline_tensor_limit,
        )
        if plan.refused:
            raise RemoteParserLimitError(
                "The offsets of the ragged property values pass the peer's limits, whatever "
                "travels as a head."
            )
        for index, head in enumerate(plan.leased):
            if head:
                values[index] = TensorHead.of(values[index])

    def _needs_head(self, tensor: Any, values: list[Any]) -> bool:
        """Whether the peer receives the head of the tensor of a notification and not its
        elements: they pass this node's inline limit or what the peer advertised. ``values``
        is the notification with the elements, composed only when the packet limit is close.
        A ragged value is sized by its content length, offsets and elements."""
        elements = _element_bytes(tensor)
        # A tensor or a ragged value without elements has no head, and always fits.
        if elements == 0:
            return False
        size = elements + _offset_bytes(tensor)
        inline_limit = self.connection.inline_tensor_limit
        if inline_limit > 0 and size > inline_limit:
            return True
        allocation = self.connection.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE)
        if allocation > 0 and size > allocation:
            return True
        packet = self.connection.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE)
        if packet > 0 and size + 4096 > packet:
            return len(self._compose(values)) > packet
        return False

    def _offsets_fit(self, value: RaggedTensor) -> bool:
        """Whether the offsets of a ragged value, which travel inline as a head too, fit the
        peer: at most its allocation limit and half its packet limit. Zero means no limit."""
        offsets = value.offset_bytes
        allocation = self.connection.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE)
        if allocation > 0 and offsets > allocation:
            return False
        packet = self.connection.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE)
        return not (packet > 0 and offsets > packet // 2)

    def _watch(self, instance_id: int, resource: Resource) -> None:
        instance = resource.instance
        assert instance is not None

        def property_changed(change: PropertyModified) -> None:
            region = change.region
            unfit = self._unfit.get(instance_id)
            if region is not None:
                if unfit is not None and change.index in unfit:
                    # The copy of the peer is behind: a region would not fit it. The property
                    # stays unfit until its next whole value.
                    return
                # Only the part that changed, and the age it builds on.
                values = region_values(change.base_age, region)
                heading = notification_values(
                    instance_id, change.cursor, change.recorded_at, change.index
                )
                if self._needs_head(region.value, heading + values):
                    # Too large to send: the size of the region, and no elements.
                    values[-1] = TensorHead.of(region.value)
                self._notify(
                    EpPacketNotification.PROPERTY_REGION_MODIFIED,
                    instance_id,
                    change.cursor,
                    change.recorded_at,
                    change.index,
                    *values,
                )
                return
            value = change.value
            if isinstance(value, RaggedTensor) and not self._offsets_fit(value):
                # Its offsets travel inline as a head too: the value is not sent and the
                # property is unfit (docs/tensor-ragged.md, "Properties, heads and loading")
                # until its next whole value, which is tried again.
                self._unfit.setdefault(instance_id, set()).add(change.index)
                logger.warning(
                    "EP did not send property %d of resource %d: the offsets of %s pass the "
                    "peer's limits.",
                    change.index,
                    instance_id,
                    value,
                )
                return
            if unfit is not None:
                unfit.discard(change.index)
                if not unfit:
                    self._unfit.pop(instance_id, None)
            if (
                as_tensor(value) is not None or isinstance(value, RaggedTensor)
            ) and self._needs_head(
                value,
                notification_values(
                    instance_id, change.cursor, change.recorded_at, change.index, value
                ),
            ):
                value = TensorHead.of(value)
            self._notify(
                EpPacketNotification.PROPERTY_MODIFIED,
                instance_id,
                change.cursor,
                change.recorded_at,
                change.index,
                value,
            )

        def event_raised(occurrence: EventOccurred) -> None:
            event = instance.type.events[occurrence.index]
            if (
                not event.auto_delivered
                and occurrence.index not in self._events.get(instance_id, ())
            ):
                return
            self._notify(
                EpPacketNotification.EVENT_OCCURRED,
                instance_id,
                occurrence.cursor,
                occurrence.recorded_at,
                occurrence.index,
                occurrence.value,
            )

        instance.add_property_listener(property_changed)
        instance.add_event_listener(event_raised)

        def stop() -> None:
            instance.remove_property_listener(property_changed)
            instance.remove_event_listener(event_raised)
            # An attach sends every value whole, so what was unfit ends with the attachment.
            self._unfit.pop(instance_id, None)

        self._attached[instance_id] = stop

    def _notify(
        self,
        action: EpPacketNotification,
        instance_id: int,
        cursor: Any,
        recorded_at: dt.datetime,
        index: int,
        *values: Any,
    ) -> None:
        connection = self.connection
        event = action == EpPacketNotification.EVENT_OCCURRED
        try:
            connection.send_notification(
                action, *notification_values(instance_id, cursor, recorded_at, index, *values)
            )
        except Exception as error:
            # A value this peer cannot be sent must not stop the others from being told, nor
            # reach the code that raised it (docs/tensor-arguments.md, "Events and stream
            # items"): an event is skipped for this connection, logged and counted.
            if not event:
                logger.exception("EP could not send a notification of resource %d", instance_id)
                return
            connection.refused_events += 1
            logger.warning(
                "EP did not send event %d of resource %d on a connection: %s",
                index,
                instance_id,
                _message_of(error),
            )
            listener = connection.on_event_refused
            if listener is not None:
                try:
                    listener(instance_id, index, error)
                except Exception:
                    logger.exception("EP on_event_refused handler failed")
            return
        if event:
            connection.sent_events += 1

    async def _detach(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        resource = self._resource(self._values(tdu, 1)[0])
        self._permit(resource, ActionType.DETACH, None, ExceptionCode.NOT_ALLOWED)
        assert resource.instance is not None
        instance_id = resource.instance.id
        stop = self._attached.pop(instance_id, None)
        self._events.pop(instance_id, None)
        if stop is not None:
            stop()
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id)

    # ---- links and types ------------------------------------------------------------------

    async def _resource_id_by_link(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        link = self._values(tdu, 1)[0]
        resource = await self.warehouse.query(str(link or ""))
        if resource is None or resource.instance is None:
            raise _refuse(ExceptionCode.RESOURCE_NOT_FOUND)
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id, resource.instance.id)

    async def _typedef_by_id(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        type_id = self._integer(self._values(tdu, 1)[0], "type id")
        if is_well_known_id(type_id):
            # A well-known definition is answered from its fixed TypeDefInfo, never composed
            # from the definition (docs/tensor-quantized.md, "Well-known definitions"); an id
            # of the range this library has none for is not found.
            info = well_known_info(type_id)
            if info is None:
                raise _refuse(ExceptionCode.TYPEDEF_NOT_FOUND)
            self._permit(None, ActionType.VIEW_TYPEDEF, None, ExceptionCode.NOT_ALLOWED)
            self.connection.send_reply(EpPacketReply.COMPLETED, callback_id, info.answer)
            return
        try:
            hosted = self.warehouse.type_by_id(type_id)
        except KeyError:
            raise _refuse(ExceptionCode.TYPEDEF_NOT_FOUND) from None
        self._permit(None, ActionType.VIEW_TYPEDEF, None, ExceptionCode.NOT_ALLOWED)
        # Like esiur-ts, the definition travels as raw data holding a complete TypeDef TDU.
        self.connection.send_reply(
            EpPacketReply.COMPLETED, callback_id, compose(hosted.info, types=self.warehouse.registry)
        )

    async def _typedef_by_resource_id(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        resource = self._resource(self._values(tdu, 1)[0])
        self._permit(resource, ActionType.VIEW_TYPEDEF, None, ExceptionCode.NOT_ALLOWED)
        assert resource.instance is not None
        self.connection.send_reply(
            EpPacketReply.COMPLETED,
            callback_id,
            compose(resource.instance.type.info, types=self.warehouse.registry),
        )

    # ---- calls and writes -----------------------------------------------------------------

    async def _invoke(
        self, callback_id: int, tdu: ParsedTdu | None, deadline: ServedDeadline
    ) -> None:
        # The session the call arrived on: its ids mean nothing in the next one.
        session = self.connection.leases.session_token
        call = self._call_value(tdu, EpPacketRequest.INVOKE_FUNCTION, deadline)
        if deadline.check():
            return
        resource = self._resource(call.target[0])
        assert resource.instance is not None
        function = self._function(resource.instance.type.functions, call.target[1])
        self._permit(resource, ActionType.EXECUTE, function, ExceptionCode.INVOKE_DENIED)
        await self._serve_call(callback_id, function, resource, call, session, deadline)

    async def _static_call(
        self, callback_id: int, tdu: ParsedTdu | None, deadline: ServedDeadline
    ) -> None:
        session = self.connection.leases.session_token
        call = self._call_value(tdu, EpPacketRequest.STATIC_CALL, deadline)
        if deadline.check():
            return
        type_id = self._integer(call.target[0], "type id")
        try:
            hosted = self.warehouse.type_by_id(type_id)
        except KeyError:
            raise _refuse(ExceptionCode.TYPEDEF_NOT_FOUND) from None
        function = self._function(hosted.functions, call.target[1])
        if not function.static:
            raise _refuse(ExceptionCode.METHOD_NOT_FOUND)
        self._permit(None, ActionType.EXECUTE, function, ExceptionCode.INVOKE_DENIED)
        await self._serve_call(callback_id, function, None, call, session, deadline)

    async def _terminate_execution(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        """``TerminateExecution``: cancel a call in progress (docs/call-deadline.md, "Cancel").
        It ends as at its deadline, answered ``CANCELLED``: its argument reads stop, its task is
        cancelled, and a result it gives later is dropped; a call that waits for admission or
        loads never runs. Then the request itself is answered ``Completed``. A call that is not in
        progress, or whose deadline is due, is answered ``NOT_ALLOWED``, and so is a request the
        managers refuse, which leaves the call running. This library has no streams."""
        target = self._integer(self._values(tdu, 1)[0], "callback id")
        if target not in self._served_calls:
            raise _refuse(ExceptionCode.NOT_ALLOWED)
        self._permit(None, ActionType.TERMINATE_EXECUTION, None, ExceptionCode.NOT_ALLOWED)
        # Answers the call CANCELLED and tells what works for it; false for a call that was
        # answered meanwhile, or that its deadline ends first.
        served = self._served_calls.get(target)
        if served is None or not served.cancel():
            raise _refuse(ExceptionCode.NOT_ALLOWED)
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id)

    async def _serve_call(
        self,
        callback_id: int,
        function: Function,
        resource: Resource | None,
        call: CallRequestRead,
        session: object,
        deadline: ServedDeadline,
    ) -> None:
        """Bind a call's arguments, loading its leased ones, run it and answer it
        (docs/tensor-arguments.md, "Node", steps 2 to 7). Its argument handles and admission end
        after its reply, or when it fails; a call whose deadline passed while its function ran
        keeps them until the function returns (docs/call-deadline.md, "Node", step 5)."""
        bound = await self._bind_call(callback_id, function, call, session, deadline)
        if bound is None:
            return
        arguments, served = bound
        # What the running function reads from its handles.
        deadline.when_passed(lambda: self.connection.leases.stop_reads(served._handles))
        try:
            await self._call(callback_id, function, resource, arguments, served)
        finally:
            served.end()

    def _function(self, functions: tuple[Function, ...], index: Any) -> Function:
        position = self._integer(index, "function index")
        if not 0 <= position < len(functions):
            raise _refuse(ExceptionCode.METHOD_NOT_FOUND)
        return functions[position]

    def _call_value(
        self, tdu: ParsedTdu | None, action: EpPacketRequest, deadline: ServedDeadline
    ) -> CallRequestRead:
        """The value of a call request, ``[target..., Arguments, Leases]`` and a ``Deadline``,
        which starts here (docs/tensor-arguments.md, "Call requests"). One that breaks a rule, or
        cannot be decoded, is a parse error; an inline value above this side's limits a
        parser-limit error."""
        if tdu is None:
            raise _refuse(ExceptionCode.PARSE_ERROR, "The request carries no value.")
        connection = self.connection
        return read_call_request(
            tdu.tdu_bytes,
            0,
            call_target_count(action),
            sender_parity=connection.peer_lease_parity,
            types=connection.registry,
            on_deadline=deadline.start,
            **connection.parser.parse_limits(),
        )

    async def _bind_call(
        self,
        callback_id: int,
        function: Function,
        call: CallRequestRead,
        session: object,
        deadline: ServedDeadline,
    ) -> tuple[list[Any], _ServedCall] | None:
        """Bind the arguments of a call this node serves, once its managers passed
        (docs/tensor-arguments.md, "Node", steps 2 to 6): returns to owner are resolved; every
        head is checked against its declaration, the parameter's declared maximum and what a
        tensor here holds, before any read; the heads to load are admitted against
        ``maximum_argument_load`` and loaded. A parameter annotated ``TensorLease`` gets the
        handle, every other one the loaded tensor. A failure is answered here, and the function
        is not called: ``None``.

        Nothing is resolved, held or answered once ``session``, the one the call arrived on, has
        ended: its ids may name other leases in the next session (docs/tensor-arguments.md,
        "Failure, timeout and connection loss").

        The indexed form leaves an optional argument out, which takes the parameter's default,
        or ``None`` without one."""
        connection = self.connection
        leases = connection.leases

        def answer(kind: ErrorType, code: int, message: str) -> None:
            # A call whose connection closed while it loaded is not answered, nor is one again
            # whose deadline passed.
            if leases.is_session(session) and not deadline.check():
                try:
                    connection.send_error(kind, callback_id, code, message)
                except Exception:
                    logger.debug("EP could not answer a call", exc_info=True)

        # A call whose session ended before it was read is dropped, unanswered, and one whose
        # deadline passed is answered by that.
        if not leases.is_session(session) or deadline.check():
            return None

        # Returns to owner: this side's own leases, used as they are; they are not idle while
        # the call runs.
        bound: dict[LeaseRef, Any] = {}
        returned: list[int] = []
        for ref in call.leases:
            if not ref.returned:
                continue
            source = leases.returned_value(ref.lease_id)
            if source is None:
                answer(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.TRANSFER_FAILED,
                    LeaseErrors.lease_not_found(ref.lease_id),
                )
                return None
            bound[ref] = source
            returned.append(ref.lease_id)
        served = _ServedCall(session, leases, leases.name_in_call(returned), deadline)

        def as_handle(ref: LeaseRef) -> bool:
            argument = ref.position.argument
            return (
                ref.position.member is None
                and argument is not None
                and argument < len(function.lease_parameters)
                and function.lease_parameters[argument]
            )

        # Every head, before any read.
        for ref in call.leases:
            if ref.returned:
                continue
            refused = self._check_argument_head(function, ref, as_handle(ref))
            if refused is not None:
                served.end()
                answer(*refused)
                return None

        # Then a QuantizedTensor argument by its own rules, a field that is a head by its
        # descriptor, so a record that fails loads nothing (docs/tensor-quantized.md, "Heads and
        # leases"), and so is one anywhere inside an argument, when the parser decoded one.
        try:
            if call.well_known:
                validate_quantized_deep(call.arguments)
            else:
                validate_quantized_arguments(call.arguments)
        except QuantizedTensorError as error:
            served.end()
            answer(ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION, str(error))
            return None

        held: list[tuple[LeaseRef, TensorLease]] = []
        try:
            for ref in call.leases:
                if not ref.returned:
                    held.append((ref, leases.create_handle(ref, "argument")))
        except Exception as error:
            served._handles = [handle for _, handle in held]
            served.end()
            answer(ErrorType.MANAGEMENT, ExceptionCode.TRANSFER_FAILED, _message_of(error))
            return None
        served._handles = [handle for _, handle in held]
        for ref, handle in held:
            bound[ref] = handle

        # Admission and loads; a handle parameter allocates only what it reads.
        loads = [(ref, handle) for ref, handle in held if not as_handle(ref)]
        if loads:
            try:
                tensors, admission = await leases.load_arguments([handle for _, handle in loads])
            except asyncio.CancelledError:
                served.end()
                raise
            except Exception as error:
                served.end()
                failure = AsyncException.from_error(error)
                answer(failure.type, failure.code, failure.message)
                return None
            served._admission = admission
            for (ref, _), tensor in zip(loads, tensors, strict=True):
                bound[ref] = decoded_value(tensor)
        if not leases.is_session(session):
            served.end()
            return None

        try:
            leased_arguments = {ref.position.argument for ref in call.leases}

            def bind(argument: int, value: Any) -> Any:
                if argument not in leased_arguments:
                    return value
                return replace_lease_refs(value, bound.__getitem__)

            raw = call.arguments
            if isinstance(raw, dict):
                size = max(raw, default=-1) + 1
                arguments = [
                    bind(index, raw[index]) if index in raw else _default_of(function, index)
                    for index in range(size)
                ]
            else:
                arguments = [bind(index, value) for index, value in enumerate(raw)]
            return [await self._materialize(item) for item in arguments], served
        except BaseException:
            served.end()
            raise

    def _check_argument_head(
        self, function: Function, ref: LeaseRef, as_handle: bool
    ) -> tuple[ErrorType, int, str] | None:
        """The checks of a leased argument before any read (docs/tensor-arguments.md, "Node",
        step 3): the declared type (Execution ``RUNTIME_EXCEPTION``), and, as sizes, the
        parameter's declared maximum and what a tensor of this library holds (Management
        ``PARSER_LIMIT_EXCEEDED``)."""
        argument = ref.position.argument
        member = ref.position.member
        known = argument is not None and argument < len(function.parameters)
        declared = function.argument_types[argument] if known and argument is not None else None
        if known and argument is not None:
            start = f"Argument `{function.parameters[argument].name}` of `{function.name}`"
        else:
            start = f"Argument {'?' if argument is None else argument} of `{function.name}`"
        registry = self.connection.registry
        place = place_of_head(start, declared, member, registry)
        mismatch = describe_head_mismatch(declared_at(declared, member, registry), ref.head)
        if mismatch is not None:
            return ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION, f"{place} {mismatch}."
        maximum = 0
        if member is None and known and argument is not None:
            maximum = function.maximum_bytes.get(function.parameters[argument].name, 0)
        if maximum > 0 and ref.head.byte_length > maximum:
            message = (
                f"{place} is declared at most {maximum} bytes and cannot hold {ref.head} "
                f"({ref.head.byte_length} bytes)."
            )
            return ErrorType.MANAGEMENT, ExceptionCode.PARSER_LIMIT_EXCEEDED, message
        if not as_handle and ref.head.byte_length > _MAXIMUM_LOADED_BYTES:
            return (
                ErrorType.MANAGEMENT,
                ExceptionCode.PARSER_LIMIT_EXCEEDED,
                f"{place}: {ref.head} has more elements than a tensor holds here.",
            )
        return None

    async def _call(
        self,
        callback_id: int,
        function: Function,
        resource: Resource | None,
        arguments: list[Any],
        served: _ServedCall,
    ) -> None:
        for parameter, declared, argument in zip(
            function.parameters, function.argument_types, arguments, strict=False
        ):
            mismatch = describe_tensor_mismatch(declared, argument)
            if mismatch is not None:
                raise TensorDeclarationError(
                    f"Argument `{parameter.name}` of `{function.name}` {mismatch}"
                )
        # Immediately before it runs (docs/call-deadline.md, "Node", step 2).
        if served.deadline.check():
            return
        try:
            if resource is None or function.static:
                result = function.implementation(*arguments)
            else:
                result = function.implementation(resource, *arguments)
            if inspect.isawaitable(result):
                result = await result
            if not self._answers(served):
                return
            mismatch = describe_tensor_mismatch(function.returns, result)
            if mismatch is not None:
                raise TensorDeclarationError(f"Return value of `{function.name}` {mismatch}")
            # A QuantizedTensor result that breaks a rule of its own is answered as a refused
            # one is (docs/tensor-quantized.md, "Validation").
            validate_quantized_value(result)
        except TensorDeclarationError as error:
            self._answer_call(
                served, ErrorType.EXCEPTION, callback_id, ExceptionCode.RUNTIME_EXCEPTION,
                str(error),
            )
            return
        except AsyncException as error:
            # An error the function raises keeps its code, and is sent with its message alone
            # (docs/serving.md, "Decisions for the owner", 2): a Busy (52) reaches the caller
            # as 52. It is an Execution error whatever its own type.
            self._answer_call(
                served, ErrorType.EXCEPTION, callback_id, error.code, error.message
            )
            return
        except Exception as error:
            self._answer_call(
                served,
                ErrorType.EXCEPTION,
                callback_id,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"{type(error).__name__}: {error}",
            )
            return
        await self._send_call_result(callback_id, result, served)

    def _answers(self, served: _ServedCall) -> bool:
        """Whether a call can still be answered: its connection is open and in the session the
        call arrived on. A reply in another session would carry an old callback id, and its
        result leases would outlive their holder. A call whose deadline has passed is answered by
        that, here if its timer is late (docs/call-deadline.md, "Node", step 4)."""
        if served.deadline.check():
            return False
        return bool(self.connection.leases.is_session(served.session))

    def _answer_call(
        self, served: _ServedCall, kind: ErrorType, callback_id: int, code: int, message: str
    ) -> None:
        if not self._answers(served):
            return
        try:
            self.connection.send_error(kind, callback_id, code, message)
        except Exception:
            logger.debug("EP could not answer a call", exc_info=True)

    async def _send_call_result(self, callback_id: int, result: Any, served: _ServedCall) -> None:
        """Answer a call with its result (docs/tensor-arguments.md, "Node", step 7): the head
        rule decides which tensors in positions 7 and 8 are leased; with a lease the reply is
        ``Leased``, the leases registered before it is queued, and ``Completed`` otherwise. A
        result lease past this side's bounds is not created, and the answer is Execution
        ``PARSER_LIMIT_EXCEEDED``. A call whose session ended is not answered, and nothing of
        its result is leased."""
        connection = self.connection
        if not self._answers(served):
            return
        # A handle of another connection is loaded and sent as any tensor (rule 4).
        positions = lease_positions(result, connection.registry)
        foreign = [
            slot
            for slot in positions.slots
            if isinstance(slot.value, TensorLease)
            and not connection.leases.is_session_handle(slot.value)
        ]
        for slot in foreign:
            handle: TensorLease = slot.value
            if handle.is_dead:
                self._answer_call(
                    served, ErrorType.MANAGEMENT, callback_id, ExceptionCode.TRANSFER_FAILED,
                    f"Lease {handle.lease_id} belongs to a session that has closed.",
                )
                return
            try:
                slot.replacement = await handle.load()
            except Exception as error:
                self._answer_call(
                    served, ErrorType.MANAGEMENT, callback_id, ExceptionCode.TRANSFER_FAILED,
                    f"Lease {handle.lease_id} could not be loaded: {_message_of(error)}",
                )
                return
        value = positions.rebuild() if foreign else result
        if not self._answers(served):
            return
        # Everything below answers the call, in this turn: its deadline does not any more.
        served.deadline.clear()

        try:
            prepared, registered, returned = connection._prepare_leases([value], call=None)
        except AsyncException as error:
            self._answer_call(served, error.type, callback_id, error.code, error.message)
            return
        except RemoteParserLimitError as error:
            self._answer_call(
                served, ErrorType.EXCEPTION, callback_id, ExceptionCode.PARSER_LIMIT_EXCEEDED,
                str(error),
            )
            return
        except Exception as error:
            self._answer_call(
                served, ErrorType.EXCEPTION, callback_id, ExceptionCode.RUNTIME_EXCEPTION,
                f"{type(error).__name__}: {error}",
            )
            return

        if not registered and not returned:
            try:
                connection.send_reply(EpPacketReply.COMPLETED, callback_id, prepared[0])
            except AsyncException as error:
                # A value the caller's limits refuse, in a position that cannot lease
                # (docs/tensor-arguments.md, "Sender: head or inline", rule 5).
                kind = (
                    ErrorType.EXCEPTION
                    if error.code == ExceptionCode.PARSER_LIMIT_EXCEEDED
                    else error.type
                )
                self._answer_call(served, kind, callback_id, error.code, error.message)
            except Exception as error:
                self._answer_call(
                    served, ErrorType.EXCEPTION, callback_id, ExceptionCode.RUNTIME_EXCEPTION,
                    f"{type(error).__name__}: {error}",
                )
            return

        try:
            composed = compose_leased_reply(
                prepared[0],
                types=connection.registry,
                resources=connection._compose_resource,
                sender_parity=connection.lease_parity,
                maximum_allocation_size=connection.remote_limit(
                    EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE
                ),
                maximum_packet_size=connection.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE),
            )
            packet = EpPacket.compose_reply(EpPacketReply.LEASED, callback_id, composed.value)
        except Exception as error:
            connection.leases.end_owned_leases(registered)
            code = (
                ExceptionCode.PARSER_LIMIT_EXCEEDED
                if isinstance(error, RemoteParserLimitError)
                else ExceptionCode.RUNTIME_EXCEPTION
            )
            self._answer_call(served, ErrorType.EXCEPTION, callback_id, code, _message_of(error))
            return
        try:
            connection.send(packet)
        except Exception:
            connection.leases.end_owned_leases(registered)
            logger.debug("EP could not send a Leased reply", exc_info=True)
            return
        # A socket that closed does not always say so: a reply it dropped leaves nobody to
        # release the leases.
        if not self._answers(served):
            connection.leases.end_owned_leases(registered)

    async def _set_property(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        decoded_before = well_known_records_decoded()
        values = self._values(tdu, 3)
        nested = well_known_records_decoded() != decoded_before
        resource = self._resource(values[0])
        assert resource.instance is not None
        properties = resource.instance.type.properties
        position = self._integer(values[1], "property index")
        if not 0 <= position < len(properties):
            raise _refuse(ExceptionCode.PROPERTY_NOT_FOUND)
        property_: Property[Any] = properties[position]
        self._permit(
            resource,
            ActionType.SET_PROPERTY,
            property_,
            ExceptionCode.SET_PROPERTY_DENIED,
            ErrorType.EXCEPTION,
        )
        if property_.read_only:
            raise _refuse(ExceptionCode.READ_ONLY_PROPERTY, f"'{property_.name}' is read-only.")
        value = await self._materialize(values[2])
        # A QuantizedTensor anywhere inside the written value is checked by its own rules, after
        # the declaration, as the property checks one that is the value itself
        # (docs/tensor-quantized.md, "Validation"): Execution RUNTIME_EXCEPTION.
        if nested and describe_tensor_mismatch(property_.type, value) is None:
            validate_quantized_deep(value)
        setattr(resource, property_.attribute, value)
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id)

    # ---- regions --------------------------------------------------------------------------

    def _property_at(self, resource: Resource, index: Any) -> tuple[int, Property[Any]]:
        assert resource.instance is not None
        properties = resource.instance.type.properties
        position = self._integer(index, "property index")
        if not 0 <= position < len(properties):
            raise _refuse(ExceptionCode.PROPERTY_NOT_FOUND)
        return position, properties[position]

    async def _set_property_region(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        # resource id, index, base age (or null), offset, elements
        values = self._values(tdu, 5)
        # A ragged value decodes, and is refused before the region is looked at; nothing
        # changes (docs/tensor-ragged.md, "Heads").
        if isinstance(values[4], RaggedTensor):
            raise _Refusal(
                ErrorType.MANAGEMENT,
                ExceptionCode.PARSE_ERROR,
                ragged_region_value_message(values[4]),
            )
        resource = self._resource(values[0])
        instance = resource.instance
        assert instance is not None
        position, property_ = self._property_at(resource, values[1])
        base_age = None if values[2] is None else _region_base(values[2])
        offset = _region_extent(values[3])
        elements = as_tensor(values[4])
        # A manager that lets a client set a property lets it set a part of it.
        self._permit(
            resource,
            ActionType.SET_PROPERTY,
            property_,
            ExceptionCode.SET_PROPERTY_DENIED,
            ErrorType.EXCEPTION,
        )
        if elements is None:
            raise _Refusal(
                ErrorType.EXCEPTION,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"Property `{property_.name}` cannot take a region that is no tensor.",
            )
        try:
            # The notification of the write is sent inside this call, before the reply.
            revision = instance.write_region(position, offset, elements, base_age, self.connection)
        except AsyncException:
            raise
        except Exception as error:
            raise _Refusal(
                ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION, str(error)
            ) from error
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id, UInt64(revision))

    async def _get_property_region(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        # resource id, index, offset, size
        values = self._values(tdu, 4)
        resource = self._resource(values[0])
        instance = resource.instance
        assert instance is not None
        # The ordering a load relies on exists only between a reply and the notifications of
        # the same connection.
        if instance.id not in self._attached:
            raise _refuse(ExceptionCode.NOT_ATTACHED)
        position, property_ = self._property_at(resource, values[1])
        self._permit(resource, ActionType.GET_PROPERTY, property_, ExceptionCode.NOT_ALLOWED)
        offset = _region_extent(values[2])
        size = _region_extent(values[3])

        # A region the peer would refuse is not copied first.
        allocation = self.connection.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE)
        held = region_target(instance.value_of(position))
        if allocation > 0 and held is not None and region_fits(held.shape, offset, size):
            wanted = held.element_size
            for extent in size:
                wanted *= extent
            if wanted > allocation:
                # The words and the error type esiur-dotnet answers with.
                raise _Refusal(
                    ErrorType.EXCEPTION,
                    ExceptionCode.PARSER_LIMIT_EXCEEDED,
                    f"Composed tensor would allocate {wanted} bytes at the peer, exceeding "
                    f"its advertised {allocation}-byte limit.",
                )

        # The age and the elements are read and the reply is sent in one step, with nothing
        # awaited in between: that is what orders the reply against the notifications of the
        # property.
        try:
            age, region = instance.read_region(position, offset, size)
        except Exception as error:
            raise _Refusal(
                ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION, str(error)
            ) from error
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id, UInt64(age), region)

    # ---- events ---------------------------------------------------------------------------

    def _event_target(self, values: list[Any]) -> tuple[Resource, int]:
        resource = self._resource(values[0])
        assert resource.instance is not None
        instance_id = resource.instance.id
        if instance_id not in self._attached:
            raise _refuse(ExceptionCode.NOT_ATTACHED)
        index = self._integer(values[1], "event index")
        if not 0 <= index < len(resource.instance.type.events):
            raise _refuse(ExceptionCode.GENERAL_FAILURE)
        return resource, index

    async def _subscribe(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        resource, index = self._event_target(self._values(tdu, 2))
        instance = resource.instance
        assert instance is not None
        event = instance.type.events[index]
        if event.auto_delivered:
            raise _refuse(ExceptionCode.NOT_SUBSCRIBABLE)
        self._permit(resource, ActionType.SUBSCRIBE, event, ExceptionCode.ACCESS_DENIED)
        self._permit(resource, ActionType.RECEIVE_EVENT, event, ExceptionCode.NOT_ALLOWED)
        subscribed = self._events.setdefault(instance.id, set())
        if index in subscribed:
            raise _refuse(ExceptionCode.ALREADY_LISTENED)
        subscribed.add(index)
        head = instance.cursor
        self.connection.send_reply(
            EpPacketReply.COMPLETED, callback_id, head.generation_bytes, UInt64(head.revision)
        )

    async def _unsubscribe(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        resource, index = self._event_target(self._values(tdu, 2))
        instance = resource.instance
        assert instance is not None
        event = instance.type.events[index]
        subscribed = self._events.get(instance.id)
        if subscribed is None or index not in subscribed:
            raise _refuse(ExceptionCode.ALREADY_UNSUBSCRIBED)
        self._permit(resource, ActionType.UNSUBSCRIBE, event, ExceptionCode.ACCESS_DENIED)
        subscribed.discard(index)
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id)


def notification_values(
    instance_id: int, cursor: Any, recorded_at: dt.datetime, index: int, *values: Any
) -> list[Any]:
    """The values of a ``PropertyModified``, ``PropertyRegionModified`` or ``EventOccurred``
    notification: the resource, the cursor and time of the change, the member's index (16 bits
    wide, in the fewest bytes), then what the notification carries."""
    return [
        UInt32(instance_id),
        cursor.generation_bytes,
        UInt64(cursor.revision),
        recorded_at,
        UInt16(index),
        *values,
    ]


def region_values(base_age: int, region: TensorRegion) -> list[Any]:
    """What a ``PropertyRegionModified`` carries after the member's index: the age the region
    builds on, where it starts, and its elements."""
    return [UInt64(base_age), TypedList(t.u32, list(region.offset)), region.value]


_NO_AGE = (1 << 64) - 1


def _element_bytes(value: Any) -> int:
    """Bytes of the elements of a tensor or of the values tensor of a ragged value; 0 for
    anything else, a head among them."""
    return tensor_byte_length(value)


def _offset_bytes(value: Any) -> int:
    """Bytes of the offsets of a ragged value, or of a ragged head, which travel inline; 0 for
    anything else."""
    if isinstance(value, RaggedTensor):
        return value.offset_bytes
    if isinstance(value, TensorHead) and value.ragged is not None:
        return value.ragged.content_length
    return 0


def _region_base(value: Any) -> int:
    """The age a region write builds on. A base that is not a number matches no age, so the
    write is refused like one that builds on another revision."""
    base = getattr(value, "value", value)
    if isinstance(base, bool) or not isinstance(base, int) or base < 0:
        return _NO_AGE
    return base


def _region_extent(value: Any) -> tuple[int, ...]:
    """The offset or the size of a region as the node uses it. One that is not a list of
    numbers an index can hold becomes one no tensor has a region at."""
    if not isinstance(value, list | tuple):
        return (-1,)
    extent: list[int] = []
    for item in value:
        number = getattr(item, "value", item)
        if isinstance(number, bool) or not isinstance(number, int) or not 0 <= number <= 0x7FFF_FFFF:
            extent.append(-1)
        else:
            extent.append(number)
    return tuple(extent)


def _default_of(function: Function, index: int) -> Any:
    """What an argument the caller left out takes: the parameter's default, else ``None``."""
    if index < len(function.parameters):
        default = function.parameters[index].default
        if default is not inspect.Parameter.empty:
            return default
    return None


def _has_reference(value: Any) -> bool:
    if isinstance(value, ResourceId):
        return True
    if isinstance(value, list | tuple):
        return any(_has_reference(item) for item in value)
    if isinstance(value, dict):
        return any(_has_reference(item) for item in value.values())
    return False


def _message_of(error: BaseException) -> str:
    return error.message if isinstance(error, AsyncException) else str(error)
