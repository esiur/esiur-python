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

import datetime as dt
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    ParsedTdu,
    ParserError,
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
from esiur.data.tensor import describe_tensor_mismatch, region_fits
from esiur.data.tensor_head import tensor_byte_length
from esiur.resource import (
    EventOccurred,
    Function,
    Property,
    PropertyModified,
    Resource,
    Warehouse,
)
from esiur.security.permissions import ActionType

from .packets import EpAuthPacketHeader, EpPacketNotification, EpPacketReply, EpPacketRequest

if TYPE_CHECKING:
    from .connection import EpConnection

logger = logging.getLogger("esiur.net")

Handler = Callable[[int, ParsedTdu | None], Awaitable[None]]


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


class HostedSession:
    """The server half of one :class:`~esiur.net.EpConnection`."""

    def __init__(self, connection: EpConnection, warehouse: Warehouse) -> None:
        self.connection = connection
        self.warehouse = warehouse
        #: Attached instance id -> stops the notifications for the peer.
        self._attached: dict[int, Callable[[], None]] = {}
        #: Instance id -> indexes of the events the peer subscribed to.
        self._events: dict[int, set[int]] = {}
        self._attaching: set[int] = set()
        self._handlers: dict[int, Handler] = {
            EpPacketRequest.ATTACH_RESOURCE: self._attach,
            EpPacketRequest.DETACH_RESOURCE: self._detach,
            EpPacketRequest.GET_RESOURCE_ID_BY_LINK: self._resource_id_by_link,
            EpPacketRequest.TYPEDEF_BY_ID: self._typedef_by_id,
            EpPacketRequest.TYPEDEF_BY_RESOURCE_ID: self._typedef_by_resource_id,
            EpPacketRequest.INVOKE_FUNCTION: self._invoke,
            EpPacketRequest.STATIC_CALL: self._static_call,
            EpPacketRequest.SET_PROPERTY: self._set_property,
            EpPacketRequest.SET_PROPERTY_REGION: self._set_property_region,
            EpPacketRequest.GET_PROPERTY_REGION: self._get_property_region,
            EpPacketRequest.SUBSCRIBE: self._subscribe,
            EpPacketRequest.UNSUBSCRIBE: self._unsubscribe,
        }

    # ---- entry points ---------------------------------------------------------------------

    def handler_for(self, action: int) -> Handler | None:
        return self._handlers.get(action)

    async def run(self, handler: Handler, callback_id: int, tdu: ParsedTdu | None) -> None:
        """Run a handler and turn whatever goes wrong into the error reply it deserves."""
        try:
            await handler(callback_id, tdu)
        except _Refusal as refusal:
            self.connection.send_error(refusal.kind, callback_id, refusal.code, refusal.message)
        except AsyncException as error:
            self.connection.send_error(error.type, callback_id, error.code, error.message)
        except TensorDeclarationError as error:
            # A tensor the member's declaration does not accept: the message names the member.
            self.connection.send_error(
                ErrorType.EXCEPTION, callback_id, ExceptionCode.RUNTIME_EXCEPTION, str(error)
            )
        except (ParserError, NotImplementedError) as error:
            self.connection.send_error(
                ErrorType.MANAGEMENT, callback_id, ExceptionCode.PARSE_ERROR, str(error)
            )
        except Exception as error:
            logger.exception("EP request %s failed", handler.__name__)
            self.connection.send_error(
                ErrorType.EXCEPTION,
                callback_id,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"{type(error).__name__}: {error}",
            )

    def close(self) -> None:
        """The connection ended: stop watching every resource."""
        stops, self._attached = list(self._attached.values()), {}
        self._events.clear()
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
        largest ones until the tensors left inline are at most half of the peer's packet limit."""
        allocation = self.connection.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE)
        packet = self.connection.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE)
        inline_limit = self.connection.inline_tensor_limit
        inline: list[tuple[int, int]] = []
        total = 0
        for index, value in enumerate(values):
            size = tensor_byte_length(value)
            if size == 0:
                continue
            if (allocation > 0 and size > allocation) or (inline_limit > 0 and size > inline_limit):
                values[index] = TensorHead.of(value)
                continue
            inline.append((index, size))
            total += size
        if not inline or packet <= 0 or total <= packet // 2:
            return
        inline.sort(key=lambda entry: -entry[1])
        for index, size in inline:
            values[index] = TensorHead.of(values[index])
            total -= size
            if total <= packet // 2:
                break

    def _needs_head(self, tensor: Any, values: list[Any]) -> bool:
        """Whether the peer receives the head of the tensor of a notification and not its
        elements: they pass this node's inline limit or what the peer advertised. ``values``
        is the notification with the elements, composed only when the packet limit is close."""
        size = tensor_byte_length(tensor)
        # A tensor without elements has no head, and always fits.
        if size == 0:
            return False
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

    def _watch(self, instance_id: int, resource: Resource) -> None:
        instance = resource.instance
        assert instance is not None

        def property_changed(change: PropertyModified) -> None:
            region = change.region
            if region is not None:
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
            if as_tensor(value) is not None and self._needs_head(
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
        try:
            self.connection.send_notification(
                action, *notification_values(instance_id, cursor, recorded_at, index, *values)
            )
        except Exception:
            # A value this peer cannot be sent must not stop the others from being told.
            logger.exception("EP could not send a notification of resource %d", instance_id)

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

    async def _invoke(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        values = self._values(tdu, 2)
        resource = self._resource(values[0])
        assert resource.instance is not None
        function = self._function(resource.instance.type.functions, values[1])
        self._permit(resource, ActionType.EXECUTE, function, ExceptionCode.INVOKE_DENIED)
        arguments = await self._arguments(values[2] if len(values) > 2 else None)
        await self._call(callback_id, function, resource, arguments)

    async def _static_call(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        values = self._values(tdu, 2)
        type_id = self._integer(values[0], "type id")
        try:
            hosted = self.warehouse.type_by_id(type_id)
        except KeyError:
            raise _refuse(ExceptionCode.TYPEDEF_NOT_FOUND) from None
        function = self._function(hosted.functions, values[1])
        if not function.static:
            raise _refuse(ExceptionCode.METHOD_NOT_FOUND)
        self._permit(None, ActionType.EXECUTE, function, ExceptionCode.INVOKE_DENIED)
        arguments = await self._arguments(values[2] if len(values) > 2 else None)
        await self._call(callback_id, function, None, arguments)

    def _function(self, functions: tuple[Function, ...], index: Any) -> Function:
        position = self._integer(index, "function index")
        if not 0 <= position < len(functions):
            raise _refuse(ExceptionCode.METHOD_NOT_FOUND)
        return functions[position]

    async def _arguments(self, raw: Any) -> list[Any]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise _refuse(ExceptionCode.PARSE_ERROR, "The arguments must be a list.")
        return [await self._materialize(item) for item in raw]

    async def _call(
        self,
        callback_id: int,
        function: Function,
        resource: Resource | None,
        arguments: list[Any],
    ) -> None:
        for parameter, declared, argument in zip(
            function.parameters, function.argument_types, arguments, strict=False
        ):
            mismatch = describe_tensor_mismatch(declared, argument)
            if mismatch is not None:
                raise TensorDeclarationError(
                    f"Argument `{parameter.name}` of `{function.name}` {mismatch}"
                )
        try:
            if resource is None or function.static:
                result = function.implementation(*arguments)
            else:
                result = function.implementation(resource, *arguments)
            if inspect.isawaitable(result):
                result = await result
            mismatch = describe_tensor_mismatch(function.returns, result)
            if mismatch is not None:
                raise TensorDeclarationError(f"Return value of `{function.name}` {mismatch}")
        except TensorDeclarationError as error:
            self.connection.send_error(
                ErrorType.EXCEPTION, callback_id, ExceptionCode.RUNTIME_EXCEPTION, str(error)
            )
            return
        except Exception as error:
            self.connection.send_error(
                ErrorType.EXCEPTION,
                callback_id,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"{type(error).__name__}: {error}",
            )
            return
        self.connection.send_reply(EpPacketReply.COMPLETED, callback_id, result)

    async def _set_property(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        values = self._values(tdu, 3)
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
        setattr(resource, property_.attribute, await self._materialize(values[2]))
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
        held = as_tensor(instance.value_of(position))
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


def _has_reference(value: Any) -> bool:
    if isinstance(value, ResourceId):
        return True
    if isinstance(value, list | tuple):
        return any(_has_reference(item) for item in value)
    if isinstance(value, dict):
        return any(_has_reference(item) for item in value.values())
    return False
