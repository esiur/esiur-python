"""The EP connection (port of the transport, handshake and request/reply core of esiur-ts
``EpConnection``).

A connection owns one socket and speaks one of two roles. The *initiator* (client) sends an
``Initialize`` auth packet and waits for the responder's ``SessionEstablished``; the *responder*
(server) answers the peer's ``Initialize``. Once the handshake completes, both sides exchange EP
packets: requests (answered by replies, matched through a callback id), and notifications.

With a ``warehouse`` the connection also serves the resources it hosts (see
:mod:`esiur.net.hosting`); without one it is a pure client.

Not yet ported, and refused rather than ignored: authentication providers (a peer asking for
anything but anonymous access gets ``NotSupported``), transport encryption and reconnection.
A peer's ``KeepAlive`` is answered; none is sent.

What a connection does with what it does not know, and the ``FEATURES`` header that says what
it answers, follow esiur-dotnet ``docs/protocol-compatibility.md``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import inspect
import logging
import math
import secrets
import struct
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar
from urllib.parse import urlsplit

from esiur.core import AsyncException, ErrorType, ExceptionCode
from esiur.data import (
    ParsedTdu,
    ParserError,
    ParserLimitError,
    RemoteParserLimitError,
    ResourceId,
    Tensor,
    TypeDefInfo,
    TypedList,
    TypedMap,
    TypeRegistry,
    UInt16,
    UInt32,
    UInt64,
    UndecodableValue,
    as_tensor,
    chunk_bytes,
    compose,
    parse,
    parse_notification,
    parse_state_with_length,
    parse_with_length,
    t,
)
from esiur.data.lease_ref import LeaseRef
from esiur.data.leases import (
    CallValueError,
    LeasedReplyRead,
    LeaseErrors,
    LeaseParity,
    compose_call_request,
    is_leased_answerable,
    lease_parity,
    plan_leases,
    read_leased_reply,
)
from esiur.data.quantized import (
    QuantizedTensorError,
    validate_quantized_arguments,
    validate_quantized_received,
)
from esiur.data.ragged import (
    RaggedTensor,
    decoded_value,
    ragged_region_value_message,
    region_target,
)
from esiur.data.tensor import tensor_byte_length
from esiur.data.tensor_head import TensorHead, describe_head_mismatch
from esiur.data.tru import Tru, is_well_known_id
from esiur.data.wellknown import well_known_records_decoded
from esiur.resource import Resource, ResourceCursor, TypeDef, Warehouse
from esiur.security.authentication import (
    AuthenticationContext,
    AuthenticationDirection,
    AuthenticationHandler,
    AuthenticationMaterial,
    AuthenticationMaterialType,
    AuthenticationProvider,
    AuthenticationResult,
    AuthenticationRuling,
    AuthenticationSession,
)
from esiur.security.encryption import (
    AesEncryptionProvider,
    EncryptionContext,
    EncryptionProvider,
    SymmetricCipher,
)
from esiur.security.encryption import available as encryption_available
from esiur.security.modes import AuthenticationMode, EncryptionMode

from .call_deadline import DeadlineTimer, call_deadline, deadline_exceeded, monotonic_now
from .call_leases import (
    LeaseSlot,
    declared_at,
    lease_positions,
    place_of_head,
    replace_lease_refs,
)
from .configuration import ParserConfiguration
from .endpoint import normalize_endpoint, websocket_url
from .ep_resource import EpResource
from .hosting import HostedSession
from .leases import (
    _MAXIMUM_LOADED_BYTES,
    ConnectionLeases,
    LeaseCopies,
    TensorLease,
    lease_copies_of,
)
from .packets import (
    EpAuthPacket,
    EpAuthPacketCommand,
    EpAuthPacketHeader,
    EpAuthPacketMethod,
    EpFeature,
    EpPacket,
    EpPacketMethod,
    EpPacketNotification,
    EpPacketReply,
    EpPacketRequest,
)
from .sockets import ISocket, SocketState, TcpSocket, WebSocketSocket

logger = logging.getLogger("esiur.net")

_T = TypeVar("_T")

#: Called for an inbound request when this node does not answer it itself:
#: ``(connection, action, callback_id, tdu)``. It may be a coroutine function; the reply is
#: sent with :meth:`EpConnection.send_reply` / :meth:`EpConnection.send_error`.
RequestHandler = Callable[["EpConnection", int, int, ParsedTdu | None], Any]
#: Called for an inbound notification: ``(connection, action, tdu)``. May be a coroutine function.
NotificationHandler = Callable[["EpConnection", int, ParsedTdu | None], Any]

_MAXIMUM_CALLBACK_ID = 0xFFFF_FFFF

#: The protocol version this library speaks and states in its handshake headers. Version 2
#: added tensors, packed float lists, region updates and 16-bit member indexes. Nothing is
#: negotiated: a peer of another version is refused.
EP_PROTOCOL_VERSION = 2
#: The version of a peer that states none.
EP_PROTOCOL_VERSION_UNSTATED = 1
#: What this library answers or understands beyond the baseline of the version, stated in the
#: ``FEATURES`` header (docs/protocol-compatibility.md). There is no reattach and no journal.
EP_FEATURES: tuple[int, ...] = (int(EpFeature.KEEP_ALIVE),)


@dataclass(slots=True, eq=False)
class _Pending:
    future: asyncio.Future[Any]
    on_progress: Callable[[int, int], Any] | None = None
    on_warning: Callable[[int, str], Any] | None = None
    on_propagated: Callable[[Any], Any] | None = None
    on_chunk: Callable[[Any], Any] | None = None
    #: Whether resource references in the result are attached before the request completes.
    resolve: bool = True
    #: Takes the answer, ``(result, error)``, in the order of the notifications of the
    #: connection instead of through the future: after every notification that precedes the
    #: reply on the wire and before every later one.
    ordered: Callable[[Any, AsyncException | None], None] | None = None
    #: A call this side sent, with its argument leases (docs/tensor-arguments.md, "Caller").
    call: _CallState | None = None


@dataclass(slots=True, eq=False)
class _CallDeadline:
    """The deadline of a call this side sent (docs/call-deadline.md, "Caller")."""

    #: When it passes, by :func:`~esiur.net.call_deadline.monotonic_now`.
    ends_at: float
    #: What the request carries.
    milliseconds: int
    #: Whether the call waited for handles to load before it is composed.
    waited: bool = False


@dataclass(slots=True, eq=False)
class _CallState:
    """A call this side sent and has no ending reply to (docs/tensor-arguments.md, "Caller")."""

    action: int
    #: What the argument leases of the call belong to.
    token: object
    #: The handle API: a ``Leased`` result gives handles in place of the leased tensors.
    leased: bool = False
    #: The declared return type the heads of a ``Leased`` result are checked against.
    return_type: Tru | None = None
    #: The name of the function, for the message of that check.
    function_name: str | None = None
    #: Handles of this session the call returns to their owner; not released until it ends.
    pinned: list[TensorLease] = field(default_factory=list)
    #: The deadline of the call, when it has one.
    deadline: _CallDeadline | None = None
    #: The handles of a ``Leased`` result the caller has not been given yet.
    result: list[TensorLease] = field(default_factory=list)
    #: Whether the request was sent: a call cancelled before it tells the node nothing.
    sent: bool = False


class EpConnection:
    """One EP session over a socket."""

    def __init__(
        self,
        *,
        registry: TypeRegistry | None = None,
        parser: ParserConfiguration | None = None,
        domain: str = "",
        allow_unauthorized: bool = True,
        authentication_timeout: float | None = 30.0,
        warehouse: Warehouse | None = None,
        authentication_mode: AuthenticationMode = AuthenticationMode.NONE,
        encryption_mode: EncryptionMode = EncryptionMode.NONE,
        authentication_provider: AuthenticationProvider | None = None,
        authentication_protocol: str = "password-sha3-v1",
        identity: str | None = None,
        responder_identity: str | None = None,
        encryption_providers: Iterable[EncryptionProvider] | None = None,
        maximum_tensor_size: int = 0,
        tensor_chunk_size: int = 1024 * 1024,
        tensor_fetch_window: int = 4,
        inline_tensor_limit: int = 0,
        maximum_argument_load: int = 256 * 1024 * 1024,
        maximum_result_load: int = 256 * 1024 * 1024,
        maximum_leased_bytes: int = 256 * 1024 * 1024,
        maximum_leases: int = 1024,
        lease_idle_timeout: float = 60.0,
        maximum_pending_lease_reads: int = 64,
        lease_copies: LeaseCopies | str | bool = LeaseCopies.RESULTS,
        lease_read_window: int = 4,
        lease_stall_timeout: float = 30.0,
        send_bound: int = 16 * 1024 * 1024,
    ) -> None:
        #: Record and enum definitions used to encode and decode values.
        self.registry = registry
        #: A tensor the node sent without its elements is loaded without being asked for when
        #: it is at most this many bytes. With the default of 0 nothing loads by itself: the
        #: property reads as ``None`` until :meth:`EpResource.load_tensor` is called.
        self.maximum_tensor_size = maximum_tensor_size
        #: Target size in bytes of a chunk asked for while a tensor loads.
        self.tensor_chunk_size = tensor_chunk_size
        #: Chunk requests a loading tensor keeps outstanding.
        self.tensor_fetch_window = tensor_fetch_window
        #: A tensor of more bytes than this is sent to the peer as a head, without its
        #: elements, whatever the peer allows: a property value (docs/tensor-large.md), an
        #: argument or a return value, which is leased (docs/tensor-arguments.md, "Sender: head
        #: or inline"). 0, the default, leaves the decision to the limits the peer advertises. A
        #: server gives its own value to the connections it accepts (see
        #: :class:`~esiur.net.EpServer`); a client sets its own.
        self.inline_tensor_limit = inline_tensor_limit

        # ---- tensors above the limits as arguments and return values ----
        # (docs/tensor-arguments.md, "Limits and memory bounds"; each is local to this side, and
        # 0 is no bound unless said otherwise)

        #: Node: bytes of leased arguments loaded for the calls in progress on this connection.
        self.maximum_argument_load = maximum_argument_load
        #: Caller: bytes of the leased tensors of one result loaded by default.
        self.maximum_result_load = maximum_result_load
        #: Owner: bytes of the result leases held for this connection.
        self.maximum_leased_bytes = maximum_leased_bytes
        #: Owner: result leases held for this connection.
        self.maximum_leases = maximum_leases
        #: Owner: seconds after which a result lease with no read and no call naming it ends,
        #: with ``LeaseEnded`` ``TIMEOUT``. 0: never.
        self.lease_idle_timeout = lease_idle_timeout
        #: Owner: lease reads of this connection waiting behind the sender guard.
        self.maximum_pending_lease_reads = maximum_pending_lease_reads
        self.lease_copies = lease_copies
        #: Holder: lease reads outstanding on this connection, shared by every load and handle
        #: read; at least 1. Taken when the first read of a session is sent.
        self.lease_read_window = lease_read_window
        #: Holder: seconds a lease read, or a call waiting for argument admission, may go
        #: without progress before it fails with ``TIMEOUT``. 0: no limit.
        self.lease_stall_timeout = lease_stall_timeout
        #: The bound on the bytes queued on the socket and not written yet. The sockets of this
        #: library queue without one; the sender guard of lease reads takes this one, the
        #: default of esiur-dotnet's sockets, and queues a read reply only while the unsent
        #: bytes and the reply stay within half of it (docs/tensor-arguments.md, "The sender
        #: guard"). 0: no guard.
        self.send_bound = send_bound
        #: The resources this node hosts for the peer (``None`` for a pure client).
        self.warehouse = warehouse
        #: Limits applied to what this connection receives (and advertised to the peer).
        self.parser = parser or ParserConfiguration()
        self.domain = domain
        #: Responder: accept anonymous peers.
        self.allow_unauthorized = allow_unauthorized
        #: Longest the handshake may take, in seconds; ``None`` or ``0`` disables the deadline.
        self.authentication_timeout = authentication_timeout
        self.on_request: RequestHandler | None = None
        self.on_notification: NotificationHandler | None = None
        #: Called with this connection when it closes (from either side).
        self.on_close: list[Callable[[EpConnection], None]] = []
        #: Events of the resources this node hosts that were sent on this connection.
        self.sent_events = 0
        #: Events skipped for this connection because they could not be composed or sent (a
        #: tensor argument above the peer's limits, for one): the other subscribers still
        #: receive them (docs/tensor-arguments.md, "Events and stream items").
        self.refused_events = 0
        #: Called as ``(instance_id, event_index, error)`` for each event skipped for this
        #: connection.
        self.on_event_refused: Callable[[int, int, Exception], Any] | None = None
        #: Called as ``(resource, error)`` when the node gave up the attachment of a proxy to
        #: send its whole state and then refused to attach it again (a ragged value whose
        #: offsets pass this side's limits, for one, by rule 6 of docs/tensor-ragged.md,
        #: "Limits"). The proxy is no longer attached: it receives no notification, its
        #: :attr:`~EpResource.attached` is false, and :meth:`attach` makes a new one.
        self.on_resource_lost: Callable[[EpResource, Exception], Any] | None = None

        self._socket: ISocket | None = None
        self._buffer = bytearray()
        self._packet = EpPacket()
        self._auth_packet = EpAuthPacket()
        self._requests: dict[int, _Pending] = {}
        self._callback_counter = 0
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = asyncio.Event()

        # Remote resources. ``_attached`` holds finished proxies; ``_needed`` the one being
        # filled in, so a reference back to it resolves to the placeholder instead of waiting
        # on itself; ``_attaching`` shares one attach between concurrent callers.
        self._attached: dict[int, EpResource] = {}
        self._needed: dict[int, EpResource] = {}
        self._attaching: dict[int, asyncio.Future[EpResource]] = {}
        self._typedefs: dict[int, TypeDef] = {}
        self._notifications: asyncio.Task[None] | None = None
        self._hosted = HostedSession(self, warehouse) if warehouse is not None else None
        #: The leases this side owns and holds on this connection, for the session that is open
        #: (docs/tensor-arguments.md, "Implementation notes").
        self.leases = ConnectionLeases(self)

        # Handshake state. A connection assigned a socket without a handshake is authenticated,
        # like a directly assigned connection in esiur-ts.
        self._authenticated = True
        self._session_established = True
        self._direction: str | None = None
        self._host_name: str | None = None
        self._authentication_mode = AuthenticationMode(authentication_mode)
        self._encryption_mode = EncryptionMode(encryption_mode)
        self._authentication_provider = authentication_provider
        self._authentication_protocol = authentication_protocol
        self._authentication_handler: AuthenticationHandler | None = None
        self._local_identity = identity
        self._remote_identity: str | None = None
        self._responder_identity = responder_identity
        self._session_key: bytes | None = None
        self._variables: dict[str, Any] = {}
        self._encryption_providers: dict[str, EncryptionProvider] = {
            p.default_name: p for p in (encryption_providers or ())
        }
        self._offered_encryption: list[str] = []
        self._encryption_provider: EncryptionProvider | None = None
        self._cipher: SymmetricCipher | None = None
        self._decrypt_inbound = False
        self._encryption_active = False
        self._ready: asyncio.Future[None] | None = None
        self._deadline: asyncio.TimerHandle | None = None
        self._local_headers: dict[int, Any] = {}
        self._remote_headers: dict[int, Any] = {}
        #: When the peer's previous keep-alive arrived, on the monotonic clock.
        self._last_keep_alive: float | None = None

    # ---- state ----------------------------------------------------------------------------

    @property
    def lease_copies(self) -> LeaseCopies:
        """Owner: which tensors are copied when they are leased, so that every read of a lease
        gives the bytes the tensor had when it was leased (docs/tensor-arguments.md,
        "LeaseCopies"). :attr:`LeaseCopies.RESULTS` (the default) copies a result lease and
        serves an argument lease by reference; ``ALL`` copies both; ``NONE`` copies neither, for
        a node whose functions return tensors that nothing else can change.

        It is set with a :class:`~esiur.net.LeaseCopies`, with ``"none"``, ``"results"`` or
        ``"all"``, or with the boolean of the first previews (``True`` is ``ALL``, ``False`` is
        ``NONE``); any other value raises ``ValueError``."""
        return self._lease_copies

    @lease_copies.setter
    def lease_copies(self, value: LeaseCopies | str | bool) -> None:
        self._lease_copies = lease_copies_of(value)

    @property
    def is_connected(self) -> bool:
        return self._socket is not None and self._socket.state == SocketState.ESTABLISHED

    @property
    def is_authenticated(self) -> bool:
        """True once the handshake has completed."""
        return self._authenticated

    @property
    def remote_headers(self) -> dict[int, Any]:
        """The headers of the peer's handshake packets, keyed by :class:`EpAuthPacketHeader`."""
        return dict(self._remote_headers)

    @property
    def remote_features(self) -> frozenset[int]:
        """The numbers the peer listed in its ``FEATURES`` header (see :class:`EpFeature`):
        what it answers or understands beyond the baseline. Numbers this version does not know
        are kept. Empty when the peer sent no such header, or one that is not a list of
        integers."""
        return _features(self._remote_headers.get(EpAuthPacketHeader.FEATURES))

    def supports(self, feature: EpFeature | int) -> bool:
        """Whether the peer listed ``feature``. An optional feature is used only towards a
        peer that lists it."""
        return int(feature) in self.remote_features

    def remote_limit(self, header: EpAuthPacketHeader) -> int:
        """A budget the peer advertised in its headers; ``0`` when it advertised none."""
        value = self._remote_headers.get(header, 0)
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

    @property
    def chunk_bytes(self) -> int:
        """The size of a chunk on this connection: the configured target, and never more than
        what either side accepts in one value or in half a packet, nor, once the session is
        encrypted, in half an encrypted record (docs/tensor-arguments.md, "Holder: loading a
        lease")."""
        return chunk_bytes(
            self.tensor_chunk_size,
            local_allocation=self.parser.maximum_allocation_size,
            local_packet=self.parser.maximum_packet_size,
            remote_allocation=self.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE),
            remote_packet=self.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE),
            encrypted=self._encryption_active,
            local_encrypted_record=self.parser.maximum_encrypted_record_size,
            remote_encrypted_record=self.remote_limit(
                EpAuthPacketHeader.MAXIMUM_ENCRYPTED_RECORD_SIZE
            ),
        )

    @property
    def lease_parity(self) -> LeaseParity:
        """The low bit of the lease ids this side allocates (docs/tensor-arguments.md, "Lease
        ids"): 0 when it opened the connection, 1 when it accepted it."""
        return lease_parity(self._direction != "responder")

    @property
    def peer_lease_parity(self) -> LeaseParity:
        """The low bit of the lease ids the peer allocates."""
        return 1 if self.lease_parity == 0 else 0

    # ---- lifecycle ------------------------------------------------------------------------

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        registry: TypeRegistry | None = None,
        parser: ParserConfiguration | None = None,
        domain: str | None = None,
        authentication_timeout: float | None = 30.0,
        connect_timeout: float | None = 30.0,
        warehouse: Warehouse | None = None,
        authentication_mode: AuthenticationMode = AuthenticationMode.NONE,
        encryption_mode: EncryptionMode = EncryptionMode.NONE,
        authentication_provider: AuthenticationProvider | None = None,
        authentication_protocol: str = "password-sha3-v1",
        identity: str | None = None,
        responder_identity: str | None = None,
        encryption_providers: Iterable[EncryptionProvider] | None = None,
        maximum_tensor_size: int = 0,
        tensor_chunk_size: int = 1024 * 1024,
        tensor_fetch_window: int = 4,
        inline_tensor_limit: int = 0,
        maximum_argument_load: int = 256 * 1024 * 1024,
        maximum_result_load: int = 256 * 1024 * 1024,
        maximum_leased_bytes: int = 256 * 1024 * 1024,
        maximum_leases: int = 1024,
        lease_idle_timeout: float = 60.0,
        maximum_pending_lease_reads: int = 64,
        lease_copies: LeaseCopies | str | bool = LeaseCopies.RESULTS,
        lease_read_window: int = 4,
        lease_stall_timeout: float = 30.0,
    ) -> EpConnection:
        """Open a client connection to ``url`` (``ws://``, ``wss://``, ``ep://``, ``eps://`` or
        ``tcp://``), run the handshake, and return once the session is established.

        By default the handshake is anonymous. For an authenticated session give an
        ``authentication_mode``, a provider for the protocol (here, or registered on
        ``warehouse``) and the ``identity`` to prove; ``encryption_mode`` additionally encrypts
        everything after the handshake (``pip install esiur[crypto]``).

        ``maximum_tensor_size``, ``tensor_chunk_size`` and ``tensor_fetch_window`` decide how
        tensors the node sends without their elements are loaded, and ``inline_tensor_limit``
        and the lease settings how tensors above the limits travel as arguments and return
        values (see the attributes)."""
        endpoint = normalize_endpoint(url)
        socket_url = websocket_url(endpoint)
        scheme = urlsplit(socket_url).scheme
        socket: ISocket
        if scheme == "tcp":
            socket = TcpSocket()
        elif scheme in ("ws", "wss"):
            socket = WebSocketSocket(
                maximum_message_size=(parser or ParserConfiguration()).maximum_encrypted_record_size
                or None
            )
        else:
            raise ValueError(f"Unsupported EP transport '{scheme}'.")

        connection = cls(
            registry=registry,
            parser=parser,
            authentication_timeout=authentication_timeout,
            warehouse=warehouse,
            authentication_mode=authentication_mode,
            encryption_mode=encryption_mode,
            authentication_provider=authentication_provider,
            authentication_protocol=authentication_protocol,
            identity=identity,
            responder_identity=responder_identity,
            encryption_providers=encryption_providers,
            maximum_tensor_size=maximum_tensor_size,
            tensor_chunk_size=tensor_chunk_size,
            tensor_fetch_window=tensor_fetch_window,
            inline_tensor_limit=inline_tensor_limit,
            maximum_argument_load=maximum_argument_load,
            maximum_result_load=maximum_result_load,
            maximum_leased_bytes=maximum_leased_bytes,
            maximum_leases=maximum_leases,
            lease_idle_timeout=lease_idle_timeout,
            maximum_pending_lease_reads=maximum_pending_lease_reads,
            lease_copies=lease_copies,
            lease_read_window=lease_read_window,
            lease_stall_timeout=lease_stall_timeout,
        )
        connection._host_name = urlsplit(socket_url).hostname
        connection.start_initiator_handshake(domain or urlsplit(socket_url).hostname or "")
        connection.assign(socket)
        try:
            await asyncio.wait_for(socket.connect(socket_url), connect_timeout)
            await connection.when_ready()
        except BaseException:
            connection.close()
            raise
        return connection

    def assign(self, socket: ISocket) -> None:
        """Attach a socket and route its events here. A socket that is already established
        starts the handshake (or serves the responder) straight away."""
        self._socket = socket
        socket.receiver = self
        if socket.state == SocketState.ESTABLISHED:
            self.network_connect(socket)

    def start_initiator_handshake(self, domain: str = "") -> None:
        """Begin the client-side handshake, which runs once the socket is established; await
        :meth:`when_ready` for its end."""
        self._authenticated = False
        self._session_established = False
        self._direction = "initiator"
        if domain:
            self.domain = domain
        self._authentication_handler = None
        self._remote_headers.clear()
        self._local_headers.clear()
        if self.domain:
            self._local_headers[EpAuthPacketHeader.DOMAIN] = self.domain
        self._ready = asyncio.get_running_loop().create_future()
        # Whoever is waiting reports a failure; one nobody awaits must not warn.
        self._ready.add_done_callback(lambda f: f.cancelled() or f.exception())
        self._restart_deadline()

    def start_responder_handshake(self) -> None:
        """Begin the server-side handshake: wait for the peer's ``Initialize``."""
        self._authenticated = False
        self._session_established = False
        self._direction = "responder"
        self._authentication_handler = None
        self._remote_headers.clear()
        self._local_headers.clear()
        self._local_identity = None
        self._remote_identity = None
        self._session_key = None
        self._restart_deadline()

    async def when_ready(self) -> None:
        """Wait for the handshake to complete; raises ``AsyncException`` if it fails."""
        if self._ready is not None:
            await asyncio.shield(self._ready)

    def close(self) -> None:
        """Close the connection. Pending requests fail with ``HOST_NOT_REACHABLE``."""
        self._cancel_deadline()
        if self._socket is not None:
            self._socket.close()

    async def wait_closed(self) -> None:
        await self._closed.wait()

    async def __aenter__(self) -> EpConnection:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.close()
        if self._socket is not None:
            await self.wait_closed()

    # ---- socket events --------------------------------------------------------------------

    def network_connect(self, sender: ISocket) -> None:
        if sender is not self._socket:
            return
        if self._direction == "initiator" and not self._authenticated:
            self._declare()

    def network_close(self, sender: ISocket) -> None:
        if sender is not self._socket:
            return
        self._cancel_deadline()
        # Both lease tables end with the session, before the pending requests fail, so a load
        # in flight fails with TRANSFER_FAILED and every handle of the session is dead from now
        # on.
        self.leases.close()
        closed = AsyncException(
            ErrorType.MANAGEMENT, ExceptionCode.HOST_NOT_REACHABLE, "Connection closed."
        )
        if self._ready is not None and not self._ready.done():
            self._ready.set_exception(
                AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.HOST_NOT_REACHABLE,
                    "Connection closed during handshake.",
                )
            )
        # The requests of every load are gone with the connection.
        for resource in list(self._attached.values()):
            resource._connection_lost(closed)
        self._attached.clear()
        self._needed.clear()
        if self._hosted is not None:
            self._hosted.close()
        pending, self._requests = list(self._requests.values()), {}
        for request in pending:
            if request.ordered is not None:
                # Nothing is left to be in order with.
                self._run_ordered(request.ordered, None, closed)
                if not request.future.done():
                    request.future.set_result(None)
            elif not request.future.done():
                request.future.set_exception(closed)
        for task in list(self._tasks):
            task.cancel()
        if self._authenticated and self._authentication_provider is not None:
            self._run_provider_hook("logout")  # after the cancelling, so an async hook runs
        self._closed.set()
        for handler in list(self.on_close):
            try:
                handler(self)
            except Exception:
                logger.exception("EP on_close handler failed")

    def network_receive(self, sender: ISocket, data: bytes) -> None:
        if sender is not self._socket or sender.state == SocketState.CLOSED:
            return
        self._buffer += data
        try:
            self._drain()
        except ParserError as error:
            # Malformed or oversized input: the stream cannot be resynchronized.
            log = logger.warning if isinstance(error, ParserLimitError) else logger.error
            log("EP closing a connection after a protocol violation: %s", error)
            self.close()

    def _drain(self) -> None:
        """Handle every whole frame (packet, or encrypted record) at the front of the buffer.

        The length of the next frame is read from the buffer itself, without copying it; a frame
        is copied out, once, only when all of it has arrived. Each frame is handled from its own
        immutable snapshot, so a packet's TDU, and every tensor received as a view over it, stays
        valid after the buffer moves on. A packet of 8 MiB that arrives in 64 KiB reads is copied
        once, not on every read."""
        buffer = self._buffer
        offset = 0
        try:
            while offset < len(buffer) and self.is_connected:
                # The kind of frame is decided per frame: a packet can turn encryption on.
                with memoryview(buffer) as view:
                    length = self._frame_length(view, offset, len(view))
                if length <= 0:
                    break
                frame = _snapshot(buffer, offset, offset + length)
                offset += length
                self._handle_frame(frame)
        finally:
            del buffer[:offset]

    def _frame_length(self, data: memoryview, offset: int, ends: int) -> int:
        """The length of the frame at ``offset`` when all of it is in ``data[:ends]``; ``0`` or
        less while more bytes are needed. Reads the frame's header and its value's length only;
        a malformed or oversized declaration raises ``ParserError`` as handling it would."""
        if self._decrypt_inbound:
            if ends - offset < _RECORD_HEADER_SIZE:
                return 0
            length: int = struct.unpack_from(">I", data, offset)[0]
            limit = self.parser.maximum_encrypted_record_size
            if limit and length > limit:
                raise ParserLimitError(f"An encrypted record of {length} bytes exceeds {limit}.")
            total = _RECORD_HEADER_SIZE + length
            return total if ends - offset >= total else 0
        # Measuring does not decode the value; the frame is parsed again from its snapshot.
        packet: EpAuthPacket | EpPacket = (
            self._auth_packet if not self._authenticated else self._packet
        )
        limit = self.parser.maximum_packet_size
        return packet.parse(data, offset, ends, maximum_payload_length=limit)

    def _handle_frame(self, frame: bytes) -> None:
        """Handle one whole frame, from the snapshot it owns."""
        ends = len(frame)
        limit = self.parser.maximum_packet_size
        if self._decrypt_inbound:
            self._receive_record(frame, 0, ends)
        elif not self._authenticated:
            self._auth_packet.parse(frame, 0, ends, maximum_payload_length=limit)
            self._handle_auth_packet(self._auth_packet)
        else:
            self._packet.parse(frame, 0, ends, maximum_payload_length=limit)
            self._dispatch(self._packet)

    # ---- sending --------------------------------------------------------------------------

    def _receive_record(self, message: bytes, offset: int, ends: int) -> int:
        """Decrypt and dispatch one encrypted record; returns the bytes consumed, or ``0``
        when more are needed (or the connection was closed)."""
        remaining = ends - offset
        if remaining < _RECORD_HEADER_SIZE:
            return 0
        length: int = struct.unpack_from(">I", message, offset)[0]
        limit = self.parser.maximum_encrypted_record_size
        if limit and length > limit:
            raise ParserLimitError(f"An encrypted record of {length} bytes exceeds {limit}.")
        total = _RECORD_HEADER_SIZE + length
        if remaining < total:
            return 0
        assert self._cipher is not None
        try:
            plaintext = self._cipher.decrypt(message[offset + _RECORD_HEADER_SIZE : offset + total])
        except Exception as error:
            self._fail_authentication(error, suppress_send=True)
            return 0
        self._dispatch_plaintext(plaintext)
        return total

    def _dispatch_plaintext(self, plaintext: bytes) -> None:
        """Dispatch every packet of a decrypted record. The record arrived whole, so a
        truncated packet is a protocol error, not a wait for more bytes."""
        offset, ends = 0, len(plaintext)
        limit = self.parser.maximum_packet_size
        while offset < ends and self.is_connected:
            if not self._authenticated:
                consumed = self._auth_packet.parse(
                    plaintext, offset, ends, maximum_payload_length=limit
                )
                if consumed <= 0:
                    raise ParserError("Truncated encrypted auth packet.")
                offset += consumed
                self._handle_auth_packet(self._auth_packet)
            else:
                consumed = self._packet.parse(
                    plaintext, offset, ends, maximum_payload_length=limit
                )
                if consumed <= 0:
                    raise ParserError("Truncated encrypted packet.")
                offset += consumed
                self._dispatch(self._packet)

    def send(self, message: bytes) -> None:
        """Write raw, already-composed bytes to the socket, as one encrypted record once
        encryption is active."""
        if self._socket is None:
            raise AsyncException(
                ErrorType.MANAGEMENT, ExceptionCode.HOST_NOT_REACHABLE, "Connection closed."
            )
        if self._encryption_active and self._cipher is not None:
            limit = self.remote_limit(EpAuthPacketHeader.MAXIMUM_ENCRYPTED_RECORD_SIZE)
            overhead = (
                self._encryption_provider.maximum_record_overhead
                if self._encryption_provider is not None
                else 0
            )
            if limit and len(message) + overhead > limit:
                raise AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.PARSER_LIMIT_EXCEEDED,
                    f"Encrypted record would exceed the peer's advertised {limit}-byte limit.",
                )
            protected = self._cipher.encrypt(message)
            message = struct.pack(">I", len(protected)) + protected
        self._socket.send(message)

    def send_request(
        self,
        action: EpPacketRequest | int,
        *args: Any,
        on_progress: Callable[[int, int], Any] | None = None,
        on_warning: Callable[[int, str], Any] | None = None,
        on_propagated: Callable[[Any], Any] | None = None,
        on_chunk: Callable[[Any], Any] | None = None,
        resolve_resources: bool = True,
        ordered: Callable[[Any, AsyncException | None], None] | None = None,
    ) -> asyncio.Future[Any]:
        """Send a request now and return a future for the peer's answer.

        No arguments are sent as no value, one as itself, several as a list. A failure (the
        connection is down, the arguments cannot be composed, the peer refuses) is raised when
        the future is awaited, as an :class:`~esiur.core.AsyncException`. Cancelling the future
        abandons the request; a late reply is dropped. Resource references in the result are
        attached and returned as :class:`EpResource` proxies unless ``resolve_resources`` is
        false, which leaves them as :class:`~esiur.data.ResourceId`.

        With ``ordered`` the answer is not delivered through the future (which then only
        completes with ``None``): ``ordered(result, error)`` is called in the order of the
        notifications of this connection, after every notification that precedes the reply on
        the wire and before every later one.
        """
        return self._request(
            action,
            lambda: self._compose_args(args),
            on_progress=on_progress,
            on_warning=on_warning,
            on_propagated=on_propagated,
            on_chunk=on_chunk,
            resolve_resources=resolve_resources,
            ordered=ordered,
        )

    def send_call(
        self,
        action: EpPacketRequest | int,
        target: Sequence[Any],
        arguments: Sequence[Any] | Mapping[int, Any] | TypedMap = (),
        *,
        resolve_resources: bool = True,
        leased: bool = False,
        return_type: Tru | None = None,
        function_name: str | None = None,
        deadline: float | None = None,
    ) -> asyncio.Future[Any]:
        """Send a call request (``InvokeFunction``, ``StaticCall``, ``ProcedureCall``) and
        return a future for its answer, as :meth:`send_request` does (docs/tensor-arguments.md,
        "Caller"). Its value is ``[target..., Arguments, Leases]``: ``arguments`` is a sequence,
        sent as the positional list, or a mapping of argument index (0 to 255) to value, sent as
        the indexed ``TypedMap<UInt8, Dynamic>``.

        A tensor argument, or a field of a record or an element of a
        :class:`~esiur.data.TypedTuple` that is an argument, is sent inline or leased by the
        sender's rule: leased when it is above the peer's allocation limit or
        ``inline_tensor_limit``, or when the tensors inline would pass half of the peer's packet
        limit. Its lease is served until the call ends. A :class:`TensorLease` received on this
        session is returned to its owner, and one of another connection is loaded first.

        A ``Leased`` result is checked against ``return_type`` (``function_name`` names it in the
        message) and loaded, within ``maximum_result_load``; with ``leased`` the future resolves at
        once with handles in place of the leased tensors, and releasing them is the caller's
        job. Cancelling the future, or the task that awaits it, gives the call up: its argument
        leases end with ``LeaseEnded``, and a ``Leased`` reply that arrives later is released. A
        call that was sent and has no ending reply yet is also cancelled at the node with
        ``TerminateExecution`` (docs/call-deadline.md, "Cancel"), whose answer is not waited for;
        the awaiting code sees ``asyncio.CancelledError``.

        ``deadline`` is the seconds the call may take, loading a leased result included
        (docs/call-deadline.md); a fraction of a millisecond is dropped. Then it fails here with
        ``DEADLINE_EXCEEDED``, whether or not its function ran, and the node, which is told, does
        not run it any more, or cancels it and drops its result. ``None`` is no deadline; one
        that is not above 0 fails the call at once."""
        started = monotonic_now()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        try:
            milliseconds = call_deadline(deadline)
            if milliseconds == 0:
                raise deadline_exceeded(0)
        except (AsyncException, TypeError, ValueError) as error:
            future.set_exception(AsyncException.from_error(error))
            return future
        if not self.is_connected:
            future.set_exception(
                AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.HOST_NOT_REACHABLE,
                    "Connection is not available.",
                )
            )
            return future
        try:
            keys, values = _call_arguments(arguments)
        except (TypeError, ValueError) as error:
            future.set_exception(AsyncException.from_error(error))
            return future
        # A QuantizedTensor argument that breaks a rule of its own fails the call here, before
        # anything is leased or sent, with Execution RUNTIME_EXCEPTION and the rule's message
        # (docs/tensor-quantized.md, "Validation").
        try:
            validate_quantized_arguments(values)
        except QuantizedTensorError as error:
            future.set_exception(AsyncException.from_error(error))
            return future

        callback_id = self._next_callback_id()
        state = _CallState(int(action), object(), leased, return_type, function_name)
        pending = _Pending(future, resolve=resolve_resources, call=state)
        self._requests[callback_id] = pending
        # The future cancelled while the request is pending is the caller giving up.
        future.add_done_callback(lambda done: self._give_up_if_cancelled(callback_id, pending))
        if milliseconds is not None:
            state.deadline = _CallDeadline(started + milliseconds / 1000, milliseconds)
            timer = DeadlineTimer(
                state.deadline.ends_at, lambda: self._call_deadline_passed(callback_id, pending)
            )
            future.add_done_callback(lambda done: timer.stop())

        # The handles of this session among the arguments are pinned now, not when the call is
        # composed: a release while other handles load waits for the call's end, as it would
        # without them (docs/tensor-arguments.md, "Caller", step 5).
        positions = [lease_positions(value, self.registry) for value in values]
        state.pinned = [
            slot.value
            for position in positions
            for slot in position.slots
            if isinstance(slot.value, TensorLease) and self.leases.is_session_handle(slot.value)
        ]
        self.leases.pin_handles(state.pinned)

        # Handles of another connection are loaded first and then sent as any tensor (rule 4).
        foreign: list[LeaseSlot] = []
        for position in positions:
            for slot in position.slots:
                handle = slot.value
                if not isinstance(handle, TensorLease) or self.leases.is_session_handle(handle):
                    continue
                if handle.is_dead:
                    self._fail_call(callback_id, pending, _closed_handle(handle))
                    return future
                foreign.append(slot)
        if not foreign:
            self._compose_call(callback_id, pending, target, keys, values)
        else:
            if state.deadline is not None:
                state.deadline.waited = True
            self._spawn(
                self._load_foreign_then_compose(
                    callback_id, pending, target, keys, positions, foreign
                )
            )
        return future

    def invoke_with(
        self,
        instance_id: int,
        index: int,
        arguments: Sequence[Any] | Mapping[int, Any] | TypedMap = (),
        *,
        leased: bool = False,
        return_type: Tru | None = None,
        function_name: str | None = None,
        deadline: float | None = None,
    ) -> asyncio.Future[Any]:
        """Call function ``index`` of the peer's resource ``instance_id`` with the arguments in
        either form (a sequence, or a mapping of argument index to value) and the options of
        :meth:`send_call`."""
        return self.send_call(
            EpPacketRequest.INVOKE_FUNCTION,
            (UInt32(instance_id), UInt16(index)),
            arguments,
            leased=leased,
            return_type=return_type,
            function_name=function_name,
            deadline=deadline,
        )

    def invoke_leased(self, instance_id: int, index: int, *args: Any) -> asyncio.Future[Any]:
        """As :meth:`invoke`, with the handle API (docs/tensor-arguments.md, "Caller", step 5):
        a leased result resolves at once with a :class:`TensorLease` in place of each leased
        tensor, and nothing is read. The caller releases the handles (``release()``, or ``with``
        the handle); the node's idle timeout ends one that is not."""
        return self.invoke_with(instance_id, index, args, leased=True)

    def static_call_leased(self, type_id: int, index: int, *args: Any) -> asyncio.Future[Any]:
        """As :meth:`static_call`, with the handle API of :meth:`invoke_leased`."""
        return self.send_call(
            EpPacketRequest.STATIC_CALL, (UInt64(type_id), UInt16(index)), args, leased=True
        )

    async def _load_foreign_then_compose(
        self,
        callback_id: int,
        pending: _Pending,
        target: Sequence[Any],
        keys: list[int] | None,
        positions: list[Any],
        foreign: list[LeaseSlot],
    ) -> None:
        """Load the handles of other connections among a call's arguments, then compose it; a
        load that fails fails the call with ``TRANSFER_FAILED``, and nothing is sent."""
        for slot in foreign:
            handle: TensorLease = slot.value
            try:
                slot.replacement = await handle.load()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                if self._requests.get(callback_id) is pending:
                    self._fail_call(
                        callback_id,
                        pending,
                        _lease_transfer_failed(
                            f"Lease {handle.lease_id} could not be loaded: {_message_of(error)}"
                        ),
                    )
                return
            if self._requests.get(callback_id) is not pending:
                return  # given up, or closed, while loading
        self._compose_call(
            callback_id, pending, target, keys, [position.rebuild() for position in positions]
        )

    def _compose_call(
        self,
        callback_id: int,
        pending: _Pending,
        target: Sequence[Any],
        keys: list[int] | None,
        values: list[Any],
    ) -> None:
        """Decide the call's leases, register them, compose the call and send it. The call's
        argument leases end, and its pins with them, on every path that fails it."""
        state = pending.call
        assert state is not None
        try:
            deadline = state.deadline
            if deadline is not None and deadline.waited:
                # What is left, never less than there is: the node's clock may run longer than
                # this side's.
                left = math.ceil((deadline.ends_at - monotonic_now()) * 1000)
                if left <= 0:
                    raise deadline_exceeded(deadline.milliseconds)
                deadline.milliseconds = min(left, deadline.milliseconds)
            prepared, _, returned = self._prepare_leases(values, call=state.token)
            # What is returned to its owner stays pinned until the call ends; the rest was
            # pinned only while the call waited for its loads.
            early, state.pinned = state.pinned, returned
            self.leases.pin_handles(state.pinned)
            self.leases.unpin_handles(early)
            arguments: list[Any] | dict[int, Any] = (
                dict(zip(keys, prepared, strict=True)) if keys is not None else prepared
            )
            composed = compose_call_request(
                target,
                arguments,
                types=self.registry,
                resources=self._compose_resource,
                sender_parity=self.lease_parity,
                maximum_allocation_size=self.remote_limit(
                    EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE
                ),
                maximum_packet_size=self.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE),
                deadline=deadline.milliseconds if deadline is not None else None,
            )
            state.sent = True
            self.send(EpPacket.compose_request(state.action, callback_id, composed.value))
        except Exception as error:
            self._fail_call(callback_id, pending, _composition_failure(error))

    def _prepare_leases(
        self, values: Sequence[Any], *, call: object | None
    ) -> tuple[list[Any], list[int], list[TensorLease]]:
        """Decide, for the values of a message in positions 5 to 8, which tensors are leased
        (docs/tensor-arguments.md, "Sender: head or inline"): a handle of this session is
        returned to its owner, and a tensor is leased by the rule of
        :func:`~esiur.data.leases.plan_leases`. The leases are registered here, before the
        message is queued: argument leases of ``call``, or result leases without it.

        Returns the values with a :class:`~esiur.data.LeaseRef` where a head goes, the ids
        registered and the handles returned. Raises ``TRANSFER_FAILED`` for a handle that cannot
        be composed and :class:`~esiur.data.RemoteParserLimitError` when the leases would pass
        this side's bounds."""
        positions = [lease_positions(value, self.registry) for value in values]
        # An array is not converted to choose: a tensor that goes inline is composed from what
        # the code gave, and one that is leased is converted once, below.
        tensors: list[tuple[LeaseSlot, Any, int, int]] = []
        returned: list[TensorLease] = []
        # The offsets of the ragged values returned to their owner, which travel with their
        # heads (docs/tensor-ragged.md, "Leases").
        handle_offsets: list[int] = []
        for position in positions:
            for slot in position.slots:
                value = slot.value
                if not isinstance(value, TensorLease):
                    tensors.append((slot, value, *_lease_sizes(value)))
                    continue
                if value.is_dead:
                    raise _closed_handle(value)
                if (
                    self.leases.is_session_handle(value)
                    and not value.is_released
                    and not value.is_ended
                ):
                    # A return to owner: the owner's own id, and no element moves.
                    slot.replacement = LeaseRef(value.lease_id, value.head)
                    returned.append(value)
                    ragged = value.head.ragged
                    handle_offsets.append(ragged.content_length if ragged is not None else 0)
                    continue
                # A handle released or ended here, or one of another connection: its loaded copy.
                loaded = value._record.loaded
                if loaded is None:
                    state = "released" if value.is_released else "ended"
                    raise _lease_transfer_failed(
                        f"Lease {value.lease_id} is {state} and was not loaded; it cannot be sent."
                    )
                tensors.append((slot, loaded, *_lease_sizes(loaded)))

        # A ragged value is sized by its content length; its offsets stay inline when it is
        # leased (docs/tensor-ragged.md, "Leases").
        plan = plan_leases(
            [length for _, _, length, _ in tensors] + [0] * len(handle_offsets),
            [offsets for _, _, _, offsets in tensors] + handle_offsets,
            maximum_allocation_size=self.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE),
            maximum_packet_size=self.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE),
            inline_tensor_limit=self.inline_tensor_limit,
        )
        # Sender rule 6: the offsets do not fit, leased or not.
        if plan.refused:
            raise RemoteParserLimitError(
                "The offsets of the ragged values of the message pass the peer's limits, "
                "whatever is leased."
            )
        sources: list[Any] = []
        converted: list[Tensor] = []
        targets: list[LeaseSlot] = []
        for (slot, source, _, _), lease in zip(tensors, plan.leased, strict=False):
            if lease:
                tensor = region_target(source)
                assert tensor is not None
                sources.append(source)
                converted.append(tensor)
                targets.append(slot)
            else:
                slot.replacement = source
        ids = (
            self.leases.register_owned_leases(sources, call=call, tensors=converted)
            if sources
            else []
        )
        for slot, lease_id in zip(targets, ids, strict=True):
            slot.replacement = self.leases.owned_lease_ref(lease_id)
        return [position.rebuild() for position in positions], ids, returned

    def _fail_call(self, callback_id: int, pending: _Pending, error: AsyncException) -> None:
        """Fail a call that is still pending: it is forgotten, and its argument leases end."""
        if self._requests.get(callback_id) is pending:
            del self._requests[callback_id]
        if pending.call is not None:
            self._end_call_state(pending.call)
        self._settle_error(pending, error)

    def _give_up_if_cancelled(self, callback_id: int, pending: _Pending) -> None:
        """The caller gives a call up (docs/tensor-arguments.md, "Caller", step 3): cancelling
        its future while it is pending forgets it, so a late reply is one to an unknown id, and
        ends its argument leases with ``LeaseEnded``, so a node still loading them stops and
        never runs the function.

        It is also how a call is cancelled (docs/call-deadline.md, "Cancel"): a call that was
        sent and has no ending reply yet is ended at the node with ``TerminateExecution``, and
        neither answer is waited for. A call cancelled before it is sent, while handles of
        another connection load, or after its ending reply, while its result decodes or loads,
        tells the node nothing."""
        if not pending.future.cancelled():
            return
        unanswered = self._requests.get(callback_id) is pending
        self._give_up_call(callback_id, pending)
        state = pending.call
        if unanswered and state is not None and state.sent and self.is_connected:
            self._terminate_call(callback_id)

    def _terminate_call(self, callback_id: int) -> None:
        """Send ``TerminateExecution`` for a call this side gave up. Its answer is ignored:
        ``NOT_ALLOWED`` from a node that cancels only streams, or none at a close."""
        try:
            terminated = self.send_request(
                EpPacketRequest.TERMINATE_EXECUTION, UInt32(callback_id), resolve_resources=False
            )
        except Exception:
            logger.debug("EP could not cancel a call", exc_info=True)
            return
        terminated.add_done_callback(lambda done: done.cancelled() or done.exception())

    def _give_up_call(self, callback_id: int, pending: _Pending) -> None:
        if self._requests.get(callback_id) is not pending:
            return
        del self._requests[callback_id]
        state = pending.call
        if state is None:
            return
        self.leases.end_call_leases(state.token, give_up=True)
        self.leases.unpin_handles(state.pinned)
        state.pinned = []

    def _call_deadline_passed(self, callback_id: int, pending: _Pending) -> None:
        """The deadline of a call passed before it resolved (docs/call-deadline.md, "Caller"):
        the caller gives it up, with what it has of a leased result."""
        state = pending.call
        if pending.future.done() or state is None or state.deadline is None:
            return
        self._settle_error(pending, deadline_exceeded(state.deadline.milliseconds))
        self._give_up_call(callback_id, pending)
        self.leases.release_handles(state.result)

    def _end_call_state(self, state: _CallState) -> None:
        """The call ended with a reply or a failure: its argument leases end, with no packet."""
        self.leases.end_call_leases(state.token)
        self.leases.unpin_handles(state.pinned)
        state.pinned = []

    def _request(
        self,
        action: EpPacketRequest | int,
        compose_value: Callable[[], bytes | None],
        *,
        on_progress: Callable[[int, int], Any] | None = None,
        on_warning: Callable[[int, str], Any] | None = None,
        on_propagated: Callable[[Any], Any] | None = None,
        on_chunk: Callable[[Any], Any] | None = None,
        resolve_resources: bool = True,
        ordered: Callable[[Any, AsyncException | None], None] | None = None,
    ) -> asyncio.Future[Any]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()

        def refuse(error: AsyncException) -> asyncio.Future[Any]:
            if ordered is not None:
                # Later, so the caller is never called back from inside its own call.
                loop.call_soon(self._run_ordered, ordered, None, error)
                future.set_result(None)
            else:
                future.set_exception(error)
            return future

        if not self.is_connected:
            return refuse(
                AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.HOST_NOT_REACHABLE,
                    "Connection is not available.",
                )
            )
        callback_id = self._next_callback_id()
        self._requests[callback_id] = _Pending(
            future, on_progress, on_warning, on_propagated, on_chunk, resolve_resources, ordered
        )
        try:
            self.send(EpPacket.compose_request(action, callback_id, compose_value()))
        except Exception as error:
            self._requests.pop(callback_id, None)
            return refuse(_composition_failure(error))

        def forget_if_cancelled(done: asyncio.Future[Any]) -> None:
            if done.cancelled():
                self._requests.pop(callback_id, None)

        future.add_done_callback(forget_if_cancelled)
        return future

    def _next_callback_id(self) -> int:
        while True:
            self._callback_counter = self._callback_counter % _MAXIMUM_CALLBACK_ID + 1
            if self._callback_counter not in self._requests:
                return self._callback_counter

    # ---- what the lease tables use --------------------------------------------------------

    def _send_composed_request(
        self, action: EpPacketRequest | int, value: bytes | None
    ) -> tuple[int, asyncio.Future[Any]]:
        """Send a request whose value is composed already and keep it pending under its
        callback id; its reply is delivered as it is parsed, with no resource attached. Raises
        when the connection cannot send."""
        if not self.is_connected:
            raise AsyncException(
                ErrorType.MANAGEMENT, ExceptionCode.HOST_NOT_REACHABLE, "Connection is not available."
            )
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        callback_id = self._next_callback_id()
        self._requests[callback_id] = _Pending(future, resolve=False)
        try:
            self.send(EpPacket.compose_request(action, callback_id, value))
        except BaseException:
            self._requests.pop(callback_id, None)
            raise
        return callback_id, future

    def _forget_request(self, callback_id: int) -> None:
        """Forget a pending request: a late reply to it is ignored, as one to an unknown id
        is."""
        pending = self._requests.pop(callback_id, None)
        if pending is not None and not pending.future.done():
            pending.future.cancel()

    def _unsent_bytes(self) -> int:
        """Bytes handed to the socket and not written yet; 0 when the socket cannot tell."""
        counter = getattr(self._socket, "unsent_bytes", None)
        if not callable(counter):
            return 0
        try:
            unsent = counter()
        except Exception:
            return 0
        return unsent if isinstance(unsent, int) and unsent > 0 else 0

    #: How long the sender guard waits for a socket that reports no drain before it looks at
    #: the unsent bytes again, in seconds.
    GUARD_POLL_INTERVAL = 0.05

    async def _wait_for_drain(self) -> None:
        """Wait until the socket has written some of what it holds, or a poll interval has
        passed. Only the sender guard's task waits here, never the packet reader."""
        poll = self.GUARD_POLL_INTERVAL
        before = self._unsent_bytes()
        drain = getattr(self._socket, "drain", None)
        if callable(drain):
            try:
                await asyncio.wait_for(drain(), poll)
            except asyncio.TimeoutError:
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("EP socket drain failed", exc_info=True)
            if self._unsent_bytes() < before:
                return
        # Drained below the socket's own mark but not below the guard's: look again later.
        await asyncio.sleep(poll)

    def _own_read_bound(self) -> int:
        """The bytes of one lease read this side sends at most: the smaller of its allocation
        limit, half its packet limit and, encrypted, half its record limit. 0 is no bound."""
        bound = 0
        limits = [
            (self.parser.maximum_allocation_size, 1),
            (self.parser.maximum_packet_size, 2),
        ]
        if self._encryption_active:
            limits.append((self.parser.maximum_encrypted_record_size, 2))
        for limit, divisor in limits:
            if limit > 0 and (bound == 0 or limit // divisor < bound):
                bound = limit // divisor
        return bound

    def _remote_allocation(self) -> int:
        """The peer's ``MaximumAllocationSize``; 0 is no limit."""
        return self.remote_limit(EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE)

    def send_reply(self, action: EpPacketReply | int, callback_id: int, *args: Any) -> None:
        """Answer a peer's request."""
        self.send(EpPacket.compose_reply(action, callback_id, self._compose_args(args)))

    def send_notification(self, action: EpPacketNotification | int, *args: Any) -> None:
        """Send a notification, which expects no reply."""
        self.send(EpPacket.compose_notification(action, self._compose_args(args)))

    def send_error(
        self, type: ErrorType, callback_id: int, code: int, message: str = ""
    ) -> None:
        """Answer a request with an error: ``MANAGEMENT`` and ``EXCEPTION`` end it, ``WARNING``
        does not."""
        if type != ErrorType.WARNING and self._hosted is not None:
            # An error answers a call this node serves: it can no longer be cancelled.
            self._hosted.answered(callback_id)
        action = {
            ErrorType.MANAGEMENT: EpPacketReply.PERMISSION_ERROR,
            ErrorType.EXCEPTION: EpPacketReply.EXECUTION_ERROR,
        }.get(type, EpPacketReply.WARNING)
        self.send_reply(action, callback_id, int(code), message)

    def send_progress(self, callback_id: int, value: int, maximum: int) -> None:
        self.send_reply(EpPacketReply.PROGRESS, callback_id, value, maximum)

    def _compose_args(self, args: tuple[Any, ...]) -> bytes | None:
        """The value of a packet: nothing, the one argument, or a list of them. A tensor the
        peer would refuse to allocate, or a value above its packet limit, is refused here with
        the Management error ``PARSER_LIMIT_EXCEEDED`` and nothing is sent."""
        if not args:
            return None
        try:
            tdu = compose(
                args[0] if len(args) == 1 else list(args),
                types=self.registry,
                resources=self._compose_resource,
                maximum_allocation_size=self.remote_limit(
                    EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE
                ),
            )
        except RemoteParserLimitError as error:
            raise _composition_failure(error) from error
        limit = self.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE)
        if limit:
            size = ParsedTdu.measure(tdu, 0, len(tdu), 0).payload_length
            if size > limit:
                raise AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.PARSER_LIMIT_EXCEEDED,
                    f"Composed packet payload of {size} bytes exceeds the peer's advertised "
                    f"{limit}-byte limit.",
                )
        return tdu

    def decode(self, tdu: ParsedTdu | None) -> Any:
        """Decode the value of a received packet (``None`` when it carried none)."""
        if tdu is None:
            return None
        return parse(tdu.tdu_bytes, types=self.registry, **self.parser.parse_limits())

    def _decode_notification(self, action: int, tdu: ParsedTdu | None) -> Any:
        """Decode the values of a resource notification. The value of a ``PropertyModified``
        and of a ``PropertyRegionModified`` is the state of a property, one of the positions
        where a tensor may arrive without its elements; it is read as a head there and nowhere
        else. A value this version cannot decode comes back as an
        :class:`~esiur.data.UndecodableValue`, and the items after the value are left out."""
        if tdu is None:
            return None
        return parse_notification(
            tdu.tdu_bytes,
            value_index=_VALUE_INDEX[action],
            allow_head=action in _STATE_NOTIFICATIONS,
            # The value of a PropertyRegionModified is a region of a values tensor, never a
            # ragged head (docs/tensor-ragged.md, "Heads").
            allow_ragged=action == EpPacketNotification.PROPERTY_MODIFIED,
            types=self.registry,
            **self.parser.parse_limits(),
        )

    # ---- inbound packets ------------------------------------------------------------------

    def _dispatch(self, packet: EpPacket) -> None:
        if packet.method == EpPacketMethod.REPLY:
            self._dispatch_reply(packet.action, packet.callback_id, packet.tdu)
        elif packet.method == EpPacketMethod.REQUEST:
            self._process_request(packet.action, packet.callback_id, packet.tdu)
        elif packet.method == EpPacketMethod.NOTIFICATION:
            if packet.action == EpPacketNotification.LEASE_ENDED:
                # Handled at the connection level, outside the queue that orders the
                # notifications of resources (docs/tensor-arguments.md, "Notification:
                # LeaseEnded").
                self.leases.receive_lease_ended(packet.tdu)
            elif packet.action in (
                EpPacketNotification.PROPERTY_MODIFIED,
                EpPacketNotification.PROPERTY_REGION_MODIFIED,
                EpPacketNotification.EVENT_OCCURRED,
            ):
                self._resource_notification(packet.action, packet.tdu)
            elif self.on_notification is not None:
                self._run_handler(self.on_notification, self, packet.action, packet.tdu)
        # Extension packets carry nothing this version understands.

    def _process_request(self, action: int, callback_id: int, tdu: ParsedTdu | None) -> None:
        if action == EpPacketRequest.KEEP_ALIVE:
            self._answer_keep_alive(callback_id, tdu)
            return
        if action == EpPacketRequest.GET_LEASE_REGION:
            # A lease read is the connection's too, so a pure client serves the leases of its
            # calls; no manager sees it (docs/tensor-arguments.md, "Request: GetLeaseRegion").
            self.leases.serve_read(callback_id, tdu)
            return
        if self._hosted is not None:
            serving = self._hosted.serve(action, callback_id, tdu)
            if serving is not None:
                self._spawn(serving)
                return
        if self.on_request is not None:
            self._run_request_handler(self.on_request, action, callback_id, tdu)
            return
        if action not in _KNOWN_REQUESTS:
            # A request this library does not know is answered, so that a peer that sends a
            # later addition to the protocol is told and does not wait.
            self.send_error(
                ErrorType.MANAGEMENT,
                callback_id,
                ExceptionCode.NOT_SUPPORTED,
                f"Request 0x{action:02X} is not supported.",
            )
            return
        # esiur-ts leaves a request nobody handles unanswered, so the peer waits forever.
        self.send_error(
            ErrorType.MANAGEMENT,
            callback_id,
            ExceptionCode.NOT_IMPLEMENTED,
            "This node does not handle that request.",
        )

    def _answer_keep_alive(self, callback_id: int, tdu: ParsedTdu | None) -> None:
        """Answer a ``KeepAlive``, ``[Time, Interval]``: the peer's UTC time and the
        milliseconds since its previous keep-alive. The reply is ``[Time, Jitter]``: the UTC
        time here, and how far the time since the previous keep-alive arrived is from
        ``Interval``, in milliseconds; 0 for the first."""
        try:
            values = self.decode(tdu)
        except (ParserError, NotImplementedError) as error:
            self._refuse_request(ErrorType.MANAGEMENT, callback_id, ExceptionCode.PARSE_ERROR, error)
            return
        interval = values[1] if isinstance(values, list) and len(values) >= 2 else None
        if (
            interval is None
            or not isinstance(values[0], dt.datetime)
            or isinstance(interval, bool)
            or not isinstance(interval, int)
            or interval < 0
        ):
            self._refuse_request(
                ErrorType.MANAGEMENT,
                callback_id,
                ExceptionCode.PARSE_ERROR,
                "A keep-alive carries a time and an interval.",
            )
            return
        arrived = time.monotonic()
        jitter = 0
        if self._last_keep_alive is not None:
            elapsed = int((arrived - self._last_keep_alive) * 1000)
            jitter = min(abs(elapsed - interval), 0xFFFF_FFFF)
        self._last_keep_alive = arrived
        try:
            self.send_reply(
                EpPacketReply.COMPLETED,
                callback_id,
                dt.datetime.now(dt.timezone.utc),
                UInt32(jitter),
            )
        except Exception:
            logger.debug("EP could not answer a keep-alive", exc_info=True)

    def _refuse_request(
        self, kind: ErrorType, callback_id: int, code: ExceptionCode, reason: object
    ) -> None:
        """Answer a request with an error; a connection that can no longer send is not one
        anybody waits on."""
        try:
            self.send_error(kind, callback_id, code, str(reason))
        except Exception:
            logger.debug("EP could not answer a request with an error", exc_info=True)

    def _run_request_handler(
        self, handler: RequestHandler, action: int, callback_id: int, tdu: ParsedTdu | None
    ) -> None:
        """Run the application's request handler. One that raises has not answered, and every
        request is answered: the peer is told, as it is for a failing function."""

        def failed(error: Exception) -> None:
            logger.exception("EP handler failed", exc_info=error)
            self._refuse_request(
                ErrorType.EXCEPTION,
                callback_id,
                ExceptionCode.RUNTIME_EXCEPTION,
                f"{type(error).__name__}: {error}",
            )

        try:
            result = handler(self, action, callback_id, tdu)
        except Exception as error:
            failed(error)
            return
        if not inspect.isawaitable(result):
            return

        async def run() -> None:
            try:
                await result
            except asyncio.CancelledError:
                raise
            except Exception as error:
                failed(error)

        self._spawn(run())

    def _run_handler(self, handler: Callable[..., Any], *args: Any) -> None:
        try:
            result = handler(*args)
        except Exception:
            logger.exception("EP handler failed")
            return
        if inspect.isawaitable(result):
            self._spawn(result)

    def _spawn(self, awaitable: Awaitable[Any]) -> asyncio.Task[None]:
        async def run() -> None:
            try:
                await awaitable
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("EP handler failed")

        task = asyncio.get_running_loop().create_task(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _share(self, work: Coroutine[Any, Any, _T]) -> asyncio.Future[_T]:
        """Run ``work`` in a task of the connection, which only its close cancels, and then
        ``HOST_NOT_REACHABLE`` is its outcome. What it gives is waited for with
        :func:`_outcome_of`, by any number of callers."""
        loop = asyncio.get_running_loop()
        outcome: asyncio.Future[_T] = loop.create_future()
        # Whoever waits reports a failure; one nobody awaits must not warn.
        outcome.add_done_callback(lambda f: f.cancelled() or f.exception())
        task = loop.create_task(work)
        self._tasks.add(task)

        def ended(done: asyncio.Task[_T]) -> None:
            self._tasks.discard(done)
            if done.cancelled():
                outcome.set_exception(
                    AsyncException(
                        ErrorType.MANAGEMENT,
                        ExceptionCode.HOST_NOT_REACHABLE,
                        "Connection closed.",
                    )
                )
            elif (error := done.exception()) is not None:
                outcome.set_exception(error)
            else:
                outcome.set_result(done.result())

        task.add_done_callback(ended)
        return outcome

    async def _complete(self, work: Coroutine[Any, Any, _T]) -> _T:
        """Run ``work``, which must not be cut halfway, to its end: a caller that is cancelled,
        by the deadline of a call it runs for, stops waiting and the work goes on."""
        return await _outcome_of(self._share(work))

    def _dispatch_reply(self, action: int, callback_id: int, tdu: ParsedTdu | None) -> None:
        pending = self._requests.get(callback_id)
        if pending is None:
            if action == EpPacketReply.LEASED:
                # A call this side gave up: its leases are released, not left to the idle
                # timeout (docs/tensor-arguments.md, "Caller", step 3).
                self._release_leased_reply(tdu)
            return  # abandoned, or already answered
        try:
            if action == EpPacketReply.COMPLETED:
                del self._requests[callback_id]
                # A call ends at its ending reply, and its argument leases with it; Completed
                # returns none of them.
                if pending.call is not None:
                    self._end_call_state(pending.call)
                decoded_before = well_known_records_decoded()
                value = self.decode(tdu)
                # The result of a call is checked as it meets the caller: a QuantizedTensor in it
                # that breaks a rule of its own, the value or one at any depth, fails the call
                # locally (docs/tensor-quantized.md, "Validation").
                refused = (
                    _quantized_refusal(value, well_known_records_decoded() != decoded_before)
                    if pending.call is not None
                    else None
                )
                if refused is not None:
                    self._settle_error(pending, refused)
                    return
                if pending.resolve and _has_remote_reference(value):
                    self._spawn(self._settle_resolved(pending, value))
                else:
                    self._settle(pending, value)
            elif action == EpPacketReply.LEASED:
                self._reply_leased(callback_id, pending, tdu)
            elif action in (EpPacketReply.PERMISSION_ERROR, EpPacketReply.EXECUTION_ERROR):
                del self._requests[callback_id]
                if pending.call is not None:
                    self._end_call_state(pending.call)
                kind = (
                    ErrorType.MANAGEMENT
                    if action == EpPacketReply.PERMISSION_ERROR
                    else ErrorType.EXCEPTION
                )
                code, message = _error_fields(self.decode(tdu))
                self._settle_error(pending, AsyncException(kind, code, message))
            elif action == EpPacketReply.PROPAGATED:
                _notify(pending.on_propagated, self.decode(tdu))
            elif action == EpPacketReply.CHUNK:
                _notify(pending.on_chunk, self.decode(tdu))
            elif action == EpPacketReply.WARNING:
                _notify(pending.on_warning, *_error_fields(self.decode(tdu)))
            elif action == EpPacketReply.PROGRESS:
                values = _as_list(self.decode(tdu))
                _notify(pending.on_progress, _int_at(values, 0), _int_at(values, 1))
            elif action == EpPacketReply.STREAM:
                pass  # only announces that chunks follow
            else:
                # A reply code of a later version. What it means is not known, so neither is
                # whether the request has ended: it ends here and never stays pending.
                del self._requests[callback_id]
                if pending.call is not None:
                    self._end_call_state(pending.call)
                self._settle_error(
                    pending,
                    AsyncException(
                        ErrorType.MANAGEMENT,
                        ExceptionCode.NOT_SUPPORTED,
                        f"Reply 0x{action:02X} is not supported.",
                    ),
                )
        except (ParserError, NotImplementedError) as error:
            self._requests.pop(callback_id, None)
            if pending.call is not None:
                self._end_call_state(pending.call)
            self._settle_error(pending, _reply_decode_failure(error))

    # ---- Leased replies ---------------------------------------------------------------------

    def _read_leased(self, tdu: ParsedTdu | None) -> LeasedReplyRead:
        if tdu is None:
            raise CallValueError(LeaseErrors.call_items(0, 2))
        return read_leased_reply(
            tdu.tdu_bytes,
            0,
            sender_parity=self.peer_lease_parity,
            types=self.registry,
            **self.parser.parse_limits(),
        )

    def _release_leased_reply(self, tdu: ParsedTdu | None) -> None:
        """Release the leases a ``Leased`` reply names, when nothing waits for its value."""
        try:
            read = self._read_leased(tdu)
        except Exception:
            return  # nothing this side can name; the node's idle timeout ends them
        self.leases.release_ids([ref.lease_id for ref in read.leases])

    def _reply_leased(self, callback_id: int, pending: _Pending, tdu: ParsedTdu | None) -> None:
        """A ``Leased`` reply (docs/tensor-arguments.md, "Reply: Leased", "Caller", steps 3 to
        5): it ends a call. One that answers any other request fails it with ``PARSE_ERROR``,
        and its leases are released."""
        del self._requests[callback_id]
        state = pending.call
        if state is None or not is_leased_answerable(state.action):
            self._settle_error(
                pending,
                AsyncException(
                    ErrorType.MANAGEMENT,
                    ExceptionCode.PARSE_ERROR,
                    "A Leased reply answers a call of a function that does not stream.",
                ),
            )
            self._release_leased_reply(tdu)
            return

        try:
            read = self._read_leased(tdu)
        except Exception as error:
            self._end_call_state(state)
            self._settle_error(pending, _reply_decode_failure(error))
            return

        # Returns to owner first, while the call's argument leases are live: a reply may return
        # an argument lease of the call it answers (docs/tensor-arguments.md, "Lease ids").
        values: dict[LeaseRef, Any] = {}
        held: list[tuple[LeaseRef, TensorLease]] = []
        failure: AsyncException | None = None
        for ref in read.leases:
            try:
                if ref.returned:
                    source = self.leases.returned_value(ref.lease_id)
                    if source is None:
                        raise _lease_transfer_failed(LeaseErrors.lease_not_found(ref.lease_id))
                    values[ref] = source
                else:
                    handle = self.leases.create_handle(ref, "result")
                    held.append((ref, handle))
                    values[ref] = handle
            except Exception as error:
                failure = AsyncException.from_error(error)
                break
        self._end_call_state(state)

        handles = [handle for _, handle in held]
        if failure is not None or pending.future.done():
            # The ids of the peer that no handle was made for are released with the handles.
            named = {handle.lease_id for handle in handles}
            self.leases.release_handles(handles)
            self.leases.release_ids(
                [
                    ref.lease_id
                    for ref in read.leases
                    if not ref.returned and ref.lease_id not in named
                ]
            )
            if failure is not None:
                self._settle_error(pending, failure)
            return

        state.result = handles

        # A QuantizedTensor result is checked by its own rules from its heads' descriptors,
        # before anything is read; one that fails releases the result's leases
        # (docs/tensor-quantized.md, "Heads and leases").
        def passes_its_rules() -> bool:
            refused = _quantized_refusal(read.value, read.well_known)
            if refused is None:
                return True
            self.leases.release_handles(handles)
            self._settle_error(pending, refused)
            return False

        if state.leased:
            if passes_its_rules():
                self._settle_value(pending, replace_lease_refs(read.value, values.__getitem__))
            return

        # Before any read: the declared return type, and what a tensor here holds.
        for ref, _ in held:
            refused = self._refuse_result_head(state, ref.position.member, ref.head)
            if refused is not None:
                self.leases.release_handles(handles)
                self._settle_error(pending, refused)
                return
        # Then the record's own rules, as the node runs its step 3 before its step 4; then
        # maximum_result_load, in the load below.
        if not passes_its_rules():
            return

        # A caller that gives up while the result loads releases what is left of it.
        def given_up(done: asyncio.Future[Any]) -> None:
            if done.cancelled():
                self.leases.release_handles(handles)

        pending.future.add_done_callback(given_up)
        asyncio.get_running_loop().create_task(
            self._load_leased_result(pending, read, values, held)
        )

    async def _load_leased_result(
        self,
        pending: _Pending,
        read: LeasedReplyRead,
        values: dict[LeaseRef, Any],
        held: list[tuple[LeaseRef, TensorLease]],
    ) -> None:
        """Load the leased tensors of a result within ``maximum_result_load``, releasing each
        lease as its load completes, and resolve the call with the loaded value
        (docs/tensor-arguments.md, "Caller", step 4)."""
        try:
            tensors = await self.leases.load_result([handle for _, handle in held])
        except asyncio.CancelledError:
            self._settle_error(pending, _lease_transfer_failed("Connection closed."))
            raise
        except Exception as error:
            self._settle_error(pending, AsyncException.from_error(error))
            return
        for (ref, _), tensor in zip(held, tensors, strict=True):
            values[ref] = decoded_value(tensor)
        self._settle_value(pending, replace_lease_refs(read.value, values.__getitem__))

    def _settle_value(self, pending: _Pending, value: Any) -> None:
        if pending.resolve and _has_remote_reference(value):
            self._spawn(self._settle_resolved(pending, value))
        else:
            self._settle(pending, value)

    def _refuse_result_head(
        self, state: _CallState, member: int | None, head: TensorHead
    ) -> AsyncException | None:
        """Why a head of a result cannot be loaded here (docs/tensor-arguments.md, "Caller", step
        4): the declared return type refuses it, or it is more than a tensor holds here; ``None``
        when it can be."""
        name = state.function_name or "the function"
        place = place_of_head(f"Return value of `{name}`", state.return_type, member, self.registry)
        declared = declared_at(state.return_type, member, self.registry)
        mismatch = describe_head_mismatch(declared, head)
        if mismatch is not None:
            return AsyncException(
                ErrorType.EXCEPTION, ExceptionCode.RUNTIME_EXCEPTION, f"{place} {mismatch}."
            )
        if head.byte_length > _MAXIMUM_LOADED_BYTES:
            return AsyncException(
                ErrorType.MANAGEMENT,
                ExceptionCode.PARSER_LIMIT_EXCEEDED,
                f"{place}: {head} has more elements than a tensor holds here.",
            )
        return None

    async def _settle_resolved(self, pending: _Pending, value: Any) -> None:
        try:
            self._settle(pending, await self._resolve_value(value))
        except asyncio.CancelledError:  # the connection closed meanwhile
            self._settle_error(
                pending,
                AsyncException(
                    ErrorType.MANAGEMENT, ExceptionCode.HOST_NOT_REACHABLE, "Connection closed."
                ),
            )
            raise
        except Exception as error:
            self._settle_error(pending, AsyncException.from_error(error))

    def _settle(self, pending: _Pending, value: Any) -> None:
        if pending.ordered is not None:
            self._in_order(pending.ordered, value, None)
            value = None
        if not pending.future.done():
            pending.future.set_result(value)

    def _settle_error(self, pending: _Pending, error: AsyncException) -> None:
        if pending.ordered is not None:
            self._in_order(pending.ordered, None, error)
            if not pending.future.done():
                pending.future.set_result(None)
        elif not pending.future.done():
            pending.future.set_exception(error)

    def _in_order(self, action: Callable[..., None], *args: Any) -> None:
        """Run ``action`` in the order of the resource notifications of this connection: now,
        unless a notification is still waiting for the resources its value refers to."""
        previous = self._notifications
        if previous is None or previous.done():
            self._run_ordered(action, *args)
        else:
            self._notifications = self._spawn(self._queued_action(previous, action, args))

    async def _queued_action(
        self, previous: asyncio.Task[None], action: Callable[..., None], args: tuple[Any, ...]
    ) -> None:
        await asyncio.gather(previous, return_exceptions=True)
        self._run_ordered(action, *args)

    @staticmethod
    def _run_ordered(action: Callable[..., None], *args: Any) -> None:
        try:
            action(*args)
        except Exception:
            logger.exception("EP ordered reply handler failed")

    # ---- remote resources -----------------------------------------------------------------

    def _compose_resource(self, value: Any) -> ResourceId | None:
        """How a resource object is written to this peer. A proxy this connection attached is
        the peer's own resource (a ``LocalResource`` reference from the receiver's view); a
        resource of this node's warehouse is one the peer attaches to (a ``RemoteResource``)."""
        if isinstance(value, EpResource):
            if value.connection is not self:
                raise ValueError(
                    "A resource attached through another connection cannot be sent here."
                )
            return ResourceId(True, value.instance_id)
        if isinstance(value, Resource):
            instance = value.instance
            if self.warehouse is None or instance is None or instance.warehouse is not self.warehouse:
                raise ValueError("Only resources hosted by this connection's warehouse can be sent.")
            return ResourceId(False, instance.id)
        return None

    def compose_value(self, value: Any) -> bytes:
        """One value as a TDU, the way it is written to this peer."""
        return compose(value, types=self.registry, resources=self._compose_resource)

    async def get(self, link: str) -> EpResource:
        """Resolve a resource link on the peer (``"sys/greeter"``) and attach to it."""
        return await self.attach(await self.get_resource_id(link))

    async def get_resource_id(self, link: str) -> int:
        """The instance id of the resource at ``link``."""
        found = await self.send_request(
            EpPacketRequest.GET_RESOURCE_ID_BY_LINK, link, resolve_resources=False
        )
        if isinstance(found, ResourceId):
            return found.id
        if isinstance(found, int) and not isinstance(found, bool):
            return found
        raise AsyncException(
            ErrorType.MANAGEMENT,
            ExceptionCode.PARSE_ERROR,
            "GetResourceIdByLink did not return a resource id.",
        )

    async def attach(self, instance_id: int) -> EpResource:
        """Attach to the peer's resource ``instance_id``: fetch its type and current property
        values, and start receiving its notifications. Attaching again returns the same proxy."""
        existing = self._attached.get(instance_id)
        if existing is not None:
            return existing
        inflight = self._attaching.get(instance_id)
        if inflight is None or inflight.done():
            # In a task of its own, so that a caller that is cancelled takes nothing from the
            # others, and the peer's attachment does not outlive what is known of it here.
            self._needed.pop(instance_id, None)
            inflight = self._share(self._attach(instance_id))
            self._attaching[instance_id] = inflight
            inflight.add_done_callback(lambda done: self._attach_ended(instance_id, done))
        return await _outcome_of(inflight)

    def _attach_ended(self, instance_id: int, attach: asyncio.Future[EpResource]) -> None:
        if self._attaching.get(instance_id) is attach:
            del self._attaching[instance_id]
            self._needed.pop(instance_id, None)

    async def _attach(self, instance_id: int) -> EpResource:
        reply = await self.send_request(
            EpPacketRequest.ATTACH_RESOURCE, instance_id, resolve_resources=False
        )
        # [type id, generation, revision, link, hops, property values]
        if not isinstance(reply, list) or len(reply) < 5:
            raise _malformed("AttachResource did not return the resource's description.")
        type_id = _as_int(reply[0])
        cursor = _cursor(reply[1], reply[2])
        typedef = await self._typedef_of(instance_id, type_id)
        resource = EpResource(
            self,
            instance_id,
            typedef,
            type_id=typedef.id or type_id,
            cursor=cursor,
            link=reply[3] if isinstance(reply[3], str) else "",
            hops=_as_int(reply[4]),
        )
        # Published before its values are decoded, so a value that refers back to this
        # resource resolves to it instead of waiting for an attach that is waiting on it.
        self._needed[instance_id] = resource
        raw = reply[5] if len(reply) > 5 else None
        if isinstance(raw, bytes):
            await self._apply_snapshot(resource, raw)
        self._attached[instance_id] = resource
        # Tensors within the connection's bound are loaded before the attach completes, so
        # code that reads the property finds them.
        await resource._load_wanted()
        return resource

    async def _apply_snapshot(self, resource: EpResource, raw: bytes) -> None:
        for index, age, date, value in await self._read_snapshot(resource, raw):
            resource._set_snapshot(index, age, date, value)

    async def _read_snapshot(
        self, resource: EpResource, raw: bytes, *, tolerant: bool = False
    ) -> list[tuple[int, int, dt.datetime | None, Any]]:
        """Read the ``(age, date, value)`` triples, one per property in definition order. The
        value is the state of a property: a tensor the node sent without its elements is read
        as a :class:`~esiur.data.TensorHead` there, and nowhere inside it. With ``tolerant`` a
        value this version cannot decode is read as an :class:`~esiur.data.UndecodableValue`
        and the properties after it are still read."""
        state: list[tuple[int, int, dt.datetime | None, Any]] = []
        offset = 0
        limits = self.parser.parse_limits()
        for property_ in resource.typedef.properties:
            parts: list[Any] = []
            decoded_before = well_known_records_decoded()
            for position in range(3):
                reader = parse_state_with_length if position == 2 else parse_with_length
                try:
                    value, used = reader(raw, offset, types=self.registry, **limits)
                except (ParserError, NotImplementedError) as error:
                    if not tolerant or position != 2 or isinstance(error, ParserLimitError):
                        raise _decode_failure(error) from error
                    try:
                        measured = ParsedTdu.measure(
                            raw, offset, len(raw), self.parser.maximum_packet_size
                        )
                    except ParserError as limit:
                        raise _decode_failure(limit) from limit
                    if not measured.valid:
                        raise _decode_failure(error) from error
                    value, used = UndecodableValue(error), measured.total_length
                parts.append(value)
                offset += used
            age, date, value = parts
            # A QuantizedTensor that breaks its own rules, the value or one at any depth inside
            # it, fails the attach of the resource with the rule's message
            # (docs/tensor-quantized.md, "Validation").
            refused = _quantized_refusal(value, well_known_records_decoded() != decoded_before)
            if refused is not None:
                raise refused
            state.append(
                (
                    property_.index,
                    _as_int(age),
                    date if isinstance(date, dt.datetime) else None,
                    await self._resolve_value(value),
                )
            )
        return state

    def _start_resynchronization(self, resource: EpResource) -> None:
        """Fetch the whole state of a resource whose copy can no longer be trusted (a region
        update that does not fit it)."""

        async def run() -> None:
            try:
                await self._resynchronize(resource)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                # The properties stay marked, so the next update that cannot be applied asks again.
                resource._resynchronizing = False
                logger.warning(
                    "EP could not resynchronize resource %d: %s", resource.instance_id, error
                )
                resource._resume_loads()
                resource._resynchronization_ended(False)

        self._spawn(run())

    async def _resynchronize(self, resource: EpResource) -> None:
        # This library has no reattach yet, so the whole state comes from a detach and a new
        # attach. The proxy stays the attached one meanwhile.
        instance_id = resource.instance_id
        await self.send_request(EpPacketRequest.DETACH_RESOURCE, instance_id)
        try:
            reply = await self.send_request(
                EpPacketRequest.ATTACH_RESOURCE, instance_id, resolve_resources=False
            )
        except AsyncException as error:
            # The node no longer holds the attachment and refused a new one: the proxy would
            # wait for notifications that never come, so it is given up and the application
            # told.
            if not self._closed.is_set():
                self._lose_resource(resource, error)
            raise
        if not isinstance(reply, list) or len(reply) < 5:
            raise _malformed("AttachResource did not return the resource's description.")
        cursor = _cursor(reply[1], reply[2])
        raw = reply[5] if len(reply) > 5 else None
        # A value that still cannot be decoded keeps its last valid copy; the rest is merged.
        state = (
            await self._read_snapshot(resource, raw, tolerant=True)
            if isinstance(raw, bytes)
            else []
        )
        resource._merge_resynchronization(state, cursor)

    def _lose_resource(self, resource: EpResource, error: Exception) -> None:
        """A proxy the node no longer holds an attachment for."""
        logger.warning(
            "EP lost the attachment of resource %d: the node refused to attach it again: %s",
            resource.instance_id,
            error,
        )
        if self._attached.get(resource.instance_id) is resource:
            del self._attached[resource.instance_id]
        resource._lost(error)
        _notify(self.on_resource_lost, resource, error)

    async def _typedef_of(self, instance_id: int, type_id: int) -> TypeDef:
        """The definition of an attached resource's type: by the id the peer reported, and
        through the resource itself when the peer does not serve the type by id (it reports 0
        for a resource it relays)."""
        if type_id != 0:
            known = self._typedefs.get(type_id)
            if known is not None:
                return known
            try:
                return await self.fetch_typedef(type_id)
            except AsyncException:
                pass
        return await self.fetch_typedef_by_resource_id(instance_id)

    async def fetch_typedef(self, type_id: int) -> TypeDef:
        """A type's definition by the id the peer knows it by."""
        known = self._typedefs.get(type_id)
        if known is not None:
            return known
        if is_well_known_id(type_id):
            # Built in, never asked for (docs/tensor-quantized.md, "Well-known definitions").
            raise _malformed(f"TypeDef {type_id} is well-known and is never taken from a peer.")
        info = await self.send_request(EpPacketRequest.TYPEDEF_BY_ID, UInt64(type_id))
        return self._remember_typedef(info, type_id)

    async def fetch_typedef_by_resource_id(self, instance_id: int) -> TypeDef:
        """The definition of the type of the peer's resource ``instance_id``."""
        info = await self.send_request(EpPacketRequest.TYPEDEF_BY_RESOURCE_ID, instance_id)
        return self._remember_typedef(info, 0)

    def _remember_typedef(self, info: Any, requested_id: int) -> TypeDef:
        if isinstance(info, bytes):
            # esiur-ts sends the definition as raw data holding a complete TypeDef TDU.
            try:
                info = parse(info, types=self.registry, **self.parser.parse_limits())
            except (ParserError, NotImplementedError) as error:
                raise _decode_failure(error) from error
        if not isinstance(info, TypeDefInfo):
            raise _malformed("The peer did not return a TypeDef.")
        for type_id in (info.id, requested_id):
            if type_id and is_well_known_id(type_id):
                # A well-known definition is taken from the built-in table only: nothing a peer
                # sends for one is kept (docs/tensor-quantized.md, "Sync and caching").
                raise _malformed(f"TypeDef {type_id} is well-known and is never taken from a peer.")
        typedef = TypeDef(info)
        if info.id != 0:
            self._typedefs[info.id] = typedef
        elif requested_id != 0:
            self._typedefs[requested_id] = typedef
        return typedef

    def invoke(self, instance_id: int, index: int, *args: Any) -> asyncio.Future[Any]:
        """Call function ``index`` of the peer's resource ``instance_id``."""
        return self.send_call(
            EpPacketRequest.INVOKE_FUNCTION, (UInt32(instance_id), UInt16(index)), args
        )

    def static_call(self, type_id: int, index: int, *args: Any) -> asyncio.Future[Any]:
        """Call static function ``index`` of the peer's type ``type_id``; no resource is involved."""
        return self.send_call(EpPacketRequest.STATIC_CALL, (UInt64(type_id), UInt16(index)), args)

    def set_property(self, instance_id: int, index: int, value: Any) -> asyncio.Future[Any]:
        """Write property ``index`` of the peer's resource ``instance_id``."""
        return self.send_request(EpPacketRequest.SET_PROPERTY, instance_id, UInt16(index), value)

    async def set_property_region(
        self,
        instance_id: int,
        index: int,
        base_age: int | None,
        offset: Iterable[int],
        value: Any,
    ) -> int:
        """Write a part of tensor property ``index`` of the peer's resource ``instance_id``:
        ``value`` is a tensor whose shape is the size of the region at ``offset``. With
        ``base_age`` the write depends on the property being at that revision. Returns the
        revision the write was given."""
        revision = await self.send_request(
            EpPacketRequest.SET_PROPERTY_REGION,
            UInt32(instance_id),
            UInt16(index),
            None if base_age is None else UInt64(base_age),
            TypedList(t.u32, list(offset)),
            value,
            resolve_resources=False,
        )
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise _malformed("SetPropertyRegion did not return a revision.")
        return revision

    def get_property_region(
        self,
        instance_id: int,
        index: int,
        offset: Iterable[int],
        size: Iterable[int],
        completed: Callable[[int, Tensor], None],
        failed: Callable[[Exception], None],
    ) -> None:
        """Read a region of tensor property ``index`` of an attached resource of the peer.
        ``completed(age, region)`` or ``failed(error)`` is called in the order of the
        notifications of this connection: after every modification that precedes the answer on
        the wire and before every later one."""

        def ordered(result: Any, error: AsyncException | None) -> None:
            if error is not None:
                failed(error)
                return
            values = result if isinstance(result, list) else []
            age = values[0] if values else None
            if len(values) > 1 and isinstance(values[1], RaggedTensor):
                # A ragged value decodes, and is refused before the region is looked at
                # (docs/tensor-ragged.md, "Heads").
                failed(_malformed(ragged_region_value_message(values[1])))
                return
            region = as_tensor(values[1]) if len(values) > 1 else None
            if isinstance(age, bool) or not isinstance(age, int):
                failed(_malformed("The reply to a region read carried no age."))
            elif region is None:
                failed(_malformed("The reply to a region read carried no tensor."))
            else:
                completed(age, region)

        self.send_request(
            EpPacketRequest.GET_PROPERTY_REGION,
            UInt32(instance_id),
            UInt16(index),
            TypedList(t.u32, list(offset)),
            TypedList(t.u32, list(size)),
            resolve_resources=False,
            ordered=ordered,
        )

    async def subscribe(
        self, instance_id: int, index: int, after: ResourceCursor | None = None
    ) -> ResourceCursor:
        """Ask the peer to push event ``index`` of resource ``instance_id``. The peer rejects a
        second subscription to the same event, so callers must track their own (see
        :meth:`EpResource.on_event`). Occurrences it replays arrive before this returns."""
        after = after or ResourceCursor.empty()
        result = await self.send_request(
            EpPacketRequest.SUBSCRIBE,
            instance_id,
            UInt16(index),
            after.generation_bytes,
            UInt64(after.revision),
        )
        if self._notifications is not None and not self._notifications.done():
            # Not gathered: a caller that is cancelled must not take the notification with it.
            await asyncio.wait({self._notifications})
        if not isinstance(result, list) or len(result) < 2:
            raise _malformed("Subscribe did not return a cursor.")
        return _cursor(result[0], result[1])

    def unsubscribe(self, instance_id: int, index: int) -> asyncio.Future[Any]:
        """Stop the peer pushing event ``index`` of resource ``instance_id``."""
        return self.send_request(EpPacketRequest.UNSUBSCRIBE, instance_id, UInt16(index))

    async def detach(self, instance_id: int) -> None:
        """Stop receiving a resource's notifications; it keeps living for other peers."""
        # A detach the peer has made is recorded here whoever still waits for it.
        await self._complete(self._detach(instance_id))

    async def _detach(self, instance_id: int) -> None:
        await self.send_request(EpPacketRequest.DETACH_RESOURCE, instance_id)
        self._attached.pop(instance_id, None)

    async def _resolve_value(self, value: Any) -> Any:
        """Replace the peer's resource references in a decoded value with attached proxies."""
        if isinstance(value, ResourceId):
            return value if value.local else await self._resolve_resource(value.id)
        if not _has_remote_reference(value):
            return value
        if isinstance(value, list):
            return [await self._resolve_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple([await self._resolve_value(item) for item in value])
        if isinstance(value, dict):
            return {key: await self._resolve_value(item) for key, item in value.items()}
        return value

    async def _resolve_resource(self, instance_id: int) -> EpResource:
        return (
            self._attached.get(instance_id)
            or self._needed.get(instance_id)
            or await self.attach(instance_id)
        )

    def _resource_notification(self, action: int, tdu: ParsedTdu | None) -> None:
        """A ``PropertyModified`` or ``EventOccurred`` notification. Values that refer to
        resources are attached first, and nothing overtakes a notification still waiting for
        that, so listeners see changes in the order the peer made them."""
        decoded_before = well_known_records_decoded()
        try:
            values = self._decode_notification(action, tdu)
        except (ParserError, NotImplementedError) as error:
            logger.error("EP closing a connection after an undecodable notification: %s", error)
            self.close()
            return
        # The parser's note: a QuantizedTensor may be anywhere inside the value.
        nested = well_known_records_decoded() != decoded_before
        previous = self._notifications
        if (previous is None or previous.done()) and not _has_remote_reference(values):
            self._apply_notification(action, values, nested)
        else:
            self._notifications = self._spawn(
                self._queued_notification(previous, action, values, nested)
            )

    async def _queued_notification(
        self, previous: asyncio.Task[None] | None, action: int, values: Any, nested: bool
    ) -> None:
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        try:
            self._apply_notification(action, await self._resolve_value(values), nested)
        except Exception:
            logger.exception("EP closing a connection after a failed notification")
            self.close()

    def _apply_notification(self, action: int, values: Any, nested: bool = False) -> None:
        # [instance id, generation, revision, date, member index, value]; a region update
        # carries [..., member index, base age, offset, elements]. What a later version adds
        # follows the value, and is not read.
        try:
            region = action == EpPacketNotification.PROPERTY_REGION_MODIFIED
            if not isinstance(values, list) or len(values) < (8 if region else 6):
                raise ValueError(f"a notification carries {'eight' if region else 'six'} values")
            resource = self._attached.get(_as_int(values[0]))
            if resource is None:
                return  # detached, or still being attached
            cursor = _cursor(values[1], values[2])
            index = _as_int(values[4])
            if not 0 <= index <= 0xFFFF:
                return  # no type has such a member
            date = values[3] if isinstance(values[3], dt.datetime) else None
            value = values[7 if region else 5]
            if isinstance(value, UndecodableValue):
                # Something a later version sends. The notification is dropped and the
                # connection stays; the copy of a property is no longer the node's state.
                if action == EpPacketNotification.EVENT_OCCURRED:
                    logger.warning(
                        "EP dropped an occurrence of event %d of resource %d: its value "
                        "cannot be decoded (%s).",
                        index,
                        resource.instance_id,
                        value.error,
                    )
                else:
                    resource._discard_undecodable(index, cursor, value.error)
            elif not region and (refused := _quantized_refusal(value, nested)) is not None:
                # A QuantizedTensor that breaks its own rules, the value or one at any depth
                # inside it, is dropped: a property keeps its value and nothing is asked again,
                # since the node would send the same record (docs/tensor-quantized.md,
                # "Validation").
                logger.warning(
                    "EP dropped a notification of member %d of resource %d: %s",
                    index,
                    resource.instance_id,
                    refused.message,
                )
            elif region:
                resource._update_property_region(index, values[5], values[6], values[7], cursor, date)
            elif action == EpPacketNotification.PROPERTY_MODIFIED:
                resource._update_property(index, values[5], cursor, date)
            else:
                resource._apply_event(index, values[5], cursor)
        except (ValueError, AsyncException) as error:
            logger.error("EP closing a connection after a malformed notification: %s", error)
            self.close()

    def _notify_listener(self, listener: Callable[[Any], Any], value: Any) -> None:
        _notify(listener, value)

    # ---- handshake ------------------------------------------------------------------------

    def _declare(self) -> None:
        """Send the initiator's ``Initialize`` packet: the limits, and when asked for the
        encryption offer and the first step of the authentication."""
        try:
            headers = self._limit_headers() | self._local_headers
            if self.domain:
                headers[EpAuthPacketHeader.DOMAIN] = self.domain
            if self._encryption_mode != EncryptionMode.NONE:
                self._prepare_encryption_offer(headers)
            if self._authentication_mode != AuthenticationMode.NONE:
                handler = self._initiator_handler()
                first = handler.process(None)
                if first.ruling == AuthenticationRuling.FAILED:
                    raise AsyncException(
                        ErrorType.MANAGEMENT, ExceptionCode.ACCESS_DENIED, "Authentication failed."
                    )
                headers[EpAuthPacketHeader.AUTHENTICATION_PROTOCOL] = handler.protocol
                headers[EpAuthPacketHeader.AUTHENTICATION_DATA] = first.authentication_data
            self.send(
                EpAuthPacket.compose_initialize(
                    self._authentication_mode,
                    self._encryption_mode,
                    self._compose_auth_headers(headers),
                )
            )
        except Exception as error:
            self._fail_authentication(error)

    # ---- encryption negotiation -----------------------------------------------------------

    def _encryption_names(self) -> list[str]:
        names = list(self._encryption_providers)
        if self.warehouse is not None:
            names += [n for n in self.warehouse.encryption_provider_names if n not in names]
        if not names and self._direction == "initiator" and encryption_available():
            self._encryption_providers[AesEncryptionProvider.NAME] = AesEncryptionProvider()
            names = [AesEncryptionProvider.NAME]
        return names

    def _encryption_provider_named(self, name: str) -> EncryptionProvider | None:
        found = self._encryption_providers.get(name)
        if found is None and self.warehouse is not None:
            found = self.warehouse.try_get_encryption_provider(name)
        return found

    def _prepare_encryption_offer(self, headers: dict[int, Any]) -> None:
        """Initiator: offer the supported cipher names and a fresh nonce."""
        if self._authentication_mode == AuthenticationMode.NONE:
            raise ValueError("Session-key encryption requires an authenticated session.")
        if self._encryption_mode != EncryptionMode.ENCRYPT_WITH_SESSION_KEY:
            raise ValueError(f"Unsupported encryption mode `{int(self._encryption_mode)}`.")
        offered = [n for n in self._encryption_names() if self._encryption_provider_named(n)]
        if not offered:
            raise ValueError(
                "Encryption was requested but none of the offered providers are registered."
            )
        self._offered_encryption = offered
        nonce = secrets.token_bytes(32)
        for target in (self._local_headers, headers):
            target[EpAuthPacketHeader.SUPPORTED_CIPHERS] = offered
            target[EpAuthPacketHeader.CIPHER_NONCE] = nonce
        self._local_headers.pop(EpAuthPacketHeader.CIPHER_TYPE, None)

    def _negotiate_encryption(self, packet: EpAuthPacket, local: dict[int, Any]) -> bool:
        """Responder: pick an offered cipher this node has, and answer with it and a nonce."""
        requested = packet.encryption_mode
        if requested == EncryptionMode.NONE:
            self._encryption_mode = EncryptionMode.NONE
            return True
        if requested != EncryptionMode.ENCRYPT_WITH_SESSION_KEY:
            return self._reject_encryption("The requested encryption mode is not supported.")
        self._encryption_mode = EncryptionMode.ENCRYPT_WITH_SESSION_KEY
        if packet.auth_mode == AuthenticationMode.NONE:
            return self._reject_encryption("Session-key encryption requires authentication.")
        offered = _strings(self._remote_headers.get(EpAuthPacketHeader.SUPPORTED_CIPHERS))
        selected = next((n for n in offered if self._encryption_provider_named(n)), None)
        if selected is None:
            return self._reject_encryption("No mutually supported encryption provider is available.")
        if not _valid_nonce(self._remote_headers.get(EpAuthPacketHeader.CIPHER_NONCE)):
            return self._reject_encryption("The initiator did not supply a valid cipher nonce.")
        self._encryption_provider = self._encryption_provider_named(selected)
        supported = [n for n in self._encryption_names() if self._encryption_provider_named(n)]
        nonce = secrets.token_bytes(32)
        for target in (self._local_headers, local):
            target[EpAuthPacketHeader.SUPPORTED_CIPHERS] = supported
            target[EpAuthPacketHeader.CIPHER_TYPE] = selected
            target[EpAuthPacketHeader.CIPHER_NONCE] = nonce
        return True

    def _accept_encryption(self) -> bool:
        """Initiator: take the responder's cipher selection from its Acknowledge headers."""
        selected = self._remote_headers.get(EpAuthPacketHeader.CIPHER_TYPE)
        if self._encryption_mode == EncryptionMode.NONE:
            return selected is None or self._reject_encryption(
                "The responder selected encryption that was not requested."
            )
        if (
            not isinstance(selected, str)
            or not selected.strip()
            or selected not in self._offered_encryption
        ):
            return self._reject_encryption("The responder did not select an offered provider.")
        if not _valid_nonce(self._remote_headers.get(EpAuthPacketHeader.CIPHER_NONCE)):
            return self._reject_encryption("The responder did not supply a valid cipher nonce.")
        provider = self._encryption_provider_named(selected)
        if provider is None:
            return self._reject_encryption(
                f"Encryption provider `{selected}` is not registered locally."
            )
        self._encryption_provider = provider
        return True

    def _reject_encryption(self, message: str) -> bool:
        try:
            self._send_auth_data(EpAuthPacketMethod.ERROR_MUST_ENCRYPT, message)
        except Exception:
            logger.debug("EP could not report an encryption refusal", exc_info=True)
        self._fail_authentication(message, suppress_send=True)
        return False

    def _start_encryption(self) -> None:
        """Derive the session cipher and turn record protection on, both directions."""
        if self._cipher is not None:
            return
        key = self._session_key
        if not key:
            raise ValueError("The authentication provider did not derive a session key.")
        if self._encryption_provider is None:
            raise ValueError("No encryption provider was negotiated.")
        initiator = self._direction == "initiator"
        local, remote = self._local_headers, self._remote_headers
        nonce = EpAuthPacketHeader.CIPHER_NONCE
        initiator_nonce, responder_nonce = (
            (local.get(nonce), remote.get(nonce))
            if initiator
            else (remote.get(nonce), local.get(nonce))
        )
        if not isinstance(initiator_nonce, bytes) or not isinstance(responder_nonce, bytes):
            raise TypeError("Missing negotiated cipher nonce.")
        if initiator:
            offered = tuple(self._offered_encryption)
            protocol = self._authentication_handler.protocol if self._authentication_handler else ""
            selected = str(remote.get(EpAuthPacketHeader.CIPHER_TYPE))
            domain = self.domain
        else:
            offered = tuple(_strings(remote.get(EpAuthPacketHeader.SUPPORTED_CIPHERS)))
            protocol = str(remote.get(EpAuthPacketHeader.AUTHENTICATION_PROTOCOL) or "")
            selected = str(local.get(EpAuthPacketHeader.CIPHER_TYPE))
            domain = str(remote.get(EpAuthPacketHeader.DOMAIN) or "")
        self._cipher = self._encryption_provider.create_cipher(
            EncryptionContext(
                key=key,
                direction=(
                    AuthenticationDirection.INITIATOR
                    if initiator
                    else AuthenticationDirection.RESPONDER
                ),
                mode=self._encryption_mode,
                protocol=selected,
                offered_protocols=offered,
                authentication_mode=self._authentication_mode,
                authentication_protocol=protocol,
                domain=domain,
                initiator_nonce=initiator_nonce,
                responder_nonce=responder_nonce,
            )
        )
        self._decrypt_inbound = True
        self._encryption_active = True

    # ---- handshake ------------------------------------------------------------------------

    def _initiator_handler(self) -> AuthenticationHandler:
        if self._authentication_handler is not None:
            return self._authentication_handler
        provider = self._authentication_provider
        if provider is None and self.warehouse is not None:
            provider = self.warehouse.try_get_authentication_provider(self._authentication_protocol)
        if provider is None:
            raise AsyncException(
                ErrorType.MANAGEMENT, ExceptionCode.ACCESS_DENIED, "Authentication provider not found."
            )
        handler = provider.create_handler(
            AuthenticationContext(
                direction=AuthenticationDirection.INITIATOR,
                mode=self._authentication_mode,
                domain=self.domain,
                host_name=self._host_name,
                initiator_identity=self._local_identity,
                responder_identity=self._responder_identity,
            )
        )
        if handler is None:
            raise AsyncException(
                ErrorType.MANAGEMENT, ExceptionCode.NOT_SUPPORTED, "Authentication handler not found."
            )
        self._authentication_provider = provider
        self._authentication_handler = handler
        return handler

    def _require_handler(self) -> AuthenticationHandler:
        if self._authentication_handler is None:
            raise AsyncException(
                ErrorType.MANAGEMENT,
                ExceptionCode.ACCESS_DENIED,
                "Authentication handler is not initialized.",
            )
        return self._authentication_handler

    def _send_auth_headers(self, method: EpAuthPacketMethod, headers: dict[int, Any]) -> None:
        self.send(EpAuthPacket.compose_method(method, self._compose_auth_headers(headers)))

    def _handle_auth_initialize(self, packet: EpAuthPacket) -> None:
        if self._direction != "responder":
            raise AsyncException(
                ErrorType.MANAGEMENT, ExceptionCode.ACCESS_DENIED, "Unexpected Initialize packet."
            )
        self._remote_headers, remote_data = self._parse_auth_headers(packet)
        local = self._limit_headers() | self._local_headers
        if not self._negotiate_encryption(packet, local):
            return

        if packet.auth_mode == AuthenticationMode.NONE:
            if not self.allow_unauthorized:
                self._send_auth_data(
                    EpAuthPacketMethod.ERROR_TERMINATE, "Unauthorized access not allowed."
                )
                self._fail_authentication("Unauthorized access not allowed.", suppress_send=True)
                return
            self._send_auth_headers(EpAuthPacketMethod.SESSION_ESTABLISHED, local)
            self._authentication_mode = AuthenticationMode.NONE
            self._complete_authentication()
            return

        protocol = self._remote_headers.get(EpAuthPacketHeader.AUTHENTICATION_PROTOCOL)
        if not isinstance(protocol, str):
            self._refuse_authentication(local, "Authentication protocol is missing.")
            return
        provider = None
        if self.warehouse is not None:
            provider = self.warehouse.try_get_authentication_provider(protocol)
        if (
            provider is None
            and self._authentication_provider is not None
            and self._authentication_provider.default_name == protocol
        ):
            provider = self._authentication_provider
        if provider is None:
            self._refuse_authentication(local, "Authentication provider not found.")
            return

        self._authentication_mode = AuthenticationMode(packet.auth_mode)
        self._authentication_protocol = protocol
        self._authentication_provider = provider
        handler = provider.create_handler(
            AuthenticationContext(
                direction=AuthenticationDirection.RESPONDER,
                mode=self._authentication_mode,
                domain=str(self._remote_headers.get(EpAuthPacketHeader.DOMAIN) or self.domain or ""),
                host_name=self._host_name,
                materials=(AuthenticationMaterial(AuthenticationMaterialType.DATA, remote_data),),
            )
        )
        if handler is None:
            self._refuse_authentication(local, "Authentication handler not found.")
            return

        self._authentication_handler = handler
        result = handler.process(remote_data)
        local[EpAuthPacketHeader.AUTHENTICATION_DATA] = result.authentication_data
        if result.ruling == AuthenticationRuling.FAILED:
            self._send_auth_headers(EpAuthPacketMethod.DENIED, local)
            self._fail_authentication("Authentication failed.", suppress_send=True)
        elif result.ruling == AuthenticationRuling.IN_PROGRESS:
            self._send_auth_headers(EpAuthPacketMethod.PROCEED_TO_HANDSHAKE, local)
        else:
            self._send_auth_headers(EpAuthPacketMethod.SESSION_ESTABLISHED, local)
            self._complete_authentication(result)

    def _refuse_authentication(self, local: dict[int, Any], message: str) -> None:
        self._send_auth_headers(EpAuthPacketMethod.NOT_SUPPORTED, local)
        self._fail_authentication(message, suppress_send=True)

    def _handle_auth_acknowledge(self, packet: EpAuthPacket) -> None:
        if self._authentication_mode == AuthenticationMode.NONE:
            if packet.method == EpAuthPacketMethod.SESSION_ESTABLISHED:
                self._remote_headers, _ = self._parse_auth_headers(packet)
                self._complete_authentication()
            else:
                self._fail_authentication(self._read_auth_error_message(packet), suppress_send=True)
            return

        if packet.method in (EpAuthPacketMethod.DENIED, EpAuthPacketMethod.NOT_SUPPORTED):
            self._fail_authentication(self._read_auth_error_message(packet), suppress_send=True)
            return
        if packet.method not in (
            EpAuthPacketMethod.PROCEED_TO_HANDSHAKE,
            EpAuthPacketMethod.PROCEED_TO_FINAL_HANDSHAKE,
            EpAuthPacketMethod.SESSION_ESTABLISHED,
        ):
            return

        self._remote_headers, remote_data = self._parse_auth_headers(packet)
        if not self._accept_encryption():
            return
        result = self._require_handler().process(remote_data)
        if result.ruling == AuthenticationRuling.FAILED:
            self._fail_authentication("Authentication failed.")
        elif result.ruling == AuthenticationRuling.IN_PROGRESS:
            if packet.method == EpAuthPacketMethod.PROCEED_TO_HANDSHAKE:
                self._send_auth_data(EpAuthPacketMethod.HANDSHAKE, result.authentication_data)
            else:
                self._fail_authentication("Bad authentication protocol sequence.")
        else:
            self._store_authentication_result(result)
            if packet.method == EpAuthPacketMethod.SESSION_ESTABLISHED:
                self._complete_authentication(result)
            else:
                self._send_auth_data(EpAuthPacketMethod.FINAL_HANDSHAKE, result.authentication_data)

    def _handle_auth_action(self, packet: EpAuthPacket) -> None:
        if packet.method not in (EpAuthPacketMethod.HANDSHAKE, EpAuthPacketMethod.FINAL_HANDSHAKE):
            return
        result = self._require_handler().process(self.decode(packet.tdu))
        if result.ruling == AuthenticationRuling.FAILED:
            self._fail_authentication("Authentication failed.")
        elif result.ruling == AuthenticationRuling.IN_PROGRESS:
            self._send_auth_data(EpAuthPacketMethod.HANDSHAKE, result.authentication_data)
        else:
            self._store_authentication_result(result)
            if result.authentication_data is not None:
                self._send_auth_data(EpAuthPacketMethod.FINAL_HANDSHAKE, result.authentication_data)
            if (
                packet.method == EpAuthPacketMethod.FINAL_HANDSHAKE
                or result.authentication_data is None
            ):
                self.send(EpAuthPacket.compose_method(EpAuthPacketMethod.ESTABLISHED))
                self._complete_authentication(result)

    def _store_authentication_result(self, result: AuthenticationResult) -> None:
        self._session_established = True
        self._local_identity = result.local_identity
        self._remote_identity = result.remote_identity
        self._session_key = result.session_key

    def _complete_authentication(self, result: AuthenticationResult | None = None) -> None:
        if result is not None:
            self._store_authentication_result(result)
        self._session_established = True
        if self._encryption_mode != EncryptionMode.NONE:
            # Everything up to here was the last plaintext; from now on records are protected.
            try:
                self._start_encryption()
            except Exception as error:
                self._fail_authentication(error)
                return
        self._cancel_deadline()
        self._authenticated = True
        if self._ready is not None and not self._ready.done():
            self._ready.set_result(None)
        self._run_provider_hook("login")

    def _run_provider_hook(self, name: str) -> None:
        provider = self._authentication_provider
        if provider is None:
            return
        try:
            result = getattr(provider, name)(self.session)
            if inspect.isawaitable(result):
                self._spawn(result)
        except Exception:
            logger.exception("EP authentication provider %s hook failed", name)

    @property
    def session(self) -> AuthenticationSession:
        """What is known about the peer: identities, key, headers, encryption state. A new
        snapshot each time, sharing its ``variables`` with the connection."""
        return AuthenticationSession(
            authentication_mode=self._authentication_mode,
            local_headers=self._local_headers,
            remote_headers=self._remote_headers,
            local_identity=self._local_identity,
            remote_identity=self._remote_identity,
            key=self._session_key,
            authenticated=self._authenticated,
            variables=self._variables,
            encryption_mode=self._encryption_mode,
            encryption_active=self._encryption_active,
            remote_maximum_packet_size=self.remote_limit(EpAuthPacketHeader.MAXIMUM_PACKET_SIZE),
            remote_maximum_allocation_size=self.remote_limit(
                EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE
            ),
            remote_maximum_collection_items=self.remote_limit(
                EpAuthPacketHeader.MAXIMUM_COLLECTION_ITEMS
            ),
            remote_maximum_type_metadata_depth=self.remote_limit(
                EpAuthPacketHeader.MAXIMUM_TYPE_METADATA_DEPTH
            ),
            remote_maximum_encrypted_record_size=self.remote_limit(
                EpAuthPacketHeader.MAXIMUM_ENCRYPTED_RECORD_SIZE
            ),
        )

    @property
    def local_identity(self) -> str | None:
        """The identity this node proved (``None`` for an anonymous session)."""
        return self._local_identity

    @property
    def remote_identity(self) -> str | None:
        """The identity the peer proved (``None`` if it proved none)."""
        return self._remote_identity

    @property
    def session_key(self) -> bytes | None:
        """The secret the authentication protocol derived, if it derives one."""
        return self._session_key

    @property
    def is_encrypted(self) -> bool:
        return self._encryption_active

    def _limit_headers(self) -> dict[int, Any]:
        parser = self.parser
        return {
            EpAuthPacketHeader.VERSION: EP_PROTOCOL_VERSION,
            EpAuthPacketHeader.MAXIMUM_PACKET_SIZE: parser.maximum_packet_size,
            EpAuthPacketHeader.MAXIMUM_ALLOCATION_SIZE: parser.maximum_allocation_size,
            EpAuthPacketHeader.MAXIMUM_COLLECTION_ITEMS: parser.maximum_collection_items,
            EpAuthPacketHeader.MAXIMUM_TYPE_METADATA_DEPTH: parser.maximum_type_metadata_depth,
            EpAuthPacketHeader.MAXIMUM_ENCRYPTED_RECORD_SIZE: parser.maximum_encrypted_record_size,
            # In every header map that carries the version.
            EpAuthPacketHeader.FEATURES: TypedList(t.u16, list(EP_FEATURES)),
        }

    def _compose_auth_headers(self, headers: dict[int, Any]) -> bytes:
        return compose(TypedMap(t.u8, t.dynamic, dict(headers)), types=self.registry)

    def _handle_auth_packet(self, packet: EpAuthPacket) -> None:
        try:
            match packet.command:
                case EpAuthPacketCommand.INITIALIZE:
                    self._handle_auth_initialize(packet)
                case EpAuthPacketCommand.ACKNOWLEDGE:
                    self._handle_auth_acknowledge(packet)
                case EpAuthPacketCommand.ACTION:
                    self._handle_auth_action(packet)
                case EpAuthPacketCommand.EVENT:
                    self._handle_auth_event(packet)
        except Exception as error:
            self._fail_authentication(error)

    def _handle_auth_event(self, packet: EpAuthPacket) -> None:
        if packet.method == EpAuthPacketMethod.ESTABLISHED:
            if self._session_established:
                self._complete_authentication()
            else:
                self._fail_authentication("Authentication error.")
        elif packet.method in (
            EpAuthPacketMethod.ERROR_TERMINATE,
            EpAuthPacketMethod.ERROR_MUST_ENCRYPT,
            EpAuthPacketMethod.ERROR_RETRY,
        ):
            self._fail_authentication(self._read_auth_error_message(packet), suppress_send=True)

    def _send_auth_data(self, method: EpAuthPacketMethod, data: Any) -> None:
        tdu = None if data is None else compose(data, types=self.registry)
        self.send(EpAuthPacket.compose_method(method, tdu))

    def _parse_auth_headers(self, packet: EpAuthPacket) -> tuple[dict[int, Any], Any]:
        """The headers of an auth packet, and the authentication data among them."""
        value = self.decode(packet.tdu)
        if value is None:
            _require_protocol_version({})
            return {}, None
        if not isinstance(value, dict):
            raise AsyncException(
                ErrorType.MANAGEMENT,
                ExceptionCode.PARSE_ERROR,
                "Authentication headers must be a map.",
            )
        headers = {int(key): item for key, item in value.items()}
        _require_protocol_version(headers)
        return headers, headers.pop(EpAuthPacketHeader.AUTHENTICATION_DATA, None)

    def _read_auth_error_message(self, packet: EpAuthPacket) -> str:
        try:
            value = self.decode(packet.tdu)
        except (ParserError, NotImplementedError):
            return "Authentication error."
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and value.get(EpAuthPacketHeader.ERROR_MESSAGE) is not None:
            return str(value[EpAuthPacketHeader.ERROR_MESSAGE])
        return "Authentication error."

    def _fail_authentication(self, error: object, *, suppress_send: bool = False) -> None:
        self._cancel_deadline()
        exception = (
            error
            if isinstance(error, AsyncException)
            else AsyncException(ErrorType.MANAGEMENT, ExceptionCode.ACCESS_DENIED, str(error))
        )
        if self._ready is not None and not self._ready.done():
            self._ready.set_exception(exception)
        if not suppress_send:
            try:
                self._send_auth_data(EpAuthPacketMethod.ERROR_TERMINATE, exception.message)
            except Exception:
                logger.debug("EP could not report an authentication failure", exc_info=True)
        self.close()

    def _restart_deadline(self) -> None:
        self._cancel_deadline()
        if not self.authentication_timeout:
            return
        self._deadline = asyncio.get_running_loop().call_later(
            self.authentication_timeout, self._deadline_expired
        )

    def _deadline_expired(self) -> None:
        self._deadline = None
        if self._authenticated:
            return
        self._fail_authentication(
            AsyncException(
                ErrorType.MANAGEMENT,
                ExceptionCode.TIMEOUT,
                "Authentication did not complete before the configured deadline.",
            ),
            suppress_send=True,
        )

    def _cancel_deadline(self) -> None:
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None


def _has_remote_reference(value: Any) -> bool:
    """Whether a decoded value holds a reference to one of the peer's resources."""
    if isinstance(value, ResourceId):
        return not value.local
    if isinstance(value, list | tuple):
        return any(_has_remote_reference(item) for item in value)
    if isinstance(value, dict):
        return any(_has_remote_reference(item) for item in value.values())
    return False


_RECORD_HEADER_SIZE = 4


def _snapshot(buffer: bytearray, start: int, end: int) -> bytes:
    """An immutable copy of ``buffer[start:end]``: one copy (slicing the bytearray first would
    make two). Received tensors are views over it, so it is never written."""
    with memoryview(buffer) as view:
        return bytes(view[start:end])

#: Where the value is in the values of a resource notification. The items before it are
#: frozen; a later version adds items after it.
_VALUE_INDEX: dict[int, int] = {
    EpPacketNotification.PROPERTY_MODIFIED: 5,
    EpPacketNotification.EVENT_OCCURRED: 5,
    EpPacketNotification.PROPERTY_REGION_MODIFIED: 7,
}
#: The notifications whose value is the state of a property, and may be a tensor head.
_STATE_NOTIFICATIONS = frozenset(
    (EpPacketNotification.PROPERTY_MODIFIED, EpPacketNotification.PROPERTY_REGION_MODIFIED)
)

_KNOWN_REQUESTS = frozenset(int(request) for request in EpPacketRequest)


def _require_protocol_version(headers: dict[int, Any]) -> None:
    """Refuse a peer of another protocol version, naming both, instead of failing at the first
    value the other side cannot parse. A peer that states no version is version 1."""
    stated = headers.get(EpAuthPacketHeader.VERSION)
    if stated is None:
        stated = EP_PROTOCOL_VERSION_UNSTATED
    if isinstance(stated, bool) or stated != EP_PROTOCOL_VERSION:
        raise AsyncException(
            ErrorType.MANAGEMENT,
            ExceptionCode.NOT_SUPPORTED,
            f"Protocol version mismatch: this peer speaks version {EP_PROTOCOL_VERSION} and "
            f"the remote peer speaks version {stated}.",
        )


def _features(value: Any) -> frozenset[int]:
    """The numbers of a ``FEATURES`` header: a list of integers of any width. Anything else,
    an absent header included, is an empty list; the header never fails a handshake."""
    if not isinstance(value, list | tuple):
        return frozenset()
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value):
        return frozenset()
    return frozenset(int(item) for item in value)


def _strings(value: Any) -> list[str]:
    """The strings of a list header; anything else is an empty list."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _valid_nonce(value: Any) -> bool:
    return isinstance(value, bytes) and 16 <= len(value) <= 64


async def _outcome_of(shared: asyncio.Future[_T]) -> _T:
    """What :meth:`EpConnection._share` runs gives. Cancelling this leaves the work running
    (``asyncio.shield`` does too, but logs a failure that its caller was cancelled before)."""
    await asyncio.wait({shared})
    return shared.result()


def _malformed(message: str) -> AsyncException:
    return AsyncException(ErrorType.MANAGEMENT, ExceptionCode.PARSE_ERROR, message)


def _as_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise _malformed(f"Expected an integer, received {type(value).__name__}.")


def _cursor(generation: Any, revision: Any) -> ResourceCursor:
    try:
        return ResourceCursor.from_wire(generation, revision)
    except ValueError as error:
        raise _malformed(str(error)) from error


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if hasattr(value, "values") and isinstance(value.values, list):  # a TypedList
        return list(value.values)
    return []


def _int_at(values: list[Any], index: int) -> int:
    item = values[index] if index < len(values) else 0
    return item if isinstance(item, int) and not isinstance(item, bool) else 0


def _error_fields(value: Any) -> tuple[int, str]:
    """The ``[code, message]`` an error or warning reply carries."""
    values = _as_list(value)
    message = values[1] if len(values) > 1 else ""
    return _int_at(values, 0), "" if message is None else str(message)


def _notify(callback: Callable[..., Any] | None, *args: Any) -> None:
    if callback is None:
        return
    try:
        result = callback(*args)
        if inspect.isawaitable(result):
            asyncio.ensure_future(result)
    except Exception:
        logger.exception("EP reply callback failed")


def _composition_failure(error: BaseException) -> AsyncException:
    """The error a request fails with when its value cannot be composed: the Management error
    ``PARSER_LIMIT_EXCEEDED`` for a value the peer's limits refuse, nothing sent."""
    if isinstance(error, RemoteParserLimitError):
        return AsyncException(ErrorType.MANAGEMENT, ExceptionCode.PARSER_LIMIT_EXCEEDED, str(error))
    return AsyncException.from_error(error)


def _decode_failure(error: Exception) -> AsyncException:
    if isinstance(error, ParserLimitError):
        code = ExceptionCode.PARSER_LIMIT_EXCEEDED
    elif isinstance(error, NotImplementedError):
        code = ExceptionCode.NOT_IMPLEMENTED
    else:
        code = ExceptionCode.PARSE_ERROR
    return AsyncException(ErrorType.MANAGEMENT, code, str(error))


def _reply_decode_failure(error: Exception) -> AsyncException:
    """How a reply that cannot be read fails its request (docs/tensor-arguments.md, "Where a head
    is valid"): a parser-limit error is ``PARSER_LIMIT_EXCEEDED``, anything else
    ``PARSE_ERROR``."""
    if isinstance(error, AsyncException):
        return error
    code = (
        ExceptionCode.PARSER_LIMIT_EXCEEDED
        if isinstance(error, ParserLimitError)
        else ExceptionCode.PARSE_ERROR
    )
    return AsyncException(ErrorType.MANAGEMENT, code, str(error))


def _quantized_refusal(value: Any, nested: bool = False) -> AsyncException | None:
    """How a received value with a QuantizedTensor breaking its own rules is refused where it
    meets this side (docs/tensor-quantized.md, "Validation"): Execution ``RUNTIME_EXCEPTION``
    with the rule's message, caused by the :class:`~esiur.data.QuantizedTensorError`. The value
    is checked when it is a QuantizedTensor, and with ``nested`` (the parser decoded a
    well-known record in the message) every one inside it, at any depth, too. ``None`` for a
    value that passes."""
    try:
        validate_quantized_received(value, nested)
    except QuantizedTensorError as error:
        return AsyncException.from_error(error)
    return None


def _lease_transfer_failed(message: str) -> AsyncException:
    return AsyncException(ErrorType.MANAGEMENT, ExceptionCode.TRANSFER_FAILED, message)


def _lease_sizes(value: Any) -> tuple[int, int]:
    """The element bytes and the offset bytes of a value that may be leased: a tensor (no
    offsets) or a ragged value."""
    if isinstance(value, RaggedTensor):
        return len(value.values_tensor.data), value.offset_bytes
    return tensor_byte_length(value), 0


def _closed_handle(handle: TensorLease) -> AsyncException:
    """A handle whose session has closed cannot be composed (docs/tensor-arguments.md, "Sender:
    head or inline", rule 4)."""
    return _lease_transfer_failed(f"Lease {handle.lease_id} belongs to a session that has closed.")


def _message_of(error: BaseException) -> str:
    return error.message if isinstance(error, AsyncException) else str(error)


def _call_arguments(arguments: Any) -> tuple[list[int] | None, list[Any]]:
    """The arguments of a call as the composer takes them (docs/tensor-arguments.md, "Call
    requests"): a sequence, positional, or a mapping (a ``TypedMap`` too) of argument index to
    value. Returns the indexes of the indexed form (``None`` for the positional one) and the
    values."""
    if isinstance(arguments, TypedMap):
        entries: list[tuple[Any, Any]] = list(arguments.entries)
    elif isinstance(arguments, Mapping):
        entries = list(arguments.items())
    elif isinstance(arguments, str | bytes) or not isinstance(arguments, Sequence):
        raise TypeError(
            "The arguments of a call are a sequence, or a mapping of argument index to value."
        )
    else:
        return None, list(arguments)
    keys: list[int] = []
    for key, _ in entries:
        number = getattr(key, "value", key)
        if isinstance(number, bool) or not isinstance(number, int) or not 0 <= number <= 0xFF:
            raise ValueError(f"An argument index is 0 to 255; {key!r} is not one.")
        keys.append(int(number))
    return keys, [value for _, value in entries]
