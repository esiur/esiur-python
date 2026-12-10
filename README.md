# Esiur for Python

Python implementation of Esiur v3, a distributed resource framework for real-time
properties, asynchronous function invocation and events over the Esiur EP protocol.
It is a port of [esiur-ts](https://github.com/esiur/esiur-ts) and must stay wire-compatible with
[esiur-dotnet](https://github.com/esiur/esiur-dotnet).

> **Status: alpha (0.2.0b1).** The wire data layer, the packet framing, an anonymous
> connection over WebSocket and TCP, **remote resources** (attach, read properties, call functions,
> write properties, events), **hosting resources** (`Resource`, `Warehouse`, `EpServer`), and
> **authentication and encryption** (password login, AES-GCM records) exist and interoperate with
> esiur-ts in both directions.
>
> **Compatibility:** interoperability is tested against a real esiur-ts client and server (the
> esiur-ts tests in `tests/test_interop_*.py` run when Node and an esiur-ts checkout are available).
> It has **not** yet been verified against esiur-dotnet, so treat that pairing as untested.

## Port status

| Layer | Status |
| --- | --- |
| TDU framing, limits (`esiur.data.tdu`, `guard`) | Done |
| Dynamic values: ints, floats, str, bytes, datetime, UUID, Decimal128, Int128/UInt128, list, map, `TypeContinuation` | Done, byte-identical to esiur-ts |
| Tru, Gvwie integer arrays, typed lists/maps/tuples (`TypedList`, `TypedMap`, `TypedTuple`, `t`) | Done, byte-identical to esiur-ts |
| TypeDefs: indexed structures, `TypeDefInfo` and member infos, signatures (`name64`), records, enums, `TypeRegistry` | Done, byte-identical to esiur-ts (resource-kind values and remote TypeDefs wait for the resource layer) |
| EP packets: `EpPacket`, `EpAuthPacket` and their enums (`esiur.net.packets`) | Done; parsing and composing match esiur-ts on every header byte and every truncation |
| `EpConnection` core: anonymous handshake (initiator and responder), request/reply correlation, progress/warning/chunk replies, notifications, limits exchange, close handling | Done, interoperates with esiur-ts over WebSocket; attach, subscribe, streaming, reconnect, keep-alive wait for the resource layer |
| Remote resources (client): `EpResource` proxies, `attach`/`get`, TypeDef fetching, property snapshots and notifications, calls, property writes, ref-counted event subscriptions, resource references (including cycles) | Done, tested against a real esiur-ts server. Not yet: streaming functions, historical event replay, reattach/reconnect, SyncTypeDefs, record/enum values from a peer's TypeDefs (the built-in `QuantizedTensor` excepted) |
| Local resources: `Resource`, `Property`/`Event`/`@function` declarations, `Instance`, `Warehouse`, `MemoryStore`, TypeDefs built from classes, permissions managers | Done. Not yet: historical members and the journal, streaming functions, per-instance managers, rate-control and auditing managers, persistent stores, store children/parents |
| Server-side request handlers: attach, detach, link lookup, TypeDef by id / by resource, invoke, static call, set property, subscribe, unsubscribe | Done, a real esiur-ts client drives a Python server. Answered `NotImplemented`: reattach, SyncTypeDefs, TypeDefIdsByNames, query, link TypeDefs, create/delete/move resource, stream control, journal query |
| Transports: WebSocket (`pip install esiur[websockets]`) and TCP | Done, client and server. HTTP long-poll not started |
| Server: `EpServer` (WebSocket and TCP listeners) | Done. No connection-admission limits yet. `EpHttpHandler` (ASGI) not started |
| Authentication: `password-sha3-v1` in all three modes (initiator, responder, dual identity), providers, sessions seen by permissions managers | Done, both directions against esiur-ts. Only the password protocol exists; others plug in as `AuthenticationProvider`s |
| Tensors: `Tensor`, `TruTensor`, `t.tensor`, Float16, BFloat16, Float8E4M3 and Float8E5M2 elements, the well-known `QuantizedTensor` record with its PyTorch and ONNX conversions, packed `TypedList` of Float32/Float64, declared shapes checked on properties, arguments, events and return values, arguments and return values above the limits leased (`TensorLease`) | Done, checked against the shared `tensor-v1.json` vectors and a live esiur-ts peer. Not yet: casting a `list` to a declared tensor, NumPy scalars |
| Region updates: `Instance.modified_region`, `Store.modify_region`, `PropertyRegionModified` on both sides | Done, both directions against esiur-ts. A proxy that misses an update detaches and attaches again (no reattach yet). No journal, so regions are not recorded |
| Protocol version 2 and 16-bit member indexes | Done. A peer that sends another version, or none, is refused in the handshake |
| Encryption: `aes-gcm` (AES-256-GCM records, HKDF-SHA256 keys), negotiated in the handshake (`pip install esiur[crypto]`) | Done, both directions against esiur-ts. Not yet: address-bound mode (`EncryptWithSessionKeyAndAddress`; esiur-ts cannot run it either) |

The plan follows the order esiur-ts was built in, so each layer can be checked against
it before the next is added.

## Python mapping

| Python | Wire |
| --- | --- |
| `None`, `bool` | Null, True/False |
| `int` | narrowest of Int8/16/32/64 (UInt64 above 2**63) |
| `float` | Int8/16/32 when whole, else Float32 when exact, else Float64; NaN/inf is one token |
| `str`, `bytes` | String (UTF-8), RawData |
| `datetime` | DateTime (naive values are taken as UTC; 100 ns ticks round to microseconds) |
| `uuid.UUID`, `decimal.Decimal` | UUID, Decimal128 (96-bit mantissa, scale 0 to 28) |
| `list`/`tuple`, `dict` | List, Map |
| `Int8`, `UInt32`, `Float32`, `Int128`, ... | pin a specific width |
| `TypedList(t.i32, [...])`, `TypedMap(t.string, t.f64, {...})`, `TypedTuple([t.i32, t.string], (...))` | Typed list / map / tuple; decode back to `list` / `dict` / `tuple` |
| `TypedList(t.f32, [...])`, `TypedList(t.f64, [...])` | Packed: the raw little-endian floats, no per-element header |
| `Tensor`, `numpy.ndarray` | Tensor (`t.tensor(t.f32, (None, 768))` declares one; `None` is a free dimension). Decodes to a read-only `numpy.ndarray` over the packet when NumPy is installed (`pip install esiur[numpy]`), otherwise to a `Tensor`; `set_numpy_mapping(False)` always gives a `Tensor`, and `set_writable_tensors(True)` gives each received tensor a writable copy of its own. A `BFloat16`, `Float8E4M3` or `Float8E5M2` tensor decodes to an `ndarray` of `ml_dtypes.bfloat16`, `ml_dtypes.float8_e4m3fn` or `ml_dtypes.float8_e5m2` only when `ml_dtypes` is installed too (`pip install esiur[ml]`), and stays a `Tensor` otherwise, never a `uint16` or `uint8` array |
| `QuantizedTensor` | The well-known record `Esiur.QuantizedTensor` (TypeDef `0xFFFFFFFFFFFFFF01`, `t.quantized_tensor`): quantized values and their scale, zero point, axis, block size and packing. Built in, so it needs no registry and decodes from any peer |
| `t.list(t.i32)`, `t.nullable(t.string)`, ... (a `Tru`) | TRU value |
| `TypeDefInfo`, `PropertyDefInfo`, ... or any `IndexedStructure` dataclass | TypeDef (0x81) / sparse `TypedMap<UInt8, dynamic>`; decode back to the dataclass (`TypeDefInfo`) or a `dict` |
| dataclass registered with `TypeRegistry.register_record`, `Enum` registered with `register_enum` | Typed value with a `TruTypeDef`; pass `types=registry` to `compose` and `parse` |

## Development

```bash
python -m venv .venv
.venv/Scripts/python -m pip install pytest pytest-asyncio ruff mypy websockets cryptography   # Windows; use .venv/bin on Linux/macOS
.venv/Scripts/python -m pytest
.venv/Scripts/python -m ruff check src tests examples
.venv/Scripts/python -m mypy
```

`tests/fixtures/ts-vectors.json` holds bytes produced by the real esiur-ts encoder.
Regenerate it after building esiur-ts with `node tools/gen-ts-vectors.mjs ../esiur-ts`.
`tests/fixtures/ts-typedef-vectors.json` (TypeDefs, records, enums, signatures) is built from the esiur-ts
source instead, with `node tools/gen-typedef-vectors.mjs ../esiur-ts`.
`tests/fixtures/ts-packet-vectors.json` (packet composing, all 256 header bytes, every truncated prefix)
comes from the esiur-ts build, with `node tools/gen-packet-vectors.mjs ../esiur-ts`.
`tests/fixtures/tensor-v1.json` is a copy of `test/conformance/fixtures/tensor-v1.json` in esiur-ts, the
vector set every Esiur library reads; copy it again when esiur-ts regenerates it.
The NumPy half of the tensor tests is skipped when NumPy is not installed.

## Connecting

```python
from esiur.net import EpConnection
from esiur.net.packets import EpPacketRequest

async with await EpConnection.connect("ws://127.0.0.1:51018") as connection:
    resource_id = await connection.send_request(EpPacketRequest.GET_RESOURCE_ID_BY_LINK, "sys/greeter")
```

Or work with the resource itself:

```python
greeter = await connection.get("sys/greeter")        # attach: fetches the type and the values
print(greeter.visits)                                # cached, kept fresh by the peer's notifications
print(await greeter.greet("Ahmed"))                  # a remote call (`say_hi` finds `sayHi`)
await greeter.set("label", "hello")                  # a remote write
greeter.on_property("visits", print)                 # property listeners are synchronous
await greeter.on_event("ping", print)                # subscribes on the first listener
```

Resource references in results, properties and notifications become `EpResource` proxies; a
reference back to a resource being attached resolves to that proxy. Listeners may be plain functions
or coroutine functions, and one that raises is logged without affecting the others.

`send_request` sends at once and returns a future, so requests can be pipelined with `asyncio.gather`.
A failed request raises `esiur.core.AsyncException` (its `type` and `code` are what the peer sent).
`tcp://`, `ws://`, `wss://`, `ep://` and `eps://` endpoints are accepted; a missing port means 51018.

`tests/test_interop_ts.py` starts a real esiur-ts `EpServer` (`tools/ts-test-server.mjs`) and talks to it;
it is skipped without Node and an esiur-ts checkout (`ESIUR_TS_PATH`, default `../esiur-ts`).

## Hosting resources

```python
import asyncio
from esiur.data import t
from esiur.net import EpServer
from esiur.resource import Event, MemoryStore, Property, Resource, Warehouse, function
from esiur.security import AllowAll


class Greeter(Resource):
    visits = Property(t.i32, default=0)                 # peers are told when it changes
    serial = Property(t.string, default="S-1", read_only=True)
    ping = Event(t.string)                              # peers subscribe to it
    tick = Event(t.string, auto_delivered=True)         # pushed to every attached peer

    @function(t.string, [t.string])                     # a method (sync or async) peers can call
    def greet(self, name):
        self.visits += 1
        self.ping.emit(f"greeted {name}")
        return f"Hi {name}"


async def main():
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())          # without a manager, peers cannot write
    await warehouse.put("sys", MemoryStore())           # a store, then resources into it
    await warehouse.put("sys/greeter", Greeter())
    await warehouse.open()
    server = await EpServer.listen(warehouse, port=51018)   # transport="tcp" for raw TCP
    await asyncio.Event().wait()

asyncio.run(main())
```

Members are indexed in declaration order (base classes first), and peers address them by index, so
reorder or remove them only together with their clients. Python names are exported as written
(`fire_ping`); `name="firePing"` on `Property`, `Event` or `@function` exports a different one. The
declared types describe the members to peers; values are written the way esiur-ts writes them
(integers in the narrowest width). A peer's call that raises answers with an `Exception` error
(`RuntimeError: boom`); an `AsyncException` the function raises keeps its code and is sent with
its message alone; one the permissions managers deny is answered `AccessDenied`.
`esiur.net.current_call()` gives a running function its connection and the seconds left of its
deadline (`time_left`, `None` without one); outside a served call it is `None`. By default a
peer may attach, read and call but not write; register a `PermissionsManager` (or `AllowAll`) to
decide otherwise.

### Tensors and region updates

```python
from esiur.data import Tensor, TensorRegion, as_tensor, t

class Model(Resource):
    weights = Property(t.tensor(t.f32, (2, 3)),
                       default_factory=lambda: Tensor.from_values(t.f32, (2, 3), [0] * 6))
    batch = Property(t.tensor(t.f32, (None, 4)))        # None is a free dimension

    @function(t.void, [t.i32, t.f32])
    def fill_row(self, row, value):
        tensor = as_tensor(self.weights)                # a Tensor, whatever the property holds
        tensor.assign_region(TensorRegion((row, 0), Tensor.from_values(t.f32, (1, 3), [value] * 3)))
        self.instance.modified_region("weights", (row, 0), (1, 3))   # peers get this row only
```

A tensor is sent as its raw little-endian elements after a small header. Assigning the property
replaces the tensor for every peer; `modified_region` sends only the part changed in place. A value
that does not fit the declared element type and shape is refused where it is assigned, passed or
returned (``Property `weights` is declared Tensor<Float32>[2,3] and cannot hold
Tensor<Float32>[2,4].``). With NumPy installed a property may hold an `ndarray` directly, and what
a peer receives is a read-only `ndarray`; a proxy that missed an update notices on the next region
update, detaches and attaches again, and then holds the current tensor.

`examples/infer` is a runnable server and client for a function that takes several tensors.

### Tensors in NumPy and PyTorch

A `Tensor` hands its elements to other libraries without a copy and without the NumPy mapping:
`numpy.asarray(t)` (`__array__`, NumPy 2 `dtype` and `copy` semantics), `numpy.from_dlpack(t)` and
`torch.from_dlpack(t)` (`__dlpack__`, on the CPU, every element type, no NumPy needed), and on
Python 3.12 and later `memoryview(t)`, a typed view with the tensor's shape (`t.data` is the buffer
of bytes on 3.10 and 3.11). `BFloat16` and the FP8 types have no buffer format: `memoryview(t)`
refuses them, and without `ml_dtypes` `numpy.asarray(t)` raises unless a `dtype` is asked for,
which widens them exactly. With `pip install esiur[torch]`, `esiur.data.torch_tensors.to_torch` and
`from_torch` convert to and from `torch.Tensor`, `bfloat16` and the FP8 types included.

A received tensor is read-only: it views the packet it arrived in, an immutable snapshot that is
never copied (each packet is copied once, when the last of it arrives). PyTorch has no read-only
tensors: `torch.from_numpy` warns about one, and `torch.from_dlpack` ignores the read-only flag of
DLPack. `set_writable_tensors(True)` gives each received tensor its own buffer (one copy) and
makes it, and its `ndarray`, writable, which every version of NumPy and PyTorch takes as it is;
`to_torch` copies a read-only tensor instead of sharing it.

### Leased arguments and results

A tensor argument or return value above the peer's limits (4 MiB by default) travels as a head and
is read by the receiver in chunks (`docs/tensor-arguments.md` of esiur-dotnet). By default nothing
changes in your code: a function receives its arguments loaded, and a caller receives the result
loaded. To read only part of a large tensor, take the handle:

```python
from esiur.net import TensorLease

class Encoder(Resource):
    @function(t.tensor(t.f32, (1, 768)), [t.tensor(t.f32, (None, 768))],
              maximum_bytes={"batch": 256 << 20})
    async def first_row(self, batch: TensorLease):       # the handle, not the loaded tensor
        return await batch.get_region((0, 0), (1, 768))  # reads one row from the caller

result = await model.call_leased("encode", images)       # a TensorLease where the result was leased
if isinstance(result, TensorLease):
    with result:                                         # releases the lease on the node
        top = await result.get_region((0, 0), (16, 768))
```

`load(on_progress=...)` reads a whole handle. A node loads at most `maximum_argument_load`
(256 MiB) of leased arguments per connection, and `Warehouse.maximum_argument_load` (1 GiB) over
all the connections of its warehouse, where a call waits first come first served; a caller loads
at most `maximum_result_load` (256 MiB) per result. `Warehouse.maximum_leased_bytes` (1 GiB)
bounds the result leases of all the connections; 0 is no bound for either; `maximum_bytes` bounds one parameter, refused before any read. A handle belongs to the
session it came from, and a result handle that is never released ends after `lease_idle_timeout`
(60 s) on the node. A leased result is a copy taken when the function returned, so a later write
to the tensor does not reach a caller that is still loading it (`lease_copies="results"`, the
default; `"all"` copies leased arguments too and `"none"` copies nothing). Events are not leased: an event whose argument a subscriber's limits refuse is
skipped for that subscriber (`on_event_refused`).

### Serving models

`esiur.serving` batches the calls to a model (`docs/serving.md` of esiur-dotnet). The function
keeps its declaration and hands its input to a batcher:

```python
from esiur.serving import Batcher, Priority

class Model(Resource):
    def __init__(self, session):
        self.batcher = Batcher.for_tensors(session.run, maximum_batch_size=32, queue_limit=256)

    @function(t.tensor(t.f32, (None, 1000)), [t.tensor(t.f32, (None, 3, 224, 224))])
    async def classify(self, images):
        return await self.batcher.run(images)       # priority=Priority.HIGH, by caller

await warehouse.put("sys/model/status", model.batcher.status)   # the load, for peers to read
```

Calls that wait while a batch runs form the next one, of at most `maximum_batch_size` rows (by
default nothing waits on purpose; `maximum_delay` makes a free model wait for more). A plain model
runs on the batcher's own pool of `concurrency` threads, an `async` one on the event loop. A full
queue answers `Busy` (52, "The queue is full: 256 calls are waiting."), after refusing a waiting call
of a lower priority if there is one; `close(timeout)` refuses new calls ("The service is
stopping.") and lets the others finish. A call whose deadline passes, whose caller cancels it or
whose connection closes leaves the queue, or its result is dropped; when every call of a running
batch has ended, an `async` model is cancelled and `batch_cancelled()` turns true for a plain one.
`Batcher(model)` takes a model of lists, with `size` and `key`; for `for_tensors` a `key` is added
to the key of the tensors (element type and sizes after the first). `esiur.serving.tensor_batch`
has `join`, `split`, `pad` and `to_ragged` for a model of several inputs.

### FP8 and quantized tensors

`Float8E4M3` (OCP E4M3, `float8_e4m3fn`, largest finite 448, no infinities) and `Float8E5M2`
(`float8_e5m2`) are tensor elements of one byte, carried as their bits (`docs/tensor-quantized.md`
of esiur-dotnet). `float8_e4m3_bits(x, saturate=False)` and `float8_e5m2_bits` narrow a number,
rounding to nearest even once; by default an overflow becomes NaN in E4M3 and an infinity in E5M2,
and `saturate=True` clamps to the largest finite value. `float8_e4m3_value(bits)` and
`float8_e5m2_value` widen exactly. With `ml_dtypes` installed (`pip install esiur[ml]`) an FP8
tensor is handed over as an `ndarray` of `ml_dtypes.float8_e4m3fn` or `float8_e5m2`.

`QuantizedTensor` holds quantized values (`Int8`, `UInt8`, `Int16`, `UInt16`, `Int32` or FP8, or
4-bit values packed two to a byte) with their scale (a tensor of `Float16`, `BFloat16`, `Float32`
or `Float64`), zero point and `Blocks`, one block size per dimension or `None`: per tensor, per
axis or blocked, the forms of ONNX `QuantizeLinear` and PyTorch, and blocks in several dimensions
(`QuantizedTensor.per_axis(rank, axis)` and `blocked(rank, axis, block_size)` make the list). Every Esiur
library has it built in. It is checked where it meets a member (`validate()`): on send when it
is the value itself, and on receipt wherever it is in the value, inside a list, a map, a tuple or
another record too. `dequantize()` gives a `float32` array.

```python
from esiur.data import QuantizedTensor, quantize_linear, t

class Model(Resource):
    weights = Property(t.quantized_tensor)

q = QuantizedTensor.from_torch(torch.quantize_per_channel(w, scales, zero_points, 0, torch.qint8))
params = q.onnx_parameters()                    # y, y_scale, y_zero_point, axis, block_size, ...
q = QuantizedTensor.from_onnx(y, y_scale, axis=0)
q = quantize_linear(x, scale, axis=0, element=t.i8)
q = QuantizedTensor.from_float8(values, scale)  # a torch.float8_e4m3fn tensor and its scale
q = QuantizedTensor.from_float8(values, scale, blocks=[128, 128])   # one scale per block
```

`torch` is imported only by the PyTorch conversions and `onnx` never: they take and return NumPy
arrays and PyTorch tensors. A record received under the handle API, with `TensorLease` fields, is
made whole with `await QuantizedTensor.from_leased(record)`.

## Authentication and encryption

By default a connection is anonymous. To log in, give the client a provider and the identity to
prove; to encrypt, add the mode (everything after the handshake then travels as AES-GCM records):

```python
from esiur.security import (AuthenticationMode, EncryptionMode, StaticPasswordProvider,
                            AesEncryptionProvider)

provider = StaticPasswordProvider(credentials={"alice": "wonderland"}, identity="alice")
connection = await EpConnection.connect(
    "ws://server:51018",
    authentication_mode=AuthenticationMode.INITIALIZER_IDENTITY,   # or RESPONDER_/DUAL_IDENTITY
    encryption_mode=EncryptionMode.ENCRYPT_WITH_SESSION_KEY,       # optional; needs esiur[crypto]
    authentication_provider=provider,
    identity="alice",
)
```

A server hosts accounts (only salted SHA3 hashes are kept) and decides who may connect:

```python
accounts = StaticPasswordProvider(
    accounts={"alice": "wonderland"},                              # who may log in
    credentials={"server": "srv-secret"}, identity="server",       # how it proves itself
)
server = await EpServer.listen(
    warehouse, port=51018,
    allow_unauthorized=False,                                      # refuse anonymous peers
    authentication_provider=accounts,
    encryption_providers=[AesEncryptionProvider()],
)
```

`RESPONDER_IDENTITY` makes the *server* prove its identity to the client (which needs the server's
account to check it), and `DUAL_IDENTITY` both. Subclass `PasswordAuthenticationProvider` to look
accounts up elsewhere (`get_hosted_account_credential`, `get_self_credential`,
`get_self_identity_and_credential`), and `AuthenticationProvider` for another protocol. A finished
session is `connection.session` (identities, key, the peer's headers); `local_identity`,
`remote_identity` and `session_key` are shortcuts, and permissions managers receive the session as
their second argument, so rules can depend on who is asking.

The session identities are from each side's own point of view: `remote_identity` is what the
*peer* proved. (esiur-ts reports the initiator's identity as the responder's `localIdentity`.)
Encryption needs a session key, so it requires authentication; a server rejects an offer it has no
matching provider for. Logging in over an unencrypted connection sends the nonces and challenges
in the clear, so use encryption (or `wss://`) on an untrusted network.

`tests/test_hosting_net.py` runs a Python client against a Python server, and
`tests/test_interop_ts_client.py` runs a real esiur-ts client (`tools/ts-test-client.mjs`) against one.
`tests/test_interop_security.py` repeats the authentication modes, with and without encryption, in both
directions against esiur-ts, and `tests/test_secure_sessions.py` checks with a recording relay that an
encrypted session shows nothing readable on the wire.
