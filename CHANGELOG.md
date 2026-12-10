# Release notes

## Unreleased

- **`BFloat16` tensor elements** (`docs/tensor-bfloat16.md` of esiur-dotnet). A new element type,
  TRU `0x19`, two bytes: the upper half of a `Float32` bit pattern, carried unchanged. `t.bf16` is
  the descriptor; `bfloat16_bits`, `bfloat16_value` and `bfloat16_from_float32_bits` convert
  (round to nearest even, once), and `Tensor.from_values` / `values()` take and give floats. Under
  the NumPy mapping a received tensor is an `ndarray` of `ml_dtypes.bfloat16` when `ml_dtypes` is
  installed (the new extra `pip install esiur[ml]`) and stays a `Tensor` otherwise, never a
  `uint16` array. Like `Float16` it is valid only as a tensor element; its `dtype` name is
  `bfloat16`. Part of the protocol version 2 baseline: a peer from an earlier preview, such as
  0.2.0b1, rejects it.
- **Tensors above the limits as arguments and return values** (`docs/tensor-arguments.md` of
  esiur-dotnet). A tensor argument or return value that the peer's limits refuse, or that passes
  `inline_tensor_limit`, travels as a head and is served by a *lease*: the receiver reads it in
  chunks with the new request `GetLeaseRegion` (0x7), and either side ends it with the new
  notification `LeaseEnded` (0xC). A result that holds a head is answered with the new ending
  reply `Leased` (0x3). New exception codes `LEASE_NOT_FOUND` (48) and `TRANSFER_FAILED` (49). A
  head may be an argument, the result, or a field or element of a record or tuple that is one;
  anywhere else it is answered `PARSE_ERROR` and never closes the connection.
- **Call requests.** `InvokeFunction` and `StaticCall` end in a new item, `Leases`: the lease ids
  of the heads in the arguments, or `Null`. The arguments are a positional list or a
  `TypedMap<UInt8, Dynamic>` by argument index, which a node now reads too (`call_with` and
  `invoke_with` send it from a mapping); a bare value or a dynamic `Map` is answered
  `PARSE_ERROR`. A caller checks the peer's allocation limit as well as its packet limit, and an
  inline argument above the allocation limit is answered `PARSER_LIMIT_EXCEEDED` instead of
  `PARSE_ERROR`.
- **Loading and handles.** A node loads leased arguments before the function runs, and a caller
  loads a leased result, both in chunks within `lease_read_window`. The handle API takes the lease
  instead: a parameter annotated `TensorLease`, `connection.invoke_leased`,
  `static_call_leased`, `EpResource.call_leased`, or `leased=True`. `esiur.net.TensorLease` has
  `lease_id`, `head`, `get_region(offset, size)`, `load(on_progress=None)` and `release()`, and is
  a context manager (`with` or `async with`); a handle sent back to its owner moves no elements.
  `@function(maximum_bytes={"name": n})` refuses a larger leased argument before any read. A pure
  client with no warehouse serves the leases of its arguments.
- **Settings**, keyword arguments and attributes of the connection: `maximum_argument_load`,
  `maximum_result_load` and `maximum_leased_bytes` (256 MiB each), `maximum_leases` (1024),
  `lease_idle_timeout` (60 s), `maximum_pending_lease_reads` (64), `lease_copies` (`"results"`),
  `lease_read_window` (4) and `lease_stall_timeout` (30 s); `Warehouse.maximum_leased_bytes`
  (1 GiB) bounds the process. 0 is no bound, or never for a timeout. `inline_tensor_limit` is a setting of
  every connection; a server's value is the default of its connections, and a client sets its own.
- **`lease_copies` has three values**, `"none"`, `"results"` (the default) and `"all"`, also
  `esiur.net.LeaseCopies.NONE`, `RESULTS` and `ALL`. A leased result is copied when it is
  registered, so a caller that loads it reads the elements it had when the function returned,
  whatever the node writes to the tensor afterwards; a leased argument is served by reference
  unless the value is `"all"`; and an array the library already converted or copied to send is
  not copied twice. `"none"` serves everything by reference, as the earlier default did. The
  boolean of the first previews is still taken: `True` is `"all"` and `False` is `"none"`.
- **Events above the limits are refused on the sender.** An event argument the peer's limits
  refuse skips that connection, is reported to `on_event_refused` and counted in
  `refused_events`; the other subscribers receive it and the receiver no longer closes the
  connection.
- **Breaking for previews.** Calls do not cross between this release and an earlier preview such
  as 0.2.0b1: a node of this release answers a call request without `Leases` with `PARSE_ERROR`,
  and an earlier preview answers a leased argument with `PARSE_ERROR`, fails a `Leased` reply and
  answers `GetLeaseRegion` with `NotSupported`.
- **`Float8E4M3` and `Float8E5M2` tensor elements** (`docs/tensor-quantized.md` of esiur-dotnet).
  Two new element types, one byte each: TRU `0x1A` is OCP E4M3 (bias 7, no infinities, largest
  finite 448; `dtype` name `float8_e4m3fn`) and `0x1B` is OCP E5M2 (`float8_e5m2`), carried
  unchanged. `t.f8e4m3` and `t.f8e5m2` are the descriptors. `float8_e4m3_bits(x, saturate=False)`
  and `float8_e5m2_bits` round to nearest even, once, from the binary64 value; by default an
  overflow or an infinity becomes NaN in E4M3 and an infinity in E5M2, and `saturate` clamps to
  the largest finite value. `float8_e4m3_value(bits)` and `float8_e5m2_value` widen exactly, and
  `Tensor.from_values` narrows by the default rule. Under the NumPy mapping a received FP8 tensor
  is an `ndarray` of `ml_dtypes.float8_e4m3fn` or `ml_dtypes.float8_e5m2` when `ml_dtypes` is
  installed (`pip install esiur[ml]`) and stays a `Tensor` otherwise, never a `uint8` array. The
  other 1-byte ml_dtypes types are refused by name (``float8_e4m3 is not an element type;
  Float8E4M3 is float8_e4m3fn.``). Like `Float16` and `BFloat16` they are valid only as tensor
  elements.
- **The well-known record `Esiur.QuantizedTensor`.** TypeDef ids `0xFFFFFFFFFFFFFF00` to
  `0xFFFFFFFFFFFFFFFF` are reserved for definitions built into every library;
  `esiur.data.QuantizedTensor`, a dataclass, is `0xFFFFFFFFFFFFFF01`, a record of the quantized
  values and their parameters with the fields `Blocks`, `Packing`
  (`QuantizedPacking.INT4`, ...), `Scale`, `Values`, `Width` and `ZeroPoint`,
  named as on the wire. `Blocks` is `None` or one block size per dimension of the values (0 for
  a dimension one scale covers), so it covers per-tensor and per-axis quantization and blocks in
  any number of dimensions, and 4-bit values packed two to a byte;
  `QuantizedTensor.per_axis(rank, axis)` and `QuantizedTensor.blocked(rank, axis, block_size)`
  make the list of the two common forms. `Scale` is a tensor of `Float16`, `BFloat16`, `Float32`
  or `Float64` and keeps its type. (The fields `Axis` and `BlockSize` of the earlier previews
  are gone, and the definition's signature changed with them.) `t.quantized_tensor` declares a member of it. It is the first record this
  library decodes from a .NET or esiur-ts peer: the definition is built in, so a connection with no
  registry composes, decodes and leases it. It is written as `LocalType64` with its integer fields
  as `UInt8`, `UInt32` and a `TypedList<UInt32>`, is never fetched, and `TypeDefById` answers it with a fixed
  `TypeDefInfo`. A definition a peer sends for an id in the range is refused, and so are
  `RemoteType64` with such an id and an id with no built-in definition. `register_record` and `add`
  refuse an id in the range and the name `Esiur.QuantizedTensor`.
- **Rule 0 of `QuantizedTensor` validation.** `Packing`, `Width` and `Blocks` are judged before
  the other rules, by the type they arrived as: any integer type in the declared range passes
  (and any typed list of integers for `Blocks`), an integer out of range is refused with
  ``QuantizedTensor `Packing` must be an integer from 0 to 255, not 300.``, and anything else,
  a float from the wire whatever its value and a boolean included, with the same message
  without its tail. A record built in code is judged by value: `4.0` is the integer 4 and a
  `bool` never passes. A `None` `Packing` or `Width` is not taken as 0, and the composer writes a
  decoded field that does not pass as it was received, so a relay forwards it unchanged. The
  fixture had 1197 entries then.
- **Validation at the member boundary.** `validate()` checks the shapes and element types of the
  fields, never the elements, and raises `QuantizedTensorError` (a `TensorDeclarationError`) with
  the rule's message. It runs on a top-level record when a property is set, an event is emitted or
  a call is made, before anything is sent; a return value that fails is answered Execution
  `RuntimeException`. On receipt an argument or a written property is answered the same, a reply
  fails locally and releases its leases, an attach fails, and a `PropertyModified` or an event is
  dropped. Leased fields are checked from their heads before any load. `dequantize()` gives a
  `float32` NumPy array in one evaluation order (binary64, rounded once), and
  `await QuantizedTensor.from_leased(record)` loads the `TensorLease` fields of a record taken under
  the handle API.
- **PyTorch and ONNX conversions**, which import `torch` only when called and never import `onnx`:
  `QuantizedTensor.from_torch(q)` and `to_torch()` for per-tensor and per-channel
  `qint8`, `quint8` and `qint32`; `from_float8(values, scale, axis=None, block_size=0,
  blocks=None)` and `to_float8()` for FP8 values with a separate scale; `from_onnx(y, y_scale,
  y_zero_point=None, axis=1, block_size=0, y_type=None)` and `onnx_parameters()` for the
  `QuantizeLinear` / `DequantizeLinear` parameters, 4-bit types included; and
  `quantize_linear(x, scale, ...)`, `QuantizeLinear` in NumPy with the division in binary64.
  The scale keeps its type in every direction, so the `strict` parameter of `from_torch` and
  the `scale_dtype` parameter of `onnx_parameters` are gone: a PyTorch scale stays the
  `Float64` it is. `onnx_parameters()` and `to_torch()` refuse a record they cannot state, such
  as blocks in two dimensions.
- **Breaking for previews.** An earlier preview such as 0.2.0b1 rejects a tensor of `0x1A` or
  `0x1B` and cannot decode TypeDef `0xFFFFFFFFFFFFFF01`.
- **Ragged tensors** (workstream C of `docs/ml-roadmap.md`; `docs/tensor-ragged.md` of
  esiur-dotnet). `RaggedTensor` holds rows of different lengths as a values tensor and one offset
  list per ragged dimension, sent as a `Typed` TDU of the new descriptor `TruRagged` (TRU `0x4A`);
  `t.ragged(element, shape)` declares one, with `RAGGED` (`"~"`) for a ragged size. It converts
  from rows (`from_rows`), padded arrays (`from_padded` / `to_padded`) and `torch.nested`
  (`from_torch_nested` / `to_torch_nested`), and rows are views of the values (`rows`,
  `slice_rows`). A ragged property travels inline or as a head that carries its offsets, is
  loaded like a tensor, and is updated by regions of its values tensor; `EpResource.get_rows` and
  `set_rows` read and write rows by number. Ragged arguments and results are leased like tensors.
  A whole value whose offsets pass a peer's limits is not sent and leaves the property *unfit* on
  that connection: its regions are skipped until its next whole value, so the resource keeps
  updating. When the node gives up a proxy's attachment to resynchronize it and then refuses to
  attach it again (such a value, by rule 6), `EpResource.attached` becomes false and the new
  `EpConnection.on_resource_lost(resource, error)` is called; `attach` makes a new proxy.
- **Array protocols on `Tensor`** (workstream D of `docs/ml-roadmap.md` of esiur-dotnet; no wire
  change). `numpy.asarray(t)`, `numpy.from_dlpack(t)`, `torch.from_dlpack(t)` and `memoryview(t)`
  take a `Tensor` directly, without the NumPy mapping, and copy nothing:
  - `__array__(dtype=None, copy=None)` gives the `to_numpy()` view, with NumPy 2 semantics:
    `copy=False` refuses a conversion with `ValueError`, `copy=True` always copies. `BFloat16`
    and the FP8 types are arrays of the ml_dtypes types; without ml_dtypes they raise
    `ImportError` unless a `dtype` is asked for (`numpy.asarray(t, dtype=numpy.float32)` widens
    them exactly), never `uint16` or `uint8`.
  - `__dlpack__` / `__dlpack_device__` export on the CPU through `ctypes`, with no NumPy, every
    element type included: `BFloat16` as `kDLBfloat`, `Float8E4M3` as `kDLFloat8_e4m3fn`,
    `Float8E5M2` as `kDLFloat8_e5m2`, `Bool` as `kDLBool`. A consumer that asks for DLPack 1.0
    gets a versioned capsule with the read-only flag where it applies; one that does not gets the
    legacy capsule, and a read-only tensor is refused with `BufferError` unless `copy=True`.
  - `__buffer__` (Python 3.12 and later) makes `memoryview(t)` a typed view with the tensor's
    shape (`"f"`, `(2, 3)`). `BFloat16` and FP8 have no buffer format and raise `BufferError`
    (NumPy reads a buffer before `__array__`, and their bits would be integers); `t.data` gives
    their bits, and is the buffer on Python 3.10 and 3.11, which do not call `__buffer__`.
- **Writable received tensors: `set_writable_tensors(True)`.** A received tensor stays by default
  a read-only view over the packet, which is an immutable snapshot, with no copy. With the switch
  on, each received tensor gets its own buffer (one copy of its elements) and is writable, as is
  its `ndarray`. This is the one answer to read-only received arrays, chosen over relying on the
  read-only flag of DLPack 1.0: `torch.from_numpy` warns about a read-only array, PyTorch's
  DLPack import ignores the read-only flag (it would give a writable tensor over the packet), and
  NumPy refuses to export a read-only array to a DLPack consumer that does not ask for 1.0. A
  writable tensor goes to every version of NumPy and PyTorch as it is.
- **`esiur.data.torch_tensors`** (the new extra `pip install esiur[torch]`): `to_torch(value,
  copy=None)` and `from_torch(tensor, copy=None)` convert a `Tensor` (or an `ndarray`) and a
  `torch.Tensor` for every element type, `torch.bfloat16`, `torch.float8_e4m3fn` and
  `torch.float8_e5m2` included. A writable tensor is shared; a read-only one is copied, since
  PyTorch has no read-only tensors. `torch` is imported by the functions, never with the package.
  `QuantizedTensor.to_float8()` builds its values with `to_torch`.
- **Received packets are copied once.** `EpConnection._drain` copied everything buffered on every
  socket read, so a packet was copied once per read until it was whole. It now reads the length
  of the next packet (or encrypted record) from the buffer, waits until all of it is there, and
  copies that packet alone into the immutable snapshot its received tensors view. A tensor
  returned by a call over loopback TCP (64 KiB reads; `tools/bench_receive.py`, median of 5,
  Windows 11, Python 3.14):

  | Tensor | Reads | Copied before | Copied after | Call before | Call after |
  |---|---|---|---|---|---|
  | 8 MiB | 129 | 524 MiB (65.5 x) | 8 MiB (1 x) | 97 ms | 23 ms |
  | 64 MiB | 1025 | 32 864 MiB (513.5 x) | 64 MiB (1 x) | 5 488 ms | 183 ms |
- **Call deadlines** (step 3 of workstream I of `docs/ml-roadmap.md`; `docs/call-deadline.md` of
  esiur-dotnet). `deadline=`, in seconds, on `EpResource.call_with`, `EpConnection.invoke_with` and
  `EpConnection.send_call` bounds a call, loading its leased result included: then it fails at
  the caller with the new exception code `DEADLINE_EXCEEDED` (50). The request carries the
  milliseconds as a new last item, `Deadline`, which an earlier peer ignores. A node does not run
  a call whose deadline passed while it waited or loaded its arguments; at the deadline it answers
  the error, cancels an `async` function (which sees `asyncio.CancelledError`) and drops a late
  result, with no lease. A plain function blocks the event loop and runs to its end. There is no
  default, and a call without a deadline has the bytes it had.
- **Cancelling a call** (`docs/call-deadline.md` of esiur-ts, "Cancel"; item 2 of
  `docs/review-follow-ups.md`). No new request: a node now answers `TerminateExecution` (0x1D),
  which it answered `NOT_IMPLEMENTED` before, for any call in progress on the connection, from when
  its request is read until it is answered. The managers are asked for
  `ActionType.TERMINATE_EXECUTION` first; a refusal answers `NOT_ALLOWED` and the call goes on.
  Otherwise the call ends as at its deadline, with the new exception code `CANCELLED` (51, "The
  call was cancelled."): it is answered, its argument reads stop, its task is cancelled (an
  `async` function sees `asyncio.CancelledError`), a later result is dropped with no lease, and a
  call that waits for admission or loads its arguments never runs and gives back its place. Then
  the request is answered `Completed`. A callback id with no call in progress, or one whose
  deadline is due, is answered `NOT_ALLOWED`. At the caller, cancelling the task that awaits a
  call, or its future (`asyncio.wait_for` and `asyncio.timeout` do), gives the call up as before
  (its argument leases end with `LeaseEnded`) and, when the request was sent and has no ending
  reply yet, sends `TerminateExecution` for it; neither answer is waited for. The awaiting code
  sees `asyncio.CancelledError`, not `CANCELLED`.
- **A `QuantizedTensor` inside another value is checked on receipt** (`docs/review-follow-ups.md`
  of esiur-ts, the follow-ups of 2026-12-10), breaking for earlier 4.0 previews, which accepted
  it. A record in a list, a map value, a tuple or a field of another record, at any depth, is
  validated with the rules and messages of a top-level one: an argument or a written property is
  answered Execution `RuntimeException`, a reply fails locally, an attach fails, and a
  `PropertyModified` or an event is dropped. The first invalid record in the order of the bytes
  gives the message; map keys are not walked and a record is not walked into. Sending is
  unchanged (the top level only). The record parser notes each well-known record it decodes
  (`esiur.data.wellknown.well_known_records_decoded()`), and a message in which it decoded none
  is not walked; `validate_quantized_deep(value)` in `esiur.data.quantized` is the walk. The
  fixture gains three entries in `quantizedRejects` (32, and 1200 in all), and `nested-in-list`
  now carries the message.
- **A process bound on argument loads.** `Warehouse.maximum_argument_load`, 1 GiB by default,
  bounds the leased arguments being loaded or held by the calls in progress on every connection
  of a warehouse, beside `maximum_argument_load` of each connection: a call above it alone is
  answered Management `PARSER_LIMIT_EXCEEDED` before any read (``The leased arguments of the call
  are 16384 bytes, above maximumArgumentLoad of this process (8192).``), and one that fits alone
  but not beside the others waits, after its connection admitted it and counted against it, in
  one first-come-first-served queue of the warehouse, and is answered Management `TIMEOUT` after
  its connection's `lease_stall_timeout`. A connection that closes gives back what both counted
  for it. `Warehouse.argument_load` and `connection.leases.process_argument_load` read the count.
  `Warehouse.maximum_leased_bytes` is 1 GiB by default too; it was 0 (unset). 0 is still no
  bound, and a connection with no warehouse has no process bound.
- **Stated and tested, with no change of behaviour.** A region may be empty: a read of one
  answers `[Age, Value]` with a tensor of no elements, and a write of one is a write, which
  checks `Base`, takes a revision and is notified with a tensor of no elements. `LeaseEnded` from
  a holder ends an argument lease, or a lease the holder is still reading: waiting and later
  reads are answered `LEASE_NOT_FOUND`, and the call goes on.
- **Serving models: `esiur.serving`** (step 2 of workstream I of `docs/ml-roadmap.md`;
  `docs/serving.md` of esiur-dotnet; no wire change, no new dependency). `Batcher(model, ...)`
  runs a model of lists on batches of calls, and `Batcher.for_tensors(model, ...)` joins tensors
  along dimension 0 and cuts the result back; a function awaits `batcher.run(input,
  priority=Priority.NORMAL)`. Options: `maximum_batch_size` (32), `maximum_delay` (0 s),
  `queue_limit` (256), `concurrency` (1), `size`, `key`, `status_interval` (0.5 s), `is_async` and
  `clock`. A plain model runs on the batcher's own pool of `concurrency` threads, an `async` one on
  the event loop. A full queue refuses with the new exception code `BUSY` (52, Execution, "The
  queue is full: 256 calls are waiting."), refusing instead the newest waiting call of the lowest
  priority when the new one is higher; priorities are strict. `close(timeout)` refuses new calls
  ("The service is stopping.") and lets the others finish, then fails what is left. A call whose
  task is cancelled (its deadline, its caller's cancel, its closed connection) leaves the queue or
  has its result dropped, and the batch runs on until every one of its calls has ended; then an
  `async` model is cancelled and `batch_cancelled()` turns true for a plain one.
  `batcher.status` is a `ServingStatus` resource (`queueDepth`, `queueLimit`, `running`,
  `completed`, `failed`, `refused`, `cancelled`, `latencyP50`, `latencyP95`, `latencyP99`,
  `batchSize`, read-only), set at most every `status_interval`. `esiur.serving.tensor_batch` has
  `join`, `split`, `pad` and `to_ragged`. With `for_tensors`, a `key` the node gives is added to
  the key of the tensors (element type and sizes after the first), a `size` replaces the rows, and
  a batch of one call is passed to the model and returned without a copy. The texts of the
  failures, and what each counter counts, are those of the .NET port. `tools/bench_serving.py` measures it and
  `tools/serving_node.py` is a node for the interop tests of other libraries.
- **An `AsyncException` a function raises keeps its code**, breaking for callers that relied on
  the old answer (`docs/serving.md`, decision 2). It is answered as an Execution error with its own
  code and its message alone; it was `RUNTIME_EXCEPTION` with `"AsyncException: ..."`. Any other
  exception is answered as before.
- **`esiur.net.current_call()`** (`docs/serving.md`, decision 6) gives the running function an
  `InvocationContext`: its `connection` and the seconds left of its deadline (`time_left`, `None`
  for a call without one). Tasks the function starts inherit it; outside a served call it is
  `None`.

## 0.2.0b1

Tensor values and region updates, as designed in `docs/tensor-type.md` of esiur-dotnet. This
release speaks protocol version 2, the version of esiur-dotnet and esiur-ts 4.0.

- **Breaking protocol change: protocol version 2.** A peer states its protocol version in the
  session header `VERSION` (key 0) and refuses a handshake whose version differs from its own; an
  absent header means version 1. The refusal names both versions (`Protocol version mismatch: this
  peer speaks version 2 and the remote peer speaks version 1.`).
- **Tensors.** A block of numbers with a shape, sent as one descriptor and the raw little-endian
  elements. A received tensor is a read-only `numpy.ndarray` over the packet when NumPy can be
  imported (`pip install esiur[numpy]`) and an `esiur.data.tensor.Tensor` otherwise;
  `set_numpy_mapping` forces either. A member declares its type with
  `t.tensor(t.f32, (None, 768))`, `None` for a free size; `t.f16` is the new `Float16` element.
  The shape is checked where a value enters or leaves a member, and a mismatch names the member:
  ``Property `X` is declared Tensor<Float32>[*,4] and cannot hold Tensor<Float32>[2,3].``
- **Packed float lists.** `TypedList(t.f32)` and `TypedList(t.f64)` carry their elements raw
  instead of one TDU per element, so NaN and the infinities survive in a list.
- **Region updates.** `Instance.modified_region(name, offset, size)` publishes a part of a tensor
  property that was changed in place, as the new notification `PropertyRegionModified` (0x2). A
  store can implement `modify_region`. A proxy applies a region only to a copy at the revision the
  region builds on; otherwise it detaches, attaches again and merges the snapshot into the same
  proxy object.
- **Member indexes** are sent in the fewest bytes, `UInt8` up to 255 and `UInt16` above. A type
  can have 65,536 properties, functions and events each and at most 256 constants.

- **Tensors beyond one packet.** A node sends a tensor too large for the peer as a *head*: the
  descriptor and no elements (`docs/tensor-large.md` of esiur-dotnet). A proxy property is then
  unloaded and reads as `None`; `get_tensor_head` gives the shape, `load_tensor(name,
  on_progress=None)` fetches it in chunks with the new request `GetPropertyRegion` (0x6),
  `get_region(name, offset, size)` fetches one box and `unload_tensor` gives the memory back.
  `maximum_tensor_size` on the connection loads tensors up to that size without being asked;
  `tensor_chunk_size` and `tensor_fetch_window` tune the load. A node forces heads with
  `inline_tensor_limit`. `on_modification` listeners receive the head or the region with the value.
- **Region writes from a client.** `Property(region_writable=True)` lets a peer change a box of a
  tensor property with the new request `SetPropertyRegion` (0x5): `set_region(name, offset, value,
  *, base_age=None)` on a proxy, which returns the new revision; with `base_age` the write is
  refused with `RevisionConflict` unless the node is still at that revision. A resource refuses a
  write in `on_region_writing(self, name, region, sender)`. The proxy does not change its own copy;
  the change comes back as a region update.
- A request whose code this library does not know is answered with the error `NotSupported`
  instead of silence.

- **Compatibility contract** (`docs/protocol-compatibility.md` of esiur-dotnet). A peer lists what
  it answers in the new session header `FEATURES` (23): `EpFeature`, `connection.remote_features`
  and `connection.supports(feature)`. This library lists `KeepAlive`, which it now answers. An
  unknown reply code ends its request instead of leaving it pending; a notification whose value
  cannot be decoded is dropped and the property resynchronized, and the connection stays open.
- Permission denials now use the codes of esiur-dotnet: a denied `SetProperty` is
  `Exception`/`SET_PROPERTY_DENIED` and a denied call `Management`/`INVOKE_DENIED` (both were
  `ACCESS_DENIED`).

### Not in this release

- The casting rules: a declared tensor takes a `Tensor` or an `ndarray` and nothing else, not a
  list of numbers. There is no JSON form.
- The journal, the slow-subscriber rule and the shared packet. `ReattachResource` is answered
  with `NotImplemented`, so a .NET or TypeScript proxy that has to resynchronize against a Python
  node gets that error. The region deltas of a reattach (`docs/tensor-reattach.md`) are therefore not
  here either: a proxy resynchronizes by detaching and attaching again.
- The tests run against esiur-ts in both directions and against the shared wire vectors. Against
  esiur-dotnet only the large tensors and the region writes are run, in both directions, by
  `tests/test_interop_dotnet.py` when `ESIUR_DOTNET_INTEROP` names a built interop node.

### Migration notes

- Upgrade a node and its clients together: a version 2 peer and an older peer refuse each other
  at connection time.
- The content of a `Float32` or `Float64` list has changed on the wire. Anything that keeps
  composed values outside a connection has to be read with the library that wrote it and written
  again.
- A store that keeps a reference to a value it is given has to copy a tensor: the application
  changes it in place afterwards.
