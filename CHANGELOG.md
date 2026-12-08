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
  `lease_idle_timeout` (60 s), `maximum_pending_lease_reads` (64), `lease_copies` (False),
  `lease_read_window` (4) and `lease_stall_timeout` (30 s); `Warehouse.maximum_leased_bytes` (0)
  bounds the process. 0 is no bound, or never for a timeout. `inline_tensor_limit` is a setting of
  every connection; a server's value is the default of its connections, and a client sets its own.
- **Events above the limits are refused on the sender.** An event argument the peer's limits
  refuse skips that connection, is reported to `on_event_refused` and counted in
  `refused_events`; the other subscribers receive it and the receiver no longer closes the
  connection.
- **Breaking for previews.** Calls do not cross between this release and an earlier preview such
  as 0.2.0b1: a node of this release answers a call request without `Leases` with `PARSE_ERROR`,
  and an earlier preview answers a leased argument with `PARSE_ERROR`, fails a `Leased` reply and
  answers `GetLeaseRegion` with `NotSupported`.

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
