# Release notes

## Unreleased

Tensor values and region updates, as designed in `docs/tensor-type.md` of esiur-dotnet. This
release speaks protocol version 2, the version of the esiur-dotnet and esiur-ts releases after 3.2.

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
