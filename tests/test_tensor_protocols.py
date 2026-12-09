"""The array protocols of ``Tensor`` (``__array__``, ``__dlpack__``, ``__dlpack_device__``,
``__buffer__``), writable received tensors, the PyTorch conversions and the receive path that
snapshots each packet once (workstream D of docs/ml-roadmap.md in esiur-dotnet).

Each protocol is tested with NumPy and without it: without, by making the tensor module see no
NumPy, and in a child interpreter in which ``import numpy`` fails.
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import math
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from memory_socket import MemorySocket

from esiur.data import (
    Tensor,
    TruIdentifier,
    _dlpack,
    compose,
    parse,
    set_numpy_mapping,
    set_writable_tensors,
    t,
    torch_tensors,
)
from esiur.data import tensor as tensor_module
from esiur.net import EpConnection
from esiur.net import connection as connection_module
from esiur.resource import MemoryStore, Resource, Warehouse, function
from esiur.security import AllowAll

T = TruIdentifier

#: One sample per element type: element, shape, values (exact in every type that has them).
SAMPLES: list[tuple[int, tuple[int, ...], list[Any]]] = [
    (T.BOOL, (3,), [True, False, True]),
    (T.UINT8, (2, 2), [0, 1, 254, 255]),
    (T.INT8, (2, 2), [-128, -1, 0, 127]),
    (T.UINT16, (2,), [0, 65535]),
    (T.INT16, (2,), [-32768, 32767]),
    (T.UINT32, (2,), [0, 2**32 - 1]),
    (T.INT32, (2, 1), [-(2**31), 2**31 - 1]),
    (T.UINT64, (2,), [0, 2**64 - 1]),
    (T.INT64, (2,), [-(2**63), 2**63 - 1]),
    (T.FLOAT16, (2, 2), [0.5, -2.0, 65504.0, 0.0]),
    (T.FLOAT32, (2, 3), [0.5, 0.25, 1, 2, 3, 4]),
    (T.FLOAT64, (), [math.pi]),
    (T.BFLOAT16, (2, 2), [1.5, -2.0, 3.0e38, 0.0]),
    (T.FLOAT8_E4M3, (2, 2), [0.5, -448.0, 0.001953125, 0.0]),
    (T.FLOAT8_E5M2, (2, 2), [0.5, -57344.0, 1.52587890625e-05, 0.0]),
]
NO_FORMAT = (T.BFLOAT16, T.FLOAT8_E4M3, T.FLOAT8_E5M2)
FORMATS = {
    T.BOOL: "?", T.UINT8: "B", T.INT8: "b", T.UINT16: "H", T.INT16: "h", T.UINT32: "I",
    T.INT32: "i", T.UINT64: "Q", T.INT64: "q", T.FLOAT16: "e", T.FLOAT32: "f", T.FLOAT64: "d",
}  # fmt: skip
DLPACK_TYPES = {
    T.BOOL: (6, 8), T.UINT8: (1, 8), T.INT8: (0, 8), T.UINT16: (1, 16), T.INT16: (0, 16),
    T.UINT32: (1, 32), T.INT32: (0, 32), T.UINT64: (1, 64), T.INT64: (0, 64),
    T.FLOAT16: (2, 16), T.FLOAT32: (2, 32), T.FLOAT64: (2, 64), T.BFLOAT16: (4, 16),
    T.FLOAT8_E4M3: (10, 8), T.FLOAT8_E5M2: (12, 8),
}  # fmt: skip
NEEDS_BUFFER = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="__buffer__ is called from Python 3.12 (PEP 688)"
)
SAMPLE_IDS = [str(element) for element, _, _ in SAMPLES]


@pytest.fixture(autouse=True)
def plain_tensors() -> Iterator[None]:
    """Decode to ``Tensor`` here, read-only, whether or not NumPy is installed."""
    set_numpy_mapping(False)
    set_writable_tensors(False)
    yield
    set_numpy_mapping(None)
    set_writable_tensors(False)


@pytest.fixture
def without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tensor module sees no NumPy and no ml_dtypes."""
    monkeypatch.setattr(tensor_module, "_numpy", lambda: None)
    monkeypatch.setattr(tensor_module, "_ml_dtypes", lambda: None)


def make(element: int, shape: tuple[int, ...], values: list[Any]) -> Tensor:
    return Tensor.from_values(element, shape, values)


def received(tensor: Tensor) -> Tensor:
    """The tensor as a connection hands it over: a read-only view over the packet."""
    value = parse(compose(tensor))
    assert isinstance(value, Tensor)
    return value


# ---- the buffer protocol ----------------------------------------------------------------------


@NEEDS_BUFFER
@pytest.mark.parametrize(("element", "shape", "values"), SAMPLES, ids=SAMPLE_IDS)
def test_memoryview_is_a_typed_view_without_a_copy(
    element: int, shape: tuple[int, ...], values: list[Any]
) -> None:
    tensor = make(element, shape, values)
    if element in NO_FORMAT:
        with pytest.raises(BufferError, match="no buffer format; Tensor.data gives its bits"):
            memoryview(tensor)
        return
    view = memoryview(tensor)
    assert view.format == FORMATS[element]
    assert view.shape == shape and view.itemsize == tensor.element_size
    assert not view.readonly
    assert view.tobytes() == bytes(tensor.data)
    if shape:
        assert view.cast("B").cast(FORMATS[element]).tolist() == tensor.values()
    else:
        assert view.tolist() == tensor.values()[0]
    # It is the tensor's own memory.
    tensor.data[0] ^= 1
    assert view.tobytes() == bytes(tensor.data)


@NEEDS_BUFFER
def test_memoryview_of_a_received_tensor_is_read_only() -> None:
    tensor = received(make(T.FLOAT32, (2, 3), [0.5, 0.25, 1, 2, 3, 4]))
    view = memoryview(tensor)
    assert view.readonly and view.shape == (2, 3) and view[1, 2] == 4.0
    with pytest.raises(TypeError):
        view[0, 0] = 1.0


@NEEDS_BUFFER
def test_memoryview_of_tensors_without_elements() -> None:
    assert memoryview(make(T.INT32, (0,), [])).shape == (0,)
    assert memoryview(make(T.FLOAT64, (), [2.5])).shape == ()
    with pytest.raises(BufferError, match="a memoryview cannot take its shape"):
        memoryview(make(T.INT8, (2, 0), []))


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="Python 3.12 calls __buffer__")
def test_before_python_3_12_the_buffer_is_data() -> None:
    tensor = make(T.FLOAT32, (2,), [1, 2])
    with pytest.raises(TypeError):
        memoryview(tensor)
    assert memoryview(tensor.data).cast("f", tensor.shape).tolist() == [1.0, 2.0]


@NEEDS_BUFFER
def test_memoryview_needs_no_numpy(without_numpy: None) -> None:
    assert memoryview(make(T.INT16, (2,), [-1, 7])).tolist() == [-1, 7]


@NEEDS_BUFFER
def test_a_big_endian_host_has_no_buffer_for_wide_elements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tensor_module.sys, "byteorder", "big")
    with pytest.raises(BufferError, match="little-endian"):
        memoryview(make(T.INT16, (1,), [1]))
    assert memoryview(make(T.INT8, (1,), [1])).tolist() == [1]


# ---- DLPack, read without NumPy -----------------------------------------------------------------


class _Capsule:
    """Reads a capsule as a consumer would, through the C API."""

    def __init__(self) -> None:
        python = ctypes.pythonapi
        self.get_pointer = python["PyCapsule_GetPointer"]
        self.get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        self.get_pointer.restype = ctypes.c_void_p
        self.get_name = python["PyCapsule_GetName"]
        self.get_name.argtypes = [ctypes.py_object]
        self.get_name.restype = ctypes.c_char_p
        self.set_name = python["PyCapsule_SetName"]
        self.set_name.argtypes = [ctypes.py_object, ctypes.c_char_p]
        self.set_name.restype = ctypes.c_int

    def managed(self, capsule: Any) -> Any:
        name = self.get_name(capsule)
        kind = _dlpack._ManagedVersioned if name == b"dltensor_versioned" else _dlpack._Managed
        return kind.from_address(self.get_pointer(capsule, name))

    def consume(self, capsule: Any) -> Any:
        """Take the tensor: rename the capsule as a consumer does; the deleter is now ours."""
        managed = self.managed(capsule)
        name = self.get_name(capsule)
        self.set_name(capsule, b"used_" + name)
        return managed


CAPSULES = _Capsule()


def read_dl_tensor(managed: Any) -> tuple[int, tuple[int, int], tuple[int, ...], tuple[int, ...]]:
    tensor = managed.dl_tensor
    rank = tensor.ndim
    return (
        tensor.data,
        (tensor.dtype.code, tensor.dtype.bits),
        tuple(tensor.shape[i] for i in range(rank)),
        tuple(tensor.strides[i] for i in range(rank)),
    )


def buffer_address(view: memoryview) -> int:
    """Where the bytes of ``view`` start, read or write."""
    get_buffer, release = ctypes.pythonapi["PyObject_GetBuffer"], ctypes.pythonapi["PyBuffer_Release"]
    get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_dlpack._PyBuffer), ctypes.c_int]
    release.argtypes = [ctypes.POINTER(_dlpack._PyBuffer)]
    buffer = _dlpack._PyBuffer()
    get_buffer(view, ctypes.byref(buffer), 0)
    address = buffer.buf or 0
    release(ctypes.byref(buffer))
    return int(address)


def row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides, step = [], 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def test_dlpack_device_is_the_cpu() -> None:
    assert make(T.FLOAT32, (1,), [1]).__dlpack_device__() == (1, 0)


@pytest.mark.parametrize(("element", "shape", "values"), SAMPLES, ids=SAMPLE_IDS)
def test_dlpack_exports_every_element_type_in_place(
    element: int, shape: tuple[int, ...], values: list[Any], without_numpy: None
) -> None:
    tensor = make(element, shape, values)
    before = _dlpack.live_exports()
    capsule = tensor.__dlpack__(max_version=(1, 0))
    managed = CAPSULES.managed(capsule)
    assert (managed.version.major, managed.version.minor) == _dlpack.VERSION
    assert managed.flags == 0  # writable, not copied
    address, dtype, sizes, strides = read_dl_tensor(managed)
    assert address == buffer_address(tensor.data)
    assert dtype == DLPACK_TYPES[element] and managed.dl_tensor.dtype.lanes == 1
    assert (managed.dl_tensor.device.device_type, managed.dl_tensor.device.device_id) == (1, 0)
    assert sizes == shape
    assert strides == row_major_strides(shape)  # in elements
    assert _dlpack.live_exports() == before + 1
    del capsule  # never consumed: the destructor deletes it
    gc.collect()
    assert _dlpack.live_exports() == before


def test_a_consumed_capsule_is_released_by_the_deleter() -> None:
    view = memoryview(bytearray(24))
    tensor = Tensor(T.INT32, (2, 3), view)
    before = _dlpack.live_exports()
    capsule = tensor.__dlpack__()
    managed = CAPSULES.consume(capsule)
    assert isinstance(managed, _dlpack._Managed)  # no max_version: the legacy capsule
    del capsule  # renamed: the destructor leaves it to the consumer
    gc.collect()
    assert _dlpack.live_exports() == before + 1
    # The buffer is held: the view under the tensor cannot be released meanwhile.
    with pytest.raises(BufferError):
        view.release()
    deleter = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(managed.deleter)
    deleter(ctypes.addressof(managed))
    assert _dlpack.live_exports() == before
    view.release()


def test_dlpack_of_a_received_tensor() -> None:
    tensor = received(make(T.FLOAT32, (2,), [1, 2]))
    capsule = tensor.__dlpack__(max_version=(1, 2))
    managed = CAPSULES.managed(capsule)
    assert managed.flags == _dlpack.READ_ONLY
    assert read_dl_tensor(managed)[0] == buffer_address(tensor.data)
    # The legacy capsule cannot say read-only.
    with pytest.raises(BufferError, match="read-only.*copy=True.*set_writable_tensors"):
        tensor.__dlpack__()
    with pytest.raises(BufferError, match="read-only"):
        tensor.__dlpack__(max_version=(0, 8), copy=False)
    legacy = tensor.__dlpack__(copy=True)
    assert read_dl_tensor(CAPSULES.managed(legacy))[0] != buffer_address(tensor.data)
    versioned = tensor.__dlpack__(max_version=(1, 0), copy=True)
    copied_versioned = CAPSULES.managed(versioned)
    assert copied_versioned.flags == _dlpack.IS_COPIED
    data = ctypes.string_at(copied_versioned.dl_tensor.data, 8)
    assert data == bytes(tensor.data)


def test_dlpack_arguments() -> None:
    tensor = make(T.FLOAT32, (1,), [1])
    with pytest.raises(ValueError, match="stream must be None"):
        tensor.__dlpack__(stream=0)
    with pytest.raises(BufferError, match="CPU"):
        tensor.__dlpack__(dl_device=(2, 0))
    assert tensor.__dlpack__(dl_device=(1, 0)) is not None


def test_dlpack_on_a_big_endian_host_copies_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tensor_module.sys, "byteorder", "big")
    monkeypatch.setattr(_dlpack.sys, "byteorder", "big")
    tensor = make(T.UINT16, (2,), [0x0102, 0x0304])
    with pytest.raises(BufferError, match="little-endian"):
        tensor.__dlpack__(copy=False)
    capsule = tensor.__dlpack__(max_version=(1, 0))
    managed = CAPSULES.managed(capsule)
    assert managed.flags == _dlpack.IS_COPIED
    assert ctypes.string_at(managed.dl_tensor.data, 4) == bytes([1, 2, 3, 4])


# ---- NumPy ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("element", "shape", "values"), SAMPLES, ids=SAMPLE_IDS)
def test_numpy_asarray_and_from_dlpack(
    element: int, shape: tuple[int, ...], values: list[Any]
) -> None:
    numpy = pytest.importorskip("numpy")
    if element in NO_FORMAT:
        pytest.importorskip("ml_dtypes")
    tensor = make(element, shape, values)
    expected = tensor.to_numpy()
    array = numpy.asarray(tensor)
    assert array.dtype == expected.dtype and array.shape == shape
    assert array.tobytes() == expected.tobytes()
    assert numpy.shares_memory(array, expected)  # no copy
    shared = numpy.from_dlpack(tensor)
    assert shared.dtype == expected.dtype and shared.shape == shape
    assert shared.tobytes() == expected.tobytes()
    assert numpy.shares_memory(shared, expected)


def test_numpy_from_a_received_tensor_is_read_only() -> None:
    numpy = pytest.importorskip("numpy")
    tensor = received(make(T.FLOAT32, (2,), [1, 2]))
    assert not numpy.asarray(tensor).flags.writeable
    assert not numpy.from_dlpack(tensor).flags.writeable
    assert numpy.array(tensor).flags.writeable  # numpy.array copies


def test_array_dtype_and_copy_follow_numpy_2() -> None:
    numpy = pytest.importorskip("numpy")
    tensor = make(T.INT16, (3,), [1, -2, 3])
    same = tensor.__array__()
    assert same.dtype == numpy.int16 and not same.flags.owndata
    assert tensor.__array__(numpy.int16, copy=False).base is not None
    owned = tensor.__array__(copy=True)
    owned[0] = 9
    assert tensor.values()[0] == 1
    assert tensor.__array__(numpy.float64).tolist() == [1.0, -2.0, 3.0]
    with pytest.raises(ValueError, match="without a copy"):
        tensor.__array__(numpy.float64, copy=False)
    assert numpy.asarray(tensor, dtype=numpy.float32).dtype == numpy.float32
    with pytest.raises(ValueError):
        numpy.asarray(tensor, dtype=numpy.float32, copy=False)


@pytest.mark.parametrize("element", NO_FORMAT, ids=[str(e) for e in NO_FORMAT])
def test_bfloat16_and_fp8_without_ml_dtypes(
    element: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    numpy = pytest.importorskip("numpy")
    monkeypatch.setattr(tensor_module, "_ml_dtypes", lambda: None)
    sample = next(item for item in SAMPLES if item[0] == element)
    tensor = make(*sample)
    with pytest.raises(ImportError, match=r"ml_dtypes.*dtype=numpy.float32"):
        numpy.asarray(tensor)
    widened = numpy.asarray(tensor, dtype=numpy.float32)
    assert widened.dtype == numpy.float32 and widened.shape == tensor.shape
    assert widened.reshape(-1).tolist() == tensor.values()  # exactly
    assert numpy.asarray(tensor, dtype=numpy.float64).reshape(-1).tolist() == tensor.values()
    with pytest.raises(ValueError, match="without a copy"):
        tensor.__array__(numpy.float32, copy=False)


def test_array_without_numpy(without_numpy: None) -> None:
    with pytest.raises(ImportError, match="NumPy is not installed"):
        make(T.FLOAT32, (1,), [1]).__array__()


def test_the_protocols_in_an_interpreter_without_numpy() -> None:
    """``import numpy`` fails in the child; memoryview and DLPack still work."""
    script = textwrap.dedent(
        """
        import sys
        sys.modules["numpy"] = None  # import numpy raises ImportError
        sys.modules["ml_dtypes"] = None
        from esiur.data import Tensor, compose, parse, set_writable_tensors, t
        tensor = Tensor.from_values(t.f32, (2, 2), [1, 2, 3, 4])
        if sys.version_info >= (3, 12):
            assert memoryview(tensor).tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert tensor.__dlpack_device__() == (1, 0)
        assert type(tensor.__dlpack__(max_version=(1, 0))).__name__ == "PyCapsule"
        try:
            tensor.__array__()
            raise AssertionError("__array__ needs NumPy")
        except ImportError:
            pass
        incoming = parse(compose(tensor))
        assert isinstance(incoming, Tensor) and not incoming.writable
        set_writable_tensors(True)
        incoming = parse(compose(tensor))
        assert isinstance(incoming, Tensor) and incoming.writable
        assert type(incoming.__dlpack__()).__name__ == "PyCapsule"
        bf16 = Tensor.from_values(t.bf16, (1,), [1.5])
        assert type(bf16.__dlpack__()).__name__ == "PyCapsule"
        assert "numpy" not in [name for name, module in sys.modules.items() if module]
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=child_environment(),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def child_environment() -> dict[str, str]:
    """This environment, with ``src`` on the path, for a child interpreter."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    return environment


# ---- writable received tensors ------------------------------------------------------------------


def test_received_tensors_are_read_only_views_by_default() -> None:
    tensor = received(make(T.INT32, (2,), [1, 2]))
    assert not tensor.writable
    assert isinstance(tensor.data.obj, bytes)


def test_set_writable_tensors_gives_each_its_own_buffer() -> None:
    set_writable_tensors(True)
    packet = compose([make(T.INT32, (2,), [1, 2]), make(T.INT32, (2,), [3, 4])])
    first, second = parse(packet)
    assert first.writable and second.writable
    assert first.data.obj is not second.data.obj
    first.data[0] = 9
    assert first.values() == [9, 2] and second.values() == [3, 4]
    assert packet == compose([make(T.INT32, (2,), [1, 2]), make(T.INT32, (2,), [3, 4])])


def test_set_writable_tensors_with_the_numpy_mapping() -> None:
    numpy = pytest.importorskip("numpy")
    set_numpy_mapping(True)
    assert not parse(compose(make(T.FLOAT32, (2,), [1, 2]))).flags.writeable
    set_writable_tensors(True)
    array = parse(compose(make(T.FLOAT32, (2,), [1, 2])))
    assert isinstance(array, numpy.ndarray) and array.flags.writeable
    array[0] = 5
    assert array.tolist() == [5.0, 2.0]


# ---- PyTorch -------------------------------------------------------------------------------------


def test_torch_is_not_imported_with_esiur() -> None:
    script = (
        "import sys, esiur, esiur.data, esiur.net, esiur.data.torch_tensors;"
        " print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=child_environment(),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_without_torch_the_conversions_name_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"esiur\[torch\]"):
        torch_tensors.to_torch(make(T.FLOAT32, (1,), [1]))
    with pytest.raises(ImportError, match=r"esiur\[torch\]"):
        torch_tensors.from_torch(object())


def test_every_element_type_has_a_torch_dtype() -> None:
    assert set(torch_tensors.TORCH_DTYPES) == set(DLPACK_TYPES)


@pytest.mark.parametrize(("element", "shape", "values"), SAMPLES, ids=SAMPLE_IDS)
def test_to_torch_and_back(element: int, shape: tuple[int, ...], values: list[Any]) -> None:
    torch = pytest.importorskip("torch")
    name = torch_tensors.TORCH_DTYPES[element]
    if getattr(torch, name, None) is None:
        pytest.skip(f"this PyTorch has no torch.{name}")
    tensor = make(element, shape, values)
    result = torch_tensors.to_torch(tensor)
    assert str(result.dtype) == f"torch.{name}" and tuple(result.shape) == shape
    back = torch_tensors.from_torch(result)
    assert back == tensor
    # Shared: a writable tensor is not copied.
    tensor.data[0] ^= 1
    assert torch_tensors.from_torch(result, copy=True) == tensor


def test_to_torch_copies_a_received_tensor() -> None:
    torch = pytest.importorskip("torch")
    tensor = received(make(T.FLOAT32, (2,), [1, 2]))
    with pytest.raises(ValueError, match="read-only"):
        torch_tensors.to_torch(tensor, copy=False)
    result = torch_tensors.to_torch(tensor)
    result[0] = 7
    assert tensor.values() == [1.0, 2.0]
    assert result.dtype == torch.float32


def test_from_torch_refuses_what_is_not_an_element_type() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(TypeError, match="complex64 is not an element type"):
        torch_tensors.from_torch(torch.zeros(2, dtype=torch.complex64))
    strided = torch.arange(12, dtype=torch.int32).reshape(3, 4)[:, ::2]
    with pytest.raises(ValueError, match="without a copy"):
        torch_tensors.from_torch(strided, copy=False)
    assert torch_tensors.from_torch(strided).values() == [0, 2, 4, 6, 8, 10]


# ---- the receive path ---------------------------------------------------------------------------


class Source(Resource):
    @function(t.tensor(t.f32), [t.i32])
    def make(self, count: int) -> Tensor:
        return Tensor.from_values(t.f32, (count,), [float(i) for i in range(count)])


async def test_a_packet_in_pieces_is_copied_once_and_its_tensors_stay_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[int] = []
    snapshot = connection_module._snapshot

    def counted(buffer: bytearray, start: int, end: int) -> bytes:
        copied.append(end - start)
        return snapshot(buffer, start, end)

    monkeypatch.setattr(connection_module, "_snapshot", counted)
    warehouse = Warehouse()
    warehouse.register_permissions(AllowAll())
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/source", Source())
    await warehouse.open()
    client = EpConnection()
    server = EpConnection(warehouse=warehouse)
    a, b = MemorySocket.pair(chunk=4096)
    server.start_responder_handshake()
    server.assign(b)
    client.start_initiator_handshake("example.test")
    client.assign(a)
    try:
        await client.when_ready()
        remote = await client.get("sys/source")
        count = 256 * 1024  # 1 MiB of elements, in 256 pieces of 4 KiB
        copied.clear()
        first = await remote.call("make", count)
        reply = [size for size in copied if size > count * 4]
        assert len(reply) == 1 and reply[0] < count * 4 + 64  # the reply packet, once
        assert sum(copied) < count * 4 + 4096  # and nothing else of size
        assert isinstance(first, Tensor) and not first.writable
        # The buffer moves on; the first result still views its own snapshot.
        second = await remote.call("make", 3)
        await asyncio.sleep(0)
        assert second.values() == [0.0, 1.0, 2.0]
        assert first.values()[:3] == [0.0, 1.0, 2.0] and first.values()[-1] == count - 1
        assert len(client._buffer) == 0
    finally:
        client.close()
        await client.wait_closed()
        await warehouse.close()
