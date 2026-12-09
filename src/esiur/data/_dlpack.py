"""DLPack export of a :class:`~esiur.data.Tensor` without NumPy (``Tensor.__dlpack__``).

A tensor's elements are handed to the consumer in place: the capsule points into the buffer the
tensor views, and holds that buffer (``PyObject_GetBuffer``) until the consumer's deleter, or
the capsule's destructor when no consumer took it, releases it. The structures are those of
``dlpack.h`` 1.x; the legacy, unversioned capsule is given to a consumer that does not ask for a
version, as the Python array API standard says.
"""

from __future__ import annotations

import array
import ctypes
import sys
from typing import Any

from .tru import TruIdentifier

#: ``kDLCPU``.
CPU = 1

#: The version written into a versioned capsule. 1.1 added the FP8 type codes; the structures
#: are those of 1.0.
VERSION = (1, 1)

READ_ONLY = 1 << 0
IS_COPIED = 1 << 1

#: Element type -> (DLPack type code, bits).
DTYPES: dict[int, tuple[int, int]] = {
    TruIdentifier.BOOL: (6, 8),  # kDLBool
    TruIdentifier.UINT8: (1, 8),  # kDLUInt
    TruIdentifier.INT8: (0, 8),  # kDLInt
    TruIdentifier.UINT16: (1, 16),
    TruIdentifier.INT16: (0, 16),
    TruIdentifier.UINT32: (1, 32),
    TruIdentifier.INT32: (0, 32),
    TruIdentifier.UINT64: (1, 64),
    TruIdentifier.INT64: (0, 64),
    TruIdentifier.FLOAT16: (2, 16),  # kDLFloat
    TruIdentifier.FLOAT32: (2, 32),
    TruIdentifier.FLOAT64: (2, 64),
    TruIdentifier.BFLOAT16: (4, 16),  # kDLBfloat
    TruIdentifier.FLOAT8_E4M3: (10, 8),  # kDLFloat8_e4m3fn
    TruIdentifier.FLOAT8_E5M2: (12, 8),  # kDLFloat8_e5m2
}


class _Device(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _Device),
        ("ndim", ctypes.c_int32),
        ("dtype", _DataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _Managed(ctypes.Structure):
    """``DLManagedTensor``: the legacy, unversioned form."""

    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


class _Version(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class _ManagedVersioned(ctypes.Structure):
    """``DLManagedTensorVersioned``."""

    _fields_ = [
        ("version", _Version),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", _DLTensor),
    ]


class _PyBuffer(ctypes.Structure):
    """``Py_buffer``, whose layout is part of the stable ABI."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
    ]


_LEGACY_NAME = b"dltensor"
_VERSIONED_NAME = b"dltensor_versioned"

_DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_DESTRUCTOR = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _Export:
    """Everything a capsule points at, kept alive until the deleter runs."""

    __slots__ = ("buffer", "managed", "shape", "strides")

    def __init__(self, managed: Any, shape: Any, strides: Any, buffer: _PyBuffer) -> None:
        self.managed = managed
        self.shape = shape
        self.strides = strides
        self.buffer = buffer


#: Live exports by the address of their managed structure.
_exports: dict[int, _Export] = {}

_api: Any = None


def _python_api() -> Any:
    """The C API functions used here, as private function objects (indexing ``pythonapi``
    makes new ones, so the argument types set here change nothing for other users)."""
    global _api
    if _api is None:
        python = getattr(ctypes, "pythonapi", None)
        if python is None:
            raise BufferError("DLPack export needs the CPython C API (ctypes.pythonapi).")
        get_buffer = python["PyObject_GetBuffer"]
        get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
        get_buffer.restype = ctypes.c_int
        release = python["PyBuffer_Release"]
        release.argtypes = [ctypes.POINTER(_PyBuffer)]
        release.restype = None
        capsule_new = python["PyCapsule_New"]
        capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        capsule_new.restype = ctypes.py_object
        is_valid = python["PyCapsule_IsValid"]
        is_valid.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        is_valid.restype = ctypes.c_int
        get_pointer = python["PyCapsule_GetPointer"]
        get_pointer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        get_pointer.restype = ctypes.c_void_p
        _api = (get_buffer, release, capsule_new, is_valid, get_pointer)
    return _api


def _delete(address: int | None) -> None:
    """The deleter of every managed structure: releases the buffer it held."""
    export = _exports.pop(address or 0, None)
    if export is not None:
        _python_api()[1](ctypes.byref(export.buffer))


def _destroy(capsule: int | None, name: bytes) -> None:
    """A capsule no consumer renamed was never taken: delete what it points at."""
    _, _, _, is_valid, get_pointer = _python_api()
    if capsule and is_valid(capsule, name):
        _delete(get_pointer(capsule, name))


_deleter = _DELETER(_delete)
_legacy_destructor = _DESTRUCTOR(lambda capsule: _destroy(capsule, _LEGACY_NAME))
_versioned_destructor = _DESTRUCTOR(lambda capsule: _destroy(capsule, _VERSIONED_NAME))


def capsule(source: Any, element: int, shape: tuple[int, ...], versioned: bool, flags: int) -> Any:
    """A DLPack capsule over the bytes of ``source`` (a buffer of the elements, little-endian
    and row-major, in this host's byte order), on the CPU."""
    get_buffer, release, capsule_new, _, _ = _python_api()
    buffer = _PyBuffer()
    get_buffer(source, ctypes.byref(buffer), 0)  # PyBUF_SIMPLE; raises on failure
    try:
        rank = len(shape)
        sizes = (ctypes.c_int64 * max(rank, 1))(*shape)
        steps = (ctypes.c_int64 * max(rank, 1))()
        step = 1
        for dimension in range(rank - 1, -1, -1):
            steps[dimension] = step
            step *= shape[dimension]
        managed: Any = _ManagedVersioned() if versioned else _Managed()
        tensor = managed.dl_tensor
        tensor.data = buffer.buf
        tensor.device = _Device(CPU, 0)
        tensor.ndim = rank
        code, bits = DTYPES[element]
        tensor.dtype = _DataType(code, bits, 1)
        tensor.shape = ctypes.cast(sizes, ctypes.POINTER(ctypes.c_int64))
        tensor.strides = ctypes.cast(steps, ctypes.POINTER(ctypes.c_int64))
        tensor.byte_offset = 0
        managed.manager_ctx = None
        managed.deleter = ctypes.cast(_deleter, ctypes.c_void_p).value
        if versioned:
            managed.version = _Version(*VERSION)
            managed.flags = flags
        address = ctypes.addressof(managed)
        _exports[address] = _Export(managed, sizes, steps, buffer)
    except BaseException:
        release(ctypes.byref(buffer))
        raise
    destructor = _versioned_destructor if versioned else _legacy_destructor
    try:
        return capsule_new(
            address,
            _VERSIONED_NAME if versioned else _LEGACY_NAME,
            ctypes.cast(destructor, ctypes.c_void_p),
        )
    except BaseException:
        _delete(address)
        raise


def live_exports() -> int:
    """How many exports are still held (for the tests)."""
    return len(_exports)


def native_copy(data: memoryview, element_size: int) -> bytearray:
    """A copy of little-endian elements in this host's byte order."""
    copy = bytearray(data)
    if sys.byteorder == "big" and element_size > 1:
        code = next(c for c in "HILQ" if array.array(c).itemsize == element_size)
        swapped = array.array(code)
        swapped.frombytes(bytes(copy))
        swapped.byteswap()
        copy = bytearray(swapped.tobytes())
    return copy
