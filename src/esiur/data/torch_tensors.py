"""PyTorch conversions of tensors (``pip install esiur[torch]``).

:func:`to_torch` makes a ``torch.Tensor`` of a :class:`~esiur.data.Tensor` (or of an ``ndarray``
the NumPy mapping gave), and :func:`from_torch` a :class:`~esiur.data.Tensor` of a
``torch.Tensor``, for every element type: ``BFloat16`` is ``torch.bfloat16``, ``Float8E4M3`` is
``torch.float8_e4m3fn`` and ``Float8E5M2`` is ``torch.float8_e5m2``. The unsigned types of more
than one byte need a PyTorch that has ``torch.uint16``, ``torch.uint32`` and ``torch.uint64``.

``torch`` is imported by these functions, never when ``esiur`` is imported. Nothing here needs
NumPy or ml_dtypes, though :func:`from_torch` uses NumPy, when it is installed, to share the
elements instead of copying them. A quantized ``torch`` tensor is a
:class:`~esiur.data.QuantizedTensor` (``QuantizedTensor.from_torch``), not a tensor.
"""

from __future__ import annotations

import ctypes
import importlib
import sys
from typing import Any

from . import _dlpack
from .tensor import Tensor, _numpy, as_tensor
from .tru import TruIdentifier

#: Element type -> the name of its ``torch`` dtype.
TORCH_DTYPES: dict[int, str] = {
    TruIdentifier.BOOL: "bool",
    TruIdentifier.UINT8: "uint8",
    TruIdentifier.INT8: "int8",
    TruIdentifier.UINT16: "uint16",
    TruIdentifier.INT16: "int16",
    TruIdentifier.UINT32: "uint32",
    TruIdentifier.INT32: "int32",
    TruIdentifier.UINT64: "uint64",
    TruIdentifier.INT64: "int64",
    TruIdentifier.FLOAT16: "float16",
    TruIdentifier.FLOAT32: "float32",
    TruIdentifier.FLOAT64: "float64",
    TruIdentifier.BFLOAT16: "bfloat16",
    TruIdentifier.FLOAT8_E4M3: "float8_e4m3fn",
    TruIdentifier.FLOAT8_E5M2: "float8_e5m2",
}
_ELEMENTS = {name: element for element, name in TORCH_DTYPES.items()}


def _torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError:
        raise ImportError("PyTorch is not installed (pip install esiur[torch]).") from None


def _dtype(torch: Any, element: int) -> Any:
    name = TORCH_DTYPES[element]
    dtype = getattr(torch, name, None)
    if dtype is None:
        raise TypeError(f"This version of PyTorch has no torch.{name}.")
    return dtype


def to_torch(value: Any, *, copy: bool | None = None) -> Any:
    """A ``torch.Tensor`` on the CPU with the elements, the element type and the shape of
    ``value``, a :class:`~esiur.data.Tensor` or an ``ndarray``.

    PyTorch has no read-only tensors. A writable tensor is shared (``copy=None``, the default)
    and a read-only one, such as a received tensor, is copied, so that writing to the result
    never writes into the packet it arrived in; ``copy=True`` always copies, and ``copy=False``
    refuses a read-only tensor with ``ValueError``. ``esiur.data.set_writable_tensors(True)``
    makes received tensors writable, and so shared here."""
    tensor = as_tensor(value)
    if tensor is None:
        raise TypeError("to_torch takes a Tensor or a numpy.ndarray.")
    torch = _torch()
    dtype = _dtype(torch, tensor.element)
    swap = sys.byteorder == "big" and tensor.element_size > 1
    if not copy and not swap and not tensor.data.readonly:
        data: Any = tensor.data
    elif copy is False:
        raise ValueError(
            f"{tensor} is read-only, or not in this host's byte order, and PyTorch cannot "
            "share it without a copy."
        )
    else:
        data = _dlpack.native_copy(tensor.data, tensor.element_size)
    if len(data) == 0:
        return torch.empty(tensor.shape, dtype=dtype)
    # torch.frombuffer holds the buffer for as long as the result lives.
    return torch.frombuffer(data, dtype=torch.uint8).view(dtype).reshape(tensor.shape)


def from_torch(value: Any, *, copy: bool | None = None) -> Tensor:
    """A :class:`~esiur.data.Tensor` of a ``torch.Tensor`` on the CPU.

    The elements are shared when the tensor is contiguous and NumPy is installed (the result
    views them, and holds the ``torch`` tensor), and copied otherwise or with ``copy=True``.
    ``copy=False`` refuses a tensor it cannot share with ``ValueError``. A ``torch`` dtype that
    is not an element type (``complex64``, ``float8_e4m3fnuz``, a quantized dtype, ...) is
    refused by name with ``TypeError``."""
    torch = _torch()
    if not isinstance(value, torch.Tensor):
        raise TypeError("from_torch takes a torch.Tensor.")
    name = str(value.dtype).removeprefix("torch.")
    element = _ELEMENTS.get(name)
    if element is None:
        hint = "; it is a QuantizedTensor (QuantizedTensor.from_torch)" if value.is_quantized else ""
        raise TypeError(f"from_torch: {name} is not an element type{hint}.")
    if value.device.type != "cpu":
        raise TypeError(f"from_torch takes a tensor on the CPU, not on {value.device}.")
    source = value.detach()
    shape = tuple(int(size) for size in source.shape)
    width = source.element_size()
    numpy = _numpy()
    share = (
        not copy
        and source.is_contiguous()
        and numpy is not None
        and not (sys.byteorder == "big" and width > 1)
    )
    if copy is False and not share:
        raise ValueError("from_torch cannot share the elements of this tensor without a copy.")
    flat = source.contiguous().reshape(-1)
    if share:
        # The bytes of the elements, as uint8; numpy holds the torch tensor, the view the array.
        raw = flat.view(torch.uint8).numpy()
        return Tensor(element, shape, memoryview(raw))
    count = flat.numel() * width
    data = bytearray(count)
    if count:
        ctypes.memmove((ctypes.c_char * count).from_buffer(data), flat.data_ptr(), count)
    if sys.byteorder == "big" and width > 1:
        data = _dlpack.native_copy(memoryview(data), width)  # the swap is its own inverse
    return Tensor(element, shape, data)


__all__ = ["TORCH_DTYPES", "from_torch", "to_torch"]
