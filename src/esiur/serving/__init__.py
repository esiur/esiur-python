"""Serving models (esiur-dotnet ``docs/serving.md``): batch the calls to a function, bound what
waits, order it, drop what nobody waits for, keep the model off the event loop, and show the load
as a resource.

* :class:`Batcher` runs a model on batches of calls; :meth:`Batcher.for_tensors` joins tensors
  along dimension 0 and cuts the result back.
* :mod:`esiur.serving.tensor_batch` has the joining and cutting, for a model of several inputs.
* :class:`ServingStatus` is the load of a batcher, a resource.
* :func:`batch_cancelled` tells a plain model that nobody waits for its batch any more.
"""

from . import tensor_batch
from .batcher import STOPPING, Batcher, Priority, batch_cancelled, busy, queue_full
from .clock import Clock, LoopClock, ManualClock, Timer
from .status import ServingStatus

__all__ = [
    "STOPPING",
    "Batcher",
    "Clock",
    "LoopClock",
    "ManualClock",
    "Priority",
    "ServingStatus",
    "Timer",
    "batch_cancelled",
    "busy",
    "queue_full",
    "tensor_batch",
]
