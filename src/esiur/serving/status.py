"""The load of a batcher as a resource (esiur-dotnet ``docs/serving.md``, "Status")."""

from __future__ import annotations

from esiur.data import t
from esiur.resource import Property, Resource


class ServingStatus(Resource):
    """The load of a batcher. Its batcher sets it, at most every ``status_interval`` and only
    what has changed; a peer can only read it. The node's author decides whether peers see it, by
    putting it in the warehouse::

        await warehouse.put("sys/model/status", model.batcher.status)
    """

    #: Calls waiting.
    queue_depth = Property(t.i32, default=0, read_only=True, name="queueDepth")
    #: The ``queue_limit`` of the batcher.
    queue_limit = Property(t.i32, default=0, read_only=True, name="queueLimit")
    #: Calls in running batches.
    running = Property(t.i32, default=0, read_only=True, name="running")
    #: Calls that got a result, since the start.
    completed = Property(t.u64, default=0, read_only=True, name="completed")
    #: Calls whose batch failed.
    failed = Property(t.u64, default=0, read_only=True, name="failed")
    #: Calls answered ``BUSY``.
    refused = Property(t.u64, default=0, read_only=True, name="refused")
    #: Calls that ended before their result: by a deadline, a cancel or a closed connection.
    cancelled = Property(t.u64, default=0, read_only=True, name="cancelled")
    #: Milliseconds from entering the queue to the result, over the last 1,024 completed calls;
    #: 0 before the first.
    latency_p50 = Property(t.f64, default=0.0, read_only=True, name="latencyP50")
    latency_p95 = Property(t.f64, default=0.0, read_only=True, name="latencyP95")
    latency_p99 = Property(t.f64, default=0.0, read_only=True, name="latencyP99")
    #: Mean rows per batch, over the last 128 batches; 0 before the first.
    batch_size = Property(t.f64, default=0.0, read_only=True, name="batchSize")


__all__ = ["ServingStatus"]
