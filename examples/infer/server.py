"""Hosts sys/model on ws://127.0.0.1:51018 (``pip install esiur[websockets,numpy]``)::

    python examples/infer/server.py

The other Esiur libraries have the same example, and any of their clients can call this node.
"""

import asyncio

import numpy as np
import numpy.typing as npt

from esiur.data import t
from esiur.net import EpServer
from esiur.resource import MemoryStore, Resource, Warehouse, function

CLASSES = 2

# None is a free dimension: a call with another element type or shape is refused before the
# function runs.
TOKENS = t.tensor(t.i64, (None, None))
IMAGES = t.tensor(t.f32, (None, 3, None, None))


class Model(Resource):
    @function(t.tensor(t.f32, (None, CLASSES)), [TOKENS, TOKENS, IMAGES])
    def infer(
        self,
        input_ids: npt.NDArray[np.int64],
        attention_mask: npt.NDArray[np.int64],
        pixel_values: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        batch = input_ids.shape[0]

        # The declarations say nothing about how the arguments relate to each other.
        if attention_mask.shape != input_ids.shape or pixel_values.shape[0] != batch:
            raise ValueError("The arguments differ in batch or sequence size.")

        # A real model runs here. This one scores a row by the mean of its unmasked ids and the
        # mean of its pixels.
        logits = np.zeros((batch, CLASSES), np.float32)
        for row in range(batch):
            kept = input_ids[row][attention_mask[row] != 0]
            pixels = pixel_values[row]
            logits[row] = (
                kept.mean() if kept.size else 0,
                pixels.mean() if pixels.size else 0,
            )
        return logits


async def main() -> None:
    warehouse = Warehouse()
    await warehouse.put("sys", MemoryStore())
    await warehouse.put("sys/model", Model())
    await warehouse.open()

    await EpServer.listen(warehouse)
    print("serving sys/model on ws://127.0.0.1:51018; press Ctrl+C to stop", flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
