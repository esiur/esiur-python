"""Calls sys/model on a node, by default the one server.py runs::

    python examples/infer/client.py [ws://127.0.0.1:51018]
"""

import asyncio
import sys

import numpy as np

from esiur.net import EpConnection


async def main(url: str) -> None:
    async with await EpConnection.connect(url) as connection:
        model = await connection.get("sys/model")

        # Two sentences of up to four tokens, and one 8x8 image for each.
        input_ids = np.array([[101, 7592, 2088, 102], [101, 7592, 102, 0]], np.int64)
        attention_mask = np.array([[1, 1, 1, 1], [1, 1, 1, 0]], np.int64)
        pixel_values = np.full((2, 3, 8, 8), 0.5, np.float32)

        # Each tensor is an argument of its own, so one too large for a packet is leased by itself.
        logits = await model.infer(input_ids, attention_mask, pixel_values)

        print("shape", list(logits.shape))
        print("logits", logits.ravel().tolist())


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:51018"))
