"""Shape the arc of each reaching foot relative to the press bearing."""

import numpy as np


def extension(d, j):
    push = d.active == "wall"
    if not push and d.pushed >= d.jumped:
        return d.pose(d.gait.radial * j["rest"], j["catch"])
    # Keep at least one foot facing the stick as the body rotates.
    # The driver owns the second edge, with or without sensed contact.
    gain = np.clip((d.front - j["sector"]) / (1 - j["sector"]), 0.0, 1.0)
    gain = np.maximum(gain, np.where(d.front == d.front.max(), 1.0, 0.0))
    gain = gain ** j["shape"]
    length = j["push"] if push else j["reach"]
    align = j["toward"] if push else j["align"]
    reach = d.bearing * length + align * (d.bearing - d.gait.radial)
    xy = j["rest"] * d.gait.radial + gain[:, None] * reach
    if push:
        phase = min(1.0, (d.time - d.pushed) / 0.10)
        drop = j["high"] + j["slide"] * phase
    else:
        drop = j["lift"]
    return d.pose(xy, j["catch"] - gain * drop)
