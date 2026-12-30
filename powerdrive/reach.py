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
    down = j["catch"] - gain * drop
    if "settle" in j and not push:
        # Start opening the landing stance on the way down. The first
        # switch closure still disables reach power without a second edge.
        a = np.clip((d.time - d.jumped - j["settle"] + 0.02) / j["open"], 0.0, 1.0)
        down = (1 - a) * down + a * (j["landing"] - j["tip"] * gain)
        xy = (1 - a) * xy + a * (d.gait.radial * j["width"] + gain[:, None] * d.bearing * j["lead"])
    return d.pose(xy, down)
