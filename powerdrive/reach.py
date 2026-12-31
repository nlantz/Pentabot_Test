"""Shape the arc of each reaching foot relative to the press bearing."""

import numpy as np


def extension(d, j):
    push = d.active == "wall"
    if not push and d.pushed >= d.jumped:
        if "cushion" in j:
            imu = d.samples["imu"]["value"]
            xy = d.gait.radial * j["base"] + j["shift"] * d.bearing
            tilt = xy @ imu[:2]
            rotational = xy[:, 1] * imu[3] - xy[:, 0] * imu[4]
            depth = j["cushion"] + np.clip(j["pitch"] * tilt + j["rate"] * rotational, -0.065, 0.065)
            return d.pose(xy, depth)
        return d.pose(d.gait.radial * j["rest"], j["catch"])
    # Keep at least one foot facing the stick as the body rotates.
    # The driver owns the second edge, with or without sensed contact.
    gain = np.clip((d.front - j["sector"]) / (1 - j["sector"]), 0.0, 1.0)
    gain = np.maximum(gain, np.where(d.front == d.front.max(), 1.0, 0.0))
    gain = gain ** j["shape"]
    length = j["push"] if push else j["reach"]
    align = j["toward"] if push else j["align"]
    if push and "timed" in j:
        # Later presses happen at a different point in the arc. Keep the
        # pushing foot's angle relative to gravity as the trunk rotates.
        late = np.clip((d.pushed - d.jumped - 0.19) / 0.1, -1.0, 1.0)
        length += late * j["timed"]
        align += late * j["turn_late"]
    if push and "engage" in j:
        # Use the commanded azimuth relative to the nearest leg and
        # the current angular motion to set the initial foot angle.
        direct = np.clip((d.front.max() - 0.93) / 0.07, -1.0, 1.0)
        start = max(0.0, 1.0 - (d.time - d.pushed) / 0.06)
        length += j["engage"] * start + j["straight"] * direct
        align += j["square"] * direct
    reach = d.bearing * length + align * (d.bearing - d.gait.radial)
    xy = j["rest"] * d.gait.radial + gain[:, None] * reach
    if push:
        phase = min(1.0, (d.time - d.pushed) / 0.10)
        drop = j["high"] + j["slide"] * phase
    else:
        drop = j["lift"]
    down = j["catch"] - gain * drop
    if push and "timed" in j:
        imu = np.asarray(d.samples["imu"]["value"])
        slope = xy @ imu[:2]
        rate = xy[:, 1] * imu[3] - xy[:, 0] * imu[4]
        down -= d.sign * (j["plane"] * slope - j["spin"] * rate)
        down -= gain * late * (j["angle_late"] + phase * j["slide_late"])
    if push and "engage" in j:
        imu = np.asarray(d.samples["imu"]["value"])
        rate = xy[:, 1] * imu[3] - xy[:, 0] * imu[4]
        down += gain * (start * j["entry"] + direct * (j["point"] + phase * j["fall"]))
        down += d.sign * np.clip(j["level_push"] * (xy @ imu[:2]) + j["gyro_push"] * rate, -0.08, 0.08)
    if "settle" in j and not push:
        # Start opening the landing stance on the way down. The first
        # switch closure still disables reach power without a second edge.
        a = np.clip((d.time - d.jumped - j["settle"] + 0.02) / j["open"], 0.0, 1.0)
        down = (1 - a) * down + a * (j["landing"] - j["tip"] * gain)
        xy = (1 - a) * xy + a * (d.gait.radial * j["width"] + gain[:, None] * d.bearing * j["lead"])
    return d.pose(xy, down)
