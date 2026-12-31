"""Time the lateral swing of the front and rear legs independently on a long leap."""

import numpy as np


def tuck(d, j):
    t = d.time - d.jumped
    g = d.gait
    front = d.front
    side = g.tangent @ d.bearing
    sign = np.where(side < 0, -1.0, 1.0)
    imu = np.asarray(d.samples["imu"]["value"])
    if getattr(d, "fold_start", None) != d.jumped:
        d.fold_start = d.jumped
        d.turn_fold = 0.0
    d.turn_fold += imu[5] * 0.02
    edge = np.tanh((t - j["swing_at"] - j["offset"] * front) / j["width"])
    tight = np.clip(-front * edge, 0, 1)
    angle = -np.arctan2(front, abs(side)) * sign * j["fold"]
    angle += sign * edge * j["back"]
    angle -= j["reaction"] * (d.turn_fold + j["anticipate"] * imu[5])
    angle += sign * j["corner"] * front * front * edge
    angle = np.clip(angle, -1.548, 1.548)
    normal = np.cos(angle[:, None]) * g.radial + np.sin(angle[:, None]) * g.tangent
    length = j["spread"] - j["pinch"] * tight + j["time_length"] * edge
    xy = g.mount * g.radial + (length - g.mount)[:, None] * normal
    z = j["tuck_depth"] - front * j["elevate"] + j["elevate_end"] * edge
    z += j["flatten"] * np.clip(xy @ imu[:2], -0.11, 0.11)
    z += j["brake_pitch"] * np.clip(xy[:, 1] * imu[3] - xy[:, 0] * imu[4], -1, 1)
    q = d.pose(xy, z)
    q[::3] = angle
    return q
