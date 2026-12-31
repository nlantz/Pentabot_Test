"""Tune the inverted jog and walk at the upper end of continuous walking."""

import numpy as np
from .plant import episode
from mobility.check import sustained


def prepare(d, j):
    if not hasattr(d, "original_high"):
        d.original_high = d.gait.params["high"].copy()
        d.original_curve = d.gait.params["curve_gait"].copy()
    m = np.clip((np.linalg.norm(d.move) - 0.214) / 0.12, 0.0, 1.0)
    for slot, source in [("high", d.original_high), ("curve_gait", d.original_curve)]:
        values = d.gait.params[slot]
        for k in source:
            if k in j:
                values[k] = source[k] + m * j[k]
    d.power(1.0 + j["boost"] * m, 35.0 + m * j["spring"], 0.65 + m * j["damp"])


def measure(p, key, i):
    buf = []
    poses = []
    for name, c, s in episode(p, key, i, walk_test=True):
        if name == "settle":
            continue
        buf.append(s.trace.copy())
        poses.append(s.w.data.qpos[7:].copy())
    r = np.vstack(buf)
    speed = 2 * np.linalg.norm(c.move)
    u = np.asarray(c.move) * 2 / speed
    vx = r[:, 2:4] @ u
    vy = abs(r[:, 2:4] @ [-u[1], u[0]])
    yaw = abs(r[:, 4] - c.yaw)
    hold = (abs(vx - speed) <= 0.2) & (vy <= 0.18) & (yaw <= 0.35) & (r[:, 6] == 0) & (r[:, 18] == 0)
    track = sustained(hold)
    a = slice(500, None)
    side = vy[a].mean()
    turn = yaw[a].mean()
    slip = abs(vx[a].mean() - speed)
    peak = np.quantile(yaw[a], 0.994)
    wobble = r[a, 15].mean()
    good = track >= 500 and slip < speed * 0.24 and turn <= 0.23 and side <= 0.085 and wobble <= 1.5
    jerk = np.sqrt(np.mean(np.diff(poses, n=2, axis=0) ** 2))
    watts = r[:, 0].mean()
    metric = (
        0.004 * min(800, track)
        + 4 * hold[a].mean()
        - 13 * turn
        - 24 * slip
        - 9 * side
        - 2 * peak
        - 0.6 * wobble
    )
    return np.array(
        [
            metric,
            good,
            vx[a].mean(),
            side,
            turn,
            track,
            hold[a].mean(),
            r[:, 1].max() * 1000,
            jerk,
            watts,
            r[a, 6].mean(),
            wobble,
            peak,
            speed,
            c.yaw,
        ],
        float,
    )
