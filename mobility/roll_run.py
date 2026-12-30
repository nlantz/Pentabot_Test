"""Transfer from the inverted high gait into the running stance under load."""

import numpy as np
from .search import optimize, options
from .plant import Plant
from .pilot import settings
from . import high, unroll
from .check import sustained
from workbench.driver import Command


def init():
    high.plant = Plant()
    high.base = settings("drive6")


def make(r, n):
    return [
        (
            r.choice([1.0, 1.0, 1.0, r.uniform(0.65, 1.0)]),
            r.choice([0.0, 0.0, 0.0, r.uniform(-0.88, 0.88)]),
            u,
            rot,
            noise,
            k,
        )
        for _, _, u, rot, noise, k in high.make(r, n)
    ]


def compose(base, p):
    start = dict(base["start"], handoff=p["release"], decay=p["return"])
    return dict(base, unroll=p, roll_release=-p["release"], roll_guard=p["catch"], start=start)


def measure(code, item):
    speed, yaw, u, rot, noise, n = item
    h = high.plant
    h.reset(code, pose=h.w.neutral + noise, orientation=rot)
    tr = []
    lowest = 0.2
    for i in range(-n, 74):
        h.act(
            Command(0.02 * (n + i), tuple(u * speed) if i >= 0 else (0.0, 0.0), yaw if i >= 0 else 0.0)
        )
        if i >= 0:
            lowest = min(lowest, h.w.data.qpos[2])
            tr.append(np.column_stack([h.summary[2:62].reshape(-1, 3), h.summary[63::3]]))
    z = np.vstack(tr)
    f = z[:, :2] @ u
    b = z[:, :2] @ (-u[1], u[0])
    spin = z[:, 2] - yaw
    hold = (abs(f - speed) < 0.2) & (abs(b) < 0.18) & (abs(spin) < 0.35) & (z[:, 3] == 0.0)
    onset = np.flatnonzero(f > 0.3 * speed)
    lag = onset[0] if len(onset) else 1600
    yaw_error = np.cumsum(spin) * 0.001
    loss = 6 * abs(f[470:] - speed).mean() + 3 * abs(b[470:]).mean() + 2.6 * abs(spin[470:]).mean()
    loss += 0.0017 * max(0.0, lag - 264) + 3.0 * abs(yaw_error).mean() + 2.0 * abs(yaw_error[-1])
    loss += (
        abs(spin).mean() * 0.57
        + 1.2 * abs(f - speed).mean()
        + 1.8 * z[300:, 3].mean()
        - 0.001 * sustained(hold)
    )
    return float(loss + max(0.0, h.summary[1] - 0.004) * 1000.0 + max(0.0, 0.053 - lowest) * 140.0)


def score(job):
    p, batch = job
    code = compose(high.base, p)
    loss = [measure(code, x) for x in batch]
    return float(np.mean(loss) + 0.12 * np.quantile(loss, 0.88))


if __name__ == "__main__":
    bounds = {
        "lead": (0.037, 0.193),
        "depth": (0.239, 0.4),
        "under": (-0.055, 0.067),
        "move": (1.5, 7.5),
        "yaw": (0.51, 2.0),
        "gyro": (-0.06, 0.92),
        "decay": (0.83, 1.0),
        "width": (0.136, 0.60),
        "level": (-0.5, 1.13),
        "drive": (0.17, 0.69),
        "release": (0.06, 0.92),
        "catch": (0.26, 0.362),
        "return": (0.47, 0.89),
    }
    optimize(
        options(),
        bounds,
        [0.104, 0.30, 0.014, 4.0, 1.16, 0.24, 0.92, 0.3, 0.33, 0.43, 0.19, 0.29, 0.68],
        score,
        make,
        init,
    )
