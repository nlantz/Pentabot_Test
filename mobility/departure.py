"""Reduce load imbalance at release for both lateral and longitudinal commands."""

import numpy as np
from . import loft
from .search import optimize, options
from .plant import Plant
from .pilot import settings


def init():
    loft.plant = Plant()
    loft.base = settings("drive6")


def make(r, n):
    return [
        (a, r.uniform(0.445, 0.58), min(t, 32), noise, tilt, gap)
        for a, s, t, noise, tilt, gap in loft.make(r, n)
    ]


def score(job):
    p, batch = job
    policy = dict(loft.base, departure=p)
    loss = np.asarray([loft.trial(policy, item) for item in batch])
    return float(np.mean(loss) + 0.12 * np.quantile(loss, 0.89))


def ease(d, q, v, t, load):
    p = d.params["departure"]
    s = min(1.0, t / load)
    u = np.clip((t - load) / 3.0, 0.0, 1.0)
    low = np.arange(5) == 0
    # Keep the pitch and knee pair coordinated while the low-friction
    # foot is loaded. Shift the extension with the commanded bearing.
    q[:, 1] += s * p["bias"] + u * (p["hip"] + p["side"] * v[1] ** 2)
    q[:, 2] += s * (p["load"] + low * p["tip"]) + u * (
        p["knee"] + p["rear"] * v[0] + low * p["material"]
    )
    q[:, 0] += s * p["travel"] * (d.gait.tangent @ v)
    return q


if __name__ == "__main__":
    width = dict(
        bias=0.0016,
        hip=0.003,
        side=0.002,
        load=0.002,
        tip=0.002,
        knee=0.004,
        rear=0.002,
        material=0.003,
        travel=0.024,
    )
    optimize(options(), {k: (-v, v) for k, v in width.items()}, np.zeros(len(width)), score, make, init)
