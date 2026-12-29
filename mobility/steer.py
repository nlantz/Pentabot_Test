"""Calibrate yaw-rate tracking on previously unseen long stick inputs."""

import numpy as np
from .search import options, optimize
from .pilot import settings
from .plant import Plant
from .drift import probe


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet5")


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.uniform(-0.016, 0.016, 15), r.uniform(1.3, 2.35)) for i in range(n)
    ]


def evaluate(job):
    code, items = job
    scores = []
    for a, noise, t in items:
        tr = probe(plant, dict(base, steer=code), a, noise, t)
        turns = np.cumsum(tr[:, 3]) * 0.02
        speed, side, lat, _, _, spin, _ = tr[20:].mean(axis=0)
        scores.append(
            np.mean(abs(turns)) * 4
            + abs(turns[-1]) * 3
            + spin * 2
            + abs(side) * 3
            + lat
            + 5 * abs(1 - speed)
            + max(plant.summary[1] - 0.004, 0) * 1000
        )
    return float(0.8 * np.mean(scores) + 0.2 * np.max(scores))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        ki=(0.045, 0.20),
        memory=(0.98, 1.0),
        offset=(-0.22, 0.04),
        kp=(-0.10, 0.32),
        band=(0.15, 0.9),
        crab=(-0.04, 0.065),
    )
    optimize(args, bounds, [0.11, 0.999, -0.1, 0.05, 0.42, 0.018], evaluate, make, init)
