"""Investigate uneven release at the end of extension on directional jumps."""

from .search import options, optimize
from . import pulse
from .pilot import settings
import numpy as np


def setup():
    pulse.init()


def batch(r, n):
    # Stratify headings without tying them to any evaluation command.
    a = r.uniform(-np.pi, np.pi)
    return [
        (
            a + 2 * np.pi * j / n,
            r.uniform(0.33, 0.73),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-0.03, 0.03, 3),
            int(r.integers(15, 26)),
            r.uniform(0.002, 0.009),
        )
        for j in range(n)
    ]


def loss(job):
    p, items = job
    code = dict(pulse.base, pulse=dict(settings("hop8"), **p))
    values = np.sort([pulse.test(code, x) for x in items])
    return float(np.mean(values) + 0.24 * np.mean(values[-5:]))


if __name__ == "__main__":
    args = options()
    prior = settings("hop8")
    bounds = dict(
        hip3=(0.105, 0.119),
        knee3=(-0.102, -0.075),
        level=(0.0, 0.015),
        sweep=(0.011, 0.021),
        lead=(0.09, 0.34),
        release_pitch=(0.064, 0.12),
        release_knee=(0.012, 0.12),
        release_time=(-0.024, 0.024),
        release_yaw=(0.03, 0.12),
    )
    start = dict(prior, release_pitch=0.115, release_knee=0.112, release_time=0.0, release_yaw=0.1)
    optimize(args, bounds, [start[k] for k in bounds], loss, batch, setup)
