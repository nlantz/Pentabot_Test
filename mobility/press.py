"""Robust directional push from a planted stance. Optimize for the worst incoming headings."""

from .takeoff import init, hop
from .search import options, optimize
import numpy as np


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.uniform(0.25, 0.75),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-0.03, 0.03, 3),
            int(r.integers(15, 24)),
        )
        for _ in range(n)
    ]


def evaluate(job):
    p, batch = job
    scores = np.sort([hop(p, item) for item in batch])
    return float(np.mean(scores) + 0.25 * np.mean(scores[-3:]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        wind=(0.65, 2.42),
        duration=(2.55, 4.45),
        sweep=(0.012, 0.045),
        tuck=(0.065, 0.108),
        reach=(0.006, 0.08),
        push=(0.083, 0.118),
        flex=(-0.083, -0.033),
        curve=(-0.045, 0.015),
        spread=(-0.006, 0.006),
        toe=(-0.005, 0.005),
        ramp_up=(-0.28, 0.25),
        lead=(-0.24, 0.55),
    )
    optimize(
        args,
        bounds,
        [1.0, 3.0, 0.021, 0.078, 0.043, 0.101, -0.064, -0.016, 0.0, 0.0, 0.0, 0.32],
        evaluate,
        make,
        init,
    )
