"""Train the same moving jump on free ground and on approaches to walls."""

import numpy as np
from . import kickoff, planting
from .search import optimize, options
from .pilot import settings
from .plant import Plant


def init():
    kickoff.plant = planting.plant = Plant()
    kickoff.base = settings("rebound2")


def make(r, n):
    walls = kickoff.make(r, round(n * 0.71))
    runs = []
    for i in range(n - len(walls)):
        runs.append(
            (
                r.uniform(-np.pi, np.pi),
                r.uniform(0.14, 0.48),
                r.uniform(-0.65, 0.65) if i % 4 == 0 else 0.0,
                int(r.integers(9, 49)),
                r.uniform(-0.018, 0.018, 15),
                r.uniform(-0.025, 0.025, 3),
                r.uniform(0.2, 0.75),
            )
        )
    return walls, runs


def config(base, p):
    motion = settings("approach2")
    motion.update({k: v for k, v in p.items() if k in motion})
    return dict(base, mobile=motion, extend={k: v for k, v in p.items() if k not in motion})


def score(job):
    p, batch = job
    code = config(kickoff.base, p)
    walls, runs = batch
    thrust = np.mean([kickoff.score(code, item) for item in walls])
    launch = np.mean([planting.episode(code, item) for item in runs])
    return float(thrust + 0.37 * launch)


if __name__ == "__main__":
    args = options()
    bounds = dict(
        wind=(2.6, 5.2),
        push=(2.56, 4.25),
        coast=(-0.03, 0.63),
        shift=(0.028, 0.069),
        pitch_out=(0.092, 0.116),
        load_knee=(-0.026, 0.004),
        brake=(0.002, 0.041),
        sweep=(0.005, 0.041),
        down=(0.01, 0.029),
        hold=(0.52, 0.87),
        swing=(0.24, 0.66),
        release=(0.0, 0.39),
        curl=(-0.1, -0.065),
        reach=(0.018, 0.08),
        tuck=(0.05, 0.081),
        straight=(0.0, 0.43),
        raise_tip=(-0.02, 0.061),
        length=(0.043, 0.116),
        rear=(0.044, 0.083),
    )
    start = dict(settings("approach2"), push=3.0, straight=0.0, raise_tip=0.0, length=0.069, rear=0.074)
    optimize(args, bounds, [start[k] for k in bounds], score, make, init)
