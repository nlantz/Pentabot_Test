"""Refine continuous contact while preserving learned yaw compensation on curves."""

import numpy as np
from .search import optimize, options
from . import refine
from .pilot import settings
from .plant import Plant


def init():
    refine.plant = Plant()
    refine.base = settings("ripple1")


def make(r, n):
    return refine.items(r, n, True)


def config(base, p):
    return dict(base, curve_params={**base["curve_params"], **p})


def cost(job):
    p, items = job
    code = config(refine.base, p)
    scores = np.sort([refine.score(code, item) for item in items])
    return float(0.70 * np.mean(scores) + 0.30 * np.mean(scores[-max(2, len(scores) // 6) :]))


if __name__ == "__main__":
    args = options()
    prior = settings("curve2")
    width = dict(
        freq=0.1,
        lift=0.0021,
        height=0.0024,
        gain=0.021,
        duty=0.028,
        lead=0.017,
        margin=0.018,
        curve=0.19,
        gyro=0.023,
        feed=0.047,
        blend=0.132,
        turn=0.019,
    )
    bounds = {k: (prior[k] - v, prior[k] + v) for k, v in width.items()}
    optimize(args, bounds, [prior[k] for k in bounds], cost, make, init)
