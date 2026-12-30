"""Scale the timing and support of alternating pairs at sub-maximal speeds."""

from .search import optimize, options
from .pilot import settings
from . import overlap
from .handoff import compose
import numpy as np


def cruise(base, p):
    return dict(compose(base), cruise=p)


def init():
    overlap.init()
    overlap.base = settings("load1")


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.uniform(0.58, 0.80), r.uniform(-0.018, 0.018, 15))
        for i in range(n)
    ]


def score(job):
    p, items = job
    code = cruise(overlap.base, p)
    losses = [overlap.trial(code, x) for x in items]
    return float(0.85 * np.mean(losses) + 0.15 * np.quantile(losses, 0.9))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(2.29, 3.71),
        lift=(0.005, 0.02),
        height=(0.07, 0.10),
        radius=(0.232, 0.268),
        gain=(0.96, 1.19),
        gyro=(-0.035, 0.125),
        duty=(0.48, 0.63),
        lead=(-0.09, 0.0),
        margin=(-0.03, 0.09),
        curve=(0.68, 1.55),
        feed=(0.06, 0.52),
        splay=(0.27, 0.79),
        split=(-0.075, 0.107),
        shorten=(0.26, 0.84),
        tuck=(-0.002, 0.009),
        bounce_cos=(-0.003, 0.003),
        bounce_sin=(-0.003, 0.003),
        load_shift=(-0.004, 0.004),
        extra_lift=(0.006, 0.02),
        extra_phase=(0.12, 0.71),
    )
    start = dict(settings("load1")["fast"], freq=2.78, lift=0.012, gain=1.038, shorten=0.52)
    optimize(args, bounds, [start[k] for k in bounds], score, make, init)
