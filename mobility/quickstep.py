"""Retune loading and foot exchange around the independent fifth support."""

import numpy as np
from .search import options, optimize
from .pilot import settings
from .plant import Plant
from . import support


def init():
    support.plant = Plant()
    support.base = settings("crossing")


def combine(code, p):
    pressure = code["pressure"].copy()
    fast = code["fast"].copy()
    for k, v in p.items():
        if k in pressure:
            pressure[k] = v
        else:
            fast[k] = v
    return dict(code, pressure=pressure, fast=fast)


def cost(job):
    p, items = job
    code = combine(support.base, p)
    values = np.asarray([support.trial(code, item) for item in items])
    return float(values.mean() + 0.13 * np.quantile(values, 0.93))


if __name__ == "__main__":
    prior = settings("crossing")
    start = {**prior["fast"], **prior["pressure"]}
    width = dict(
        force=2.4,
        sense=0.18,
        level=24.0,
        damp=3.2,
        heave=3.0,
        toe_speed=2.4,
        height=0.004,
        radius=0.006,
        gain=0.045,
        duty=0.026,
        lead=0.022,
        margin=0.022,
        splay=0.083,
        split=0.025,
        gyro=0.053,
        feed=0.084,
        lift=0.004,
        bounce_sin=0.002,
        bounce_cos=0.002,
        load_shift=0.002,
    )
    bounds = {k: (start[k] - v, start[k] + v) for k, v in width.items()}
    optimize(options(), bounds, [start[k] for k in width], cost, support.make, init)
