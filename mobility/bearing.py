"""Fit a three-tick inverted push while steering through encoder yaw."""

import numpy as np
from . import loft
from .search import options, optimize
from .pilot import settings
from .plant import Plant


def init():
    loft.plant = Plant()
    loft.base = settings("drive5")


def make(r, n):
    return [
        (a, r.uniform(0.42, 0.63), min(t, 28), noise, tilt, gap)
        for a, s, t, noise, tilt, gap in loft.make(r, n)
    ]


def score(job):
    p, batch = job
    code = dict(loft.base, bearing=p)
    values = [loft.trial(code, e) for e in batch]
    return float(np.mean(values) + 0.14 * np.quantile(values, 0.91))


if __name__ == "__main__":
    prior = dict(settings("flip11"), sweep=0.024, hip=0.0, knee=0.0, return_rate=0.0)
    bounds = dict(
        pitch0=(0.012, 0.026),
        pitch1=(0.009, 0.024),
        pitch2=(0.012, 0.03),
        pitch3=(0.014, 0.05),
        knee0=(-0.119, -0.096),
        knee1=(-0.12, -0.097),
        knee2=(-0.108, -0.07),
        sweep=(0.014, 0.045),
        hip=(-0.005, 0.005),
        knee=(-0.005, 0.005),
        return_rate=(-0.044, 0.03),
    )
    optimize(options(), bounds, [prior[k] for k in bounds], score, make, init)
