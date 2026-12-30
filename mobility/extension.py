"""Tune the elevated launch through the transition from support into free flight."""

import numpy as np
from .search import optimize, options
from . import loft, bearing
from .pilot import settings


def make(r, n):
    return [
        (a, r.uniform(0.43, 0.62), min(t, 30), noise, tilt, gap)
        for a, s, t, noise, tilt, gap in loft.make(r, n)
    ]


def score(job):
    p, batch = job
    code = dict(loft.base, tangent=p)
    values = [loft.trial(code, x) for x in batch]
    return float(np.mean(values) + 0.21 * np.quantile(values, 0.9))


if __name__ == "__main__":
    width = dict(
        takeup=0.4,
        rate=0.00055,
        change=0.00052,
        cross=0.19,
        yaw=0.32,
        level=0.13,
        pressure=0.0016,
        tip=0.0012,
        reach=0.009,
        speed=0.006,
        lift=0.013,
        open=0.014,
    )
    prior = settings("loft3")
    mean = [prior.get(k, 0.0) for k in width]
    optimize(
        options(),
        {k: (m - v, m + v) for (k, v), m in zip(width.items(), mean)},
        mean,
        score,
        make,
        bearing.init,
    )
