"""Carry the five-beat walking rhythm into a jog before changing support patterns."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from . import middle


def compose(base, p):
    return dict(base, jog=p, handoff=dict(base["handoff"], entry=0.70))


def blend(q, speed):
    p = q["jog"]
    weight = np.clip((speed - 0.49) / 0.128, 0.0, 1.0)
    gait = q["middle"]["gait"]
    for k in gait:
        if k in p:
            q[k] += weight * (p[k] - q[k])
    q["balance"] += weight * np.array(
        [p["c2"], p["s2"], p["c3"], p["s3"], 0.0, 0.0, p["c7"], p["s7"], 0.0, 0.0]
    )
    q["trim_arm"] = p["radial"] * weight
    q["trim_load"] = p["vertical"] * weight


def init():
    middle.plant = Plant()
    middle.base = settings("ripple3")


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.uniform(0.505, 0.70), r.uniform(-0.018, 0.018, 15))
        for _ in range(n)
    ]


def evaluate(job):
    p, batch = job
    code = compose(middle.base, p)
    loss = [middle.episode(code, x) for x in batch]
    return float(np.mean(loss) + 0.14 * np.quantile(loss, 0.89))


if __name__ == "__main__":
    bounds = dict(
        freq=(2.6, 3.66),
        lift=(0.007, 0.021),
        height=(0.074, 0.095),
        radius=(0.23, 0.262),
        gyro=(-0.02, 0.064),
        gain=(0.95, 1.16),
        duty=(0.513, 0.647),
        lead=(-0.081, -0.012),
        margin=(0.017, 0.072),
        curve=(0.61, 1.36),
        feed=(0.04, 0.42),
        blend=(0.02, 0.5),
        stride=(0.121, 0.159),
        skew=(-0.048, 0.012),
        radial=(-0.09, 0.27),
        vertical=(-0.003, 0.005),
        c2=(-0.003, 0.003),
        s2=(-0.003, 0.003),
        c3=(-0.003, 0.003),
        s3=(-0.003, 0.003),
        c7=(-0.002, 0.002),
        s7=(-0.002, 0.002),
    )
    start = dict(
        settings("ripple3")["middle"]["gait"],
        freq=3.02,
        gain=1.026,
        stride=0.139,
        skew=-0.021,
        radial=0.054,
    )
    optimize(options(), bounds, [start.get(k, 0.0) for k in bounds], evaluate, make, init)
