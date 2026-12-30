"""Tune transfer and shoulder compensation for the elbow-down curved gait."""

import numpy as np
from .search import options, optimize
from . import high
from .plant import Plant
from .pilot import settings


def parameters(p, angle, speed):
    c = p["curve_gait"]
    mix = min(1.0, abs(angle)) * min(1.0, speed / 0.155)
    return {k: x + mix * (c[k] - x) if k in c else x for k, x in p["high"].items()}, mix


def adjust(g, weight, phase, yaw, r):
    a = g.params["curve_gait"]
    turn = np.sign(yaw)
    theta = 2.0 * np.pi * phase
    return weight * (
        a["c5"] * np.cos(5 * theta) * turn
        + a["s5"] * np.sin(5 * theta) * turn
        + a["c2"] * np.cos(2 * theta + r)
        + a["s2"] * np.sin(2 * theta + r)
        + a["c3"] * np.cos(3 * theta - r)
        + a["s3"] * np.sin(3 * theta - r)
    )


def init():
    high.plant = Plant()
    high.base = settings("drive5")


def make(r, n):
    return [
        (r.uniform(0.19, 0.362), r.choice([-1.0, 1.0]), u, rot, noise, k)
        for _, _, u, rot, noise, k in high.make(r, n)
    ]


def score(job):
    p, batch = job
    code = dict(high.base, curve_gait=p)
    values = [high.trial(code, e) for e in batch]
    return float(np.mean(values) + 0.27 * np.quantile(values, 0.84))


if __name__ == "__main__":
    prior = settings("tall1")
    width = dict(
        freq=0.29,
        duty=0.056,
        lead=0.028,
        margin=0.027,
        curve=0.32,
        lift=0.004,
        height=0.006,
        radius=0.007,
        turn=0.062,
        gain=0.059,
        feed=0.12,
        gyro=0.04,
        c2=0.004,
        s2=0.004,
        c3=0.004,
        s3=0.004,
        c5=0.004,
        s5=0.004,
    )
    start = [prior.get(k, 0.0) for k in width]
    optimize(
        options(),
        {k: (x - v, x + v) for x, (k, v) in zip(start, width.items())},
        start,
        score,
        make,
        init,
    )
