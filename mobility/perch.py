"""Invert onto a bent elbow and a level lower leg, then launch through knee rotation."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .pivot import make
from . import rest
from .plant import Plant


def crouch(g, p):
    target = np.zeros((5, 3))
    target[:, 1] = -p["elbow"]
    target[:, 2] = p["elbow"] - p["angle"]
    return target.ravel()


def pulse(d, age, v):
    g = d.gait
    p = d.params["perch"]
    if "pitch0" in p:
        from .hinge import stroke

        return stroke(d, age, v)
    if "press" in p:
        from .lever import extend

        return extend(d, age, v)
    t = age + 1
    length = round(p["period"])
    u = min(1.0, t / length)
    q = crouch(g, p).reshape(5, 3)
    if t > length:
        return q.ravel()
    # Push with the lower link starting near horizontal. Roll the
    # upper link back toward the body as the lower tip arcs inward.
    pitch = (p["pitch"] + p["roll"] * u) * t
    knee = (p["rate"] + p["ramp"] * (u - 0.5)) * t
    q[:, 1] += pitch + p["preload"]
    q[:, 2] -= knee
    q[:, 0] -= p["sweep"] * u * (g.tangent @ v)
    return q.ravel()


def init():
    rest.plant = Plant()
    rest.base = settings("puppet9")


def score(job):
    p, batch = job
    code = dict(rest.base, perch=p)
    values = [rest.measure(code, x) for x in batch]
    return float(np.mean(values))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        elbow=(0.51, 0.94),
        angle=(0.032, 0.21),
        period=(3.2, 8.2),
        pitch=(-0.044, 0.022),
        roll=(-0.012, 0.038),
        preload=(-0.023, 0.015),
        rate=(0.081, 0.12),
        ramp=(-0.028, 0.035),
        sweep=(0.09, 0.18),
    )
    mean = [0.71, 0.096, 5.0, -0.009, 0.024, -0.009, 0.113, 0.0, 0.145]
    optimize(args, bounds, mean, score, make, init)
