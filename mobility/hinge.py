"""Inverted extension from nearly horizontal shins, with a distinct unloading stroke."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .pivot import make
from . import rest
from .plant import Plant


def stroke(d, age, v):
    from .perch import crouch

    if "tangent" in d.params and any(v):
        from .tangent import transfer

        return transfer(d, age, v)
    p = d.params["perch"]
    goal = crouch(d.gait, p).reshape(5, 3)
    if "bearing" in d.params and any(v):
        p = dict(p, **d.params["bearing"])
    if age >= 5:
        return goal.ravel()
    goal[:, 1] += sum(p["pitch" + str(i)] for i in range(age + 1))
    goal[:, 2] += sum(p["knee" + str(i)] for i in range(age + 1))
    if "return_rate" in p:
        t = min(3, age + 1)
        goal[:, 0] -= (t * p["sweep"] + max(0, age - 2) * p["return_rate"]) * (d.gait.tangent @ v)
        goal[:, 1] += t * p["hip"] * (d.gait.radial @ v)
        goal[:, 2] += t * p["knee"] * (d.gait.radial @ v)
        return goal.ravel()
    if "loft" in d.params and any(v):
        from .loft import aim

        return aim(d, v, age, goal)
    goal[:, 0] -= p["sweep"] * min(3, age + 1) * (d.gait.tangent @ v)
    return goal.ravel()


def init():
    rest.plant = Plant()
    rest.base = settings("drive1")


def evaluate(job):
    p, batch = job
    policy = dict(rest.base, perch=p)
    values = [rest.measure(policy, x) for x in batch]
    return float(np.mean(values) + 0.1 * max(values))


if __name__ == "__main__":
    bounds = dict(
        elbow=(0.57, 1.16),
        angle=(0.039, 0.131),
        sweep=(0.008, 0.026),
        pitch0=(-0.039, 0.022),
        pitch1=(-0.02, 0.052),
        pitch2=(-0.018, 0.065),
        pitch3=(-0.105, 0.12),
        pitch4=(-0.12, 0.12),
        knee0=(-0.12, -0.086),
        knee1=(-0.12, -0.088),
        knee2=(-0.12, -0.047),
        knee3=(-0.12, 0.12),
        knee4=(0.033, 0.12),
    )
    optimize(
        options(),
        bounds,
        [
            0.89,
            0.061,
            0.017,
            -0.005,
            0.021,
            0.025,
            0.019,
            -0.061,
            -0.111,
            -0.116,
            -0.118,
            -0.113,
            0.112,
        ],
        evaluate,
        make,
        init,
    )
