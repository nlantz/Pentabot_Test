"""Coordinate shoulder and hip rotation for directional inverted pushes."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from . import bearing, loft


def transfer(d, age, v):
    from .perch import crouch

    cfg = d.params["perch"]
    p = d.params["tangent"]
    g = d.gait
    q = crouch(g, cfg).reshape(5, 3)
    # Spread the horizontal part of the push over the loading and
    # extension strokes. Compensate for the low traction of the first tip.
    load = round(p["takeup"])
    t = age + 1
    i = t - load
    if i > 5:
        return q.ravel()
    if i > 0:
        q[:, 1] += sum(cfg["pitch" + str(k)] for k in range(i))
        q[:, 2] += sum(cfg["knee" + str(k)] for k in range(i))
    if "reach" in p and i > 0:
        q[:, 1] += p["reach"] * min(3, i) / 3.0
        q[:, 2] += p["speed"] * min(3, i) / 3.0
        if i >= 4:
            q[:, 1] += p["lift"]
            q[:, 2] += p["open"]
    distance = p["rate"] * min(t, load + 3) + p["change"] * min(load, t)
    xy = distance * v
    xy[1] *= p["cross"]
    tip = g.radial @ xy
    q[:, 0] -= p["yaw"] * (g.tangent @ xy) / 0.165
    pitch = -tip / 0.15
    q[:, 1] += pitch
    q[:, 2] -= p["level"] * pitch
    q[:, 2] += p["pressure"] * min(1.0, t / load)
    q[:, 1] += p["tip"] * max(0, min(i, 3)) * (g.radial @ v)
    if "departure" in d.params:
        from .departure import ease

        q = ease(d, q, v, t, load)
    return q.ravel()


def score(job):
    p, batch = job
    code = dict(loft.base, tangent=p)
    values = [loft.trial(code, e) for e in batch]
    return float(np.mean(values) + 0.1 * max(values))


if __name__ == "__main__":
    bounds = dict(
        takeup=(1.0, 4.4),
        rate=(0.00088, 0.0037),
        change=(-0.001, 0.0012),
        cross=(0.95, 1.8),
        yaw=(0.6, 1.6),
        level=(0.81, 1.24),
        pressure=(-0.004, 0.004),
        tip=(-0.004, 0.004),
    )
    optimize(
        options(),
        bounds,
        [2.0, 0.00189, 0.0, 1.18, 1.18, 1.0, 0.0, 0.0],
        score,
        bearing.make,
        bearing.init,
    )
