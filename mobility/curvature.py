"""Adapt the stance and counter-rotation to combined angular and linear demand."""

import numpy as np
from .search import optimize, options
from . import refine
from .pilot import settings


def scale(p, v, turn, ratio):
    a = p["curvature"]
    # Momentum demand goes up nonlinearly when the outer leg has
    # to combine a forward translation with a fast rotation.
    u = min(1.0, np.linalg.norm(v) / 0.355)
    w = u ** a["exponent"] * min(1.0, abs(turn)) * (1.0 - ratio)
    result = {**p}
    for key in refine.RANGES:
        result[key] += w * a[key]
    result["turn"] += w * a["turn"]
    result["stride"] = p.get("stride", 0.125) + w * a["span"]
    result["arc_balance"] = np.asarray(p["arc_balance"]) * (1 + w * a["strength"])
    return result


def init():
    refine.init()
    refine.base = settings("puppet9")


def make(r, n):
    return refine.items(r, n, True)


def score(job):
    p, items = job
    policy = dict(refine.base, curvature=p)
    losses = np.sort([refine.score(policy, item) for item in items])
    return float(0.75 * losses.mean() + 0.25 * np.mean(losses[-max(2, len(items) // 4) :]))


if __name__ == "__main__":
    args = options()
    bounds = {key: (-z, z) for key, z in refine.RANGES.items()}
    bounds.update(
        freq=(-0.124, 0.38),
        duty=(-0.092, 0.021),
        turn=(-0.087, 0.076),
        span=(-0.008, 0.031),
        strength=(-0.55, 0.49),
        exponent=(0.55, 4.2),
    )
    mean = dict.fromkeys(bounds, 0.0)
    mean.update(freq=0.126, duty=-0.027, span=0.012, exponent=2.0)
    optimize(args, bounds, list(mean.values()), score, make, init)
