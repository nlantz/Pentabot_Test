"""Extend toward a held bearing, then transfer weight through sensed front contacts."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from . import surfaces
from .plant import Plant


def transfer(d, legs, bearings, sign):
    g = d.gait
    p = d.params["transfer_wall"]
    q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    yaw, hip, knee = q[legs].T
    arm = 0.15 * (np.cos(hip) + np.cos(hip + knee))
    down = sign * 0.15 * (np.sin(hip) + np.sin(hip + knee))
    axis = g.radial[legs] * np.cos(yaw[:, None]) + g.tangent[legs] * np.sin(yaw[:, None])
    foot = g.radial[legs] * g.mount + arm[:, None] * axis
    span = np.sum(foot * bearings, axis=1)
    touching = np.asarray(d.samples["switches"]["value"])[legs] > 0.5
    if d.time == d.held_since or not np.array_equal(getattr(d, "clasp", None), legs):
        d.clasp = legs.copy()
        d.weight = 0.0
        d.stretch = span.copy()
        d.contact_z = np.full(2, p["toes"])
        d.loaded = np.zeros(2, dtype=bool)
    # Exclude the ground contact at the start of a reach.
    touching &= (span > p["near"]) & ((down < p["sense"]) | d.loaded)
    d.contact_z = np.where(touching & ~d.loaded, down, d.contact_z)
    d.loaded = touching
    rate = p["take"] if touching.all() else -p["give"]
    d.weight = np.clip(d.weight + rate, 0.0, 1.0)
    sweep = p["squeeze"] + (p["carry"] - p["squeeze"]) * d.weight
    d.stretch = np.minimum(
        p["span"], np.where(touching, span + sweep, np.maximum(d.stretch, span) + p["grow"])
    )
    side = d.params["radius"] * g.radial
    high = sign < 0 and d.params.get("elevated_reach") and not getattr(g, "stood_up", False)
    z = np.full(5, d.params["high"]["height"] if high else d.params["height"])
    # Lift along the wall only during an explicit climb. The rear
    # legs extend under load and fold as the front takes the weight.
    climbing = d.active == "climb"
    support = d.weight
    if climbing:
        z += p["raise"] * np.sin(np.pi * support)
    z -= p["fold"] * support ** p["delay"]
    side[legs] = d.stretch[:, None] * bearings
    stroke = p["lower"] if climbing else p["rest"]
    z[legs] = np.where(touching, d.contact_z + stroke * support, p["toes"])
    tilt = side @ np.asarray(d.samples["imu"]["value"][:2])
    z -= p["level"] * support * tilt
    if high:
        from .high import inverse

        return inverse(g, side, z)
    return g.ik(side, z, sign)


def init():
    surfaces.plant = Plant()
    surfaces.base = settings("rebound2")


def make(r, n):
    keys = ["brace", "climb", "jump_brace", "jump_climb"]
    return [(keys[j % 4], int(r.integers(0, 10000))) for j in range(n)]


def evaluate(job):
    p, batch = job
    code = dict(surfaces.base, transfer_wall=p)
    values = []
    for key, i in batch:
        item = surfaces.contacts(code, key, i)
        reward = 0.12 * item["duration"] + 0.016 * item["two"] + 0.003 * min(160, item["total"])
        if "climb" in key:
            reward += item["rise"] * 57.0
        values.append(-reward + max(0.0, item["depth"] - 0.004) * 1000)
    return float(np.mean(values))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        toes=(-0.064, 0.034),
        near=(0.22, 0.302),
        sense=(0.009, 0.073),
        take=(0.08, 0.52),
        give=(0.035, 0.31),
        squeeze=(0.001, 0.014),
        carry=(0.001, 0.024),
        span=(0.322, 0.36),
        grow=(0.004, 0.027),
        fold=(0.042, 0.114),
        delay=(0.65, 3.7),
        lower=(0.035, 0.143),
        rest=(-0.027, 0.046),
        level=(-0.45, 0.89),
    )
    bounds["raise"] = (0.0, 0.079)
    mean = [
        -0.016,
        0.245,
        0.056,
        0.31,
        0.08,
        0.007,
        0.012,
        0.345,
        0.008,
        0.084,
        1.7,
        0.085,
        0.005,
        0.11,
        0.029,
    ]
    optimize(args, bounds, mean, evaluate, make, init)
