"""Corner experiment. Stop extending at sensed contact and regulate compression."""

import numpy as np
from . import surfaces
from .pilot import settings
from .search import optimize, options
from .plant import Plant


def brace(d, legs, bearings, sign):
    g = d.gait
    p = d.params["grip"]
    raw = np.array(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    q = raw[0, legs]
    contact = np.array(d.samples["switches"]["value"])[legs] > 0.5
    # Resolve the measured tip position in the two stick-relative planes.
    nz = g.radial[legs] * np.cos(q[:, 0, None]) + g.tangent[legs] * np.sin(q[:, 0, None])
    arm = 0.15 * (np.cos(q[:, 1]) + np.cos(q[:, 1] + q[:, 2]))
    toe = g.mount * g.radial[legs] + arm[:, None] * nz
    extension = np.sum(toe * bearings, axis=1)
    if d.time == d.held_since or not np.array_equal(getattr(d, "grip_legs", None), legs):
        d.grip_legs = legs.copy()
        d.grip_length = extension.copy()
        d.grip_lift = 0.0
    ready = d.time - d.held_since > p["settle"]
    # Touch switches do not identify walls. Do not infer a grasp from
    # the initial ground contact while the selected legs are still low.
    foot_z = sign * 0.15 * (np.sin(q[:, 1]) + np.sin(q[:, 1] + q[:, 2]))
    touching = contact & (foot_z < p["sense"] + d.grip_lift * p["lower"])
    both = ready and touching.all()
    d.grip_length = np.minimum(
        p["max_span"],
        np.where(
            touching, extension + p["compress"], np.maximum(d.grip_length, extension) + p["reach_vel"]
        ),
    )
    if both:
        d.grip_lift = min(1.0, d.grip_lift + p["load_rate"])
    else:
        d.grip_lift = max(0.0, d.grip_lift - p["unload"])
    scale = d.grip_lift
    side = d.params["radius"] * g.radial
    side[legs] = d.grip_length[:, None] * bearings
    down = np.full(5, (1.0 - scale) * d.params["height"] + scale * p["retract"])
    down[legs] = p["high"] + scale * (p["lower"] if d.active == "climb" else p["yield_z"])
    return g.ik(side, down, sign)


def init():
    surfaces.plant = Plant()
    surfaces.base = settings("puppet8")


def make(r, n):
    return [
        (("brace", "climb", "jump_brace", "jump_climb")[i % 4], int(r.integers(0, 10000)))
        for i in range(n)
    ]


def cost(job):
    p, items = job
    scores = []
    policy = dict(surfaces.base, grip=p)
    for key, i in items:
        d = surfaces.contacts(policy, key, i)
        score = d["duration"] * 0.15 + d["two"] * 0.016 + min(1.0, d["total"] * 0.005)
        if "climb" in key:
            score += d["rise"] * 12.0
        scores.append(max(0, d["depth"] - 0.004) * 1000 - score)
    return float(np.mean(scores))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        max_span=(0.307, 0.357),
        reach_vel=(0.007, 0.044),
        compress=(0.001, 0.022),
        settle=(0.04, 0.185),
        sense=(0.024, 0.083),
        load_rate=(0.1, 0.59),
        unload=(0.02, 0.35),
        high=(-0.027, 0.034),
        lower=(0.044, 0.15),
        yield_z=(-0.02, 0.065),
        retract=(-0.025, 0.057),
    )
    optimize(
        args,
        bounds,
        [0.343, 0.021, 0.007, 0.10, 0.043, 0.32, 0.06, 0.0, 0.11, 0.031, 0.012],
        cost,
        make,
        init,
    )
