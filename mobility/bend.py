"""Use arcs in the rotating body frame and local stance duration on turns."""

import numpy as np


def paths(g, p, v, omega, phase, weight):
    params = p["bend"]
    r = p["radius"]
    center = g.radial * r
    translation = v * p["gain"]
    combined = translation + omega * r * g.tangent
    # Translation in the direction of the yaw sweep increases the
    # speed demand on the outside legs, and decreases it on the inside.
    outside = (g.tangent @ v) * np.sign(omega) / max(0.05, np.linalg.norm(v))
    duty = p["duty"] + params["duty"] * outside
    clock = (phase + params["shift"] * outside) % 1.0
    swing = np.clip((clock - duty) / (1.0 - duty), 0.0, 1.0)
    swing += p["blend"] * (swing * swing * (3.0 - 2 * swing) - swing)
    stride = params["span"] / np.maximum(0.001, np.linalg.norm(combined, axis=1) * duty)
    extent = np.minimum(1.0 / p["freq"], stride)
    t = (0.5 * duty - clock + swing) * extent
    # Solve dx/dt = v + omega Jx. A blending parameter tests the
    # curvature against the straight-line approximation.
    angle = omega * t
    c = np.cos(angle)
    s = np.sin(angle)
    sideways = t * np.sinc(angle / np.pi)
    along = t * 0.5 * angle * np.sinc(0.5 * angle / np.pi) ** 2
    exact = (
        c[:, None] * center
        + s[:, None] * g.tangent * r
        + sideways[:, None] * translation
        + along[:, None] * translation[::-1] * [-1, 1]
    )
    straight = center + t[:, None] * combined
    xy = straight + params["curve"] * (exact - straight)
    xy += params["skew"] * outside[:, None] * g.tangent
    lead = p["lead"] + params["lead"] * outside
    duration = 1 - duty + 2 * p["margin"]
    frac = ((clock - duty + p["margin"] + lead) % 1.0) / duration
    lift = np.sin(np.pi * np.minimum(1.0, frac)) ** p["curve"]
    down = p["height"] - (p["lift"] + params["lift"] * outside) * lift
    down += outside * (params["load"] + params["pre"] * np.sin(2 * np.pi * clock))
    return xy, down


def make(r, n):
    from .refine import items

    rows = items(r, n, True)
    for j, (prev, cmd, noise, ticks) in enumerate(rows):
        if j % 3:
            v = cmd[0]
            rows[j] = (
                prev,
                (tuple(np.array(v) * r.uniform(0.326, 0.372) / np.linalg.norm(v)), cmd[1]),
                noise,
                ticks,
            )
    return rows


def evaluate(job):
    from . import refine

    p, episodes = job
    policy = dict(refine.base, bend=p)
    scores = np.sort([refine.score(policy, e) for e in episodes])
    return float(np.mean(scores) + 0.18 * np.mean(scores[-3:]))


def init():
    from . import refine
    from .pilot import settings

    refine.init()
    refine.base = settings("puppet9")


if __name__ == "__main__":
    from .search import options, optimize

    args = options()
    bounds = dict(
        duty=(-0.096, 0.052),
        shift=(-0.046, 0.046),
        span=(0.103, 0.16),
        curve=(-0.5, 1.34),
        skew=(-0.021, 0.021),
        lead=(-0.045, 0.041),
        lift=(-0.006, 0.006),
        load=(-0.0027, 0.0027),
        pre=(-0.003, 0.003),
    )
    optimize(args, bounds, [-0.016, 0.0, 0.128, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0], evaluate, make, init)
