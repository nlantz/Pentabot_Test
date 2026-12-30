"""Oblique stance to share the sweep between knee and hip on all five legs."""

import numpy as np


def reach(g, p, v, omega, phase, sign):
    unit = v / max(0.001, np.linalg.norm(v))
    side = g.tangent @ unit
    fore = g.radial @ unit
    # Choose the closest transverse plane. Keep its handedness through
    # small changes instead of flipping the hip across the leg.
    before = getattr(g, "plane", np.ones(5))
    g.plane = np.where(abs(side) > 0.09, np.sign(side), before)
    swivel = np.clip(-g.plane * np.arctan2(fore, abs(side)) * p["oblique"], -p["cap"], p["cap"])
    axis = g.radial * np.cos(swivel[:, None]) + g.tangent * np.sin(swivel[:, None])
    projection = axis @ unit
    reach = p["radius"] - g.mount + p["long"] * (projection**2)
    center = g.radial * g.mount + axis * reach[:, None]
    # Use a shorter stance for a leg with high axial speed demand. Allocate
    # more time to its return and avoid losing the next touchdown.
    radial = abs(projection)
    duty = p["duty"] - p["duty_bias"] * radial
    offset = (phase + p["timing"] * fore) % 1.0
    sweep = np.clip((offset - duty) / (1 - duty), 0.0, 1.0)
    swing = sweep + p["ease"] * (sweep * sweep * (3 - 2 * sweep) - sweep)
    travel = (duty * 0.5 - offset + swing) / p["freq"]
    local = v * p["gain"] * (1.0 - p["relief_gain"] * radial[:, None]) + omega * center[:, ::-1] * [
        -1.0,
        1.0,
    ]
    xy = center + local * travel[:, None]
    up = ((offset - duty + p["margin"] + p["lead"] + radial * p["delay"]) % 1.0) / (
        1.0 - duty + 2 * p["margin"]
    )
    lift = np.sin(np.pi * np.minimum(1.0, up)) ** p["curve"]
    down = p["height"] - p["lift"] * lift + p["bias"] * fore
    down += p["stance"] * np.cos(2 * np.pi * (offset - duty * 0.5))
    down += p["roll"] * radial
    return g.ik(xy, down, sign)


def init():
    from .plant import Plant
    from .pilot import settings

    global plant, base
    plant = Plant()
    base = settings("puppet8")


def variant(p):
    from .sprint import config

    return config(base, p)


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.choice([1.0, 1.0, 1.0, 0.86, 0.78]), r.uniform(-0.018, 0.018, 15))
        for i in range(n)
    ]


def score(policy, e):
    from workbench.driver import Command
    from .check import sustained

    a, speed, noise = e
    plant.reset(policy, pose=plant.w.neutral + noise)
    m = np.array([np.cos(a), np.sin(a)])
    z = []
    for i in range(-12, 69):
        plant.act(Command(0.02 * (i + 12), tuple(speed * m) if i >= 0 else (0.0, 0.0)))
        if i >= 21:
            z.append(
                np.column_stack([plant.summary[2:62].reshape(-1, 3), plant.summary[62:].reshape(-1, 3)])
            )
    x = np.vstack(z)
    err = x[:, :2] @ m - speed
    lat = x[:, :2] @ (-m[1], m[0])
    yaw = x[:, 2]
    cost = abs(err.mean()) * 10 + max(0.0, abs(err.mean()) - 0.113) * 28 + abs(lat).mean() * 4.5
    cost += abs(yaw.mean()) * 2.2 + abs(yaw).mean() * 2.35 + abs(yaw).max() * 0.42
    air = x[:, 4]
    cost += air.mean() * 8 + air.reshape(-1, 10).max(axis=1).mean() * 1.6
    mask = (abs(err) < 0.2) & (abs(lat) < 0.18) & (abs(yaw) < 0.35)
    cost += 1.25 * (1 - mask.mean()) + 0.001 * max(0, 500 - sustained(mask))
    cost += max(0, plant.summary[1] - 0.004) * 1000
    return float(cost)


def evaluate(job):
    p, inputs = job
    policy = variant(p)
    scores = [score(policy, item) for item in inputs]
    return float(np.mean(scores) * 0.86 + max(scores) * 0.14)


if __name__ == "__main__":
    from .search import options, optimize

    args = options()
    bounds = dict(
        freq=(2.58, 4.36),
        lift=(0.004, 0.033),
        height=(0.068, 0.128),
        radius=(0.24, 0.293),
        gyro=(-0.12, 0.16),
        gain=(0.90, 1.24),
        duty=(0.422, 0.592),
        lead=(-0.096, 0.008),
        margin=(-0.048, 0.076),
        curve=(0.69, 2.35),
        feed=(-0.06, 0.6),
        oblique=(0.42, 1.14),
        cap=(0.55, 0.99),
        long=(-0.046, 0.021),
        duty_bias=(-0.072, 0.18),
        timing=(-0.06, 0.06),
        ease=(0.0, 0.51),
        relief_gain=(-0.18, 0.35),
        delay=(-0.08, 0.08),
        bias=(-0.004, 0.004),
        roll=(-0.005, 0.006),
        stance=(-0.004, 0.006),
        c2=(-0.004, 0.004),
        s2=(-0.004, 0.004),
        c3=(-0.004, 0.004),
        s3=(-0.004, 0.004),
    )
    mean = [
        3.45,
        0.016,
        0.095,
        0.273,
        0.022,
        1.043,
        0.522,
        -0.052,
        0.036,
        1.16,
        0.27,
        0.91,
        0.86,
        -0.018,
        0.072,
        0.0,
        0.1,
        0.07,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    optimize(args, bounds, mean, evaluate, make, init)
