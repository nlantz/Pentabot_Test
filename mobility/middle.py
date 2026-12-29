"""Train continuous analog interpolation with a distinct middle-speed gait."""

import numpy as np
from .search import optimize, options
from .plant import Plant
from .pilot import settings
from .check import sustained
from workbench.driver import Command


def init():
    global plant, base
    base = settings("puppet7")
    plant = Plant()


def config(base, p):
    gait = dict(p)
    coeff = [gait.pop(key) for key in ("c2", "s2", "c3", "s3")]
    return dict(base, middle=dict(gait=gait, balance=coeff + [0.0] * 6))


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.uniform(0.39, 0.635), r.uniform(-0.016, 0.016, 15))
        for _ in range(n)
    ]


def episode(p, item):
    a, speed, noise = item
    plant.reset(p, pose=plant.w.neutral + noise)
    u = np.array([np.cos(a), np.sin(a)])
    vel = tuple(u * speed)
    trace = []
    for i in range(-14, 69):
        plant.act(Command(0.02 * (i + 14), vel if i >= 0 else (0.0, 0.0)))
        if i >= 19:
            trace.append(np.column_stack((plant.summary[2:62].reshape(-1, 3), plant.summary[63::3])))
    data = np.vstack(trace)
    err = data[:, :2] @ u - speed
    lateral = abs(data[:, :2] @ (-u[1], u[0]))
    yaw = abs(data[:, 2])
    air = data[:, 3]
    loss = abs(err.mean()) * 13 + lateral.mean() * 4.5 + yaw.mean() * 2.6
    loss += 0.8 * max(yaw) + np.mean(air) * 4 + min(0.4, air.sum() * 0.019)
    mask = (abs(err) < 0.185) & (lateral < 0.17) & (yaw < 0.34) & (air == 0)
    loss += 1.0 - mask.mean() + 0.0011 * max(0, 550 - sustained(mask))
    loss += max(0, plant.summary[1] - 0.004) * 1000
    return loss


def evaluate(job):
    p, items = job
    policy = config(base, p)
    values = [episode(policy, item) for item in items]
    return float(0.85 * np.mean(values) + 0.15 * max(values))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(2.45, 4.39),
        lift=(0.006, 0.028),
        height=(0.074, 0.11),
        radius=(0.225, 0.27),
        gyro=(-0.05, 0.13),
        gain=(0.88, 1.28),
        duty=(0.453, 0.657),
        lead=(-0.095, 0.02),
        margin=(-0.012, 0.081),
        curve=(0.6, 2.0),
        feed=(-0.1, 0.375),
        blend=(0.0, 0.63),
        stride=(0.087, 0.14),
        skew=(-0.036, 0.036),
        c2=(-0.007, 0.004),
        s2=(-0.007, 0.001),
        c3=(-0.004, 0.005),
        s3=(-0.004, 0.004),
    )
    mean = [
        2.94,
        0.015,
        0.083,
        0.241,
        0.008,
        1.08,
        0.58,
        -0.026,
        0.046,
        1.1,
        0.048,
        0.22,
        0.118,
        -0.004,
        -0.0014,
        -0.0048,
        0.0021,
        0.0009,
    ]
    optimize(args, bounds, mean, evaluate, make, init)
