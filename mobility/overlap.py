"""Stagger touchdowns across the two transverse pairs and the short radial sweep."""

import numpy as np
from workbench.driver import Command
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from .sprint import config
from .check import sustained


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet7")


def variant(p):
    params = settings("support1")
    params.update(p)
    return params


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.choice([1.0, 1.0, 1.0, 0.91, 0.81]), r.uniform(-0.018, 0.018, 15))
        for _ in range(n)
    ]


def trial(p, item):
    angle, speed, noise = item
    plant.reset(p, pose=plant.w.neutral + noise)
    axis = np.array([np.cos(angle), np.sin(angle)])
    velocity = tuple(speed * axis)
    z = []
    for i in range(-12, 72):
        plant.act(Command(0.02 * (i + 12), velocity if i >= 0 else (0.0, 0.0)))
        if i >= 24:
            z.append(
                np.column_stack((plant.summary[2:62].reshape(-1, 3), plant.summary[62:].reshape(-1, 3)))
            )
    trace = np.vstack(z)
    err = trace[:, :2] @ axis - speed
    lat = trace[:, :2] @ (-axis[1], axis[0])
    yaw = trace[:, 2]
    speed_error = abs(err.mean())
    gap = trace[:, 4]
    # Include the shortest contact gaps, even those below 0.1 mm.
    gaps = gap.mean() * 10 + np.mean(gap.reshape(-1, 10).max(axis=1)) * 1.8
    gaps += max(0.0, trace[:, 5].max()) * 100
    loss = speed_error * 13 + max(0.0, speed_error - 0.13) * 25 + abs(lat).mean() * 4
    loss += abs(yaw).mean() * 3.5 + abs(yaw.mean()) * 2 + 0.35 * abs(yaw).max()
    mask = (abs(yaw) < 0.35) & (abs(lat) < 0.18) & (abs(err) < 0.2)
    loss += 1 - mask.mean() + 0.001 * max(0, 500 - sustained(mask))
    loss += max(0.0, plant.summary[1] - 0.004) * 1000
    return loss + gaps


def cost(job):
    p, batch = job
    policy = config(base, variant(p))
    losses = np.array([trial(policy, e) for e in batch])
    return float(np.mean(losses) * 0.8 + 0.2 * losses.max())


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(2.9, 4.21),
        lift=(0.004, 0.024),
        height=(0.085, 0.122),
        radius=(0.241, 0.285),
        gyro=(-0.08, 0.145),
        gain=(0.93, 1.21),
        duty=(0.475, 0.61),
        lead=(-0.103, 0.012),
        margin=(-0.041, 0.067),
        curve=(0.61, 2.2),
        feed=(0.05, 0.53),
        splay=(0.46, 0.97),
        split=(0.052, 0.305),
        shorten=(0.18, 0.76),
        tuck=(-0.004, 0.015),
        extra_lift=(0.004, 0.025),
        bridge=(0.0, 1.0),
        diagonal=(-0.09, 0.09),
        preload=(-0.005, 0.005),
        bias_z=(-0.005, 0.005),
        relax=(-0.1, 0.55),
        load_shift=(-0.005, 0.005),
        bounce_sin=(-0.003, 0.003),
        bounce_cos=(-0.003, 0.003),
    )
    start = dict(
        settings("support1"),
        lift=0.012,
        split=0.162,
        bridge=0.26,
        diagonal=0.0,
        preload=0.0,
        bias_z=0.0,
        relax=0.19,
    )
    optimize(args, bounds, [start[k] for k in bounds], cost, make, init)
