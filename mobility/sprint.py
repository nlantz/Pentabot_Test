"""High-speed experiments. Keep the low-speed gait and fit only its fast branch."""

from .search import optimize, options
from .plant import Plant
from .pilot import settings
from workbench.driver import Command
import numpy as np


def init():
    global base, plant
    base = settings("puppet1")
    plant = Plant()


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.choice([1.0, 1.0, 1.0, 0.85, 0.72]), r.uniform(-0.018, 0.018, 15))
        for i in range(n)
    ]


def config(base, p):
    fast = dict(p)
    coeff = [fast.pop(key) for key in ("c2", "s2", "c3", "s3")] + [0.0] * 6
    return dict(base, fast=fast, speed_balance=coeff, roll_release=-0.18)


def cost(job):
    p, episodes = job
    candidate = config(base, p)
    scores = []
    for angle, speed, noise in episodes:
        plant.reset(candidate, pose=plant.w.neutral + noise)
        unit = np.array([np.cos(angle), np.sin(angle)])
        move = tuple(speed * unit)
        tr = []
        for j in range(84):
            plant.act(Command(0.02 * j, move if j >= 14 else (0.0, 0.0)))
            if j >= 39:
                tr.append(plant.summary[2:62].copy().reshape(-1, 3))
        trace = np.vstack(tr)
        fwd = trace[:, :2] @ unit
        lateral = trace[:, :2] @ (-unit[1], unit[0])
        yaw = trace[:, 2]
        errors = np.abs(np.array([(fwd - speed) / 0.2, lateral / 0.18, yaw / 0.35]))
        misses = np.mean(errors.max(axis=0) > 1)
        loss = abs(fwd.mean() - speed) * 7 + abs(lateral.mean()) * 4 + abs(yaw.mean()) * 0.75
        loss += (
            0.6 * errors.mean()
            + 0.18 * errors.max(axis=1).mean()
            + 0.45 * np.mean(errors[2])
            + 1.4 * misses
        )
        loss += max(plant.summary[1] - 0.004, 0) * 1000 + plant.summary[0] * 0.003
        scores.append(loss)
    return float(0.75 * np.mean(scores) + 0.25 * np.max(scores))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(3.15, 5.45),
        lift=(0.022, 0.068),
        height=(0.072, 0.124),
        radius=(0.216, 0.267),
        gyro=(-0.12, 0.18),
        gain=(0.96, 1.47),
        duty=(0.32, 0.57),
        lead=(-0.16, 0.035),
        margin=(-0.08, 0.1),
        curve=(0.55, 2.25),
        feed=(-0.15, 0.52),
        blend=(0.0, 0.65),
        stride=(0.089, 0.17),
        skew=(-0.09, 0.09),
        c2=(-0.011, 0.011),
        s2=(-0.011, 0.011),
        c3=(-0.011, 0.011),
        s3=(-0.011, 0.011),
    )
    mean = [
        3.88,
        0.043,
        0.089,
        0.24,
        0.0,
        1.17,
        0.445,
        -0.09,
        0.0,
        1.0,
        0.16,
        0.19,
        0.13,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    optimize(args, bounds, mean, cost, make, init)
