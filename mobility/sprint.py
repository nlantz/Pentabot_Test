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
        gaps = []
        for j in range(84):
            plant.act(Command(0.02 * j, move if j >= 14 else (0.0, 0.0)))
            if j >= 39:
                gaps.append(plant.summary[63:122:3].mean())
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
        if "splay" in p:
            loss += np.mean(gaps) * 5 + np.max(gaps) * 0.35 + max(0, speed - 0.12 - fwd.mean()) * 12
        if "bounce_sin" in p:
            loss += np.mean(gaps) * 4 + max(0, 0.84 - fwd.mean()) * 5 + np.max(errors[2]) * 0.23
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
    if args.kind == "splay":
        bounds.update(
            freq=(2.65, 4.95),
            lift=(0.009, 0.048),
            radius=(0.227, 0.28),
            duty=(0.4, 0.62),
            splay=(0.20, 1.0),
            reduce=(0.0, 1.0),
            relief=(0.0, 0.045),
        )
        mean[:14] = [
            3.55,
            0.021,
            0.096,
            0.26,
            0.0,
            1.06,
            0.51,
            -0.025,
            0.015,
            1.4,
            0.08,
            0.07,
            0.14,
            0.0,
        ]
        mean.extend([0.7, 0.7, 0.012])
    if args.kind == "trot":
        bounds = dict(
            freq=(2.6, 4.75),
            lift=(0.006, 0.039),
            height=(0.076, 0.133),
            radius=(0.235, 0.286),
            gyro=(-0.1, 0.15),
            gain=(0.91, 1.4),
            duty=(0.38, 0.59),
            lead=(-0.115, 0.06),
            margin=(-0.1, 0.095),
            curve=(0.6, 2.4),
            feed=(-0.17, 0.66),
            splay=(0.26, 1.0),
            split=(-0.12, 0.12),
            shorten=(0.04, 0.86),
            tuck=(0.0, 0.05),
            c2=(-0.002, 0.002),
            s2=(-0.002, 0.002),
            c3=(-0.002, 0.002),
            s3=(-0.002, 0.002),
        )
        mean = [
            3.5,
            0.017,
            0.098,
            0.262,
            0.0,
            1.04,
            0.484,
            -0.015,
            0.01,
            1.18,
            0.11,
            0.82,
            0.0,
            0.4,
            0.022,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    if args.kind == "support":
        bounds = dict(
            freq=(3.1, 4.18),
            lift=(0.006, 0.027),
            height=(0.083, 0.115),
            radius=(0.248, 0.277),
            gyro=(-0.1, 0.15),
            gain=(0.91, 1.21),
            duty=(0.43, 0.60),
            lead=(-0.119, -0.012),
            margin=(-0.07, 0.075),
            curve=(0.6, 2.0),
            feed=(-0.05, 0.55),
            splay=(0.54, 0.91),
            split=(-0.05, 0.1),
            shorten=(0.20, 0.7),
            tuck=(-0.002, 0.015),
            c2=(-0.002, 0.002),
            s2=(-0.002, 0.002),
            c3=(-0.002, 0.002),
            s3=(-0.002, 0.002),
            bounce_sin=(-0.0035, 0.0035),
            bounce_cos=(-0.0035, 0.0035),
            load_shift=(-0.004, 0.004),
            extra_lift=(0.0, 0.024),
            extra_phase=(0.0, 1.0),
        )
        prior = settings("trot1")
        mean = [prior.get(k, 0.0) for k in bounds]
        mean[-2:] = [0.012, 0.45]
    optimize(args, bounds, mean, cost, make, init)
