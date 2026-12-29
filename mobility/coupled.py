"""Tune simultaneous motion with soft penalties for impact yaw and lost support."""

from .search import optimize, options
from .plant import Plant
from .pilot import settings
from workbench.driver import Command
import numpy as np


def init():
    global plant, base
    base = settings("arc1")
    plant = Plant()


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.uniform(0.17, 0.36),
            1 if i % 2 == 0 else -1,
            r.uniform(-0.018, 0.018, 15),
        )
        for i in range(n)
    ]


def score(p, item):
    a, speed, yaw, noise = item
    plant.reset(dict(base, curve_params=p), pose=plant.w.neutral + noise)
    v = np.array([np.cos(a), np.sin(a)])
    trace = []
    for j in range(-10, 60):
        plant.act(
            Command((j + 10) * 0.02, tuple(speed * v), yaw) if j >= 0 else Command((j + 10) * 0.02)
        )
        if j >= 19:
            trace.append(np.column_stack([plant.summary[2:62].reshape(-1, 3), plant.summary[63:122:3]]))
    tr = np.vstack(trace)
    err = tr[:, :2] @ v - speed
    lateral = tr[:, :2] @ (-v[1], v[0])
    spin = np.abs(tr[:, 2] - yaw)
    loss = abs(err.mean()) * 13 + np.mean(abs(lateral)) * 6 + np.mean(spin) * 3
    loss += max(0, spin.max() - 0.25) * 3 + np.mean(spin > 0.35) * 5
    loss += 0.5 * max(abs(err).max(), abs(lateral).max())
    loss += min(0.95, tr[:, 3].sum() * 0.06)
    return float(loss)


def evaluate(job):
    p, batch = job
    scores = np.sort([score(p, item) for item in batch])
    return float(np.mean(scores) + 0.25 * np.mean(scores[-3:]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(-0.3, 0.3),
        lift=(-0.005, 0.009),
        height=(-0.007, 0.017),
        turn=(-0.08, 0.09),
        gain=(-0.05, 0.14),
        duty=(-0.06, 0.06),
        lead=(-0.04, 0.04),
        margin=(-0.045, 0.035),
        curve=(-0.4, 0.65),
        feed=(-0.1, 0.15),
        gyro=(-0.06, 0.08),
    )
    optimize(args, bounds, [0.0] * len(bounds), evaluate, make, init)
