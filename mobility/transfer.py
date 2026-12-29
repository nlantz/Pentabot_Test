"""Switching to a jump from motion. Train against commands with no resets at the press."""

from .search import options, optimize
from .plant import Plant
from .pilot import settings
from workbench.driver import Command
import numpy as np


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet5")


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.choice([0.3, 0.34, 1.0, 0.25]),
            int(r.integers(19, 46)),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-1.0, 1.0),
        )
        for i in range(n)
    ]


def score(p, item):
    a, speed, delay, noise, spin = item
    plant.reset(dict(base, transfer=p), pose=plant.w.neutral + noise)
    v = np.array([np.cos(a), np.sin(a)])
    trace = []
    d = plant.w.data
    jump_move = tuple(v * speed) if speed > 0.3 else (0.0, 0.0)
    for i in range(-delay, 32):
        move = tuple(v * speed) if i < 0 else jump_move if i < 16 else (0.0, 0.0)
        plant.act(
            Command((i + delay) * 0.02, move, spin if i < 0 and speed <= 0.3 else 0.0, jump=i == 0)
        )
        if i >= 0:
            if i == 0 and plant.driver.active != "launch":
                return 2.8
            trace.append((plant.summary[62:].copy().reshape(-1, 3), d.qpos[2], np.hypot(*d.qvel[3:5])))
    z = np.vstack([x[0] for x in trace])
    onsets = np.flatnonzero((z[:-1, 1] == 0) & (z[1:, 1] == 1) & (z[1:, 2] > 0)) + 1
    if not len(onsets):
        return 2.9
    i = onsets[0]
    j = next((k for k in range(i + 1, len(z)) if not z[k, 1]), len(z))
    rise = z[i:j, 0].max() - z[i - 1, 0]
    loss = -min(0.05, rise) * 10 + max(0, 90 - j + i) * 0.023 + max(0.012 - rise, 0) * 50
    loss += max(0, 0.058 - min(x[1] for x in trace)) * 55 + np.mean([x[2] for x in trace]) * 0.1
    loss += max(0, plant.summary[1] - 0.004) * 1000
    return float(loss)


def evaluate(job):
    p, batch = job
    return float(np.mean([score(p, item) for item in batch]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        load=(0.0, 0.11),
        drop=(-0.065, 0.03),
        spread=(0.0, 0.035),
        prepare=(1.0, 5.0),
        follow=(0.0, 1.0),
        duration=(2.0, 6.0),
        pitch=(0.06, 0.12),
        knee=(-0.11, -0.02),
        travel=(0.0, 0.052),
        keep=(0.0, 1.0),
    )
    optimize(
        args,
        bounds,
        [0.05, -0.025, 0.008, 3.0, 0.3, 3.0, 0.104, -0.065, 0.022, 0.4],
        evaluate,
        make,
        init,
    )
