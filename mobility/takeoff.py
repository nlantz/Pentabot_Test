"""Fit loaded extension against the first physical departure, never a later bounce."""

from .search import options, optimize
from .plant import Plant
from .pilot import settings
from workbench.driver import Command
import numpy as np
from scipy.spatial.transform import Rotation


def init():
    global base, plant
    base = settings("puppet2")
    plant = Plant()


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            0.0 if i % 3 == 0 else r.uniform(0.30, 0.75),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-0.035, 0.035, 3),
            int(r.integers(15, 24)),
        )
        for i in range(n)
    ]


def hop(p, item, report=False):
    a, magnitude, noise, orientation, delay = item
    plant.reset(
        dict(base, jump=p),
        pose=plant.w.neutral + noise,
        orientation=Rotation.from_rotvec(orientation).as_quat()[[3, 0, 1, 2]],
    )
    v = np.array([np.cos(a), np.sin(a)])
    trace = []
    data = plant.w.data
    for tick in range(-delay, 29):
        move = tuple(magnitude * v) if 0 <= tick < 16 else (0.0, 0.0)
        if tick == 0:
            origin = data.qpos[:2].copy()
        plant.act(Command((tick + delay) * 0.02, move, jump=tick == 0))
        if tick >= 0:
            trace.append(
                (
                    plant.summary[62:].copy().reshape(-1, 3),
                    (data.qpos[:2] - origin) @ v,
                    data.qpos[2],
                    np.linalg.norm(data.qvel[3:5]),
                )
            )
    z = np.vstack([x[0] for x in trace])
    onsets = np.flatnonzero((z[:-1, 1] == 0) & (z[1:, 1] == 1) & (z[1:, 2] > 0)) + 1
    if not len(onsets):
        return 5.0
    i = onsets[0]
    j = next((k for k in range(i + 1, len(z)) if not z[k, 1]), len(z))
    rise = z[i:j, 0].max() - z[i - 1, 0]
    gain = trace[(i + j) // 40][1]
    tilt = np.mean([v[-1] for v in trace])
    along = trace[(j - 1) // 20][1]
    loss = (
        -30 * rise - 3 * z[i:j, 2].max() + 0.05 * tilt + 55 * max(0.057 - min(x[2] for x in trace), 0)
    )
    loss += (
        max(0.013 - rise, 0) * 60 + max(0, 95 - j + i) * 0.015 + max(plant.summary[1] - 0.004, 0) * 1000
    )
    if magnitude:
        loss += max(0.035 - along, 0) * 17
    else:
        loss += abs(along)
    if report:
        print(np.round([i, j - i, rise, along, tilt, loss], 5))
    return float(loss)


def evaluate(job):
    p, batch = job
    scores = [hop(p, item) for item in batch]
    return float(np.mean(scores) + 0.15 * max(scores))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        wind=(0.1, 3.2),
        duration=(2, 5),
        sweep=(0.008, 0.067),
        tuck=(0.065, 0.115),
        reach=(0.015, 0.08),
        push=(0.075, 0.12),
        flex=(-0.108, 0.018),
        curve=(-0.08, 0.05),
    )
    optimize(args, bounds, [1.0, 3.0, 0.02, 0.08, 0.045, 0.115, -0.06, -0.024], evaluate, make, init)
