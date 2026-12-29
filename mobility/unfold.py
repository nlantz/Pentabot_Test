"""Tune the transient extension from the inverted stance while knees are reversing."""

from .search import options, optimize
from .plant import Plant
from .pilot import settings
from workbench.driver import Command
import numpy as np
from scipy.spatial.transform import Rotation


def init():
    global plant, base
    base = settings("puppet3")
    plant = Plant()


def make(r, n):
    return [
        (r.uniform(-0.025, 0.025, 2), int(r.integers(15, 24)), r.uniform(-0.018, 0.018, 15))
        for _ in range(n)
    ]


def score(p, item):
    tilt, ticks, noise = item
    rot = Rotation.from_euler("ZYX", [0, tilt[0], np.pi + tilt[1]]).as_quat()[[3, 0, 1, 2]]
    plant.reset(
        dict(base, **({"stroke": p} if "stagger" in p else {"unfold": p})),
        pose=plant.w.neutral + noise,
        orientation=rot,
    )
    trace = []
    data = plant.w.data
    launched = False
    for j in range(-ticks, 36):
        plant.act(Command((j + ticks) * 0.02, jump=j == 0))
        if j == 0:
            launched = plant.driver.active == "launch"
        if j >= 0:
            trace.append(
                (plant.summary[62:].copy().reshape(-1, 3), data.qpos[2], np.linalg.norm(data.qvel[3:5]))
            )
    z = np.vstack([x[0] for x in trace])
    onsets = np.flatnonzero((z[:-1, 1] == 0) & (z[1:, 1] == 1) & (z[1:, 2] > 0)) + 1
    if not len(onsets) or not launched:
        return 3.0
    i = onsets[0]
    j = next((k for k in range(i + 1, len(z)) if not z[k, 1]), len(z))
    rise = z[i:j, 0].max() - z[i - 1, 0]
    loss = -20 * rise - 2 * z[i:j, 2].max() + 0.04 * np.mean([v[-1] for v in trace])
    loss += (
        max(0.012 - rise, 0) * 65
        + max(0, 75 - j + i) * 0.014
        + max(0.059 - min(x[1] for x in trace), 0) * 90
    )
    loss += max(plant.summary[1] - 0.004, 0) * 1000
    return float(loss)


def evaluate(job):
    p, batch = job
    return float(np.mean([score(p, item) for item in batch]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        extension=(1, 5),
        pitch=(-0.12, 0.04),
        knee=(-0.12, 0.08),
        release=(0.04, 0.12),
        fold=(-0.12, 0.02),
        catch=(0.18, 0.41),
    )
    optimize(args, bounds, [2.0, -0.063, -0.065, 0.112, -0.042, 0.27], evaluate, make, init)
