from .plant import Plant
from .search import options, optimize
from .pilot import settings
from .benchmark import SPEC
from workbench.driver import Command
import numpy as np


def init():
    global plant, base
    plant = Plant()
    base = settings("walk1")


def episodes(r, n):
    return [
        (r.uniform(-3.14, 3.14), [0.0, 0.5, 0.0, 0.5, 1.0][i % 5], r.uniform(-0.016, 0.016, 15))
        for i in range(n)
    ]


def run(p, episode, verbose=False):
    a, magnitude, noise = episode
    plant.reset(dict(base, jump=p, ramp=p.get("ramp", False)), pose=plant.w.neutral + noise)
    v = np.array([np.cos(a), np.sin(a)])
    move = tuple(magnitude * v)
    d = plant.w.data
    trace = []
    sub = []
    for j in range(-18, 38):
        cmd = Command(
            (j + 18) * 0.02,
            move if (0 <= j < 16 or magnitude == 1 and j < 0) else (0.0, 0.0),
            jump=j == 0,
        )
        plant.act(cmd)
        if j < 0:
            continue
        sub.append(plant.summary[62:].copy().reshape(-1, 3))
        if not j:
            origin = d.qpos[:2].copy()
        shift = d.qpos[:2] - origin
        trace.append(
            [
                plant.w.clearance(),
                d.subtree_com[1, 2],
                shift @ v,
                np.linalg.norm(d.qvel[3:5]),
                d.qpos[2],
            ]
        )
        if verbose:
            print(
                j,
                plant.driver.active,
                plant.driver.support,
                np.round(trace[-1], 4),
                np.round(d.qpos[7:10], 3),
            )
    x = np.array(trace)
    if p.get("precise"):
        z = np.vstack(sub)
        indices = np.flatnonzero((z[:-1, 1] == 0) & (z[1:, 1] == 1) & (z[1:, 2] > 0)) + 1
        if not len(indices):
            return 2.0
        i = indices[0]
        j = next((k for k in range(i + 1, len(z)) if not z[k, 1]), len(z))
        rise = z[i:j, 0].max() - z[i - 1, 0]
        along = x[(j - 1) // 20, 2]
        error = max(0.026 - along, 0) * 12 if magnitude else abs(along) * 2
        loss = (
            -min(rise, 0.2) * 20.0
            - max(z[i:j, 2]) * 2
            - min(0.24, (j - i) / 1000)
            + error
            + 0.05 * x[:, 3].mean()
        )
        loss += (
            max(0.012 - rise, 0) * 52
            + max(60 - j + i, 0) * 0.012
            + max(0.055 - x[:, 4].min(), 0) * 45
            + max(plant.summary[1] - 0.004, 0) * 1000
        )
        if verbose:
            print("flight", i, j, rise, along, loss)
        return float(loss)
    indices = np.where(x[:, 0] > 0.001)[0]
    if len(indices) == 0:
        return 2.0 - max(x[:, 0])
    first = indices[0]
    last = next((i for i in range(first + 1, len(x)) if x[i, 0] < 0.001), len(x))
    rise = max(x[first:last, 1]) - x[max(first - 1, 0), 1]
    along = x[last - 1, 2]
    error = max(0.025 - along, 0) * 8 if magnitude else abs(along)
    loss = (
        -min(0.22, rise) * 8.0
        - min(0.22, x[:, 0].max())
        - 0.02 * min(14, last - first)
        + error
        + 0.03 * x[:, 3].mean()
    )
    loss += (
        max(0.06 - x[:, 4].min(), 0) * 35
        + max(0, plant.summary[1] - 0.004) * 1000
        + max(0, first - 12) * 0.4
    )
    if verbose:
        print("loss", loss, plant.summary)
    return float(loss)


def evaluate(job):
    p, batch = job
    return float(np.mean([run(p, ep) for ep in batch]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        wind=(1, 6),
        duration=(2, 7),
        down=(0.06, 0.11),
        extension=(0.05, 0.16),
        sweep=(0.012, 0.090),
        tuck=(0.064, 0.14),
        reach=(0.005, 0.065),
    )
    mean = [3, 5, 0.078, 0.105, 0.045, 0.081, 0.038]
    if args.kind in ("precise", "smooth"):
        bounds.update(down=(0.082, 0.125), wind=(0, 4), precise=(0.8, 1.0))
        mean = [1, 5, 0.086, 0.10, 0.04, 0.075, 0.04, 1.0]
    if args.kind == "smooth":
        bounds.update(duration=(2, 6), down=(0.081, 0.116), bend=(-0.07, 0.045), ramp=(0.8, 1.0))
        mean.extend([0.0, 1.0])
    if args.kind == "angular":
        bounds = dict(
            wind=(0, 4),
            duration=(2, 7),
            sweep=(0.009, 0.085),
            tuck=(0.065, 0.12),
            reach=(0.008, 0.072),
            precise=(0.8, 1.0),
            ramp=(0.8, 1.0),
            push=(0.068, 0.12),
            flex=(-0.115, 0.04),
            curve=(-0.06, 0.045),
        )
        mean = [2, 4, 0.036, 0.083, 0.04, 1.0, 1.0, 0.115, -0.055, -0.02]
    optimize(args, bounds, mean, evaluate, episodes, init)
