"""Front support and impulse measurements on deliberate second presses."""

import numpy as np
from .plant import Plant
from .search import options, optimize
from .pilot import settings
from .benchmark import SPEC
from .suite import plan, seed_for
from .sequence import intervals
from workbench.driver import Command


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet8")


def make(r, n):
    return [(int(r.integers(0, 10000)), r.choice(["wall", "wall_drive"])) for _ in range(n)]


def episode(code, item):
    j, key = item
    seed = seed_for("train", key, j)
    _, spawn, stages = plan(SPEC, key, seed)
    plant.reset(
        code,
        pose=plant.w.neutral + np.random.default_rng(seed + 7000000).uniform(-0.018, 0.018, 15),
        **spawn
    )
    records = []
    time = 0
    for name, n, fields in stages:
        if name == "landing":
            break
        if name == "jump":
            start = time * 20
        for q in range(n):
            plant.act(Command(time * 0.02, **dict(fields, jump=q == 0 and fields.get("jump", False))))
            time += 1
            records.append(
                (
                    plant.summary[62:].copy().reshape(20, 3),
                    plant.walls.copy(),
                    plant.driver.active,
                    plant.w.data.qvel[:2].copy(),
                )
            )
    z = np.vstack([r[0] for r in records])
    force, slip, work = np.vstack([r[1] for r in records]).transpose(2, 0, 1)
    action = np.repeat([r[2] for r in records], 20)
    velocity = np.repeat([r[3] for r in records], 20, axis=0)
    air = z[:, 1] > 0
    starts = [(a, b) for a, b in intervals(air) if a >= start and z[a, 2] > 0]
    if not starts:
        return 2.0
    a, b = starts[0]
    reward = 0.2 * min(1, (b - a) / 60.0)
    reward += 0.1 * min(1, np.sum(force[a:b] > 0) / 20.0)
    good = (action == "wall") & air
    values = []
    for k in range(4):
        touching = force[:, k] > 0
        for i, j in intervals(touching & good):
            if j >= len(z):
                continue
            end = next((h for h in range(j, len(z)) if not touching[h]), None)
            if end is None:
                continue
            outgoing = velocity[end, k % 2] * (1 if k >= 2 else -1)
            impulse = force[i:j, k].sum() * 0.001
            energy = work[i:j, k].sum()
            valid = (
                b - a >= 60
                and air[end]
                and j - i >= 4
                and outgoing >= 0.12
                and impulse >= 0.2
                and energy >= 0.02
            )
            score = (
                min(1, (j - i) / 4)
                + min(1, impulse / 0.2)
                + np.clip(energy / 0.02, 0, 1)
                + np.clip(outgoing / 0.12, 0, 1)
            )
            values.append(score * 0.20 + float(valid))
    reward += max(values, default=0.0) + 0.05 * float(any(good))
    return float(-reward + max(0, plant.summary[1] - 0.004) * 1000)


def cost(job):
    p, batch = job
    code = dict(base, rebound=p)
    return float(np.mean([episode(code, item) for item in batch]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        facing=(0.28, 0.7),
        begin=(0.10, 0.218),
        align=(0.05, 0.91),
        reach=(0.026, 0.12),
        high=(-0.036, 0.093),
        push=(0.062, 0.173),
        slope=(-0.028, 0.107),
        hips=(0.037, 0.099),
    )
    optimize(args, bounds, [0.4, 0.134, 0.38, 0.064, 0.019, 0.12, 0.026, 0.072], cost, make, init)
