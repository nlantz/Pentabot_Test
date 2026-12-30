"""Compare physical support on commanded approaches to the four arena walls."""

from .search import options, optimize
from .plant import Plant
from .suite import plan, seed_for
from .benchmark import SPEC
from .pilot import settings
from workbench.driver import Command
import numpy as np


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet3")


def configure(base, p):
    return dict(
        base, manual=True, contact=dict(dict(base["contact"], opening=0.78, wall_height=0.024), **p)
    )


def contacts(p, key, i):
    seed = seed_for("train", key, i)
    scene, spawn, stages = plan(SPEC, key, seed)
    plant.reset(
        p,
        pose=plant.w.neutral + np.random.default_rng(seed + 7000000).uniform(-0.018, 0.018, 15),
        **spawn
    )
    time = 0
    records = []
    for name, n, cmd in stages:
        if name == "landing":
            break
        for j in range(n):
            c = dict(cmd)
            if j:
                c.update(jump=False)
            plant.act(Command(time * 0.02, **c))
            time += 1
            records.append(
                (plant.summary[62:].copy().reshape(20, 3), plant.walls.copy(), plant.driver.active)
            )
    data = np.vstack([r[0] for r in records])
    wall = np.vstack([r[1] for r in records])
    active = np.repeat([r[2] for r in records], 20)
    air = data[:, 1].astype(bool)
    force, slip, work = wall.transpose(2, 0, 1)
    loaded = (force >= 2) & (slip <= 0.3)
    both = loaded[:, 0::2].any(axis=1) & loaded[:, 1::2].any(axis=1)

    def longest(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        return max(zip(edges[::2], edges[1::2]), key=lambda x: x[1] - x[0], default=(0, 0))

    near = air & (force > 0).any(axis=1)
    if key in ("wall", "no_second"):
        a, b = longest(near & (active == "wall"))
        return dict(
            duration=b - a,
            impulse=force[a:b].sum() * 0.001,
            work=work[a:b].sum(),
            total=near.sum(),
            depth=plant.summary[1],
            wall_command=np.sum(active == "wall"),
        )
    a, b = longest(air & both & (active == key.removeprefix("jump_")))
    x, y = longest(air & (force[:, ::2] > 0).any(axis=1) & (force[:, 1::2] > 0).any(axis=1))
    return dict(
        duration=b - a,
        rise=data[b - 1, 0] - data[a, 0] if b > a else 0.0,
        total=near.sum(),
        two=y - x,
        depth=plant.summary[1],
    )


def cost(job):
    p, batch = job
    scores = []
    for key, i in batch:
        result = contacts(configure(base, p), key, i)
        score = result["duration"] / 40.0 + min(1.0, result["total"] / 80) * 0.15
        if key == "wall":
            score += (
                min(1.0, result["impulse"] / 0.2)
                + np.clip(result["work"] / 0.02, -0.1, 1.0)
                + min(0.1, result["wall_command"] / 500)
            )
        else:
            score += min(1.0, result["two"] / 100) + result["rise"] * 5.0
        scores.append(-score + max(0, result["depth"] - 0.004) * 1000)
    return float(np.mean(scores))


if __name__ == "__main__":
    args = options()
    if args.kind == "wall":
        keys = ["wall"]
        bounds = dict(push=(0.08, 0.175), push_down=(-0.04, 0.10), reach=(0.015, 0.105))
        mean = [0.12, 0.015, 0.06]
    else:
        keys = ["brace", "climb"]
        bounds = dict(
            spread=(0.28, 0.375),
            opening=(0.64, 0.94),
            wall_height=(-0.05, 0.065),
            stroke=(0.015, 0.16),
            fold=(-0.05, 0.07),
        )
        mean = [0.326, 0.78, 0.016, 0.1, 0.012]

    def make(r, n):
        return [(keys[i % len(keys)], int(r.integers(0, 10000))) for i in range(n)]

    optimize(args, bounds, mean, cost, make, init)
