"""Measure how the gait change affects turning and straight analog control."""

import argparse
import time
from pathlib import Path
from multiprocessing import get_context
from workbench.driver import Command
from workbench.design import save
from .plant import Plant, compile_backend
from .pilot import settings
from .check import sustained
import numpy as np


def init(name):
    global plant, base
    plant = Plant()
    base = settings(name)


def probe(item):
    seed, entry = item
    r = np.random.default_rng(seed)
    speed = r.uniform(0.571, 0.748)
    turn = r.choice([0.0, 0.0, 0.0, 0.0, r.uniform(-1.0, 1.0)])
    a = r.uniform(-np.pi, np.pi)
    axis = np.array([np.cos(a), np.sin(a)])
    c = dict(base, handoff=dict(base["handoff"], entry=entry))
    plant.reset(c, pose=plant.w.neutral + r.uniform(-0.018, 0.018, 15))
    prior = r.choice([0.0, 0.0, 0.3, 1.0])
    trace = []
    for j in range(-24, 76):
        cmd = Command(
            0.02 * (j + 24), tuple(axis * (prior if j < 0 else speed)), turn if j >= 0 else 0.0
        )
        plant.act(cmd)
        if j >= 16:
            trace.append(np.column_stack([plant.summary[2:62].reshape(-1, 3), plant.summary[63::3]]))
    z = np.vstack(trace)
    err = z[:, :2] @ axis - speed
    side = abs(z[:, :2] @ (-axis[1], axis[0]))
    spin = abs(z[:, 2] - turn)
    air = z[:, 3] > 0.0
    stable = sustained((abs(err) <= 0.2) & (side <= 0.18) & (spin <= 0.35) & ~air)
    return [
        speed,
        float(stable >= 500),
        float(abs(err.mean())),
        float(side.mean()),
        float(spin.mean()),
        float(air.sum()),
        stable,
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--count", type=int, default=360)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    compile_backend()
    folder = Path("runs/mobility/crossover") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(args.workers, init, (args.name,)) as pool:
        for value in (0.57, 0.642, 0.707, 0.76):
            start = time.monotonic()
            rows = np.array(pool.map(probe, [(1789900 + i, value) for i in range(args.count)], 2))
            elapsed = time.monotonic() - start
            save(folder / f"{value}.json", dict(seconds=elapsed, data=rows.tolist()))
            print(
                value,
                np.round(rows.mean(axis=0), 4),
                int(rows[:, 1].sum()),
                round(elapsed, 1),
                flush=True,
            )
