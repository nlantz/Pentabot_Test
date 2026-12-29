"""Resumable physical parameter experiments. Training stream only."""

import argparse
import json
from multiprocessing import get_context
import time
from pathlib import Path
import numpy as np
from .plant import Plant, compile_backend
from .pilot import settings
from workbench.driver import Command
from workbench.design import save

BOUNDS = {
    "freq": (2.0, 4.8),
    "duty": (0.36, 0.69),
    "lift": (0.009, 0.043),
    "height": (0.073, 0.14),
    "radius": (0.225, 0.267),
    "gyro": (-0.08, 0.38),
    "turn": (0.95, 1.58),
    "gain": (0.96, 1.64),
    "stride": (0.073, 0.165),
    "filter": (0.20, 0.63),
    "lead": (-0.14, 0.16),
    "blend": (0.0, 1.0),
    "feed": (0.0, 0.65),
}
DEFAULT = [3.125, 0.51, 0.022, 0.094, 0.25, 0.06, 1.18, 1.23, 0.125, 0.34, 0.0, 0.1, 0.1]


def episodes(r, kind, count):
    out = []
    for i in range(count):
        speed, yaw = {
            "normal": [(0.3, 0), (0, 1), (0.26, 1), (0.15, 0), (0.35, 0), (0.18, 1)],
            "fast": [(1, 0), (0.88, 0), (0.65, 0), (1, 0)],
            "sprint": [(1, 0)],
        }[kind][i % {"normal": 6, "fast": 4, "sprint": 1}[kind]]
        a = r.uniform(-np.pi, np.pi)
        move = tuple(speed * np.array([np.cos(a), np.sin(a)]))
        yaw *= r.choice([-1, 1])
        out.append(
            [
                Command(j * 0.02, move if j >= 16 else (0.0, 0.0), yaw if j >= 16 else 0.0)
                for j in range(77)
            ]
        )
    return out


def init():
    global plant
    plant = Plant()


def evaluate(job):
    p, commands = job
    scores = []
    for cmds in commands:
        plant.reset(p)
        data = plant.w.data
        trace = []
        for i, c in enumerate(cmds):
            plant.act(c)
            if i >= 33:
                v = data.xmat[1].reshape(3, 3)[:2, :2].T @ data.qvel[:2]
                trace.append([*v, data.qvel[5], np.hypot(*data.qvel[3:5]), data.qpos[2]])
        tr = np.array(trace)
        e = tr[:, :3] - [*c.move, c.yaw]
        norm = np.abs(e) / [0.10, 0.10, 0.245]
        loss = (
            norm.mean()
            + np.abs(e.mean(axis=0) / [0.045, 0.045, 0.13]).mean()
            + 0.17 * np.max(norm, axis=0).mean()
        )
        loss += 0.38 * np.mean(tr[:, 3]) + 50 * max(0.061 - min(tr[:, 4]), 0) + plant.summary[0] * 0.002
        loss += max(plant.summary[1] - 0.004, 0) * 1000
        scores.append(loss)
    return float(np.mean(scores))


def optimize(args, bounds, mean, fn, make, initializer):
    name = args.name
    path = Path("runs/mobility/search") / name
    path.mkdir(parents=True, exist_ok=True)
    low, high = np.array(list(bounds.values())).T
    rng = np.random.default_rng(args.seed)
    mean = (np.array(mean) - low) / (high - low)
    sigma = np.full(len(mean), 0.215)
    start = 0
    checkpoint = path / "state.json"
    if checkpoint.exists():
        data = json.loads(checkpoint.read_text())
        mean = np.asarray(data["mean"])
        sigma = np.asarray(data["sigma"])
        rng.bit_generator.state = data["rng"]
        start = data["next"]
    compile_backend()
    best = None if start == 0 else data["best"]
    fixed = make(np.random.default_rng(args.seed + 313), args.trials * 2)
    with get_context("fork").Pool(args.workers, initializer) as pool:
        for i in range(start, args.generations):
            t = time.monotonic()
            batch = make(rng, args.trials)
            raw = np.clip(rng.normal(mean, sigma, size=(args.population, len(mean))), 0, 1)
            raw[0] = mean
            candidates = [dict(zip(bounds, row)) for row in low + raw * (high - low)]
            costs = np.array(pool.map(fn, [(p, batch) for p in candidates], 1))
            elite = np.argsort(costs)[: max(3, len(raw) // 4)]
            mean = 0.2 * mean + 0.8 * raw[elite].mean(axis=0)
            sigma = np.maximum(0.022, 0.45 * sigma + 0.55 * raw[elite].std(axis=0))
            top = candidates[elite[0]]
            avg = dict(zip(bounds, low + mean * (high - low)))
            ranks = pool.map(fn, [(top, fixed), (avg, fixed)])
            item = [min(ranks), [top, avg][np.argmin(ranks)]]
            if best is None or item[0] < best[0]:
                best = item
                save(path / "best.json", best[1])
            data = dict(
                next=i + 1,
                best=best,
                rng=rng.bit_generator.state,
                mean=mean.tolist(),
                sigma=sigma.tolist(),
                args=vars(args),
                elapsed=time.monotonic() - t,
                round=item,
                train=costs.tolist(),
                params=candidates,
            )
            save(path / f"{i:03}.json", data)
            save(checkpoint, data)
            if i >= args.patience:
                previous = json.loads((path / f"{i-args.patience:03}.json").read_text())
                if previous["best"][0] - best[0] <= max(1.0e-5, 0.001 * abs(best[0])):
                    print("Plateau after", i + 1, "generations", flush=True)
                    break
            print(
                name,
                i,
                "train",
                round(costs.min(), 4),
                "fixed",
                np.round(ranks, 3),
                "best",
                round(best[0], 4),
                "elapsed",
                round(data["elapsed"], 2),
                flush=True,
            )


def options():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--kind", default="normal")
    p.add_argument("--seed", type=int, default=1100899)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--generations", type=int, default=15)
    p.add_argument("--population", type=int, default=20)
    p.add_argument("--trials", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    args = options()
    optimize(args, BOUNDS, DEFAULT, evaluate, lambda r, n: episodes(r, args.kind, n), init)
