"""Identify the vertical response of each support group from paired physical runs."""

from multiprocessing import get_context
from pathlib import Path
import json
import time
import numpy as np
from .plant import Plant, compile_backend
from .pilot import settings
from .search import options
from .check import sustained
from workbench.design import save
from workbench.driver import Command


def basis(g):
    # Common change of pitch for the two pairs, and an independent
    # double-frequency correction for the fore/aft support.
    speed = np.linalg.norm(g.velocity[:2])
    weight = np.clip((speed - 0.57) / 0.14, 0.0, 1.0)
    if not weight:
        return None
    near = g.spare
    axis = g.velocity[:2] / speed
    fore = g.radial @ axis
    index = (np.arange(5) - near) % 5
    angle = 2 * np.pi * g.phase
    phase = angle + np.pi * (index % 2)
    pulse = np.cos(phase[:, None] * np.arange(1, 7))
    lag = np.sin(phase[:, None] * np.arange(1, 7))
    pair = np.column_stack([pulse, lag])
    shape = np.column_stack([pair, fore[:, None] * pair, np.zeros((5, 14))])
    shape[near] = 0.0
    x = 2 * angle * np.arange(1, 4)
    shape[near, -14:] = np.outer([1.0, fore[near]], np.r_[1.0, np.cos(x), np.sin(x)]).ravel()
    return weight * shape


def apply(g, p, sign, target):
    x = basis(g)
    if x is not None:
        target[1::3] += sign * np.clip(x @ p, -0.032, 0.032)


def init():
    global plant, base
    plant = Plant()
    base = settings("drive6")


def collect(job):
    seed, coef = job
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    u = np.array([np.cos(angle), np.sin(angle)])
    speed = rng.choice([1.0, 1.0, rng.uniform(0.627, 0.98)])
    move = tuple(speed * u)
    prev = tuple(rng.choice([0.0, 0.0, 0.3]) * u)
    plant.reset(dict(base, heave=coef), pose=plant.w.neutral + rng.uniform(-0.018, 0.018, 15))
    begin = int(rng.integers(15, 33))
    trace = []
    for i in range(-begin, 66):
        plant.act(Command(0.02 * (i + begin), prev if i < 0 else move))
        if i >= 24:
            z = plant.summary
            v = z[2:62].reshape(-1, 3)
            error = v[:, :2] @ u - speed
            trace.append(np.column_stack((error, v[:, 2], z[63::3], z[64::3])))
    z = np.vstack(trace)
    e, yaw, air, clear = z.T
    good = (air == 0) & (abs(yaw) < 0.35) & (abs(e) < 0.2)
    loss = air.mean() * 4.8 + np.maximum(clear, 0.0).mean() * 3300.0 + np.max(clear) * 150.0
    loss += abs(e.mean()) * 10.0 + np.mean(abs(yaw)) * 2.75 + np.std(e) * 3.2
    loss += (
        1.5 * (1 - good.mean())
        - 0.002 * min(550, sustained(good))
        + max(0.0, plant.summary[1] - 0.004) * 500.0
    )
    # Average by step phase over three periods, subsample at 4 ms.
    a = z.reshape(3, 70, 4, 4).mean(axis=(0, 2))
    target = np.column_stack([a[:, 0] * 8, a[:, 1] * 2.8, a[:, 2] * 1.7, np.maximum(a[:, 3], 0) * 3200])
    return float(loss), target.flatten(), float(air.mean()), float(abs(yaw).mean()), float(e.mean())


def update(rows, basis, scale):
    # Central differences estimate the Jacobian of the phase-averaged
    # errors with respect to the harmonic hip offsets.
    obs = np.stack([r[1] for r in rows]).reshape(-1, 2, len(rows[0][1]))
    delta = (obs[:, 0] - obs[:, 1]) / (2.0 * scale)
    kernel = np.linalg.lstsq(basis, delta, rcond=1.0e-6)[0]
    y = obs.mean(axis=(0, 1))
    x = kernel.T
    change = np.linalg.solve(x.T @ x + np.eye(len(kernel)) * 1.0e5, -x.T @ y)
    return change * min(1.0, 0.006 / max(np.linalg.norm(change), 1.0e-9))


def train(args):
    path = Path("runs/mobility/search") / args.name
    path.mkdir(parents=True, exist_ok=True)
    compile_backend()
    weights = np.zeros(38)
    stale = 0
    with get_context("fork").Pool(args.workers, init) as pool:
        for i in range(args.generations):
            file = path / f"{i:03}.json"
            if file.exists():
                row = json.loads(file.read_text())
                weights = np.array(row["coef"])
                stale = row["stale"]
                continue
            start = time.monotonic()
            rng = np.random.default_rng(args.seed + i)
            n = args.trials
            seeds = rng.integers(100000, 2000000, size=n)
            perturb = rng.normal(size=(n, len(weights)))
            perturb /= np.linalg.norm(perturb, axis=1, keepdims=True)
            scale = 0.003
            samples = pool.map(
                collect,
                [(s, weights + sign * scale * u) for s, u in zip(seeds, perturb) for sign in (1, -1)],
                2,
            )
            step = update(samples, perturb, scale)
            results = []
            for gain in (0.0, 0.48, 1.0, 1.8):
                rows = pool.map(collect, [(s, weights + gain * step) for s in seeds], 2)
                results.append(np.mean([[r[0], *r[2:]] for r in rows], axis=0).tolist())
            gain = (0.0, 0.48, 1.0, 1.8)[np.argmin(np.asarray(results)[:, 0])]
            weights += gain * step
            stale = 0 if gain else stale + 1
            save(path / "best.json", weights.tolist())
            row = dict(
                coef=weights.tolist(),
                args=vars(args),
                stale=stale,
                results=results,
                gain=gain,
                seconds=time.monotonic() - start,
            )
            save(file, row)
            print(i, gain, np.round(results, 5).tolist(), round(row["seconds"], 1), flush=True)
            if stale >= args.patience:
                break


if __name__ == "__main__":
    train(options())
