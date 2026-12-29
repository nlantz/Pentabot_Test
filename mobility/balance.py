"""Estimate a rotation-equivariant periodic feedforward correction from simulated gyro errors."""

import argparse
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from .pilot import settings
from .plant import Plant, compile_backend
from workbench.driver import Command
from workbench.design import save


def init():
    global plant
    plant = Plant()


def motion(job):
    p, vel = job
    plant.reset(p)
    trace = []
    for j in range(82):
        plant.act(Command(0.02 * j, tuple(vel[:2]), vel[2]) if j >= 15 else Command(0.02 * j))
        if j >= 32:
            v = plant.summary[2:62].reshape(20, 3).copy()
            trace.append(v[::2] - vel)
    return np.vstack(trace)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("base")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--iterations", type=int, default=6)
    args = cli.parse_args()
    base = settings(args.base)
    path = Path("runs/mobility/search") / args.name
    path.mkdir(parents=True, exist_ok=True)
    import json, time

    fixed = [(0.3, 0, 0), (0, 0.3, 0), (-0.21, -0.21, 0), (0, 0, 1), (0.25, 0, 1), (-0.15, 0.1, -1)]
    compile_backend()
    with get_context("fork").Pool(args.workers, init) as pool:
        z = np.zeros(10)
        for i in range(args.iterations):
            checkpoint = path / f"{i:03}.json"
            if checkpoint.exists():
                z = np.array(json.loads(checkpoint.read_text())["balance"])
                continue
            start = time.monotonic()

            def batch(xs):
                jobs = [(dict(base, balance=x.tolist()), vel) for x in xs for vel in fixed]
                return np.array(pool.map(motion, jobs, 1)).reshape(len(xs), len(fixed), -1, 3)

            eps = 0.00065
            reference = batch([z, *list(z + np.eye(len(z)) * eps), *list(z - np.eye(len(z)) * eps)])
            errors = reference / [0.16, 0.16, 0.32]
            weight = np.sqrt(1 + np.minimum(np.abs(errors[0]), 2.0) ** 3 * 4)
            grad = weight * (errors[1:11] - errors[11:]) / (2 * eps)
            a = grad.reshape(10, -1)
            delta = np.linalg.solve(a @ a.T + np.eye(10) * 2e5, -a @ (errors[0] * weight).ravel())
            options = [z + delta * k for k in (0.3, 0.7, 1.0, 1.4)]
            choices = np.concatenate([reference[:1], batch(options)])
            rel = abs(choices / [0.16, 0.16, 0.33])
            cost = (
                (rel**2).mean(axis=(1, 2, 3))
                + 0.8 * (rel.max(axis=(2, 3)) ** 2).mean(axis=1)
                + 3 * (rel > 1).mean(axis=(1, 2, 3))
            )
            idx = np.argmin(cost)
            z = [z, *options][idx]
            save(path / "best.json", dict(base, balance=z.tolist()))
            save(
                checkpoint,
                dict(balance=z.tolist(), cost=cost.tolist(), seconds=time.monotonic() - start),
            )
            print(i, np.round(cost, 3), np.round(abs(choices[idx, :, :, 2]).max(axis=1), 3), flush=True)
            if not idx:
                break


if __name__ == "__main__":
    main()
