"""Fit periodic mid-speed steering by damped finite differences on training inputs."""

import json
from pathlib import Path
import time
from multiprocessing import get_context
import numpy as np
from .search import options
from .plant import compile_backend
from .balance import motion, init
from .pilot import settings
from workbench.design import save


def configure(base, z):
    coeff = np.zeros(10)
    coeff[[0, 1, 2, 3, 6, 7, 8, 9]] = z
    return dict(base, middle=dict(base["middle"], balance=coeff.tolist()))


def train(args):
    base = settings(args.kind)
    path = Path("runs/mobility/search") / args.name
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    inputs = []
    for i in range(args.trials):
        a = rng.uniform(-np.pi, np.pi)
        speed = rng.uniform(0.4, 0.61)
        inputs.append((np.cos(a) * speed, np.sin(a) * speed, 0.0))
    compile_backend()
    z = np.asarray(base["middle"]["balance"])[[0, 1, 2, 3, 6, 7, 8, 9]]
    eps = 0.00048
    with get_context("fork").Pool(args.workers, init) as pool:

        def batch(xs):
            jobs = [(configure(base, x), v) for x in xs for v in inputs]
            return np.asarray(pool.map(motion, jobs, 1)).reshape(len(xs), len(inputs), -1, 3) / [
                0.16,
                0.16,
                0.32,
            ]

        for i in range(args.generations):
            checkpoint = path / f"{i:03}.json"
            if checkpoint.exists():
                d = json.loads(checkpoint.read_text())
                z = np.array(d["z"])
                eps = d["eps"]
                continue
            start = time.monotonic()
            basis = np.eye(len(z)) * eps
            series = batch([z, *list(z + basis), *list(z - basis)])
            target = series[0]
            weight = np.sqrt(1 + np.minimum(abs(target), 2) ** 3 * 3)
            jac = ((series[1:9] - series[9:]) * weight / (2 * eps)).reshape(len(z), -1)
            delta = np.linalg.solve(
                jac @ jac.T + np.eye(len(z)) * 1e6, -jac @ (target * weight).ravel()
            )
            choices = [z + f * delta for f in (0.3, 0.6, 1.0, 1.6, 2.3)]
            error = abs(np.concatenate((series[:1], batch(choices))))
            costs = (
                (error**2).mean(axis=(1, 2, 3))
                + 0.6 * (error.max(axis=(2, 3)) ** 2).mean(axis=1)
                + 4 * (error > 1).mean(axis=(1, 2, 3))
            )
            idx = np.argmin(costs)
            z = [z, *choices][idx]
            if not idx:
                eps *= 0.55
            save(path / "best.json", configure(base, z))
            save(
                checkpoint,
                dict(
                    z=z.tolist(),
                    eps=eps,
                    cost=costs.tolist(),
                    seconds=time.monotonic() - start,
                    args=vars(args),
                ),
            )
            print(i, np.round(costs, 4), round(eps, 6), flush=True)
            if eps < 0.000065:
                break


if __name__ == "__main__":
    train(options())
