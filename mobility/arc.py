"""Identify remaining yaw ripple during combined motion, separately for both turn signs."""

from .balance import init, motion
from .plant import compile_backend
from .pilot import settings
from workbench.design import save
from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import numpy as np
import time


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("base")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--iterations", type=int, default=4)
    cli.add_argument("--angles", type=int, default=10)
    cli.add_argument("--order", type=int, default=8)
    args = cli.parse_args()
    base = settings(args.base)
    path = Path("runs/mobility/search") / args.name
    path.mkdir(parents=True, exist_ok=True)
    size = args.order * 2
    coef = np.zeros((2, size))
    compile_backend()
    with get_context("fork").Pool(args.workers, init) as pool:
        for sign in [1, -1]:
            index = int(sign < 0)
            rng = np.random.default_rng(1136797 + sign)
            fixed = []
            for j in range(args.angles):
                a = rng.uniform(-np.pi, np.pi)
                v = rng.uniform(0.21, 0.365)
                fixed.append((v * np.cos(a), v * np.sin(a), sign))
            for i in range(args.iterations):
                checkpoint = path / f"{index}-{i:03}.json"
                if checkpoint.exists():
                    item = json.loads(checkpoint.read_text())
                    coef = np.asarray(item["arc_balance"])
                    if not item["selected"]:
                        break
                    continue
                start = time.monotonic()

                def batch(xs):
                    jobs = []
                    for x in xs:
                        code = coef.copy()
                        code[index] = x
                        p = dict(base, arc_balance=code.tolist())
                        jobs.extend((p, vel) for vel in fixed)
                    return np.array(pool.map(motion, jobs, 2)).reshape(len(xs), len(fixed), -1, 3)

                eps = 0.00055
                z = coef[index].copy()
                reference = batch([z, *list(z + np.eye(size) * eps), *list(z - np.eye(size) * eps)])
                errors = reference / [0.16, 0.16, 0.32]
                weight = np.sqrt(1 + np.minimum(np.abs(errors[0]), 2.0) ** 4 * 10)
                grad = weight * (errors[1 : size + 1] - errors[size + 1 :]) / (2 * eps)
                a = grad.reshape(size, -1)
                delta = np.linalg.solve(a @ a.T + np.eye(size) * 5e5, -a @ (errors[0] * weight).ravel())
                options = [z + delta * k for k in (0.25, 0.55, 0.90, 1.25)]
                choices = np.concatenate([reference[:1], batch(options)])
                rel = abs(choices / [0.16, 0.16, 0.33])
                cost = (
                    (rel**2).mean(axis=(1, 2, 3))
                    + 0.9 * (rel.max(axis=(2, 3)) ** 2).mean(axis=1)
                    + 8 * (rel > 1).mean(axis=(1, 2, 3))
                )
                idx = int(np.argmin(cost))
                coef[index] = [z, *options][idx]
                save(path / "best.json", dict(base, arc_balance=coef.tolist()))
                save(
                    checkpoint,
                    dict(
                        arc_balance=coef.tolist(),
                        cost=cost.tolist(),
                        seconds=time.monotonic() - start,
                        selected=idx,
                    ),
                )
                print(
                    sign,
                    i,
                    np.round(cost, 3),
                    np.round(abs(choices[idx, :, :, 2]).max(axis=1), 3),
                    flush=True,
                )
                if not idx:
                    break


if __name__ == "__main__":
    main()
