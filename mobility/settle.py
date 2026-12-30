"""Test a brief, sensor-triggered deceleration during the requested launch."""

from multiprocessing import get_context
from pathlib import Path
import argparse
import time
import numpy as np
from .pilot import settings
from .plant import Plant, compile_backend
from .braking import features, execute
from .posture import infer
from .coast import make, trial
from workbench.design import save


def jump(d, age, sign):
    p = d.params["settle"]
    if age == 0:
        d.settling = 0
    if age == d.settling:
        scores = infer(features(d)[None, :], d.params["strategy"])[0]
        d.method = int(np.argmax(scores))
        if d.settling < p["ticks"] and scores[d.method] < p["threshold"]:
            d.settling += 1
            return d.gait.target((0.0, 0.0), 0.0, d.samples)
    return execute(d, age - d.settling, sign)


def init(name):
    from . import coast

    coast.plant = Plant()
    coast.base = settings(name)


def run(item):
    from .coast import base

    # Every experiment starts by applying the same random command history
    # from the initial pose, with no intervention before the press.
    return [
        trial(base if ticks == 0 else dict(base, settle=dict(threshold=t, ticks=ticks)), item)
        for t, ticks in CASES
    ]


CASES = [(0, 0)] + [(t, n) for t in (0.88, 1.14, 1.32) for n in (1, 2, 3)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--batches", type=int, default=16)
    args = cli.parse_args()
    compile_backend()
    folder = Path("runs/mobility/settle") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    import json

    rows = []
    with get_context("fork").Pool(args.workers, init, (args.name,)) as pool:
        for i in range(args.batches):
            f = folder / f"{i:03}.json"
            if not f.exists():
                start = time.monotonic()
                inputs = make(np.random.default_rng(1772000 + i), 36)
                cost = pool.map(run, inputs, 1)
                save(f, dict(cost=cost, seconds=time.monotonic() - start))
            rows.extend(json.loads(f.read_text())["cost"])
            z = np.array(rows)
            print(len(z), np.round(z.mean(axis=0), 4), np.sum(z < 0.3, axis=0), flush=True)
