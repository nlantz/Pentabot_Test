"""Check whether differently phased starts help the sprint enter a jump."""

from multiprocessing import get_context
import argparse
import numpy as np
from .learn import sample
from .plant import backend
from .combine import selected


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--count", type=int, default=240)
    cli.add_argument("--workers", type=int, default=2)
    a = cli.parse_args()
    p = selected(a.name)
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for phase in (2 / 60, 0, 0.012, 0.022, 0.028, 0.038, 0.043, 0.049, 0.055, 0.066, 0.077, 0.089):
            q = dict(p, race=dict(p["race"], start_phase=phase))
            tasks = [
                (q, ("running", "run_landing")[i % 2], 55310 + i // 2, "couple") for i in range(a.count)
            ]
            x = np.array(pool.map(sample, tasks, 1))
            print(
                round(phase, 5),
                int(sum(x[:, 1])),
                len(x),
                *x[:, [13, 14, 11, 8, 2, 3, 4]].mean(axis=0).round(4),
                flush=True
            )
