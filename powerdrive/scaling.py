"""Test incremental changes to ground speed on common randomized approaches."""

import argparse
from multiprocessing import get_context
import numpy as np
from .combine import selected
from .plant import backend
from .learn import sample


def adjust(p, step):
    return dict(p, race=dict(p["race"], gain=p["race"]["gain"] * (1 + step * 0.01)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--steps", nargs="+", type=int, default=[0, 2, 4, 6, 8])
    cli.add_argument("--count", type=int, default=260)
    cli.add_argument("--workers", type=int, default=3)
    a = cli.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for name in a.names:
            for step in a.steps:
                p = adjust(selected(name), step)
                x = np.array(
                    pool.map(
                        sample,
                        [
                            (p, ("running", "run_landing")[i % 2], 87516 + i // 2, "ready")
                            for i in range(a.count)
                        ],
                        1,
                    )
                )
                flight = (x[:, 4] >= 60) & (x[:, 2] >= 0.01)
                ok = flight & (x[:, 13] >= 1.8)
                print(
                    name,
                    step,
                    len(x),
                    int(ok.sum()),
                    int(x[:, 1].sum()),
                    int(flight.sum()),
                    *x[:, [13, 9, 10, 11, 14]].mean(0).round(4),
                    flush=True
                )
