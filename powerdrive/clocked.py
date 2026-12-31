"""Can whole gait cycles at the control rate facilitate a jump from any stride?"""

import argparse
import numpy as np
from multiprocessing import get_context
from .combine import selected
from .plant import backend
from .takeoffs import analyze


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("profiles", nargs="+")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--count", type=int, default=120)
    args = cli.parse_args()
    backend()
    with get_context("fork").Pool(args.workers) as pool:
        for name in args.profiles:
            p = selected(name)
            for cycle in (None, 12, 10, 14, 11):
                n = 1 if cycle is None else 6
                for j in range(n):
                    cfg = (
                        p
                        if cycle is None
                        else dict(p, race=dict(p["race"], freq=50 / cycle, start_phase=j / (n * cycle)))
                    )
                    inputs = [
                        (cfg, ("running", "run_landing")[i % 2], 40640 + i // 2)
                        for i in range(args.count)
                    ]
                    r = np.array(pool.map(analyze, inputs, 1))
                    fly = r[:, 3] >= 60
                    near = abs(r[:, 6] - 2) < 0.2
                    print(
                        name,
                        cycle,
                        j,
                        int(fly.sum()),
                        int(near.sum()),
                        int((near & fly).sum()),
                        np.round(r[:, 6].mean(), 3),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
