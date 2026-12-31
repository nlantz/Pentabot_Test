"""Test a distinct braking gain during unloading on paired training starts."""

import argparse
import numpy as np
from multiprocessing import get_context
from .model import profile
from .learn import sample
from .plant import backend


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--count", type=int, default=100)
    cli.add_argument("--workers", type=int, default=3)
    a = cli.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for key, slot in [
            ("inverted_wall", "inverted_mobile"),
            ("wall", "mobile"),
            ("running", "running"),
        ]:
            for v, kp, kd in [
                (0, 0, 0),
                (4, 25, 0.85),
                (6, 24, 1.26),
                (6, 55, 1.65),
                (8, 35, 2.1),
                (5, 14, 1.88),
                (5, 13, 0.63),
                (6, 30, 1.12),
            ]:
                p = profile("balanced")
                if v:
                    p[slot].update(brake=v, brake_kp=kp, brake_kd=kd)
                results = np.array(
                    pool.map(sample, [(p, key, i + 24750, "takeoff") for i in range(a.count)], 1)
                )
                print(
                    key,
                    v,
                    kp,
                    kd,
                    results[:, 1].sum(),
                    np.round(results[:, [2, 4, 5, 6, 7, 9, 10, 11, 12]].mean(0), 4),
                    flush=True,
                )


if __name__ == "__main__":
    main()
