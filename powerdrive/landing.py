"""Separate wall impacts from failures in free space, with no change to scoring."""

from multiprocessing import get_context
import argparse
import numpy as np
from .combine import selected
from .plant import backend
from .recovery import measure

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profiles", nargs="+")
    parser.add_argument("--count", type=int, default=360)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for name in a.profiles:
            p = selected(name)
            rows = np.array(
                pool.starmap(measure, [(p, "run_landing", i + 67100, True) for i in range(a.count)], 2)
            )
            for hit in (False, True):
                for clean in (False, True):
                    r = rows[(rows[:, 0] == hit) & (rows[:, 1] == clean)]
                    if len(r):
                        print(name, hit, clean, len(r), *np.round(r[:, 2:].mean(axis=0), 3), flush=True)
