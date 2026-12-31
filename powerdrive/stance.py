"""Test changes in neutral stance over the full walking approach."""

import argparse
import numpy as np
from multiprocessing import get_context
from .model import profile
from .plant import backend
from .wallstudy import measure
from .learn import sample


def job(data):
    p, key, i = data
    if key == "wall":
        group, r = measure((p, key, i))
        return [group == "ok", group in ("early", "split", "missed"), r[5], r[14]]
    v = sample((p, key, i))
    return [v[1], v[4] < 60, v[2], v[8]]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("profile")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--count", type=int, default=200)
    args = a.parse_args()
    p = profile(args.profile)
    backend()
    with get_context("fork").Pool(args.workers) as pool:
        for width, height in [
            (0, 0),
            (-0.009, 0.0),
            (-0.017, 0.006),
            (-0.022, 0.013),
            (0.009, 0.006),
            (0, 0.018),
            (-0.013, 0.023),
        ]:
            q = dict(p, stance=dict(radius=width, height=height))
            for key in ("wall", "walking_jump"):
                results = pool.map(job, [(q, key, i + 24590) for i in range(args.count)], 1)
                print(width, height, key, *np.round(np.mean(results, axis=0), 4), flush=True)
