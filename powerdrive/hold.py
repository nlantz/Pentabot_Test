"""Compare one or two 50 Hz loading intervals before a stationary jump."""

from multiprocessing import get_context
import argparse
import numpy as np
from .model import profile
from .plant import backend
from .learn import sample

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--count", type=int, default=320)
    cli.add_argument("--workers", type=int, default=2)
    a = cli.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for high in (False, True):
            for key, slot in (("inverted_jump", "inverse"), ("standing", "jump")):
                for steps in (0, 1, 2, 3):
                    p = profile(a.name)
                    p["high_default"] = high
                    p[("inverted_boost" if slot == "inverse" else "boost") if high else slot][
                        "hold_steps"
                    ] = steps
                    r = np.array(pool.map(sample, [(p, key, i + 54300) for i in range(a.count)], 1))
                    print(
                        key,
                        high,
                        steps,
                        int(sum(r[:, 1])),
                        int(sum(r[:, 3] >= 1.0)),
                        *r[:, [2, 3, 4, 9]].mean(0).round(4),
                        flush=True
                    )
