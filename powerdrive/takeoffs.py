"""Which part of the stride is responsible for interrupted running launches?"""

import argparse
import numpy as np
from multiprocessing import get_context
from .model import profile
from .plant import backend, episode
from .learn import first


def analyze(job):
    p, key, i = job
    trace = []
    t = None
    for _, cmd, sim in episode(p, key, i):
        if cmd.jump:
            t = len(trace) * 20
            phase = sim.d.gait.phase
            switches = sum(sim.d.samples["switches"]["value"])
        trace.append(sim.trace.copy())
        if t and len(trace) * 20 >= t + 180:
            break
    r = np.vstack(trace)
    ground = r[:, 6] == 0
    k = t + first(ground[t - 1 : -1] & ~ground[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(ground[k:], len(r) - k)
    return (
        phase,
        switches,
        k - t,
        z - k,
        ground[t - 1],
        r[t - 1, 14],
        np.mean(r[t - 100 : t, 2:4] @ np.asarray(cmd.move)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("profiles", nargs="+")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--count", type=int, default=480)
    a = cli.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for name in a.profiles:
            p = profile(name)
            r = np.array(pool.map(analyze, [(p, "running", i + 63000) for i in range(a.count)], 1))
            b = r[:, 3] < 60
            print(
                name,
                int(b.sum()),
                "failures,",
                int(sum(r[:, 6] < 1.8)),
                "slow,",
                int(sum(b | (r[:, 6] < 1.8))),
                "either",
            )
            bins = np.arange(0, 101, 5)
            print("departure bins", np.histogram(r[b, 2], bins)[0], np.histogram(r[~b, 2], bins)[0])
            for i in range(10):
                m = np.floor(r[:, 0] * 10) == i
                if m.any():
                    print(
                        i,
                        int(m.sum()),
                        [
                            round(k, 3)
                            for k in [b[m].mean(), r[m, 4].mean(), r[m, 5].mean(), r[m, 6].mean()]
                        ],
                    )
