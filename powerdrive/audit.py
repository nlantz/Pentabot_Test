"""Measure independent failure modes in the train-only wall screens."""

import argparse
from multiprocessing import get_context
import numpy as np
from .plant import episode, backend
from .learn import first, wall_stats
from .model import profile


def analyze(args):
    p, key, i = args
    samples = []
    pushes = []
    presses = []
    maneuvers = []
    for stage, c, sim in episode(p, key, i):
        if c.jump:
            presses.append(20 * len(samples))
        samples.append(sim.trace.copy())
        pushes.append(sim.d.active == "wall")
        maneuvers.append(sim.d.active)
    t, t2 = presses
    r = np.vstack(samples)
    floor = r[:, 6] == 0
    k = t + first(floor[t - 1 : -1] & ~floor[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(floor[k:], len(r) - k)
    s, good, impulse, work, out = wall_stats(r, floor, pushes)
    contact = np.max(r[t:t2, 24:28]) > 0
    tilt = np.rad2deg(np.arccos(r[t : t2 + 220, 9].min()))
    trial = dict(
        launched="launch" in maneuvers,
        air=z - k >= 60,
        short=z - k < 10,
        early=k < t + 20,
        preload=contact,
        pressed=any(pushes),
        loaded=impulse > 0,
        force=impulse >= 0.2,
        work=work >= 0.02,
        out=out >= 0.12,
        landed=good,
        excess=r[:, 1].max() > 0.006,
        success=good and z - k >= 60 and r[:, 1].max() <= 0.006,
    )
    return t2 - t, tilt, trial


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--key", default="wall")
    cli.add_argument("--count", type=int, default=100)
    cli.add_argument("--workers", type=int, default=3)
    a = cli.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for name in a.names:
            data = pool.map(analyze, [(profile(name), a.key, 5000 + i) for i in range(a.count)], 1)
            for begin, end in [(0, 300), (0, 190), (190, 250), (250, 300)]:
                rows = [r for k, _, r in data if begin <= k < end]
                if rows:
                    print(
                        name,
                        begin,
                        end,
                        len(rows),
                        {k: int(sum(r[k] for r in rows)) for k in rows[0]},
                        flush=True,
                    )
