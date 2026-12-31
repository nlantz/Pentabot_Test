"""Independent causes of failure per delayed command in train-only trials."""

import argparse
import numpy as np
from multiprocessing import get_context
from .combine import selected
from .plant import backend, episode
from .learn import first, wall_stats


def measure(job):
    p, key, i, *observer = job
    trace = []
    pushes = []
    presses = []
    for _, c, sim in episode(p, key, i):
        if c.jump:
            presses.append(len(trace) * 20)
            if len(presses) == 2 and observer and sim.d.pushed == c.t:
                observer[0](sim.d)
            if len(presses) == 1:
                before = np.vstack(trace)
                sensed = sum(sim.d.samples["switches"]["value"])
                phase = sim.d.gait.phase
                face = max(sim.d.gait.radial @ c.move) / np.linalg.norm(c.move)
        if len(presses) > 1 and len(trace) * 20 >= presses[-1] + 840:
            break
        trace.append(sim.trace.copy())
        pushes.append(sim.d.active == "wall")
    r = np.vstack(trace)
    t, t2 = presses
    floor = r[:, 6] == 0
    k = t + first(floor[t - 1 : -1] & ~floor[t:] & (r[t:, 7] > 0), len(r) - t - 1)
    z = k + first(floor[k:], len(r) - k)
    score, good, impulse, work, velocity = wall_stats(r, floor, pushes)
    f = r[t2:, 24:28].sum(axis=1)
    spans = np.flatnonzero(
        np.diff(np.r_[False, (f > 0) & ~floor[t2:] & np.repeat(pushes, 20)[t2:], False])
    ).reshape(-1, 2)
    length = max((b - a for a, b in spans), default=0)
    event = first(f > 0, len(f) - 1)
    bad = int(r[t2:, 18].any())
    code = (
        ("early" if k - t < 20 else "split" if k - t < 85 else "missed")
        if z - k < 60
        else (
            "ok"
            if good
            else (
                "no_edge"
                if not any(pushes)
                else (
                    "no_load"
                    if impulse == 0
                    else (
                        "short"
                        if length < 4
                        else (
                            "work"
                            if work < 0.02
                            else "out" if velocity < 0.12 else "body" if bad else "other"
                        )
                    )
                )
            )
        )
    )
    return code, np.array(
        [
            t2 - t,
            phase,
            face,
            sensed,
            before[-1, 14],
            before[-40:, 24:28].sum() / 1000,
            before[-1, 6],
            k - t,
            min(500, z - k),
            r[t2, 5],
            r[t2, 14],
            r[t2, 15],
            event,
            length,
            impulse,
            work,
            velocity,
            bad,
        ]
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("profiles", nargs="+")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--count", type=int, default=620)
    args = cli.parse_args()
    backend()
    with get_context("fork").Pool(args.workers) as pool:
        for name in args.profiles:
            for key in ("wall", "inverted_wall"):
                data = pool.map(
                    measure, [(selected(name), key, i + 49870) for i in range(args.count)], 1
                )
                print(
                    name,
                    key,
                    "delay phase face switches dz contact air k duration z vz gyro touch length impulse work out body",
                )
                for c in sorted(set(k for k, r in data)):
                    a = np.array([r for k, r in data if k == c])
                    print(c, len(a), *np.round(a.mean(0), 3), flush=True)


if __name__ == "__main__":
    main()
