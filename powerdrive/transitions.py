"""Analyze open-loop driver sessions, measuring departures from several kinds of motion."""

from multiprocessing import get_context
import argparse
import numpy as np
from .combine import selected
from .plant import backend, episode
from .learn import first
from mobility.check import sustained


def events(job):
    p, key, i = job
    starts = []
    sequence = []
    for name, c, s in episode(p, key, i):
        if c.jump:
            d = s.d
            kind = next(
                (
                    n
                    for n in ("inverse", "inverted_turning", "jump", "turning")
                    if getattr(d, "j", None) is p.get(n) and d.active == "launch"
                ),
                "other",
            )
            starts.append((len(sequence) * 20, kind, d.gait.phase, sum(d.samples["switches"]["value"])))
        sequence.append(s.trace.copy())
    result = []
    for t, kind, phase, switch in starts:
        r = np.vstack(sequence)[t - 1 : t + 920]
        floor = r[:, 6] == 0
        stable = (
            floor
            & (np.linalg.norm(r[:, 2:4], axis=1) < 0.20)
            & (abs(r[:, 4]) < 0.35)
            & (abs(r[:, 14]) < 0.25)
            & (r[:, 15] < 1)
        )
        k = 1 + first(floor[:-1] & ~floor[1:] & (r[1:, 7] > 0), len(r) - 2)
        z = k + first(floor[k:], len(r) - k)
        hold = sustained(stable[z:]) if z < len(r) else 0
        code = (
            "no_command"
            if kind == "other"
            else (
                "short"
                if z - k < 60
                else (
                    "bad"
                    if r[k:, 18].any()
                    else "long" if hold < 160 else "unstable" if not stable[-1] else "ok"
                )
            )
        )
        result.append(
            (
                kind,
                code,
                [
                    phase,
                    switch,
                    k - 1,
                    z - k,
                    hold,
                    r[0, 14],
                    r[0, 15],
                    np.linalg.norm(r[0, 2:4]),
                    r[:, 7].max(),
                ],
            )
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("profiles", nargs="+")
    cli.add_argument("--case", default="inverted_session")
    cli.add_argument("--count", type=int, default=120)
    cli.add_argument("--workers", type=int, default=2)
    a = cli.parse_args()
    backend()
    with get_context("fork").Pool(a.workers) as pool:
        for n in a.profiles:
            p = selected(n)
            outcomes = pool.map(events, [(p, a.case, i + 61930) for i in range(a.count)], 1)
            rows = [row for group in outcomes for row in group]
            for k, g in sorted(set((k, g) for k, g, _ in rows)):
                m = [r for kind, code, r in rows if (kind, code) == (k, g)]
                print(n, k, g, len(m), *np.round(np.mean(m, axis=0), 3), flush=True)
