"""Explain where contact maneuvers fail. This is a training diagnostic only."""

import argparse
from collections import Counter
from pathlib import Path
from multiprocessing import get_context
import numpy as np

from .benchmark import SPEC
from .plant import Plant, compile_backend
from .pilot import settings
from .suite import seed_for, plan
from workbench.driver import Command
from workbench.design import save


def init():
    global plant
    plant = Plant()


def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def trace(job):
    p, key, index = job
    seed = seed_for("train", key, index)
    scene, spawn, stages = plan(SPEC, key, seed)
    plant.reset(
        p,
        pose=plant.w.neutral + np.random.default_rng(seed + 7000000).uniform(-0.018, 0.018, 15),
        **spawn,
    )
    trace = []
    tick = 0
    openings = []
    for stage, n, fields in stages:
        for i in range(n):
            c = dict(fields)
            if i:
                c.update(jump=False, cancel=False)
            plant.act(Command(0.02 * tick, **c))
            d = plant.driver
            if i == 0 and stage == "jump":
                openings.append((tick * 20, d.active))
            if stage == "landing" and i > 27:
                break
            trace.append((plant.summary[62:].copy().reshape(-1, 3), plant.walls.copy(), d.active))
            tick += 1
    z = np.vstack([r[0] for r in trace])
    force, slip, work = np.vstack([r[1] for r in trace]).transpose(2, 0, 1)
    active = np.repeat([r[2] for r in trace], 20)
    events = []
    for start, mode in openings:
        end = min(start + 660, len(z))
        records = []
        for a, b in intervals(z[:, 1] > 0):
            if a < start or a >= end or z[a, 2] <= 0:
                continue
            hit = (force[a:b] > 0).any(axis=1)
            paired = (force[a:b, 0::2] > 0).any(axis=1) & (force[a:b, 1::2] > 0).any(axis=1)
            loaded = hit & (active[a:b] == "wall")
            j, k = max(intervals(loaded), key=lambda pair: pair[1] - pair[0], default=(0, 0))
            records.append(
                dict(
                    delay=int(a - start),
                    air=int(b - a),
                    rise=float(z[a:b, 0].max() - z[a - 1, 0]),
                    touched=int(hit.sum()),
                    two=int(paired.sum()),
                    powered=int(k - j),
                    impulse=float(force[a + j : a + k].sum() * 0.001),
                    work=float(work[a + j : a + k].sum()),
                )
            )
        rows = records[:1]
        best = max(records, key=lambda r: r["air"], default=None)
        first = rows[0] if rows else None
        events.append(
            dict(
                mode=mode,
                start=start,
                first=first,
                best=best,
                flight=int(np.sum(active[start:end] == "flight")),
                push=int(np.sum(active[start:end] == "wall")),
            )
        )
    return dict(index=index, events=events)


def explain(items):
    rows = [r for x in items for r in x["events"]]
    print(
        len(rows),
        "requests",
        Counter(r["mode"] for r in rows),
        "flight ticks",
        sum(bool(r["flight"]) for r in rows),
        "pushes",
        sum(bool(r["push"]) for r in rows),
    )
    for k in ("first", "best"):
        events = [
            r[k] or dict(delay=-1, air=0, rise=0.0, touched=0, two=0, powered=0, impulse=0.0, work=0.0)
            for r in rows
        ]
        if not events:
            continue
        print(
            k,
            "mean ms / mm",
            np.round(
                [np.mean([r["air"] for r in events]), np.mean([r["rise"] for r in events]) * 1000], 3
            ),
            "duration, rise, contact, power, impulse, work",
            [
                sum(r[x] >= v for r in events)
                for x, v in (
                    ("air", 60),
                    ("rise", 0.01),
                    ("touched", 1),
                    ("powered", 4),
                    ("impulse", 0.2),
                    ("work", 0.02),
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--cases", nargs="+", default=["wall", "running", "inverted_jump", "session"])
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--start", type=int, default=5712)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    compile_backend()
    with get_context("fork").Pool(args.workers, init) as pool:
        for name in args.names:
            folder = Path("runs/mobility/contact") / name
            folder.mkdir(parents=True, exist_ok=True)
            for key in args.cases:
                count = args.count
                jobs = [(settings(name), key, i) for i in range(args.start, args.start + count)]
                items = pool.map(trace, jobs, 1)
                save(folder / f"{key}-{args.start}.json", items)
                print(name, key, flush=True)
                explain(items)
