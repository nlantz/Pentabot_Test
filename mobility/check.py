"""Independent training screen for regressions and physical causes. Never opens final."""

import argparse
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from .plant import Plant, compile_backend
from .pilot import settings
from .suite import plan, seed_for
from .benchmark import SPEC
from workbench.driver import Command
from workbench.design import save


def init():
    global plant
    plant = Plant()


def series(p, key, i):
    seed = seed_for("train", key, i)
    scene, spawn, stages = plan(SPEC, key, seed)
    assert scene == "empty"
    plant.reset(
        p,
        pose=plant.w.neutral + np.random.default_rng(seed + 7000000).uniform(-0.018, 0.018, 15),
        **spawn,
    )
    time = 0
    values = []
    for name, n, cmd in stages:
        tr = []
        for j in range(n):
            c = dict(cmd)
            if j:
                c.update(jump=False, cancel=False)
            plant.act(Command(time * 0.02, **c))
            time += 1
            tr.append(
                np.column_stack((plant.summary[2:62].reshape(-1, 3), plant.summary[62:].reshape(-1, 3)))
            )
        values.append((name, c, np.vstack(tr)))
    return values


def sustained(mask):
    return int(np.diff(np.flatnonzero(np.r_[True, ~mask, True])).max() - 1)


def measure(job):
    p, key, i = job
    segments = series(p, key, i)
    rows = []
    for name, c, tr in segments[1:]:
        v = np.asarray(c["move"])
        speed = float(np.linalg.norm(v))
        a = v / speed if speed else np.array([1.0, 0.0])
        forward = tr[:, :2] @ a
        lat = tr[:, :2] @ (-a[1], a[0])
        yaw = tr[:, 2] - c["yaw"]
        hold = (np.abs(forward - speed) <= 0.20) & (np.abs(lat) <= 0.18)
        heading = np.abs(yaw) <= 0.35
        support = tr[:, 4] == 0
        late = tr[500:]
        onset = np.flatnonzero(forward >= 0.3 * speed if speed else abs(yaw) < 0.6)
        rows.append(
            dict(
                sustain=sustained(hold & heading & support),
                heading=sustained(heading),
                support=sustained(support),
                speed=sustained(hold),
                mean=np.mean(forward[500:]),
                target=speed,
                side=np.mean(np.abs(lat[500:])),
                spin=np.mean(np.abs(yaw[500:])),
                peak=np.max(np.abs(yaw[500:])),
                response=int(onset[0]) if len(onset) else 9999,
                air=int(sum(~support)),
            )
        )
    return dict(
        case=key,
        index=i,
        segments=rows,
        watts=float(plant.summary[0] / plant.w.data.time),
        depth=float(plant.summary[1]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--cases",
        nargs="+",
        default=[
            "turn",
            "walk0",
            "walk90",
            "inverted",
            "inverted_turn",
            "arc",
            "arc_turn",
            "turn_arc",
            "straight_arc",
            "analog",
            "run",
        ],
    )
    p.add_argument("--start", type=int, default=3381)
    args = p.parse_args()
    config = settings(args.name)
    compile_backend()
    path = Path("runs/mobility/screen") / args.name
    path.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(args.workers, init) as pool:
        for key in args.cases:
            jobs = [(config, key, j) for j in range(args.start, args.start + args.count)]
            results = pool.map(measure, jobs, 1)
            save(path / f"{key}-{args.start}.json", results)
            for index in range(len(results[0]["segments"])):
                group = [d["segments"][index] for d in results]
                print(
                    key,
                    index,
                    [
                        sum(d[x] >= 500 for d in group)
                        for x in ["sustain", "heading", "support", "speed"]
                    ],
                    np.round(
                        [
                            np.mean([d[x] for d in group])
                            for x in ["mean", "target", "side", "spin", "peak", "response", "air"]
                        ],
                        3,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
