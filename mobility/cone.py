"""Independent necessary reach and momentum checks during real corner attempts."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from workbench.driver import Command
from workbench.metrics import Meter, holding
from .suite import plan, seed_for, G
from .benchmark import SPEC, build
from .sequence import intervals


def necessary(position, velocity, seconds, mu, gravity, rise):
    # All material cones are bounded by the largest coefficient.
    # Project the normals onto the outward bisector of the two walls.
    k = np.sqrt(1.0 - mu * mu) / (np.sqrt(2.0) * mu)
    a = SPEC["arena"]
    d = np.sum(0.5 * np.array([a["width"], a["depth"]]) - abs(position[:2])) / np.sqrt(2.0)
    outgoing = -np.sign(position[:2]) @ velocity[:2] / np.sqrt(2.0)
    zrate = velocity[2]
    duration = max(seconds, (zrate - outgoing / k) / gravity)
    minimum = d + (outgoing - k * zrate) * duration + k * (rise + 0.5 * gravity * duration**2)
    # The five attachment vectors cancel. Each .1 kg upper-link mass
    # can shift .075 m and each .1 kg lower-link mass .225 m relative
    # to its own attachment, on a 2 kg robot with no added tip mass.
    radius = 0.05 + 0.0075 + 2 * 0.15 + 0.0075
    bound = radius * np.sqrt(2.0) + 5 * 0.1 * (0.075 + 0.225) / 2.0
    return dict(
        initial=d,
        outgoing=outgoing,
        vertical=zrate,
        time=duration,
        minimum=minimum,
        maximum=bound,
        gap=minimum - bound,
    )


def audit(job):
    name, key, index, *mode = job
    skill = mode[0] if mode else "climb"
    seed = seed_for("validation", key, index)
    scene, spawn, stages = plan(SPEC, key, seed)
    g = build(name, scene, seed)
    w = g.world
    noise = G["initial_joint_rad"]
    w.reset(w.neutral + np.random.default_rng(seed + 7000000).uniform(-noise, noise, 15), **spawn)
    meter = Meter(w)
    step = w.step
    centers = []

    def observe():
        meter.sample()
        centers.append(w.data.subtree_com[1].copy())

    def record(action, sample=None):
        return step(action, sample=observe)

    w.step = record
    ask = g.driver.request

    def read(cmd, sensors):
        obs = ask(cmd, sensors)
        meter.start(cmd, g.driver)
        return obs

    g.driver.request = read
    for label, n, fields in stages:
        if label == "landing":
            break
        for i in range(n):
            g.tick(Command(g.time, **dict(fields, jump=i == 0 and fields.get("jump", False))))
    goal = SPEC["targets"]["brace"]
    mu = max(v["wall0"] for v in SPEC["arena"]["pairs"].values())
    assert abs(w.mass - 2.0) < 1.0e-8 and mu == 0.55
    spans = intervals(np.array([holding(r, skill, goal) for r in meter.rows]))
    result = []
    for start, stop in spans:
        x = centers[start]
        speed = (x - centers[start - 1]) / w.dt
        example = necessary(
            x,
            speed,
            goal["hold_s"],
            mu,
            -w.model.opt.gravity[2],
            SPEC["targets"]["climb"]["rise"] if skill == "climb" else -x[2],
        )
        example.update(start=start * w.dt, ms=int(stop - start))
        result.append(example)
    return dict(key=key, seed=seed, samples=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    path = Path("runs/mobility/cone") / args.name
    path.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(args.workers) as pool:
        for k in ["climb", "jump_climb", "brace_climb", "climb_brace"]:
            trials = pool.map(audit, [(args.name, k, i) for i in range(G["trials"]["validation"])], 1)
            (path / f"{k}.json").write_text(json.dumps(trials, default=lambda v: v.item()))
            gaps = [min(v["gap"] for v in r["samples"]) for r in trials if r["samples"]]
            print(
                k,
                "trials with two surfaces",
                len(gaps),
                "positive gaps",
                sum(x > 0.0 for x in gaps),
                "min/median/max",
                np.round(np.quantile(gaps, [0.0, 0.5, 1.0]), 4) if gaps else None,
                flush=True,
            )
