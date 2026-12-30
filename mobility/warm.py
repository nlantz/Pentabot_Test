"""Test inverted launches after ordinary continuous driving on development seeds."""

from multiprocessing import get_context
import argparse
import json
from pathlib import Path
from workbench.driver import Command
from workbench.metrics import Meter, verdict
from .benchmark import SPEC, build
from .suite import seed_for, plan, G
import numpy as np


def run(job):
    candidate, index, drove = job
    seed = seed_for("train", "inverted_jump", index)
    scene, spawn, _ = plan(SPEC, "inverted_jump", seed)
    rng = np.random.default_rng(seed + 7000000)
    g = build(candidate, scene, seed)
    w = g.world
    w.reset(w.neutral + rng.uniform(-0.018, 0.018, 15), **spawn)
    meter = Meter(w)
    step = w.step

    def collect(action, sample=None):
        return step(action, sample=meter.sample)

    w.step = collect
    angle = rng.uniform(-np.pi, np.pi)
    move = tuple(rng.uniform(0.12, 0.36) * np.array([np.cos(angle), np.sin(angle)]))
    request = g.driver.request

    def read(cmd, sensors):
        obs = request(cmd, sensors)
        meter.start(cmd, g.driver)
        return obs

    g.driver.request = read
    send = g.tick
    for i in range(int(rng.integers(42, 72))):
        send(Command(g.time, move if drove and i >= 12 else (0.0, 0.0)))
    for j in range(int(rng.integers(17, 43))):
        send(Command(g.time))
    for j in range(68):
        send(Command(g.time, jump=j == 0))
    result = verdict(SPEC, "launch", meter.rows)
    ok = (
        result["reason"] == "controlled"
        and result["com"] >= G["jump_min_com_rise_m"]
        and abs(result["progress"]) <= G["in_place_jump_drift_m"]
        and result["takeoff_s"] <= G["jump_onset_s"]
    )
    return dict(index=index, drive=drove, controlled=bool(ok), launch=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--count", type=int, default=32)
    args = cli.parse_args()
    folder = Path("runs/mobility/warm")
    folder.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(args.workers) as pool:
        for drove in (False, True):
            items = pool.map(run, [(args.name, i, drove) for i in range(6450, 6450 + args.count)], 1)
            (folder / f"{args.name}-{int(drove)}.json").write_text(
                json.dumps(items, default=lambda n: n.item())
            )
            print(
                "after drive",
                drove,
                "controlled",
                sum(d["controlled"] for d in items),
                len(items),
                "mean rise mm",
                round(1000 * np.mean([d["launch"].get("com", 0.0) for d in items]), 3),
                flush=True,
            )
