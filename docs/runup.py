"""Run matched full-speed keyboard jumps with three driver choices for touchdown."""

import argparse
import csv
from multiprocessing import get_context
import numpy as np
from mobility import benchmark
from mobility.window import SpeedKeys
from powerdrive import evaluate
from powerdrive.freeze import check
from powerdrive.model import profile
from powerdrive.scenarios import ROOT


def attempt(job):
    pilot, seed, key, ticks, speed = job
    keys = SpeedKeys()
    for k in key:
        keys.button(k, True)
    keys.factor = 1.0
    move = keys.read(0).move
    keys.factor = speed / 2
    landing = keys.read(0).move

    def inputs(spec, case, seed):
        return (
            "empty",
            dict(seed=seed),
            [
                ("settle", 25, {}),
                ("approach", ticks, dict(move=move)),
                ("jump", 16, dict(move=move, jump=True)),
                ("landing", 80, dict(move=landing)),
            ],
        )

    meter = benchmark.Meter
    samples = []

    class Observer(meter):
        def sample(self):
            super().sample()
            samples.append(self.rows[-1])

    original = evaluate.schedule
    try:
        evaluate.schedule = inputs
        benchmark.Meter = Observer
        row = evaluate.trial(profile(pilot), "run_landing" if speed else "running", seed)
    finally:
        evaluate.schedule = original
        benchmark.Meter = meter
    t = 500 + 20 * ticks
    approach = np.mean([r.forward for r in samples[t - 100 : t]])
    if speed == 0:
        assert approach == row["approach_speed"]
    launch = row["launch"]
    return dict(
        seed=seed,
        key=key,
        approach_ms=20 * ticks,
        landing_m_s=speed,
        approach_m_s=approach,
        request_accepted=samples[t].launch,
        air_s=launch.get("air_s"),
        rise_m=launch.get("com"),
        wall=any(r.walls for r in samples),
        recovery_s=launch.get("recovery_s"),
        controlled=launch.get("reason") == "controlled",
        first_wall_ms_after_J=next((i - t for i, r in enumerate(samples) if r.walls), None),
        mean_W=row["watts"],
        peak_W=row["peak_W"],
        max_depth_m=row["depth"],
        second_diff=row["second_diff"],
        limit_fraction=row["limit"],
        torque_clip=row["torque_clip"],
        roof=any(r.roof for r in samples),
        safe=row["safe"],
        unauthorized=row["unauthorized"],
        passed=row["passed"],
        speed_and_pass=bool(row["passed"] and approach >= 1.8),
    )


def jobs(name):
    seed = 460000000
    rng = np.random.default_rng(seed)
    for key in ["W", "WA", "A", "AS", "S", "SD", "D", "DW"]:
        for steps in rng.permutation(np.arange(23, 39)):
            seed += 1
            for speed in (0.0, 0.30, 2.0):
                yield name, seed, key, int(steps), speed


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=3)
    a = cli.parse_args()
    batch = list(jobs(check()))
    with get_context("fork").Pool(a.workers) as pool:
        rows = pool.map(attempt, batch, 1)
    for k in range(0, len(rows), 3):
        assert len({r["approach_m_s"] for r in rows[k : k + 3]}) == 1
    with (ROOT / "runup.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for i in range(3):
        group = rows[i::3]
        print(
            group[0]["landing_m_s"],
            len(group),
            sum(r["speed_and_pass"] for r in group),
            sum(r["wall"] for r in group),
        )
