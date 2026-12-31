"""Post-selection driving diagnostic from arena centre, with no navigation or retries."""

import argparse
import csv
from multiprocessing import get_context
import numpy as np

from mobility.window import SpeedKeys
from . import evaluate
from .freeze import check
from .model import profile
from .scenarios import ROOT

# Each row is a whole drive. The time of both presses is set before driving.
# There is no information about distance or contact in the command stream.
DIRECTIONS = "WASD"


def attempt(job):
    name, seed, inverted, key, ticks, delay = job
    keys = SpeedKeys()
    keys.factor = 0.15
    keys.button(key, True)
    move = keys.read(0).move

    def inputs(spec, case, seed):
        spawn = dict(seed=seed, orientation=(0, 1, 0, 0) if inverted else (1, 0, 0, 0))
        return (
            "empty",
            spawn,
            [
                ("settle", 25, {}),
                ("approach", ticks, dict(move=move)),
                ("jump", delay, dict(jump=True, move=move)),
                ("second", 28, dict(jump=True, move=move)),
                ("landing", 65, {}),
            ],
        )

    original = evaluate.schedule
    try:
        evaluate.schedule = inputs
        r = evaluate.trial(profile(name), "wall", seed)
    finally:
        evaluate.schedule = original
    w = r.get("wall", {})
    return dict(
        seed=seed,
        inverted=inverted,
        key=key,
        walk_ms=ticks * 20,
        delay_ms=delay * 20,
        passed=r["passed"],
        safe=r["safe"],
        unauthorized=r["unauthorized"],
        air_s=r["launch"].get("air_s"),
        impulse=w.get("impulse"),
        work=w.get("work"),
        outgoing=w.get("outgoing"),
        push_pass=w["passed"],
        push_active=r["push"],
    )


def jobs(name):
    seed = 450000000
    rng = np.random.default_rng(seed)
    for inverted in (False, True):
        for key in DIRECTIONS:
            for delay in (7, 9, 11, 14):
                for lo in (345, 365, 385):
                    seed += 1
                    yield name, seed, inverted, key, int(rng.integers(lo, lo + 20)), delay


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=4)
    a = cli.parse_args()
    name = check()
    with get_context("fork").Pool(a.workers) as pool:
        rows = pool.map(attempt, jobs(name), 1)
    with (ROOT / "crosscourt.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for inv in (False, True):
        group = [d for d in rows if d["inverted"] == inv]
        print("inverted" if inv else "upright", sum(d["passed"] for d in group), "/", len(group))
