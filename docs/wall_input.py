"""Hold the same approach and change only the speed request at the jump press."""

import argparse
import csv
from multiprocessing import get_context
from mobility.window import SpeedKeys
from powerdrive import evaluate
from powerdrive.crosscourt import jobs
from powerdrive.freeze import check
from powerdrive.model import profile
from powerdrive.scenarios import ROOT


def trial(task):
    (pilot, seed, inv, key, ticks, delay), speed = task
    keys = SpeedKeys()
    keys.button(key, True)
    keys.factor = 0.15
    walk = keys.read(0).move
    keys.factor = speed / 2
    jump = keys.read(0).move

    def schedule(spec, case, seed):
        return (
            "empty",
            dict(seed=seed, orientation=(0, 1, 0, 0) if inv else (1, 0, 0, 0)),
            [
                ("settle", 25, {}),
                ("approach", ticks, dict(move=walk)),
                ("jump", delay, dict(move=jump, jump=True)),
                ("second", 28, dict(move=jump, jump=True)),
                ("landing", 65, {}),
            ],
        )

    original = evaluate.schedule
    try:
        evaluate.schedule = schedule
        row = evaluate.trial(profile(pilot), "wall", seed)
    finally:
        evaluate.schedule = original
    wall = row["wall"]
    return dict(
        seed=seed,
        key=key,
        inverted=inv,
        walk_ms=ticks * 20,
        delay_ms=delay * 20,
        request_at_jump=speed,
        air_s=row["launch"].get("air_s"),
        impulse=wall.get("impulse"),
        work=wall.get("work"),
        outgoing=wall.get("outgoing"),
        push_pass=wall["passed"],
        passed=row["passed"],
        safe=row["safe"],
        unauthorized=row["unauthorized"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    with (ROOT / "crosscourt.csv").open() as f:
        base = {int(d["seed"]): d for d in csv.DictReader(f)}
    requests = (0.25, 0.30, 0.35, 0.50)
    tasks = [(j, v) for j in jobs(check()) for v in requests]
    with get_context("fork").Pool(args.workers) as pool:
        results = pool.map(trial, tasks, 1)
    for d in results:
        if d["request_at_jump"] == 0.30:
            prior = base[d["seed"]]
            for key in d.keys() & prior.keys():
                assert ("" if d[key] is None else str(d[key])) == prior[key]
    with (ROOT / "wall_input.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(results)
    for speed in requests:
        for inv in (False, True):
            group = [r for r in results if r["request_at_jump"] == speed and r["inverted"] == inv]
            print(
                speed,
                inv,
                len(group),
                sum(r["passed"] for r in group),
                sum(r["push_pass"] for r in group),
                sum((r["air_s"] or 0) < 0.06 for r in group),
                sum(not r["safe"] for r in group),
            )
