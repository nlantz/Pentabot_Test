"""Pair each centre drive with both button presses shifted by ±200 ms.

The pilot, starting seeds, delay between presses, commands and gates remain
fixed. The driver inputs are fully specified before the first simulation.
"""

import argparse
import csv
from multiprocessing import get_context
from docs.approach import measure
from powerdrive.crosscourt import jobs
from powerdrive.freeze import check
from powerdrive.scenarios import ROOT


def variants(name):
    for pilot, seed, inv, key, ticks, delay in jobs(name):
        for change in (-10, 10):
            yield pilot, seed, inv, key, ticks + change, delay


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    with (ROOT / "crosscourt.csv").open() as f:
        base = {int(r["seed"]): r for r in csv.DictReader(f)}
    experiments = list(variants(check()))
    with get_context("fork").Pool(args.workers) as pool:
        data = pool.map(measure, experiments, 1)
    rows = []
    for r, d in data:
        prior = base[r["seed"]]
        change = r["walk_ms"] - int(prior["walk_ms"])
        rows.append({**r, **d, "offset_ms": change, "original_pass": prior["passed"] == "True"})
    with (ROOT / "press_timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for delta in (-200, 200):
        sample = [r for r in rows if r["offset_ms"] == delta]
        assert len(sample) == 96
        print(
            delta,
            len(sample),
            sum(r["passed"] for r in sample),
            sum(r["passed"] > r["original_pass"] for r in sample),
            sum(r["passed"] < r["original_pass"] for r in sample),
        )
