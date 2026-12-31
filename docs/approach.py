"""Measure long wall approaches offline. Replay the published commands from the centre."""

import argparse
import csv
from multiprocessing import get_context
from mobility import benchmark
from powerdrive.crosscourt import attempt, jobs
from powerdrive.freeze import check
from powerdrive.scenarios import ROOT


def measure(job):
    meter = benchmark.Meter
    samples = []

    class Observer(meter):
        def sample(self):
            super().sample()
            samples.append(self.rows[-1])

    try:
        benchmark.Meter = Observer
        row = attempt(job)
    finally:
        benchmark.Meter = meter
    tick = 500 + row["walk_ms"]
    assert samples[tick].launch
    before = samples[tick - 1]
    hit = next((i for i, r in enumerate(samples) if r.walls), None)
    after = sum(bool(r.walls) for r in samples[tick : tick + row["delay_ms"]])
    return row, dict(
        seed=row["seed"],
        contact_ms_before_J=tick - hit if hit is not None else None,
        loaded_ms_before_J=sum(bool(r.walls) for r in samples[:tick]),
        loaded_ms_between_presses=after,
        forward_before_J=before.forward,
        lateral_before_J=before.lateral,
        spin_before_J=before.spin,
        tilt_before_J=before.tilt,
        wall_distance_from_body=2.44 - max(abs(before.x), abs(before.y)),
        short_flight=(row["air_s"] or 0) < 0.06,
        push_pass=row["push_pass"],
        passed=row["passed"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    name = check()
    with (ROOT / "crosscourt.csv").open() as f:
        records = list(csv.DictReader(f))
    with get_context("fork").Pool(args.workers) as pool:
        data = pool.map(measure, jobs(name), 1)
    measurements = []
    for (r, d), expected in zip(data, records, strict=True):
        assert {k: "" if v is None else str(v) for k, v in r.items()} == expected
        measurements.append(d)
    with (ROOT / "approach.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(measurements[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(measurements)
    for t in (0, 1, 2):
        batch = [
            r
            for r in measurements
            if (0 if not r["loaded_ms_before_J"] else 1 if r["loaded_ms_before_J"] <= 100 else 2) == t
        ]
        print(
            t,
            len(batch),
            sum(r["passed"] for r in batch),
            sum(r["short_flight"] for r in batch),
            sum(r["push_pass"] for r in batch),
        )
