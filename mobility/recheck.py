"""Re-simulate archived development trials without reading benchmark result caches."""

import argparse
from collections import Counter
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import time

from . import benchmark, extra
from .selection import verify
from .suite import CASES, G, seed_for


def rerun(row):
    candidate, case, seed = row["candidate"], row["case"], row["seed"]
    expect = {
        k: v for k, v in row.items() if k not in ("candidate", "case", "seed", "split", "seconds")
    }
    plan = benchmark.plan
    start = time.monotonic()
    try:
        if case in extra.CASES:
            benchmark.plan = lambda spec, _, s: extra.schedule(spec, case, s)
        actual = benchmark.trial(candidate, extra.CASES.get(case, case), seed)
    finally:
        benchmark.plan = plan
    actual = json.loads(json.dumps(actual, default=lambda x: x.item(), allow_nan=False))
    fields = sorted(
        k
        for k in actual.keys() | expect.keys()
        if k not in actual or k not in expect or actual[k] != expect[k]
    )
    return candidate, case, seed, fields, time.monotonic() - start


def inputs(selected):
    archive = Path(__file__).with_name("trials.jsonl.gz")
    with gzip.open(archive) as stream:
        rows = [r for r in map(json.loads, stream) if r["split"] == "validation"]
    keys = [*CASES, *extra.CASES]
    expected = {
        (
            name,
            k,
            (
                seed_for("validation", k, i)
                if k in CASES
                else extra.RULES["seeds"]["validation"] + 10000 * list(extra.CASES).index(k) + i
            ),
        )
        for name in ("original", selected)
        for k in keys
        for i in range(G["trials"]["validation"])
    }
    found = {(r["candidate"], r["case"], r["seed"]) for r in rows}
    if expected != found or len(rows) != len(expected):
        raise ValueError("Development archive is incomplete or contains unexpected trials")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    selected = verify()
    rows = inputs(selected)
    benchmark.baseline()
    print(
        """# Independent reproduction of the development measurements

Each trial starts from its archived input seed and steps the current live
simulation. No benchmark result cache is consulted. The check compares
every field of the score with the [published record](trials.jsonl.gz),
including all segment and contact metrics. Only elapsed time and job
metadata are outside the comparison. Each differing field counts once
per affected trial. A changed verdict counts separately.

| Controller | Simulations | Identical scores | Changed verdicts | Changed fields | Worker s |
|---|---:|---:|---:|---|---:|""",
        flush=True,
    )
    failures = []
    with get_context("fork").Pool(args.workers) as pool:
        for name in ("original", selected):
            group = [r for r in rows if r["candidate"] == name]
            counts = Counter()
            matches = 0
            elapsed = 0.0
            for _, case, seed, fields, seconds in pool.imap_unordered(rerun, group):
                elapsed += seconds
                if fields:
                    failures.append((name, case, seed, fields))
                    counts.update(fields)
                else:
                    matches += 1
            desc = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "—"
            print(
                f'| {name} | {len(group)} | {matches} | {counts["passed"]} | {desc} | {elapsed:.1f} |',
                flush=True,
            )
    if failures:
        print("\nFirst 20 differences in seed order\n")
        for name, case, seed, fields in sorted(failures, key=lambda x: x[2])[:20]:
            print(f"* {name} {case} {seed} — {', '.join(fields)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
