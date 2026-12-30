"""Publish all gates only after verifying the identities of every counted trial."""

import gzip
from pathlib import Path
import json
from .suite import CASES, G, seed_for
from .extra import CASES as MORE, RULES
from .report import ratio
from .pilot import settings
from workbench.metrics import interval


def collect(name, split, key):
    root = Path("runs/mobility")
    extra = key in MORE
    folder = (root / "extra" if extra else root) / name / split
    rows = []
    for i in range(G["trials"][split]):
        seed = (
            RULES["seeds"][split] + 10000 * list(MORE).index(key) + i
            if extra
            else seed_for(split, key, i)
        )
        row = json.loads((folder / f"{key}-{seed}.json").read_text())
        if (row["candidate"], row["case"], row["seed"]) != (name, key, seed):
            raise ValueError((name, key, seed))
        if not isinstance(row["passed"], bool):
            raise ValueError(row)
        rows.append(dict(row, split=split))
    return rows


def main():
    root = Path(__file__).parent
    name = (root / "selection.txt").read_text().strip()
    if settings(name) != settings("best"):
        raise ValueError("Selected model differs from the default")
    print(
        f"""# Movement capability matrix

The original and {name} columns compare the same 16 development inputs.
The final column measures {name} on 100 separate held-out inputs per row.
All attempts count. The observed target is {G["success_min"]:.0%} per movement.
Intervals are pointwise 95% Wilson estimates. Only a perfect 100/100
puts the lower bound above 95% at this sample size. A pass at the
observed threshold can still carry appreciable uncertainty.

The eight walking bearings are body-relative and use 0.30 m/s. A run
requests 1 m/s. The independent 1 m clearance tests are the configured
obstacle goal. Other jumps measure controlled departures of at least 10 mm
and 60 ms in the air. Sessions score both jump requests using the original
controlled flight test and require the full set of driving segments.
Negative inputs check driver authority only. A pass there gives no credit
for pushing off a wall. Recovery begins with a tilted free settling start.
The additional suite uses the same gates with different input sequences.
See [physical results](PHYSICAL.md) and [failure analysis](FAILURES.md).
"""
    )
    probes = {"early", "late", "no_second", "cancel"}
    categories = [
        ("Driving and walking", CASES[:22]),
        ("Maneuvers", [k for k in G["maneuvers"] if k not in probes]),
        ("Command checks", [k for k in G["maneuvers"] if k in probes]),
        ("Mode changes", CASES[22 + len(G["maneuvers"]) :]),
        ("Additional transitions and stress tests", list(MORE)),
    ]
    assert sorted(k for _, items in categories for k in items) == sorted([*CASES, *MORE])
    raw = []
    for title, keys in categories:
        print(f"## {title}\n")
        print(f"| Case | Original | {name} | Final | 95% interval | Observed target |")
        print("|---|---:|---:|---:|---:|---|")
        for key in keys:
            old = collect("original", "validation", key)
            dev = collect(name, "validation", key)
            held = collect(name, "final", key)
            raw.extend(old + dev + held)
            k = sum(x["passed"] for x in held)
            n = len(held)
            low, high = interval(k, n)
            label = "pass" if k >= G["success_min"] * n else "FAIL"
            print(
                f"| {key} | {ratio(old)} | {ratio(dev)} | {ratio(held)} | {low:.1%}–{high:.1%} | {label} |"
            )
        print()
    final = [r for r in raw if r["split"] == "final"]
    assert len(set(x["seed"] for x in final)) == len(final)
    print(
        f'Held-out trials used {sum(r["seconds"] for r in final):,.0f} worker seconds. '
        f'{sum("error" in r for r in final)} simulation errors counted as failures. '
        "The [compressed JSON Lines file](trials.jsonl.gz) contains the measurements and seeds for all three columns."
    )
    (root / "trials.jsonl.gz").write_bytes(
        gzip.compress(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in raw).encode(), mtime=0
        )
    )


if __name__ == "__main__":
    main()
