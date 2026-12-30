"""Summarize independent energy and reach bounds without changing trial outcomes."""

from multiprocessing import get_context
from pathlib import Path
import argparse
import json
import numpy as np
from . import cone, limits
from .suite import G, seed_for


def energy(job):
    return limits.audit(*job)


def span(x):
    return " / ".join(f"{v:.3f}" for v in np.quantile(x, [0.0, 0.5, 1.0])) if x else "—"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    folder = Path("runs/mobility/constraints") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    n = G["trials"]["validation"]
    print(f"## {args.name} · all {n} development starts per case\n")
    print(
        "Triples give minimum, median and maximum. All bounds use the assumptions in [the mechanical analysis](LIMITS.md). Actual work covers the full 240 ms motor window, including any work after departure.\n"
    )
    print(
        "| Case | Kinetic energy at press J | Positive work J | Ideal maximum COM height m | Deficit at 1 m J |"
    )
    print("|---|---|---|---|---|")
    with get_context("fork").Pool(args.workers) as pool:
        for key in ("obstacle_standing", "obstacle_running"):
            rows = pool.map(
                energy, [(args.name, key, seed_for("validation", key, i)) for i in range(n)], 1
            )
            (folder / f"{key}.json").write_text(json.dumps(rows))
            print(
                "| "
                + key
                + " | "
                + " | ".join(
                    span([r[k] for r in rows])
                    for k in ("kinetic_J", "actual_positive_work_J", "best_case_com_m", "shortfall_J")
                )
                + " |",
                flush=True,
            )
        print(
            "\nThe reach calculation grants a brace permission to drop its COM all the way to floor height. A climb still requires 180 mm of rise. Positive shortfall means the two walls alone would carry the COM too far out of the corner even under these generous assumptions. A nonpositive shortfall is inconclusive. Each trial contributes the smallest shortfall across all of its qualifying onsets. Missing contact contributes no bound and remains a failed trial.\n"
        )
        print(
            "| Input | Hold | Both faces | Positive shortfall | Required extra reach m | Longest continuous hold ms |"
        )
        print("|---|---|---:|---:|---|---:|")
        for skill in ("brace", "climb"):
            for key in (
                skill,
                "jump_" + skill,
                "brace_climb",
                "climb_brace",
                *(["release"] if skill == "brace" else []),
            ):
                rows = pool.map(cone.audit, [(args.name, key, i, skill) for i in range(n)], 1)
                (folder / f"{key}-{skill}.json").write_text(
                    json.dumps(rows, default=lambda x: x.item())
                )
                gaps = [min(v["gap"] for v in r["samples"]) for r in rows if r["samples"]]
                duration = max((v["ms"] for r in rows for v in r["samples"]), default=0)
                print(
                    f"| {key} | {skill} | {len(gaps)}/{n} | {sum(x>0 for x in gaps)} | {span(gaps)} | {duration} |",
                    flush=True,
                )
