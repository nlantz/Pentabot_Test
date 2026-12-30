"""Replay validation inputs through the live benchmark to attribute failures."""

from collections import Counter
from multiprocessing import get_context
from pathlib import Path
import json
import argparse
import numpy as np
from . import benchmark
from .suite import G, seed_for
from .sequence import intervals
from workbench.metrics import longest, verdict


def evaluate(job):
    name, key, i = job
    saved = benchmark.score
    seed = seed_for("validation", key, i)
    detail = Counter()

    def observe(case, rows, parts, g, impulse, poses, depth):
        result = saved(case, rows, parts, g, impulse, poses, depth)
        expected = Path("runs/mobility") / name / "validation" / f"{case}-{seed}.json"
        if expected.exists():
            prior = json.loads(expected.read_text())
            assert result["passed"] == prior["passed"]
            assert abs(result["joules"] - prior["joules"]) < 1.0e-8
        if key == "session":
            detail["all commands met drive gates"] = int(all(r["passed"] for r in result["segments"]))
            for label, segment in parts:
                if label == "jump":
                    v = verdict(benchmark.SPEC, "launch", segment)
                    detail["controlled jumps"] += v["reason"] == "controlled"
                    detail["short or absent first flight"] += v.get("air_s", 0.0) < 0.06
                    detail["at least 10 mm rise"] += v.get("com", 0.0) >= 0.01
        elif key in ("standing", "directional", "running", "inverted_jump", "landing_drive"):
            v = result["launch"]
            detail["no launch request"] += v["reason"] == "no launch request"
            detail["short or absent first flight"] += v.get("air_s", 0.0) < 0.06
            detail["at least 10 mm rise"] += v.get("com", 0.0) >= 0.01
            detail["controlled"] += v["reason"] == "controlled"
            detail["landed"] += bool(v.get("landed", False))
            if key == "running":
                detail["fast enough at press"] += (
                    np.mean([r.forward for r in parts[1][1][-100:]]) >= 0.8
                )
        elif key in ("wall", "wall_drive"):
            w = result["wall"]
            detail["commanded loaded contact"] += "impulse" in w
            detail["impulse reached"] += w.get("impulse", 0.0) >= 0.20
            detail["work reached"] += w.get("work", 0.0) >= 0.02
            detail["outgoing reached"] += w.get("outgoing", 0.0) >= 0.12
            detail["landed on release"] += bool(w.get("landed"))
            detail["first flight duration met"] += result["launch"].get("air_s", 0.0) >= 0.06
        else:
            segment = parts[-1][1]
            target = benchmark.SPEC["targets"]["drive"]
            good = (
                lambda r: abs(r.forward - r.requested) <= target["error"]
                and abs(r.lateral) <= target["lateral"]
            )
            noisy = lambda r: abs(r.yaw_error) <= target["yaw"]
            for label, pred in [
                ("velocity", good),
                ("yaw", noisy),
                ("contact", lambda r: r.floor),
                ("velocity and yaw", lambda r: good(r) and noisy(r)),
                ("all three", lambda r: r.floor and r.tracking and not r.bad),
            ]:
                detail[label] = int(len(longest(segment, pred)) * g.world.dt >= target["duration"])
            gaps = intervals(np.array([not r.floor for r in segment]))
            detail["gaps"] = len(gaps)
            for a, b in gaps:
                detail["unsupported ms"] += int(b - a)
                height = max(r.low for r in segment[a:b])
                detail["under 0.1 mm"] += int(b - a) if height < 0.0001 else 0
                detail["over 1 mm"] += int(b - a) if height > 0.001 else 0
        return result

    try:
        benchmark.score = observe
        benchmark.trial(name, key, seed)
    finally:
        benchmark.score = saved
    return detail


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    n = G["trials"]["validation"]
    print(f"# {args.name} · physical failure analysis\n")
    print(
        f"Live reruns of {n} development trials per row. Counts overlap and give no additional passes. For each velocity, yaw and contact column, count trials with the required 500 ms interval. Separate intervals can occur at different times. Velocity includes lateral error. Contact gaps and milliseconds are means per command. The last two columns group unsupported milliseconds by maximum clearance during each gap.\n"
    )
    with get_context("fork").Pool(args.workers) as pool:
        for keys in (
            ["walk0", "walk90", "arc", "analog", "run", "inverted", "inverted_run"],
            ["standing", "directional", "running", "inverted_jump", "landing_drive"],
            ["wall", "wall_drive"],
            ["session"],
        ):
            print()
            if keys[0] == "session":
                print(
                    "Each session contains two jump requests. The first column counts complete sets of driving segments. The other columns count jumps.\n"
                )
            if keys[0] == "standing":
                print(
                    "For running, the last column counts trials averaging at least 0.8 m/s during the final 100 ms before the press.\n"
                )
            if keys[0] == "wall":
                print(
                    "Contact and release refer to the measured wall attempt. Landing on release requires leaving the wall in the air and subsequently settling.\n"
                )
            totals = []
            for key in keys:
                rows = pool.map(evaluate, [(args.name, key, i) for i in range(n)], 1)
                values = Counter()
                for row in rows:
                    values.update(row)
                totals.append(values)
            columns = list(dict.fromkeys(col for v in totals for col in v))
            print("| Case | " + " | ".join(columns) + " |")
            print("|---|" + "---:|" * len(columns))
            for key, row in zip(keys, totals):
                values = [
                    (
                        f"{row[c]/n:.1f}"
                        if c in ("gaps", "unsupported ms", "under 0.1 mm", "over 1 mm")
                        else str(row[c]) if c in row else "—"
                    )
                    for c in columns
                ]
                print(f"| {key} | " + " | ".join(values) + " |", flush=True)


if __name__ == "__main__":
    main()
