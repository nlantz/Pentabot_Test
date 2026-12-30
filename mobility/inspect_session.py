"""Examine motion and contact inside a continuous benchmark session."""

import argparse
from pathlib import Path
import numpy as np
from workbench.design import save
from workbench.metrics import flight
from . import benchmark
from .suite import seed_for


def inspect(candidate, split, index):
    actual = benchmark.score
    evidence = []

    def score(case, rows, parts, game, impulse, poses, depth):
        i = 0
        for label, seg in parts:
            end = i + len(seg) // game.world.steps
            keys = [f["skill"] for f in game.frames[i:end]]
            row = dict(
                name=label,
                ms=len(seg),
                min_body=min(r.z for r in seg),
                drag=sum(r.drag for r in seg),
                bad=sum(r.bad for r in seg),
                skills={k: keys.count(k) for k in sorted(set(keys))},
                tilt=max(r.tilt for r in seg),
                air=sum(not r.floor for r in seg),
            )
            if label == "jump":
                row["launch"] = flight(benchmark.SPEC, seg, game.world.dt)
                row["end_stable"] = seg[-1].stable
                row["end_tracking"] = seg[-1].tracking
                bad = next((r for r in seg if r.bad), None)
                row["bad_ms"] = None if bad is None else round((bad.t - seg[0].t) * 1000)
            evidence.append(row)
            i = end
        return actual(case, rows, parts, game, impulse, poses, depth)

    benchmark.score = score
    try:
        verdict = benchmark.trial(candidate, "session", seed_for(split, "session", index))
    finally:
        benchmark.score = actual
    return dict(verdict=verdict, sequence=evidence)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("candidate")
    cli.add_argument("--validation", action="store_true")
    cli.add_argument("--indices", nargs="+", default=[17, 18, 19], type=int)
    args = cli.parse_args()
    split = "validation" if args.validation else "train"
    root = Path("runs/mobility/inspect") / args.candidate
    root.mkdir(parents=True, exist_ok=True)
    for i in args.indices:
        result = inspect(args.candidate, split, i)
        import json

        (root / f"{split}-{i}.json").write_text(json.dumps(result, default=lambda v: v.item()))
        print(i, result["verdict"]["passed"], flush=True)
        for j, v in enumerate(result["sequence"]):
            if v["name"] in ("jump", "hold", "cancel") or v["drag"]:
                print(
                    j,
                    v["name"],
                    v["skills"],
                    v["drag"],
                    round(v["min_body"], 3),
                    v.get("launch", {}).get("reason"),
                    v.get("bad_ms"),
                    v.get("end_stable"),
                    v.get("end_tracking"),
                    flush=True,
                )
