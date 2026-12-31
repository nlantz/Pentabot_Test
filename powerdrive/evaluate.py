"""Reuse the frozen live physics scorer with a new input schedule and power configuration."""

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from mobility import benchmark
from .freeze import digest, check
from .scenarios import CASES, PRIORITY, ROOT, RULES, base, schedule, seed_for
from .model import profile, robot, game

CACHE = Path("runs/powerdrive")


HIGH = json.loads((ROOT / "vertical.json").read_text())


def variant(name, high):
    p = profile(name)
    if high:
        if not {"boost", "inverted_boost"} <= p.keys():
            raise ValueError("Missing high jumps")
        return name + "-high", dict(p, high_default=True)
    return name, p


def trial(p, key, seed, replay=None):
    old = benchmark.SPEC, benchmark.plan, benchmark.build, benchmark.score

    def build(_, scene, s):
        return game(p, scene, s)

    def score(case, rows, parts, g, impulse, poses, depth):
        result = old[3](case, rows, parts, g, impulse, poses, depth)
        reasons = [f["skill"] for f in g.frames]
        press = [i for i, f in enumerate(g.frames) if f["cmd"]["jump"]]
        pushes = [i for i, s in enumerate(reasons) if s == "wall"]
        unauthorized = any(i < press[1] if len(press) > 1 else True for i in pushes)
        unauthorized |= any(
            f["skill"] in ("brace", "climb") and not f["cmd"][f["skill"]] for f in g.frames
        )
        result.update(
            push=bool(pushes),
            flight="flight" in reasons,
            unauthorized=unauthorized,
            peak_W=g.world.bus.report()["W_peak"],
        )
        if unauthorized:
            result["passed"] = False
        if key in ("running", "obstacle_running"):
            result["approach_speed"] = np.mean([r.forward for r in parts[1][1][-100:]])
            if result["approach_speed"] < 1.8:
                result["passed"] = False
        if "launch" in result:
            result["peak_low"] = max(r.low for r in rows)
            result["roof"] = any(r.roof for r in rows)
            result["bad"] = any(r.bad for r in rows)
        if p.get("high_default"):
            launch = result.get("launch", {})
            result["passed"] = bool(
                result["passed"] and launch.get("clearance", 0.0) >= HIGH["clearance"]
            )
        return result

    try:
        benchmark.SPEC = robot(p)
        benchmark.plan = lambda s, _, i: schedule(s, key, i)
        benchmark.build = build
        benchmark.score = score
        return benchmark.trial("powered", base(key), seed, replay)
    finally:
        benchmark.SPEC, benchmark.plan, benchmark.build, benchmark.score = old


def job(task):
    name, p, key, split, i = task
    seed = seed_for(split, key, i)
    path = CACHE / "scores" / name / split / f"{key}-{seed}.json"
    if path.exists():
        d = json.loads(path.read_text())
        if (d["config"], d["case"], d["seed"]) != (digest(p), key, seed):
            raise ValueError(path)
        return d
    start = time.monotonic()
    try:
        d = trial(p, key, seed)
    except FloatingPointError as e:
        d = dict(passed=False, error=str(e))
    d.update(
        name=name, config=digest(p), case=key, seed=seed, split=split, seconds=time.monotonic() - start
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, default=lambda x: x.item(), allow_nan=False))
    tmp.replace(path)
    return d


def summary(key, rows):
    n = len(rows)
    k = sum(r["passed"] for r in rows)

    def avg(f):
        x = [f(r) for r in rows if "error" not in r]
        vals = [v for v in x if v is not None]
        return f"{np.mean(vals):.3f}" if vals else "—"

    stats = [
        f"{k}/{n}",
        avg(lambda r: r["segments"][0]["forward"] if r.get("segments") else r.get("approach_speed")),
        avg(lambda r: r.get("launch", {}).get("com")),
        avg(lambda r: r.get("peak_low")),
        avg(lambda r: r.get("launch", {}).get("air_s")),
        avg(lambda r: r.get("wall", {}).get("impulse", 0) if "wall" in r else None),
        avg(lambda r: r["watts"]),
        avg(lambda r: r["peak_W"]),
        avg(lambda r: r["power_limit"]),
        str(sum(not r.get("safe") for r in rows)),
        str(sum(r.get("unauthorized", False) for r in rows)),
    ]
    print("| " + " | ".join([key, *stats]) + " |", flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--split", choices=RULES["trials"], default="validation")
    cli.add_argument("--cases", nargs="+", choices=CASES)
    cli.add_argument("--priority", action="store_true")
    cli.add_argument("--high", action="store_true", help="Also run the driver's high standing option")
    cli.add_argument("--count", type=int)
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    n = args.count or RULES["trials"][args.split]
    keys = args.cases or (PRIORITY if args.priority else CASES)
    if args.split == "final":
        if args.names != [check()] or n != 100 or keys != CASES or n != HIGH["trials"]:
            raise ValueError("Final evaluation locked")
        args.high = True
    jobs = [(*variant(name, False), keys) for name in args.names]
    if args.high:
        jobs += [(*variant(name, True), HIGH["cases"]) for name in args.names]
    with get_context("fork").Pool(args.workers) as pool:
        for name, p, keys in jobs:
            print(f"## {name} · {args.split}\n")
            print(
                "| Movement | Passed | First speed or approach m/s | First rise m | Highest low point m | Air s | Wall Ns | Mean W | Mean peak W | Bus limited s | Unsafe | Unrequested |"
            )
            print("|---|" + "---:|" * 11, flush=True)
            total = 0
            for key in keys:
                rows = pool.map(job, [(name, p, key, args.split, i) for i in range(n)], 1)
                total += sum(r["seconds"] for r in rows)
                summary(key, rows)
            print(f"\n{total:.1f} worker seconds.\n", flush=True)


if __name__ == "__main__":
    main()
