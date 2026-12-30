"""Additional driving inputs, sharing the original live instrumentation and gates."""

from pathlib import Path
import argparse
import json
from multiprocessing import get_context
import time
import numpy as np
from workbench.metrics import interval
from . import benchmark
from .suite import G, plan


RULES = json.loads(Path(__file__).with_name("extra-v1.json").read_text())
CASES = RULES["cases"]


def schedule(spec, key, seed):
    rng = np.random.default_rng(seed + 8120000)
    u = rng.uniform
    base = CASES[key]
    inv = key.startswith("inverted_") or key == "warm_inverted"
    scene, spawn, parts = plan(spec, base, seed)
    if inv and base != "inverted_jump":
        # A single inverted initial orientation, before the first tick.
        spawn = plan(spec, "inverted", seed)[1]
    a = u(-np.pi, np.pi)
    sign = rng.choice([-1.0, 1.0])

    def drive(speed, angle, spin=0.0, duration=None):
        v = speed * np.array([np.cos(angle), np.sin(angle)])
        return (
            "request",
            round(50 * (duration or u(1.34, 1.67))),
            dict(move=tuple(v), yaw=float(spin)),
        )

    if key == "half_turn":
        parts[1] = drive(0.0, 0.0, sign * u(0.28, 0.73))
    if key in {"fast_arc", "inverted_fast_arc"}:
        parts[1] = drive(u(0.76, 1.0), a, sign * u(0.74, 1.0))
    if key in {"run_stop", "run_reverse", "run_change"}:
        parts[1] = drive(1.0, a)
        if key == "run_reverse":
            parts[2] = drive(1.0, a + np.pi)
        if key == "run_change":
            parts[2] = drive(u(0.73, 1.0), a + sign * u(0.82, 2.48))
    if key == "throttle":
        parts = parts[:1] + [
            drive(u(lo, hi), a) for lo, hi in ((0.08, 0.25), (0.40, 0.6), (0.72, 1.0), (0.25, 0.45))
        ]
    if key == "warm_inverted":
        parts.insert(1, drive(0.0, a, duration=u(0.74, 1.23)))
    if key in {"walking_jump", "turn_jump", "arc_jump", "run_landing"}:
        speed = 0.0 if key == "turn_jump" else 1.0 if key == "run_landing" else u(0.18, 0.35)
        spin = sign if key in {"turn_jump", "arc_jump"} else 0.0
        fields = parts[1][-1]
        a = np.arctan2(fields["move"][1], fields["move"][0]) if speed else a
        parts.insert(1, drive(speed, a, spin, duration=u(0.52, 0.94)))
        if key == "run_landing":
            fields["move"] = (np.cos(a), np.sin(a))
    return scene, spawn, parts


def execute(job):
    name, key, split, i = job
    seed = RULES["seeds"][split] + 10000 * list(CASES).index(key) + i
    folder = Path("runs/mobility/extra") / name / split
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{key}-{seed}.json"
    if file.exists():
        return json.loads(file.read_text())
    original = benchmark.plan
    started = time.monotonic()
    # Only the exogenous schedule changes. Neither the controller nor
    # the scoring path receives the extra case identifier.
    try:
        benchmark.plan = lambda spec, _, s: schedule(spec, key, s)
        result = benchmark.trial(name, CASES[key], seed)
    except FloatingPointError as error:
        result = dict(passed=False, error=str(error))
    finally:
        benchmark.plan = original
    result.update(candidate=name, case=key, seed=seed, seconds=time.monotonic() - started)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, default=lambda v: v.item(), allow_nan=False))
    tmp.replace(file)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--split", choices=RULES["seeds"], default="validation")
    cli.add_argument("--count", type=int)
    args = cli.parse_args()
    n = args.count or G["trials"][args.split]
    if args.split == "final":
        assert Path("mobility/selection.txt").read_text().strip() == args.name
        assert n == G["trials"]["final"]
    assert 0 < n <= G["trials"][args.split]
    if args.name == "original":
        benchmark.baseline()
    print(f"## {args.name} · additional {args.split} trials\n")
    print("| Movement | Passes | 95% Wilson interval |")
    print("|---|---:|---:|")
    with get_context("fork").Pool(args.workers) as pool:
        for key in CASES:
            trials = pool.map(execute, [(args.name, key, args.split, j) for j in range(n)], 1)
            passed = sum(t["passed"] for t in trials)
            lo, hi = interval(passed, n)
            print(f"| {key} | {passed}/{n} | {lo:.1%} to {hi:.1%} |", flush=True)
    print()


if __name__ == "__main__":
    main()
