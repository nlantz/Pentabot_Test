"""Longer fixed-speed driving and timed recovery from a real collision."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import json
import numpy as np
from . import benchmark
from .suite import plan
from workbench.metrics import longest, interval
from workbench.design import save


RULES = json.loads(Path(__file__).with_name("range-v1.json").read_text())


def schedule(spec, seed, inverted, request):
    scene, spawn, stages = plan(spec, "inverted" if inverted else "analog", seed)
    settle = stages[0]
    rng = np.random.default_rng(seed + 64000)
    u = lambda a: np.array([np.cos(a), np.sin(a)])
    if isinstance(request, float):
        ticks = round(min(5.0, 1.65 / request) * 50)
        heading = u(rng.uniform(-np.pi, np.pi))
        drive = ("drive", ticks, dict(move=tuple(heading * request)))
        return scene, spawn, [settle, drive]
    # The approach geometry and both driver inputs are sampled in advance.
    # There is no observation-driven navigation or collision-triggered input.
    from scipy.spatial.transform import Rotation

    side = int(rng.integers(4)) * np.pi / 2
    spawn["xy"] = u(side) * (spec["arena"]["width"] / 2 - rng.uniform(0.58, 1.51)) + u(
        side + np.pi / 2
    ) * rng.uniform(-0.85, 0.85)
    heading = u(side + rng.uniform(-0.48, 0.48))
    rotation = Rotation.from_quat(np.roll(spawn["orientation"], -1)).as_matrix()
    direction = rotation[:2, :2].T @ heading
    direction /= np.linalg.norm(direction)
    drive = (
        "approach",
        int(rng.integers(77, 101)),
        dict(move=tuple(direction * rng.uniform(0.83, 1.0))),
    )
    after = (
        "release",
        int(rng.integers(75, 96)),
        dict(move=tuple(direction * (-0.3 if request == "reverse" else 0.0))),
    )
    return scene, spawn, [settle, drive, after]


def measure(job):
    name, inv, req, index = job
    bump = isinstance(req, str)
    seed = (RULES["disturbance_seed"] if bump else RULES["seed"]) + index
    file = Path("runs/mobility/extended") / name / f"{inv}-{req}-{index}.json"
    if file.exists():
        return json.loads(file.read_text())
    file.parent.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    score = benchmark.score
    original = benchmark.plan
    result = {}

    def observe(case, rows, parts, g, impulse, poses, depth):
        actual = score(case, rows, parts, g, impulse, poses, depth)
        end = parts[-1][1]
        hit = any(r.walls for r in rows)
        stable = longest(end, lambda r: r.stable and r.tracking)
        duration = g.world.dt * len(stable)
        delay = stable[0].t - end[0].t if stable else None
        check = actual["segments"][-1]
        # Measure drift from the initial command axis in the world.
        start_tick = len(parts[0][1]) // 20 - 1
        from scipy.spatial.transform import Rotation

        state = g.frames[start_tick]["qpos"]
        rotation = Rotation.from_quat(np.roll(state[3:7], -1)).as_matrix()
        diff = np.array(g.frames[-1]["qpos"][:2]) - state[:2]
        aim = rotation[:2, :2] @ np.asarray(g.frames[start_tick + 1]["cmd"]["move"])
        aim = aim / max(np.linalg.norm(aim), 1.0e-9)
        sideways = abs(diff @ (-aim[1], aim[0]))
        vertical = g.world.data.xmat[1, 8]
        passed = actual["passed"]
        if bump:
            passed = (
                hit
                and actual["safe"]
                and actual["drag"] <= benchmark.SPEC["targets"]["drive"]["drag_s"]
                and check["passed"]
                and duration >= 0.1
                and delay <= benchmark.SPEC["targets"]["drive"]["recovery_s"]
            )
        result.update(
            check,
            met=bool(passed),
            hit=bool(hit),
            depth=depth,
            drag=actual["drag"],
            tilt=actual["tilt"],
            release_s=delay,
            sideways=sideways,
            energy=actual["joules"],
            same_side=bool((vertical < 0) == inv),
            heading=abs(np.degrees(sum(r.spin for r in end) * g.world.dt)),
        )
        return actual

    try:
        benchmark.plan = lambda spec, key, s: schedule(spec, s, inv, req)
        benchmark.score = observe
        benchmark.trial(name, "stop" if bump else "analog", seed)
    finally:
        benchmark.plan = original
        benchmark.score = score
    result["seconds"] = monotonic() - start
    save(file, result)
    return result


def show(pool, name, inv, req):
    bump = isinstance(req, str)
    count = RULES["disturbance_trials" if bump else "trials"]
    rows = pool.map(measure, [(name, inv, req, i) for i in range(count)], 2)
    mean = lambda k: np.mean([r[k] for r in rows if r[k] is not None])
    n = sum(r["met"] for r in rows)
    low, high = interval(n, count)
    checks = f"{n}/{count} ({low:.1%}–{high:.1%})"
    which = "inverted" if inv else "upright"
    if bump:
        cols = [
            req,
            str(sum(r["hit"] for r in rows)),
            checks,
            f'{1000*mean("release_s"):.0f}',
            f'{max(r["tilt"] for r in rows):.1f}',
            f'{1000*max(r["depth"] for r in rows):.2f}',
            str(sum(r["same_side"] for r in rows)),
        ]
    else:
        cols = (
            [f"{req:.2f}", checks]
            + [f"{mean(k):.3f}" for k in ("forward", "lat", "yaw", "sustain", "sideways", "heading")]
            + [str(sum(r["hit"] for r in rows))]
        )
    print("| " + " | ".join([name, which, *cols]) + " |", flush=True)
    return sum(r["seconds"] for r in rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--impact", action="store_true")
    args = cli.parse_args()
    if args.impact:
        print(
            """# Recovery after hitting a wall

All approaches use fixed human inputs. No external impulses were applied.
A miss counts against this diagnostic. Recovery uses the entire second
command, timing from that command to the start of the longest stable
tracking interval. The mean excludes cases without such an interval.
Same side counts trials ending in the initial upright or inverted orientation.
See the [rules](range-v1.json). The intervals are 95% Wilson intervals.

| Model | Start | Driver response | Tip touched wall | Recovered | Delay ms | Worst tilt ° | Max depth mm | Same side |
|---|---|---|---:|---:|---:|---:|---:|---:|"""
        )
        models = [args.name]
    else:
        benchmark.baseline()
        models = ["original", args.name]
        print(
            """# Speed control over longer drives

Matched random starts per speed, up to 5 seconds per request, with the original
analog gates. All trials count. Speed and lateral and angular error are steady
means in the body frame. Hold is the longest tracking interval in seconds.
Offset measures the final sideways displacement relative to the initial world
bearing. Rotation is the absolute integral of body gyro Z over the command.
Intervals are 95% Wilson intervals. See the [rules](range-v1.json).

| Model | Start | Request m/s | Met | Speed m/s | Side m/s | Yaw rad/s | Hold s | Offset m | Rotation ° | Tip on wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"""
        )
    total = 0.0
    with get_context("fork").Pool(args.workers) as pool:
        for model in models:
            for inv in (False, True):
                requests = (
                    ["stop", "reverse"]
                    if args.impact
                    else [0.3, 1.0] if model == "original" else RULES["speeds"]
                )
                for req in requests:
                    total += show(pool, model, inv, req)
    print(f"\nMeasured {total:.0f} worker seconds.")
