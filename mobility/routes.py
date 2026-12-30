"""Fixed independent comparison for the walking heading experiment."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import json
import numpy as np
from scipy.spatial.transform import Rotation
from . import benchmark
from .suite import plan
from .slow_heading import Straight
from .selection import verify
from workbench.metrics import interval

RULES = json.loads(Path(__file__).with_name("routes-v1.json").read_text())


def schedule(spec, _, seed):
    scene, spawn, stages = plan(spec, "analog", seed)
    rng = np.random.default_rng(seed + 41621)
    stages = stages[:1]
    for kind in RULES["sequence"]:
        bearing = rng.uniform(-np.pi, np.pi)
        speed = 0 if kind == "turn" else rng.uniform(*RULES["speed"])
        yaw = 0 if kind == "walk" else rng.choice([-1, 1]) * rng.uniform(*RULES["spin_rad_s"])
        move = tuple(speed * np.array([np.cos(bearing), np.sin(bearing)]))
        stages.append(
            (kind, round(50 * rng.uniform(*RULES["duration_s"])), dict(move=move, yaw=float(yaw)))
        )
    return scene, spawn, stages


def task(job):
    model, seed = job
    path = Path("runs/mobility/routes-v1") / f"{model}-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(exist_ok=True, parents=True)
    old, build, score = benchmark.plan, benchmark.build, benchmark.score

    def make(*args):
        game = build(*args)
        if model == "straight":
            game.driver.gait = Straight(game.world, game.params)
        return game

    def inspect(case, rows, parts, g, impulse, poses, depth):
        result = score(case, rows, parts, g, impulse, poses, depth)
        q = np.array([g.initial] + [f["qpos"] for f in g.frames])
        axes = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
        yaw = np.unwrap(np.arctan2(axes[:, 1, 0], axes[:, 0, 0]))
        commanded = np.cumsum([0] + [f["cmd"]["yaw"] * 0.02 for f in g.frames])
        deviation = np.degrees(yaw - yaw[0] - commanded)
        result.update(
            peak=float(max(abs(deviation))),
            end=float(abs(deviation[-1])),
            wall=any(bool(r.walls) for r in rows),
        )
        return result

    try:
        benchmark.plan, benchmark.build, benchmark.score = schedule, make, inspect
        start = monotonic()
        result = benchmark.trial(RULES["models"][0], "analog", seed)
        result.update(seed=seed, model=model, seconds=monotonic() - start)
    finally:
        benchmark.plan, benchmark.build, benchmark.score = old, build, score
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, default=lambda x: x.item(), allow_nan=False))
    temp.replace(path)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    assert verify() == RULES["models"][0]
    count = RULES["count"]
    jobs = [(key, RULES["seed"] + i) for i in range(count) for key in RULES["models"]]
    with get_context("fork").Pool(args.workers) as pool:
        data = pool.map(task, jobs, 1)
    assert [(r["model"], r["seed"]) for r in data] == jobs
    print(
        """# Steering through five consecutive commands

Each [route](routes-v1.json) starts upright. Walk, arc, walk, turn,
walk with independent bearings, durations and random turn rates.
Require the original drive gates on every command. All attempts count.
The intervals are pointwise 95% Wilson intervals. Peak and end compare
the projected heading against the integral of requested turning since
the first sample. These are means of absolute errors.
This is independent of the main benchmark and has no effect on its scores.

| Controller | Complete routes | 95% interval | Walk 1 | Arc | Walk 2 | Turn | Walk 3 | Peak ° | End ° | Hit wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"""
    )
    checks = []
    for model in RULES["models"]:
        group = [x for x in data if x["model"] == model]
        ok = np.array([x["passed"] for x in group])
        checks.append(ok)
        low, high = interval(int(ok.sum()), count)
        parts = [
            str(sum(t["passed"] for t in column)) for column in zip(*(r["segments"] for r in group))
        ]
        means = [f"{np.mean([r[k] for r in group]):.2f}" for k in ("peak", "end")]
        print(
            "| "
            + " | ".join(
                [
                    model,
                    f"{ok.sum()}/{count}",
                    f"{low:.1%}–{high:.1%}",
                    *parts,
                    *means,
                    str(sum(x["wall"] for x in group)),
                ]
            )
            + " |"
        )
    a, b = checks
    print(
        f"""
Relative to Drive10, Straight gained {sum(~a & b)} and lost {sum(a & ~b)} of the paired routes.
The comparison used {sum(x["seconds"] for x in data):.0f} worker seconds."""
    )


if __name__ == "__main__":
    main()
