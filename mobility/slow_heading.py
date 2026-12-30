"""Independent development experiment on drift during longer walks."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import json
import numpy as np

from . import benchmark, extra
from .evidence import read
from .matrix import collect
from .selection import verify
from .suite import CASES, G, plan
from .stride import Stride
from .plant import Plant, compile_backend
from .pilot import settings
from workbench.driver import Command
from workbench.design import PERIOD

SEED = 9600000
N = 128
ROOT = Path("runs/mobility/slow_heading")


class Continuous(Stride):
    def target(self, move, yaw, samples):
        self.tracking = True
        return super().target(move, yaw, samples)


class Straight(Stride):
    """Engage on straight movement and yield to low-speed steering requests."""

    def target(self, move, yaw, samples):
        if yaw and np.linalg.norm(move) <= 0.38:
            self.tracking = False
            self.azimuth = self.trim = self.smoothed = self.requested_turn = 0.0
        elif any(move):
            self.tracking = True
        return super().target(move, yaw, samples)


def paired(i):
    seed = SEED + i
    rng = np.random.default_rng(seed)
    _, spawn, _ = plan(benchmark.SPEC, "analog", seed)
    pose = engine.w.neutral + rng.uniform(-G["initial_joint_rad"], G["initial_joint_rad"], 15)
    motion = [(0.0, 0.0)] * 32
    for _ in range(5):
        a = rng.uniform(-np.pi, np.pi)
        speed = rng.uniform(0.18, 0.36)
        duration = int(rng.integers(36, 96))
        for b in [a, a + np.pi + rng.uniform(-0.28, 0.28)]:
            motion += [(speed * np.cos(b), speed * np.sin(b))] * duration
            motion += [(0.0, 0.0)] * int(rng.integers(0, 36))
    motion += [(0.0, 0.0)] * 32
    values = []
    for always in (False, True):
        engine.reset(params, pose=pose, **spawn)
        if always:
            engine.driver.gait = variant(engine.w, params)
        a = []
        gyro = []
        error = []
        contact = False
        for t, move in enumerate(motion):
            engine.act(Command(t * PERIOD, move))
            w = engine.w
            a.append(np.arctan2(w.data.xmat[1, 3], w.data.xmat[1, 0]))
            gyro.append(w.sensors.inspect()["imu"]["value"][5])
            error.append(np.linalg.norm(engine.summary[2:62].reshape(-1, 3)[:, :2].mean(0) - move))
            contact |= bool(engine.walls.any())
        heading = np.unwrap(a)
        delta = heading[-1] - heading[0]
        values.append(
            [
                np.degrees(abs(delta)),
                np.degrees(max(abs(heading - heading[0]))),
                np.degrees(abs(delta - PERIOD * sum(gyro))),
                np.mean(abs(np.array(gyro))),
                np.mean(error),
                contact,
            ]
        )
    return values


def initialize(name):
    global engine, params
    engine = Plant()
    params = settings(name)


def sample(row):
    case = row["case"]
    seed = row["seed"]
    path = ROOT / f"{case}-{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    start = monotonic()
    build, schedule = benchmark.build, benchmark.plan

    def fresh(*args):
        game = build(*args)
        game.driver.gait = variant(game.world, game.params)
        return game

    try:
        benchmark.build = fresh
        if case in extra.CASES:
            benchmark.plan = lambda spec, _, s: extra.schedule(spec, case, s)
        score = benchmark.trial(row["candidate"], extra.CASES.get(case, case), seed)
    finally:
        benchmark.build, benchmark.plan = build, schedule
    score.update(seconds=monotonic() - start, seed=seed, case=case)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(score, default=lambda x: x.item(), allow_nan=False))
    tmp.replace(path)
    return score


def main():
    global ROOT, variant, SEED
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--straight", action="store_true")
    args = cli.parse_args()
    variant = Straight if args.straight else Continuous
    column = "Straight" if args.straight else "Always"
    description = (
        "when translating straight, with feedback reset for low-speed turns"
        if args.straight
        else "from the first decision"
    )
    if args.straight:
        ROOT = ROOT.parent / "straight_heading"
        SEED = 9700000
    start = monotonic()
    name = verify()
    ROOT.mkdir(exist_ok=True, parents=True)
    compile_backend()
    print(
        f"""# Heading feedback at walking speed

The selected {name} activates its additional integrated yaw correction after a
speed request above 0.38 m/s. Compare the exact same gains enabled
{description}. No fitting. The experiment is separate from the
selected model and does not evaluate any final seed.

Re-drive 128 new, matched upright routes with ten movements apiece, no
turn requests, random headings, stops and imperfect reversals between 0.18
and 0.36 m/s. Seeds {SEED}–{SEED+N-1} on the accelerated training plant.
End and peak are mean absolute heading errors relative to initial heading.
Gyro mismatch compares integrated 50 Hz body yaw with the actual heading
change. Speed error is the average norm of the body velocity error,
including stops. Wall counts drives reaching a wall.

| Mode | End ° | Peak ° | Gyro mismatch ° | Mean absolute yaw rad/s | Speed error m/s | Wall |
|---|---:|---:|---:|---:|---:|---:|""",
        flush=True,
    )
    with get_context("fork").Pool(args.workers, initialize, (name,)) as pool:
        samples = np.array(pool.map(paired, range(N), 1))
        np.save(ROOT / "paired.npy", samples)
        for k, mode in enumerate(("Selected", column)):
            cols = [f"{x:.4f}" for x in samples[:, k, :5].mean(0)]
            print(
                "| " + " | ".join([mode, *cols, str(int(samples[:, k, -1].sum()))]) + " |", flush=True
            )
        print(
            f"""
{column} had lower absolute ending error in {sum(samples[:,1,0]<samples[:,0,0])}/{N} matched drives.

Live simulations of the same 16 development starts per case.
Gains and losses count individual trials changing status. Neither column
reports a new held-out result.

| Case | Selected | {column} | Gained | Lost |
|---|---:|---:|---:|---:|""",
            flush=True,
        )
        sec = 0.0
        for case in [*CASES, *extra.CASES]:
            old = collect(name, "validation", case)
            new = pool.map(sample, old, 1)
            sec += sum(r["seconds"] for r in new)
            assert all((a["case"], a["seed"]) == (b["case"], b["seed"]) for a, b in zip(old, new))
            switched = np.array([[a["passed"], b["passed"]] for a, b in zip(old, new)])
            a, b = switched.T
            print(f"| {case} | {sum(a)}/16 | {sum(b)}/16 | {sum(~a & b)} | {sum(a & ~b)} |", flush=True)
    source = read(Path(__file__).with_name("replays") / "driving-input.json.gz")
    game = benchmark.build(name, source["scene"], source["seed"])
    game.driver.gait = variant(game.world, game.params)
    angles = []
    for frame in source["frames"]:
        fields = frame["cmd"].copy()
        fields["move"] = tuple(np.asarray(fields["move"]) * 0.30)
        game.tick(Command(**fields))
        m = game.world.data.xmat[1]
        angles.append(np.arctan2(m[3], m[0]))
    yaw = np.degrees(np.unwrap(angles))
    print(
        f"""
On the [recorded keyboard timings](ROUTE.md) at key 2, {column} feedback
gave {yaw[-1]:+.2f}° ending heading with {max(abs(yaw)):.2f}° peak error.
The development sweep took {sec:.1f} worker seconds. The experiment took
{monotonic()-start:.1f} elapsed seconds with {args.workers} workers."""
    )


if __name__ == "__main__":
    main()
