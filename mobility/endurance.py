"""Long, imperfect driver inputs on one continuously simulated spawn per route."""

import argparse
from pathlib import Path
import json
from multiprocessing import get_context
from time import monotonic
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from workbench.driver import Command
from workbench.design import save
from .benchmark import SPEC
from .pilot import game


def route(seed, n):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi)
    inverted = bool(seed % 2)
    rotation = Rotation.from_euler(
        "ZYX", [theta, rng.uniform(-0.042, 0.042), np.pi * inverted + rng.uniform(-0.042, 0.042)]
    )
    spawn = dict(
        orientation=rotation.as_quat()[[3, 0, 1, 2]],
        clearance=rng.uniform(0.003, 0.02),
        xy=rng.uniform(-0.62, 0.62, 2),
        seed=seed,
    )
    noise = rng.uniform(-0.018, 0.018, 15)
    commands = []
    heading = 0.0
    for j in range(n):
        heading += rng.choice([np.pi, rng.uniform(-np.pi, np.pi)])
        speed = rng.choice([0.0, 0.3, 0.3, 1.0, rng.uniform(0.05, 0.99)])
        yaw = rng.choice([0.0, 0.0, 0.0, 1.0, -1.0, rng.uniform(-1.0, 1.0)])
        length = int(rng.integers(5, 82))
        move = tuple(speed * np.array([np.cos(heading), np.sin(heading)]))
        action = rng.choice(
            ["drive", "jump", "double", "brace", "climb", "cancel"],
            p=[0.54, 0.14, 0.10, 0.09, 0.07, 0.06],
        )
        second = int(rng.integers(2, 29))
        for k in range(length):
            commands.append(
                Command(
                    0.02 * len(commands),
                    move,
                    yaw,
                    jump=(
                        action in ("jump", "double") and k == 0 or action == "double" and k == second
                    ),
                    brace=action == "brace",
                    climb=action == "climb",
                    cancel=action == "cancel" and k == 0,
                )
            )
    return spawn, noise, commands


def measure(job):
    name, index, n = job
    folder = Path("runs/mobility/endurance") / name
    file = folder / f"{n}-{index}.json"
    if file.exists():
        return json.loads(file.read_text())
    seed = 1354000 + index
    spawn, noise, stream = route(seed, n)
    g = game(SPEC, name, scene="empty" if index % 4 < 2 else "obstacle", seed=seed)
    w = g.world
    w.reset(w.neutral + noise, **spawn)
    metrics = []
    requested = Counter()
    previous = g.driver.active
    wall_allowed = False
    start = monotonic()
    for command in stream:
        reference = w.target.copy()
        g.tick(command)
        d = g.driver
        if command.jump:
            requested["press"] += 1
        if command.cancel or command.brace or command.climb or d.active == "drive":
            wall_allowed = False
        if d.active == "launch" and previous != "launch":
            assert command.jump, command
            requested["launch"] += 1
            wall_allowed = False
        if d.pushed == command.t:
            assert command.jump and d.jumped < command.t, command
            wall_allowed = True
            requested["second"] += 1
        if d.active == "wall":
            assert wall_allowed, command
        assert (d.active == "brace") == command.brace
        assert (d.active == "climb") == command.climb
        assert not command.cancel or d.active == "drive"
        assert np.max(abs(w.target - reference)) <= 0.12000001
        assert not w.data.qfrc_applied.any() and not w.data.xfrc_applied.any()
        assert w.bus.draw.sum() <= 90.000001
        previous = d.active
        metrics.append(
            [
                float(np.arccos(min(1.0, abs(w.data.xmat[1, 8])))) * 180.0 / np.pi,
                max([0.0] + [r["depth"] for r in w.events if r["phase"] != "end"]),
                w.data.qpos[2],
            ]
        )
    z = np.asarray(metrics)
    item = dict(
        index=index,
        inverted=bool(index % 2),
        scene=w.scene,
        ticks=len(stream),
        seed=seed,
        presses=requested["press"],
        launches=requested["launch"],
        second=requested["second"],
        tilt=float(z[:, 0].max()),
        depth=float(z[:, 1].max()),
        low=float(z[:, 2].min()),
        energy=w.bus.report()["electrical_J"],
        seconds=monotonic() - start,
    )
    save(file, item)
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--segments", type=int, default=128)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    print("##", args.name, "· continuous live stress drives\n")
    print(
        "Each route has",
        args.segments,
        "random driver segments, including abrupt reversals, early, late and missing second presses, cancels and holds. Launch and second counts are accepted requests. This checks command authority and stability. It gives no maneuver credit.\n",
    )
    print(
        "| Seed | Start | Scene | Simulated s | Presses | Launches | Second presses | Peak tilt ° | Max contact depth mm | Lowest body center mm | Energy J | Worker s |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    with get_context("fork").Pool(args.workers) as pool:
        for r in pool.imap(measure, [(args.name, i, args.segments) for i in range(args.count)]):
            print(
                f"| {r['seed']} | {'inverted' if r['inverted'] else 'upright'} | {r['scene']} | {r['ticks']*.02:.2f} | {r['presses']} | {r['launches']} | {r['second']} | {r['tilt']:.1f} | {1000*r['depth']:.2f} | {1000*r['low']:.1f} | {r['energy']:.1f} | {r['seconds']:.1f} |",
                flush=True,
            )
