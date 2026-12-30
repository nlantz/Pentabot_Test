"""Independently measure the active motor constraints at each millisecond."""

from multiprocessing import get_context
import argparse
import numpy as np
from . import benchmark
from .suite import G, seed_for


def assess(job):
    name, key, index = job
    original = benchmark.build
    history = []

    def build(*args):
        game = original(*args)
        w = game.world
        record = w.bus.measure

        def log(data):
            record(data)
            b = w.bus
            history.append(
                np.stack(
                    [
                        b.torque_limited,
                        b.speed_limited,
                        b.power_limited,
                        np.abs(b.speed) >= b.cfg["speed"],
                        np.abs(b.requested - b.applied),
                    ],
                    axis=0,
                )
            )

        w.bus.measure = log
        return game

    try:
        benchmark.build = build
        result = benchmark.trial(name, key, seed_for("validation", key, index))
    finally:
        benchmark.build = original
    x = np.stack(history)
    assert np.isclose(x[:, 0].mean(), result["torque_clip"])
    return x.reshape(len(x), 5, 5, 3).mean(axis=(0, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--workers", default=3, type=int)
    args = cli.parse_args()
    print(
        """# Which motor constraints are active?

Each row averages 16 live development trials. Each triple gives shoulder yaw,
hip pitch and knee, in order. The percentages use all 1 ms samples of all
five legs over the full trial, including initial settling. A request above
stall can also be limited by speed. The speed envelope reduces available
torque during driving and permits braking. Reaching no-load speed includes
passively backdriven joints. The last column includes any time the controller
deliberately coasts. No limit or actuator behavior is changed here.

| Controller | Movement | Above stall % | Speed envelope % | Bus limit % | At or above 6 rad/s % | Mean absolute requested minus applied Nm |
|---|---|---:|---:|---:|---:|---:|"""
    )
    n = G["trials"]["validation"]
    for name in args.names:
        if name == "original":
            benchmark.baseline()
        with get_context("fork").Pool(args.workers) as pool:
            for k in (
                "walk0",
                "walk90",
                "turn",
                "arc",
                "analog",
                "run",
                "inverted",
                "inverted_run",
                "running",
                "standing",
                "climb",
            ):
                rows = pool.map(assess, [(name, k, i) for i in range(n)], 1)
                x = np.mean(rows, axis=0)
                x[:4] *= 100
                cols = [" / ".join(f"{val:.3f}" for val in v) for v in x]
                print(f"| {name} | {k} | " + " | ".join(cols) + " |", flush=True)
