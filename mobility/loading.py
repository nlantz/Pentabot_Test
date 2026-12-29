"""Analyze floor gaps and contact force distribution. For diagnostics only."""

from .plant import Plant
from .pilot import settings
from .sequence import intervals
from workbench.driver import Command
import numpy as np
import argparse


def trace(plant, p, a, v):
    axis = np.array([np.cos(a), np.sin(a)])
    plant.reset(p)
    rows = []
    for i in range(-12, 95):
        plant.act(Command(0.02 * (i + 12), tuple(axis * v) if i >= 0 else (0.0, 0.0)))
        if i < 25:
            continue
        data = plant.w.data
        z = plant.summary[62:].reshape(-1, 3)
        rows.append(
            np.column_stack(
                (
                    z,
                    plant.summary[2:62].reshape(-1, 3),
                    np.full(20, plant.driver.gait.phase),
                    np.full(20, data.qpos[2]),
                    np.full(20, data.qvel[2]),
                )
            )
        )
    z = np.vstack(rows)
    gaps = intervals(z[:, 1] > 0)
    if not len(gaps):
        return [0.0] * 6 + [np.mean(abs(z[:, 5])), np.std(z[:, 7]) * 1000, np.std(z[:, 8])]
    times = gaps[:, 1] - gaps[:, 0]
    peaks = np.array([np.max(z[i:j, 2]) for i, j in gaps])
    return [
        len(times),
        times.sum(),
        times.max(),
        np.sum(times[peaks < 0.0001]),
        np.sum(times[peaks > 0.001]),
        peaks.max() * 1000,
        np.mean(abs(z[:, 5])),
        np.std(z[:, 7]) * 1000,
        np.std(z[:, 8]),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.30, 0.50, 0.70, 1.0])
    parser.add_argument("--angles", type=int, default=8)
    args = parser.parse_args()
    plant = Plant()
    print(
        "gaps, ms, longest gap ms, under 0.1 mm ms, over 1 mm ms, peak clearance mm, abs yaw, height SD mm, vertical speed SD"
    )
    for name in args.names:
        p = settings(name)
        for v in args.speeds:
            rows = np.array(
                [trace(plant, p, a, v) for a in np.arange(args.angles) * np.pi * 2 / args.angles]
            )
            print(name, v, np.round(rows.mean(axis=0), 3), flush=True)
