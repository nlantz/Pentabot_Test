"""Matched ablations of the learned residuals and steering on fresh training drives."""

from pathlib import Path
from time import monotonic
from multiprocessing import get_context
import argparse
import numpy as np
from . import check, driving, human
from .pilot import settings
from .plant import compile_backend
from workbench.design import save


def measure(item):
    code, index = item
    run = check.measure((code, "run", index))["segments"][0]
    mid = check.measure((code, "analog", index))["segments"][0]
    return [
        run["mean"],
        run["spin"],
        run["side"],
        run["air"],
        run["sustain"],
        float(mid["sustain"] >= 500),
        mid["spin"],
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--count", type=int, default=144)
    args = cli.parse_args()
    start = monotonic()
    folder = Path("runs/mobility/ablation") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    compile_backend()
    record = human.read("mobility/replays/driving-input.json.gz")
    print("## Matched removals from", args.name, "\n")
    print(
        f"Each row uses {args.count} training runs and {args.count} analog requests, plus 48 continuous routes and the user's recording. Run air time is total unsupported time per command. Tracking time is the longest uninterrupted interval. The analog count uses the 500 ms joint velocity, yaw and contact check. These are diagnostic probes. They confer no benchmark credit.\n"
    )
    print(
        "| Omitted | Run m/s | Run yaw rad/s | Lateral m/s | Air ms | Tracking ms | Analog count | Analog yaw rad/s | Route drift ° | Recorded speed m/s | Net ° | Wall ticks |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def init():
        check.init()
        driving.init()

    with get_context("fork").Pool(args.workers, init) as pool:
        for omit in (
            "none",
            "shared",
            "feet",
            "shared feet",
            "heading",
            "paired_ripple",
            "bridge_swing",
        ):
            p = settings(args.name)
            if omit != "none":
                for k in omit.split():
                    del p[k]
            motion = pool.map(measure, [(p, i + 7600) for i in range(args.count)], 4)
            trips = pool.map(driving.drive, [(p, i + 560) for i in range(48)], 2)
            own = human.measure(p, record)
            own.pop("name")
            save(folder / f"{omit}.json", dict(motion=motion, trips=trips, recording=own))
            x = np.mean(motion, axis=0)
            print(
                f"| {omit} | {x[0]:.3f} | {x[1]:.3f} | {x[2]:.3f} | {x[3]:.1f} | {x[4]:.1f} | {x[5]*args.count:.0f} | {x[6]:.3f} | {np.mean([r['drift'] for r in trips]):.2f} | {own['speed']:.3f} | {own['net_rotation']:.2f} | {own['wall_ticks']} |",
                flush=True,
            )
    print(f"\nElapsed time {monotonic()-start:.1f} s using {args.workers} pool workers.")
