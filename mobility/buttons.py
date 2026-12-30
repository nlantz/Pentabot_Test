"""Check each physical keyboard setting on a combined direction and jump press."""

import argparse
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from . import benchmark
from .suite import plan, seed_for
from workbench.design import save
from time import monotonic


def check(job):
    name, speed, inverted, i = job
    seed = seed_for("train", "directional", 9200 + i)

    def request(spec, case, value):
        scene, spawn, parts = plan(spec, case, value)
        if inverted:
            spawn = plan(spec, "inverted", value)[1]
        button = parts[1][2]
        u = np.asarray(button["move"])
        button["move"] = tuple(speed * u / np.linalg.norm(u))
        return scene, spawn, parts

    before = benchmark.plan
    try:
        benchmark.plan = request
        return benchmark.trial(name, "directional", seed)
    finally:
        benchmark.plan = before


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--count", type=int, default=32)
    args = cli.parse_args()
    start = monotonic()
    folder = Path("runs/mobility/buttons") / args.name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"## {args.name} · directional jump from rest at keyboard speeds\n")
    print(
        "Live development inputs with simultaneous direction and jump, followed by release. Same randomized bearings, starting poses and first-flight requirements for each speed. These are separate training probes.\n"
    )
    print("| Orientation | Key | m/s | Passes | Air ms | Rise mm | Progress mm |")
    print("|---|---|---:|---:|---:|---:|---:|")
    with get_context("fork").Pool(args.workers) as pool:
        for inv in (False, True):
            for key, speed in enumerate((0.12, 0.30, 1.0), 1):
                rows = pool.map(check, [(args.name, speed, inv, i) for i in range(args.count)], 1)
                save(folder / f"{inv}-{key}.json", rows)
                metrics = [
                    np.mean([r["launch"].get(k, 0.0) for r in rows]) * 1000.0
                    for k in ("air_s", "com", "progress")
                ]
                print(
                    f"| {'inverted' if inv else 'upright'} | {key} | {speed:.2f} | {sum(x['passed'] for x in rows)}/{len(rows)} | "
                    + " | ".join(f"{x:.2f}" for x in metrics)
                    + " |",
                    flush=True,
                )
    print(f"\nElapsed {monotonic()-start:.1f} seconds with {args.workers} workers.")
