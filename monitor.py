"""Watch a Pentabot training CSV without importing the simulator or trainer."""

import argparse
import csv
from pathlib import Path
import time


def status(run: Path | None) -> str:
    if run is None:
        log = max(Path("runs").glob("*/progress.csv"),
                  key=lambda p: p.stat().st_mtime, default=None)
    else:
        log = run / "progress.csv"
    if log is None or not log.is_file():
        return f"Waiting for {log or 'runs/*/progress.csv'}"
    updated = log.stat().st_mtime
    with log.open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if None not in r.values() and (r.get("time/total_timesteps") or r.get("clearance_mm"))]
    if not rows:
        return f"Waiting for the first rollout in {log}"
    latest = rows[-1]
    age = max(0, int(time.time() - updated))
    if latest.get("clearance_mm"):
        state = "complete" if (log.parent / "jump.json").exists() else f"log updated {age}s ago"
        return (f"{log.parent} | jump stage {latest['stage']} | generation {latest['generation']} | "
                f"selected clearance {float(latest['clearance_mm']):.1f} mm | {state}")
    if latest.get("selection_cost"):
        checkpoint_path = log.parent / latest["checkpoint"]
        return (f"{checkpoint_path} | generation {latest['generation']} | "
                f"{int(latest['time/total_timesteps']):,} steps | {latest['time/fps']} steps/s | "
                f"selection cost {float(latest['selection_cost']):.5f} | log updated {age}s ago")
    reward = latest.get("rollout/ep_rew_mean")
    mean = f"{float(reward):.2f}" if reward else "pending"
    saves = sorted(log.parent.glob("step-*/run.json"))
    checkpoint = saves[-1].parent.name if saves else "pending"
    return (f"{log.parent} | {int(latest['time/total_timesteps']):,} steps | "
            f"{latest['time/fps']} steps/s | mean return {mean} | "
            f"saved {checkpoint} | log updated {age}s ago")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="Run directory (default: newest CSV)")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    try:
        while True:
            print(status(args.run), flush=True)
            if args.once:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
