"""Publish the first observed success and failure for each listed input, without cherry picking."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mobility.evidence import read
from workbench.play import tally
from .evaluate import trial, variant
from .report import records, check_name
from .scenarios import ROOT

CASES = (
    "standing",
    "inverted_jump",
    "directional",
    "landing_drive",
    "walking_jump",
    "turn_jump",
    "arc_jump",
    "warm_inverted",
    "inverted_directional",
    "running",
    "run_landing",
    "wall",
    "inverted_wall",
    "wall_drive",
    "no_second",
    "inverted_no_second",
    "run",
    "sprint",
    "obstacle_standing",
    "obstacle_running",
)


def reproduce(name, key, row, high):
    run, p = variant(name, high)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "trial.json"
        trial(p, key, row["seed"], replay=path)
        record = read(path)
    tally(record)
    info = record["benchmark"]
    info.update(case=key, name=run, split=row["split"], high=high)
    if not info["result"].items() <= row.items():
        raise ValueError(f"Metrics differ on replay of {key} {row['seed']}")
    return record


def publish(name, split, folder, verify, cases):
    folder.mkdir(parents=True, exist_ok=True)
    for high, keys in [
        (False, cases),
        (True, [k for k in cases if k in ("standing", "inverted_jump", "warm_inverted")]),
    ]:
        for key in keys:
            seen = set()
            for row in records(name, key, split, high):
                passed = row["passed"]
                if passed in seen or "error" in row:
                    continue
                seen.add(passed)
                prefix = "high-" if high else ""
                label = "pass" if passed else "fail"
                path = folder / f"{prefix}{key}-{label}.json.gz"
                record = reproduce(name, key, row, high)
                path.write_bytes(
                    gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0)
                )
                if verify:
                    original = read(path)
                    again = reproduce(name, key, row, high)
                    # Machine time varies between runs. Compare every physical and command field.
                    for frame in original["frames"] + again["frames"]:
                        frame.pop("inference_ms")
                    if original["frames"] != again["frames"]:
                        raise ValueError(f"Replay frames differ in {path}")
                print(path.name, row["seed"], len(record["frames"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--validation", metavar="NAME")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--cases", nargs="+", default=CASES)
    args = cli.parse_args()
    if args.validation and not args.out:
        cli.error("Use --out for validation previews")
    publish(
        args.validation or check_name(),
        "validation" if args.validation else "final",
        args.out or ROOT / "replays",
        args.verify,
        args.cases,
    )
