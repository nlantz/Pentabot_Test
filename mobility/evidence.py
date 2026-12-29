"""Recreate recorded validation trajectories from the frozen start and exogenous inputs."""

import argparse
import gzip
import json
from pathlib import Path
import tempfile
import numpy as np
from .suite import seed_for
from .benchmark import trial
from workbench.play import tally


def render(candidate, key, index, folder):
    seed = seed_for("validation", key, index)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "record.json"
        result = trial(candidate, key, seed, replay=raw)
        record = json.loads(raw.read_bytes())
        tally(record)
        record["candidate"] = candidate
        record["index"] = index
        label = "pass" if result["passed"] else "fail"
        path = folder / f"{candidate}-{key}-{index}-{label}.json.gz"
        path.write_bytes(gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0))
        print(path, flush=True)
    return path


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)


def verify(path):
    saved = read(path)
    with tempfile.TemporaryDirectory() as tmp:
        actual = read(render(saved["candidate"], saved["benchmark"]["case"], saved["index"], Path(tmp)))
    assert saved["benchmark"]["result"]["passed"] == actual["benchmark"]["result"]["passed"]
    assert len(saved["frames"]) == len(actual["frames"])
    for old, new in zip(saved["frames"], actual["frames"]):
        assert old["cmd"] == new["cmd"]
        assert old["skill"] == new["skill"]
        for key in ("qpos", "action", "velocity"):
            np.testing.assert_allclose(old[key], new[key], atol=1e-7, rtol=0)
    print("Reproduced", len(actual["frames"]), "ticks", path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("cases", nargs="+")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, default=Path("mobility/replays"))
    args = p.parse_args()
    for key in args.cases:
        path = render(args.candidate, key, args.index, args.out)
        if args.verify:
            verify(path)
