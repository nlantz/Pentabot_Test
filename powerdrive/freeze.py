"""Bind a powered pilot, the inherited plant and the entire evaluation to one manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from mobility.selection import fingerprint, verify
from .scenarios import ROOT
from .model import profile


def digest(p):
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()


def manifest(name):
    if verify() != "drive10":
        raise ValueError("Unexpected baseline")
    base = fingerprint()
    recorded = json.loads(Path("mobility/selection.sha256.json").read_text())
    for path, val in recorded.items():
        if base.get(path) != val:
            raise ValueError("Stock build changed: " + path)
    files = [
        *ROOT.glob("*.py"),
        ROOT / "servo.c",
        ROOT / "vertical.json",
        ROOT / "rules.json",
        *ROOT.glob("profiles/*.json"),
        *ROOT.glob("recipes/*.json"),
        *ROOT.glob("exports/*.json"),
        Path("requirements-rl.txt"),
        Path("drive-powered"),
        Path("mobility/controllers/drive10.json"),
        Path("mobility/selection.sha256.json"),
    ]
    for path in sorted(files):
        relative = str(path.resolve().relative_to(Path.cwd()))
        base[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    p = profile(name)
    if p.get("high_default") or not {"boost", "inverted_boost"} <= p.keys():
        raise ValueError("Both driver options are required. Quick is the default.")
    return dict(name=name, config=digest(p), high=digest(dict(p, high_default=True)), sources=base)


def check():
    saved = json.loads((ROOT / "lock.json").read_text())
    latest = manifest(saved["name"])
    if saved != latest:
        raise ValueError("Powered experiment changed after selection")
    return latest["name"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--select")
    a = cli.parse_args()
    if a.select:
        data = manifest(a.select)
        cache = Path("runs/powerdrive/scores")
        if list(cache.glob("*/final/*.json")):
            raise ValueError("Final scores already exist")
        with (ROOT / "lock.json").open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    print("Verified", check())
