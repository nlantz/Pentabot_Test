"""Record physical drives of the same human inputs, preserving world and wall contacts."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from workbench.driver import Command
from workbench.play import tally
from .benchmark import build
from .evidence import read


def replay(name):
    folder = Path("mobility/replays")
    inputs = read(folder / "driving-input.json.gz")
    g = build(name, inputs["scene"], inputs["seed"])
    np.testing.assert_allclose(g.initial, inputs["initial"], atol=1.0e-9, rtol=0)
    for item in inputs["frames"]:
        g.tick(Command(**item["cmd"]))
    destination = folder / f"{name}-human.json.gz"
    record = dict(g.record(), candidate=name)
    if not destination.exists():
        destination.write_bytes(
            gzip.compress(
                json.dumps(record, separators=(",", ":"), default=lambda x: x.item()).encode(), mtime=0
            )
        )
    expected = read(destination)
    tally(expected)
    for frame, old in zip(record["frames"], expected["frames"], strict=True):
        assert frame["skill"] == old["skill"]
        for key in ("action", "qpos", "velocity"):
            np.testing.assert_allclose(frame[key], old[key], rtol=0.0, atol=1.0e-7)
    print(name, len(record["frames"]), destination, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    for name in cli.parse_args().names:
        replay(name)
