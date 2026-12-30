"""Combine independently trained pieces without altering already scored candidates."""

from pathlib import Path
import argparse
from .pilot import settings
from .reproduce import ROOT
from .sprint import config
from .middle import config as interpolate
from workbench.design import save


def combine(base, speed=None, middle=None, **components):
    p = settings(base)
    if speed:
        p = config(p, settings(speed))
    if middle:
        p = interpolate(p, settings(middle))
    for key, name in components.items():
        if name is not None:
            p[key] = settings(name)
    return p


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--base", default="puppet8")
    for key in ("speed", "middle", "pulse", "planting", "start", "grip", "rebound", "steer"):
        cli.add_argument("--" + key)
    opts = vars(cli.parse_args())
    path = ROOT.parent / "controllers" / (opts.pop("name") + ".json")
    p = combine(**opts)
    if path.exists() and settings(path.stem) != p:
        raise ValueError("Choose a fresh candidate name")
    save(path, p)
