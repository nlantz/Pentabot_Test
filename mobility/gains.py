"""Reduce heading corrections during steady tracking, retain them under braking."""

from .pilot import settings
from workbench.design import save
from pathlib import Path
import numpy as np


def schedule(g, command):
    p = g.params
    cfg = p["gain_schedule"]
    fast = p["heading"]
    calm = cfg["steady"]
    # The filtered request is already known before the current decision.
    # Never look ahead to the next driver input.
    change = np.linalg.norm(g.velocity - command)
    drift = abs(getattr(g, "azimuth", 0.0))
    blend = np.clip(max(change / cfg["step"], drift / cfg["error"]), 0.0, 1.0)
    mix = cfg["scale"] * (1.0 - blend)
    return {k: val + mix * (calm[k] - val) for k, val in fast.items()}


if __name__ == "__main__":
    base = settings("drive7")
    for i, (step, error, scale) in enumerate(
        [(0.27, 0.065, 1.0), (0.53, 0.157, 1.0), (0.30, 0.12, 0.6), (0.45, 0.32, 1.0)], 1
    ):
        cfg = dict(step=step, error=error, scale=scale, steady=settings("drive6")["heading"])
        save(Path(f"mobility/controllers/adapt{i}.json"), dict(base, gain_schedule=cfg))
