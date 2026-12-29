"""Quick substep diagnostics on training inputs only. No benchmark claims."""

from .pilot import settings
from .plant import Plant
from workbench.driver import Command
import numpy as np
import json, sys


def screen(p):
    plant = Plant()
    for x, y, z in [
        (0.0, 0.0, 1.0),
        (0.12, 0, 0),
        (0.3, 0, 0),
        (0, 0.3, 0),
        (0.25, 0, 1.0),
        (0.40, 0, 0),
        (0.6, 0, 0),
        (1.0, 0, 0),
        (0, 1.0, 0),
    ]:
        plant.reset(p)
        rows = []
        for j in range(95):
            plant.act(Command(0.02 * j, (x, y), z) if j >= 16 else Command(0.02 * j))
            if j >= 41:
                rows.append(plant.summary[2:62].copy().reshape(-1, 3))
        rows = np.vstack(rows)
        err = rows - [x, y, z]
        bad = np.any(abs(err) > [0.18, 0.18, 0.35], axis=1)
        longest = np.diff(np.flatnonzero(np.r_[True, bad, True])).max() - 1
        print(
            x,
            y,
            z,
            "mean",
            np.round(rows.mean(axis=0), 3),
            "max err",
            np.round(np.max(abs(err), axis=0), 3),
            "continuous ms",
            longest,
            flush=True,
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(name)
        screen(json.load(open(name)) if name.endswith(".json") else settings(name))
