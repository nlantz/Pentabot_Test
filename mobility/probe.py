"""One-variable probes against the original contact reference and the calibrated plant."""

import argparse
import numpy as np
from .benchmark import SPEC, baseline
from workbench.play import Round
from workbench.driver import Command


def measure(mode, cmd):
    if mode in ("original", "zero", "sweep"):
        from .pilot import Zero

        g = Round(SPEC, baseline() if mode == "original" else {"drive": Zero()}, "empty")
        if mode == "sweep":
            support = g.driver.drive.support
            g.driver.drive.support = lambda contact, v: support(contact, 2.38 * v)
    else:
        from .pilot import game

        g = game(SPEC, mode)
    w = g.world
    trace = []
    for i in range(105):
        g.tick(Command(g.time, tuple(cmd[:2]), cmd[2]) if i >= 15 else Command(g.time))
        d = w.data
        v = d.xmat[1].reshape(3, 3)[:2, :2].T @ d.qvel[:2]
        trace.append(
            [
                *v,
                d.qvel[5],
                np.linalg.norm(d.qvel[3:5]),
                np.mean(np.abs(w.target - d.qpos[7:])),
                *w.sensors.inspect()["switches"]["value"],
            ]
        )
    trace = np.asarray(trace[40:])
    return np.round(
        [
            *trace[:, :3].mean(axis=0),
            *trace[:, :3].std(axis=0),
            *trace[:, 3:5].mean(axis=0),
            trace[:, 5:].mean(axis=0).min(),
            w.bus.report()["W_mean"],
        ],
        3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+")
    print("vx vy yaw std(x y yaw) wobble abs_error min_contact W")
    for mode in p.parse_args().modes:
        for cmd in [(0.30, 0, 0), (0, 0, 1), (1, 0, 0)]:
            print(mode, cmd, measure(mode, cmd), flush=True)
