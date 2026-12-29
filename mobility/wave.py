"""Periodic foot trajectories tuned against instantaneous substep error."""

import numpy as np
from .search import options, optimize, episodes
from .plant import Plant


def init():
    global plant
    plant = Plant()


def evaluate(job):
    p, commands = job
    scores = []
    for cmds in commands:
        plant.reset(p)
        tr = []
        for j, cmd in enumerate(cmds):
            plant.act(cmd)
            if j >= 32:
                tr.append(plant.summary[2:62].copy().reshape(20, 3))
        trace = np.vstack(tr)
        err = trace - [*cmd.move, cmd.yaw]
        ratio = np.abs(err) / [0.15, 0.15, 0.33]
        count = np.mean(np.max(ratio, axis=1) > 1)
        rms = (ratio**2).mean() ** 0.5
        worst = np.max(ratio, axis=0).mean()
        bias = np.linalg.norm(np.mean(err, axis=0) / [0.055, 0.055, 0.13])
        loss = bias * 0.55 + worst * 0.48 + rms + count * 2 + plant.summary[0] * 0.002
        loss += max(plant.summary[1] - 0.004, 0) * 1000
        scores.append(loss)
    return float(np.mean(scores))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(1.6, 4.6),
        lift=(0.005, 0.044),
        height=(0.069, 0.144),
        radius=(0.22, 0.27),
        gyro=(-0.16, 0.26),
        turn=(1.0, 2.0),
        gain=(1.0, 2.0),
        stride=(0.085, 0.24),
        filter=(0.22, 0.65),
        lead=(-0.12, 0.13),
        shape=(0.6, 4.5),
        wave=(-0.24, 0.14),
        feed=(-0.2, 0.55),
    )
    optimize(
        args,
        bounds,
        [2.7, 0.019, 0.091, 0.25, 0.04, 1.39, 1.43, 0.17, 0.34, 0.0, 2.0, -0.06, 0.0],
        evaluate,
        lambda r, n: episodes(r, args.kind, n),
        init,
    )
