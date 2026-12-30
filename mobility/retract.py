"""Coordinate the return from a wide brace using the original joint slew budget."""

import numpy as np
from workbench.driver import Command
from .pilot import settings
from .plant import Plant
from .search import options, optimize


def transition(d, target):
    # Move through feasible points along each leg's return path. A joint
    # that would saturate slows the others instead of dropping the toe.
    p = d.params["release_hold"]
    cfg = d.config
    start = d.reference.reshape(5, 3)
    goal = target.reshape(5, 3)
    delta = goal - start
    limit = cfg["slew"]
    scale = np.minimum(1.0, limit / np.maximum(1.0e-6, np.max(abs(delta), axis=1)))
    result = start + delta * scale[:, None]
    phase = np.minimum(1.0, np.max(abs(delta), axis=1) / 0.35)
    result[:, 1] += np.sign(start[:, 2]) * p["press"] * phase
    if d.active == "drive" and np.all(scale > 0.999):
        d.folding = False
    return result.ravel()


def init():
    global plant, base
    base = settings("puppet9")
    plant = Plant()


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.uniform(0.0, 0.36),
            r.choice([-1.0, 0.0, 1.0]),
            int(r.integers(8, 35)),
            int(r.integers(5, 31)),
            r.uniform(-0.018, 0.018, 15),
            int(r.integers(0, 8)),
            r.uniform(-np.pi, np.pi),
            i % 5 == 0,
        )
        for i in range(n)
    ]


def trial(code, e):
    a, v, yaw, run, hold, noise, pause, b, directional = e
    plant.reset(code, pose=plant.w.neutral + noise)
    u = np.array([np.cos(a), np.sin(a)])
    out = np.array([np.cos(b), np.sin(b)])
    tr = []
    for j in range(-run, hold + pause + 18):
        if j < 0:
            cmd = Command(0.02 * (run + j), tuple(v * u), yaw)
        elif j < hold:
            cmd = Command(0.02 * (run + j), tuple(0.3 * u) if directional else (0.0, 0.0), brace=True)
        elif j < hold + pause:
            cmd = Command(0.02 * (run + j), cancel=j == hold)
        else:
            cmd = Command(0.02 * (run + j), tuple(0.3 * out))
        plant.act(cmd)
        if j >= hold - 2:
            d = plant.w.data
            tr.append(
                [
                    d.qpos[2],
                    d.qvel[2],
                    np.linalg.norm(d.qvel[3:5]),
                    plant.summary[60],
                    plant.summary[63::3].mean(),
                ]
            )
    z = np.array(tr)
    return (
        max(0.064 - z[:, 0].min(), 0) * 90
        + abs(z[:, 1]).mean()
        + z[:, 2].mean() * 0.25
        + 0.5 * z[:, 4].mean()
        + max(0.0, plant.summary[1] - 0.004) * 1000
    )


def cost(job):
    p, batch = job
    policy = dict(base, release_hold=p)
    values = [trial(policy, e) for e in batch]
    return float(np.mean(values) + 0.2 * max(values))


if __name__ == "__main__":
    args = options()
    optimize(
        args,
        dict(press=(-0.024, 0.035), span=(0.27, 0.332), height=(0.076, 0.103)),
        [0.003, 0.305, 0.083],
        cost,
        make,
        init,
    )
