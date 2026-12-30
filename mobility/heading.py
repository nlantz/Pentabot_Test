"""Reject accumulated yaw error while braking and changing direction."""

import numpy as np
from workbench.design import PERIOD
from workbench.driver import Command
from .search import options, optimize
from .plant import Plant
from .pilot import settings


def observe(g, p, command, sample):
    # Only activate this additional feedback after a fast translation.
    # Track the integral of requested angular velocity even when braking.
    if np.linalg.norm(command[:2]) > 0.38:
        g.tracking = True
    if not getattr(g, "tracking", False):
        return 0.0
    error = sample - getattr(g, "requested_turn", 0.0)
    g.requested_turn = command[2]
    g.azimuth = np.clip(getattr(g, "azimuth", 0.0) * p["memory"] + error * PERIOD, -0.5, 0.5)
    smooth = getattr(g, "smoothed", 0.0)
    g.smoothed = smooth + p["band"] * (error - smooth)
    return np.clip(-g.azimuth * p["correct"] - g.smoothed * p["speed"], -0.8, 0.8)


def reaction(g, p, desired):
    if not getattr(g, "tracking", False):
        return
    # Keep an azimuthal offset on the feet through the brake, dissipating
    # spin via ordinary hip servo reactions on grounded legs.
    rest = max(0.0, 1.0 - np.linalg.norm(g.velocity) / 0.55)
    g.trim = np.clip(
        getattr(g, "trim", 0.0) * (1.0 - p["unwind"] * (1.0 - rest))
        + g.smoothed * p["brake"] * rest * PERIOD,
        -0.20,
        0.20,
    )
    desired[::3] += g.trim + rest * (p["damp"] * g.smoothed + p["spring"] * g.azimuth)


def init():
    global base, plant
    base = settings("puppet9")
    plant = Plant()


def make(r, n):
    batch = []
    for _ in range(n):
        a = r.uniform(-np.pi, np.pi)
        b = a + r.choice([-1.0, 1.0]) * r.uniform(1.0, np.pi)
        cmds = []
        for angle in (a, b):
            u = np.array([np.cos(angle), np.sin(angle)])
            speed = r.choice([1.0, 1.0, 1.0, r.uniform(0.6, 1.0)])
            yaw = r.choice([0.0, 0.0, 0.0, 0.0, r.uniform(-0.8, 0.8)])
            cmds.extend([(u * speed, yaw)] * int(r.integers(29, 61)))
            cmds.extend([(np.zeros(2), 0.0)] * int(r.integers(0, 23)))
        cmds.extend([(np.zeros(2), 0.0)] * 16)
        batch.append((cmds, r.uniform(-0.018, 0.018, 15)))
    return batch


def test(code, item):
    commands, noise = item
    plant.reset(code, pose=plant.w.neutral + noise)
    turn = 0.0
    tr = []
    for j in range(-14, len(commands)):
        v, yaw = commands[j] if j >= 0 else (np.zeros(2), 0.0)
        plant.act(Command(0.02 * (j + 14), tuple(v), yaw))
        if j < 0:
            continue
        z = plant.summary[2:62].reshape(-1, 3)
        turn += (z[:, 2].mean() - yaw) * 0.02
        velocity = z[:, :2].mean(axis=0)
        tr.append(
            [
                turn,
                np.linalg.norm(velocity - v),
                np.mean(abs(z[:, 2] - yaw)),
                np.linalg.norm(plant.w.data.qvel[3:5]),
            ]
        )
    tr = np.abs(np.array(tr))
    return float(
        6 * tr[:, 0].mean()
        + 4 * tr[-1, 0]
        + 3 * tr[:, 0].max()
        + 3 * tr[:, 1].mean()
        + tr[:, 2].mean() * 0.78
        + 0.13 * tr[:, 3].mean()
        + max(0.0, plant.summary[1] - 0.004) * 900
    )


def evaluate(job):
    p, batch = job
    code = dict(base, heading=p)
    costs = np.array([test(code, item) for item in batch])
    return float(0.85 * costs.mean() + 0.15 * costs.max())


if __name__ == "__main__":
    args = options()
    bounds = dict(
        memory=(0.985, 1.0),
        band=(0.11, 0.81),
        correct=(1.0, 9.0),
        speed=(-0.15, 0.59),
        brake=(0.01, 1.25),
        unwind=(0.0, 0.39),
        damp=(-0.02, 0.085),
        spring=(0.0, 0.84),
        decel=(0.145, 0.51),
    )
    optimize(args, bounds, [0.999, 0.38, 5.0, 0.17, 0.38, 0.14, 0.02, 0.24, 0.26], evaluate, make, init)
