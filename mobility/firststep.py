"""How soon can an inverted robot begin translating while knees are reversing?"""

import numpy as np
from .search import optimize, options
from .plant import Plant
from .pilot import settings
from workbench.driver import Command
from scipy.spatial.transform import Rotation


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet8")


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.choice([0.30, 0.30, 0.30, 0.55, 1.0]),
            r.uniform(-0.025, 0.025, 2),
            r.uniform(0.002, 0.009),
            r.uniform(-0.018, 0.018, 15),
            int(r.integers(13, 24)),
        )
        for i in range(n)
    ]


def probe(p, item):
    angle, speed, tilt, clear, noise, delay = item
    quat = Rotation.from_euler("ZYX", [0.0, tilt[0], np.pi + tilt[1]]).as_quat()[[3, 0, 1, 2]]
    plant.reset(p, pose=plant.w.neutral + noise, orientation=quat, clearance=clear)
    u = np.array([np.cos(angle), np.sin(angle)])
    tr = []
    for i in range(-delay, 26):
        plant.act(Command((i + delay) * 0.02, tuple(u * speed) if i >= 0 else (0.0, 0.0)))
        if i >= 0:
            tr.append((plant.summary[2:62].copy().reshape(-1, 3), plant.w.data.qpos[2]))
    z = np.vstack([r[0] for r in tr])
    vel = z[:, :2] @ u
    lateral = z[:, :2] @ (-u[1], u[0])
    yaw = z[:, 2]
    onset = next((i for i, x in enumerate(vel) if x > speed * 0.3), 520)
    loss = onset * 0.0045 + max(0.0, onset - 280) * 0.007 + np.mean(abs(vel - speed)) * 2
    loss += np.mean(abs(lateral)) * 3 + np.mean(abs(yaw)) * 0.5 + abs(yaw.mean())
    loss += max(0, 0.055 - min(r[1] for r in tr)) * 100 + max(0, plant.summary[1] - 0.004) * 1000
    return loss


def cost(job):
    p, items = job
    policy = dict(base, start=p)
    values = [probe(policy, item) for item in items]
    return float(np.mean(values) + 0.15 * max(values))


if __name__ == "__main__":
    args = options()
    optimize(
        args,
        dict(handoff=(0.31, 1.1), gain=(0.4, 2.15), width=(0.062, 0.44), decay=(0.47, 0.99)),
        [0.8, 1.0, 0.19, 0.78],
        cost,
        make,
        init,
    )
