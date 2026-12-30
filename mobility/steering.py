"""Short-stop and reverse feedback on the double-rate running gait."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from . import heading


def init():
    heading.plant = Plant()
    heading.base = settings("drive6")


def make(r, n):
    batch = []
    for j in range(n):
        a = r.uniform(-np.pi, np.pi)
        b = a + r.uniform(0.56, 3.63)
        cmds = []
        for angle in (a, b):
            u = np.array([np.cos(angle), np.sin(angle)])
            yaw = r.choice([0.0, 0.0, 0.0, r.uniform(-1.0, 1.0)])
            speed = r.choice([1.0, 1.0, r.uniform(0.71, 1.0)])
            cmds.extend([(u * speed, yaw)] * int(r.integers(21, 47)))
            cmds.extend([(np.zeros(2), 0.0)] * int(r.integers(0, 19)))
        cmds.extend([(np.zeros(2), 0.0)] * 13)
        batch.append((cmds, r.uniform(-0.018, 0.018, 15)))
    return batch


def cost(job):
    p, batch = job
    policy = dict(heading.base, heading=p)
    values = [heading.test(policy, item) for item in batch]
    return float(np.mean(values) + 0.12 * np.quantile(values, 0.88))


if __name__ == "__main__":
    bounds = dict(
        memory=(0.991, 1.0),
        band=(0.18, 0.76),
        correct=(0.9, 5.0),
        speed=(-0.05, 0.32),
        brake=(0.04, 0.81),
        unwind=(0.014, 0.24),
        damp=(-0.003, 0.045),
        spring=(0.03, 0.35),
        decel=(0.19, 0.47),
    )
    baseline = settings("drive6")["heading"]
    optimize(options(), bounds, [baseline[k] for k in bounds], cost, make, init)
