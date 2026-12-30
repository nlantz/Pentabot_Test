"""Jointly tune the inner and outer strokes while translating at speed."""

import numpy as np
from workbench.driver import Command
from .check import sustained
from .plant import Plant
from .pilot import settings
from .search import optimize, options


def init():
    global base, plant
    base = settings("drive1")
    plant = Plant()


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.uniform(0.68, 1.0),
            r.choice([-1.0, 1.0]) * r.uniform(0.49, 1.0),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(0.002, 0.008),
            int(r.integers(12, 21)),
        )
        for _ in range(n)
    ]


def measure(code, item):
    a, speed, yaw, noise, clearance, pre = item
    u = np.array([np.cos(a), np.sin(a)])
    move = tuple(u * speed)
    plant.reset(code, pose=plant.w.neutral + noise, clearance=clearance)
    trace = []
    for i in range(-pre, 72):
        plant.act(Command(0.02 * (pre + i), move if i >= 0 else (0.0, 0.0), yaw if i >= 0 else 0.0))
        if i >= 0:
            trace.append(
                np.column_stack((plant.summary[2:62].reshape(-1, 3), plant.summary[62:].reshape(-1, 3)))
            )
    tr = np.vstack(trace)
    err = tr[400:, :2] @ u - speed
    lateral = tr[400:, :2] @ (-u[1], u[0])
    spin = abs(tr[400:, 2] - yaw)
    air = tr[400:, 4] > 0
    good = (abs(err) < 0.20) & (abs(lateral) < 0.18) & (spin < 0.35) & ~air
    largest = sustained(good)
    loss = 6.0 * abs(err.mean()) + 12.0 * max(0.0, abs(err.mean()) - 0.13) + np.std(err) * 3.0
    loss += 4.0 * abs(lateral).mean() + spin.mean() * 5.0 + spin.max() * 0.56
    loss += (
        np.abs(np.cumsum(tr[:, 2] - yaw)).mean() * 0.003 + air.mean() * 6.0 + 1.6 * (1.0 - good.mean())
    )
    loss += max(0.0, plant.summary[1] - 0.004) * 1000.0 - 0.0024 * min(560, largest)
    return [
        loss,
        largest,
        err.mean() + speed,
        speed,
        abs(lateral).mean(),
        spin.mean(),
        air.sum(),
        abs((tr[:, 2] - yaw).sum() * 0.001),
    ]


def cost(job):
    p, items = job
    code = dict(base, speed_turn=p)
    values = np.asarray([measure(code, x)[0] for x in items])
    return float(values.mean() + 0.18 * np.quantile(values, 0.87))


if __name__ == "__main__":
    args = options()
    ranges = dict(
        freq=0.39,
        lift=0.006,
        height=0.009,
        gain=0.119,
        duty=0.072,
        lead=0.058,
        margin=0.047,
        curve=0.33,
        gyro=0.15,
        feed=0.26,
        turn=0.28,
        radius=0.012,
        splay=0.24,
        split=0.053,
        tuck=0.006,
        lean=0.009,
        outer=0.14,
        delay=0.05,
    )
    optimize(args, {k: (-v, v) for k, v in ranges.items()}, np.zeros(len(ranges)), cost, make, init)
