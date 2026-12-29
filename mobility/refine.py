"""Minimize spikes that interrupt drive tracking. Vary incoming direction and gait phase."""

from .plant import Plant
from .pilot import settings
from .search import optimize, options
from .check import sustained
from workbench.driver import Command
import numpy as np

# Small adjustments to stance timing in translation and in curves.
RANGES = dict(
    freq=0.16,
    lift=0.003,
    height=0.0025,
    gain=0.047,
    duty=0.036,
    lead=0.027,
    margin=0.036,
    curve=0.25,
    gyro=0.048,
    feed=0.07,
    blend=0.21,
)


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet7")


def command(angle, v, yaw):
    return (tuple(v * np.array([np.cos(angle), np.sin(angle)])), yaw)


def items(r, n, curve):
    batch = []
    for j in range(n):
        angle = r.uniform(-np.pi, np.pi)
        speed = r.uniform(0.20, 0.36) if j % 3 == 0 else r.uniform(0.295, 0.369)
        yaw = r.choice([-1.0, 1.0]) if curve else 0.0
        prev = command(
            angle + r.uniform(-np.pi, np.pi), r.choice([0.0, 0.22, 0.3]), r.choice([-1.0, 0.0, 1.0])
        )
        if j % 4 == 0:
            prev = command(angle, 0.0, 0.0)
        batch.append(
            (prev, command(angle, speed, yaw), r.uniform(-0.018, 0.018, 15), int(r.integers(11, 29)))
        )
    return batch


def variant(base, p):
    if "turn" in p:
        return dict(base, curve_params=p)
    return dict(base, walk_params=p)


def score(config, episode):
    prev, cmd, noise, ticks = episode
    plant.reset(config, pose=plant.w.neutral + noise)
    tr = []
    for i in range(-ticks, 63):
        plant.act(Command((ticks + i) * 0.02, *(prev if i < 0 else cmd)))
        if i >= 16:
            tr.append(np.column_stack([plant.summary[2:62].reshape(-1, 3), plant.summary[63::3]]))
    z = np.vstack(tr)
    v, yaw = cmd
    speed = np.linalg.norm(v)
    u = v / speed
    forward = z[:, :2] @ u - speed
    lateral = z[:, :2] @ (-u[1], u[0])
    spin = abs(z[:, 2] - yaw)
    mask = (abs(forward) < 0.18) & (abs(lateral) < 0.16) & (spin < 0.327) & (z[:, 3] == 0)
    streak = sustained(mask)
    loss = abs(np.mean(forward)) * 10 + np.mean(abs(lateral)) * 4 + spin.mean() * 2
    loss += (
        0.2 * max(abs(forward)) + max(0.0, spin.max() - 0.22) * 1.6 + max(0.0, spin.max() - 0.31) * 1.4
    )
    loss += min(1.0, np.sum(z[:, 3]) * 0.06) + min(1.0, (1.0 - mask.mean()) * 14)
    loss += max(0.0, 690 - streak) * 0.002 + max(0.0, plant.summary[1] - 0.004) * 1000
    return float(loss)


def evaluate(job):
    p, batch = job
    config = variant(base, p)
    scores = np.sort([score(config, e) for e in batch])
    return float(0.8 * np.mean(scores) + 0.2 * np.mean(scores[-3:]))


if __name__ == "__main__":
    args = options()
    curve = args.kind == "curve"
    prior = settings("curve1") if curve else {}
    bounds = RANGES.copy()
    if curve:
        bounds.update(turn=0.06)
    center = [prior.get(k, 0.0) for k in bounds]
    limits = {k: (x - width, x + width) for (k, width), x in zip(bounds.items(), center)}
    optimize(args, limits, center, evaluate, lambda r, n: items(r, n, curve), init)
