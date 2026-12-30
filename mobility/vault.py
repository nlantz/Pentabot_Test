"""Measure a symmetric jump from rest after varied previous motion."""

import numpy as np
from scipy.spatial.transform import Rotation
from workbench.driver import Command
from .pilot import settings
from .plant import Plant
from .search import optimize, options
from .sequence import intervals


def vertical(d, age, sign, params=None):
    g = d.gait
    p = d.params["vault"] if params is None else params
    r = d.params["radius"]
    h = d.params["height"]
    prep = round(p["prepare"])
    ticks = round(p["power"])
    progress = np.clip((age + 1 - prep) / ticks, 0.0, 1.0)
    t = progress * ticks
    if age >= prep + ticks:
        return g.ik(r * g.radial, p["tuck"], sign)
    q = g.ik(r * g.radial, h + p["rest"], sign).reshape(5, 3)
    # Match angular speeds through extension and unloading. Preserve
    # the same trajectory across inverted and upright resting poses.
    q[:, 1] += sign * t * (p["pitch"] + p["accel"] * (progress - 0.5))
    q[:, 2] += sign * t * (p["knee"] + p["curl"] * (progress - 0.5))
    return q.ravel()


def init():
    global plant, base
    plant = Plant()
    base = settings("gyro1")


def make(r, n):
    batch = []
    for j in range(n):
        inv = j % 2
        rot = Rotation.from_euler(
            "ZYX",
            [
                r.uniform(-np.pi, np.pi),
                r.uniform(-0.025, 0.025),
                r.uniform(-0.025, 0.025) + np.pi * inv,
            ],
        )
        vel = np.zeros(2)
        if j % 4 > 1:
            angle = r.uniform(-np.pi, np.pi)
            vel = np.array([np.cos(angle), np.sin(angle)]) * r.uniform(0.21, 0.35)
        batch.append(
            (
                rot.as_quat()[[3, 0, 1, 2]],
                r.uniform(-0.018, 0.018, 15),
                r.uniform(0.002, 0.009),
                int(r.integers(14, 32)),
                inv,
                tuple(vel),
            )
        )
    return batch


def trial(policy, item):
    ori, noise, z, delay, inv, vel = item
    plant.reset(policy, pose=plant.w.neutral + noise, orientation=ori, clearance=z)
    start = delay + 38 * inv + 24 * int(any(vel))
    trace = []
    d = plant.w.data
    for i in range(-start, 32):
        move = vel if -delay - 24 <= i < -delay else (0.0, 0.0)
        plant.act(Command(0.02 * (i + start), move, jump=i == 0))
        if i >= -1:
            trace.append(
                (plant.summary[62:].reshape(-1, 3).copy(), d.qpos[2], np.linalg.norm(d.qvel[3:5]))
            )
    events = np.vstack([v[0] for v in trace])[19:]
    first = next(((a, b) for a, b in intervals(events[:, 1] > 0) if a > 0 and events[a, 2] > 0), None)
    if not first:
        return 3.0
    a, b = first
    rise = events[a:b, 0].max() - events[a - 1, 0]
    clearance = events[a:b, 2].max()
    loss = (
        -rise * 54.0 - clearance * 3.0 + max(0.0, 0.014 - rise) * 93.0 + max(0.0, 115 - b + a) * 0.012
    )
    loss += (
        max(0.0, 0.056 - min(t[1] for t in trace)) * 84.0 + max(0.0, plant.summary[1] - 0.004) * 1000
    )
    return float(loss + 0.08 * np.mean([v[2] for v in trace]))


def evaluate(job):
    p, batch = job
    code = dict(base, vault=p)
    values = [trial(code, x) for x in batch]
    return float(np.mean(values) + 0.15 * np.quantile(values, 0.86))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        prepare=(0.0, 3.4),
        power=(2.4, 6.8),
        rest=(-0.002, 0.007),
        pitch=(0.087, 0.117),
        accel=(-0.024, 0.028),
        knee=(-0.097, -0.053),
        curl=(-0.063, 0.005),
        tuck=(0.059, 0.088),
    )
    mean = [1.0, 4.0, 0.002, 0.102, 0.006, -0.081, -0.027, 0.074]
    optimize(args, bounds, mean, evaluate, make, init)
