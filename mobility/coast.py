"""For a jump with a released stick, finish the incoming stride before extending."""

import numpy as np
from workbench.driver import Command
from .plant import Plant
from .pilot import settings
from .search import options, optimize


def stop_jump(d, age, sign):
    g = d.gait
    p = d.params["coast"]
    wind = round(p["brake"])
    length = round(p["extend"])
    r = d.params["radius"]
    h = d.params["height"]
    if age < wind:
        # Decay the commanded stride and smoothly distribute the load
        # to the returning feet. Do not issue another movement command.
        stance = g.ik(r * g.radial, h + p["squat"], sign)
        stepping = g.target((0.0, 0.0), 0.0, d.samples)
        weight = p["follow"] * (1.0 - age / wind) ** p["rate"]
        target = stance + weight * (stepping - stance)
        target[1::3] += sign * p["load"] * np.sin(np.pi * (age + 1) / wind)
        d.push_start = target.copy()
        return target
    if age >= wind + length:
        return g.ik(r * g.radial, p["catch"], sign)
    u = (age - wind + 1) / length
    target = d.push_start.copy()
    target[1::3] += sign * length * u * (p["pitch"] + p["accel"] * (u - 0.5))
    target[2::3] += sign * length * u * p["knee"]
    return target


def init():
    global base, plant
    base = settings("return1")
    plant = Plant()


def make(r, n):
    out = []
    for j in range(n):
        a = r.uniform(-np.pi, np.pi)
        speed = r.uniform(0.15, 0.38) if j % 3 else 0.0
        yaw = 0.0 if j % 3 == 1 else r.choice([-1.0, 1.0])
        out.append((a, speed, yaw, int(r.integers(28, 84)), r.uniform(-0.018, 0.018, 15)))
    return out


def trial(policy, item):
    a, speed, yaw, ticks, noise = item
    plant.reset(policy, pose=plant.w.neutral + noise)
    m = tuple(speed * np.array([np.cos(a), np.sin(a)]))
    tr = []
    for i in range(-ticks, 31):
        cmd = Command(0.02 * (i + ticks), m, yaw) if i < 0 else Command(0.02 * (i + ticks), jump=i == 0)
        plant.act(cmd)
        d = plant.w.data
        if i >= -1:
            tr.append(
                (plant.summary[62:].copy().reshape(-1, 3), d.qpos[2], np.linalg.norm(d.qvel[3:5]))
            )
    z = np.vstack([row[0] for row in tr])[19:]
    air = z[:, 1] > 0
    starts = np.flatnonzero((~air[:-1]) & air[1:] & (z[1:, 2] > 0)) + 1
    if not len(starts):
        return 4.2
    a = starts[0]
    b = next((j for j in range(a + 1, len(z)) if not air[j]), len(z))
    rise = z[a:b, 0].max() - z[a - 1, 0]
    cost = max(0.0, 0.011 - rise) * 80 + max(0, 96 - b + a) * 0.019 - max(0.0, rise) * 13
    cost += max(0, 0.056 - min(r[1] for r in tr)) * 95 + np.mean([r[2] for r in tr]) * 0.14
    cost += max(0.0, plant.summary[1] - 0.004) * 1000
    return float(cost)


def evaluate(job):
    p, items = job
    config = dict(base, coast=p)
    return float(np.mean([trial(config, t) for t in items]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        brake=(3.0, 7.9),
        extend=(2.1, 4.4),
        squat=(0.0, 0.011),
        follow=(0.68, 1.15),
        rate=(0.4, 2.25),
        load=(-0.011, 0.049),
        pitch=(0.086, 0.12),
        accel=(-0.022, 0.043),
        knee=(-0.099, -0.045),
        catch=(0.062, 0.091),
    )
    optimize(
        args,
        bounds,
        [6.0, 3.0, 0.002, 1.0, 1.2, 0.003, 0.101, 0.015, -0.074, 0.074],
        evaluate,
        make,
        init,
    )
