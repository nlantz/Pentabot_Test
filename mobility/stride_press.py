"""Extend the loaded footprint toward an explicitly requested jump bearing."""

import numpy as np
from . import kickoff
from .search import optimize, options
from .plant import Plant
from .pilot import settings
from .sequence import intervals
from workbench.driver import Command


def push(d, age, sign, v):
    from .table import transfer

    p = d.params["sweep"]
    anchor = transfer(d, age, sign, p).reshape(5, 3)
    if "cushion" in d.params and age < 3:
        from .softstep import cushion

        anchor = cushion(d, age, sign, anchor.copy())
    lead = round(p["load"])
    extend = round(p["power"])
    s = age + 1 - lead
    if s > extend:
        return d.gait.ik(d.params["radius"] * d.gait.radial + v * p["reach"], p["catch"], sign)
    if s > 0:
        f = d.gait.radial @ v
        anchor[:, 0] -= p["sweep"] * s * (d.gait.tangent @ v)
        anchor[:, 1] += sign * p["tip"] * s * f
        anchor[:, 2] += sign * p["curl"] * s * f
    return anchor.ravel()


def init():
    kickoff.plant = Plant()
    kickoff.base = settings("drive1")


def make(r, n):
    walls = kickoff.make(r, round(n * 0.33))
    runs = []
    for _ in range(n - len(walls)):
        a = r.uniform(-np.pi, np.pi)
        runs.append(
            (
                a,
                r.uniform(0.15, 0.37),
                r.choice([0.0, 0.0, 1.0, -1.0]),
                int(r.integers(10, 62)),
                r.uniform(-0.018, 0.018, 15),
                r.uniform(-0.35, 0.35),
                r.uniform(0.28, 0.76),
            )
        )
    return walls, runs


def probe(code, item):
    a, speed, yaw, ticks, noise, offset, strength = item
    plant = kickoff.plant
    plant.reset(code, pose=plant.w.neutral + noise)
    u = np.array([np.cos(a), np.sin(a)]) * speed
    v = np.array([np.cos(a + offset), np.sin(a + offset)])
    data = plant.w.data
    trace = []
    for i in range(-ticks - 14, 28):
        if i == 0:
            origin = data.qpos[:2].copy()
            direction = data.xmat[1].reshape(3, 3)[:2, :2] @ v
        if -ticks <= i < 0:
            cmd = Command(0.02 * (ticks + 14 + i), tuple(u), yaw)
        else:
            cmd = Command(
                0.02 * (ticks + 14 + i), tuple(v * strength) if 0 <= i < 16 else (0.0, 0.0), jump=i == 0
            )
        plant.act(cmd)
        if i >= -1:
            trace.append(
                (
                    plant.summary[62:].reshape(20, 3).copy(),
                    data.qpos[2],
                    np.linalg.norm(data.qvel[3:5]),
                    data.qpos[:2].copy(),
                )
            )
    z = np.vstack([t[0] for t in trace])[19:]
    for a, b in intervals(z[:, 1] > 0):
        if not a or z[a, 2] <= 0 or a > 340:
            continue
        rise = z[a:b, 0].max() - z[a - 1, 0]
        position = (trace[1 + (b - 2) // 20][3] - origin) @ direction
        success = rise >= 0.01 and position >= 0.008 and b - a >= 60
        merit = (
            1.6 * success
            + min(1.0, (b - a) / 100.0) * 0.42
            + np.clip(rise / 0.012, 0.0, 1.0)
            + np.clip(position / 0.018, 0.0, 1.0) * 0.74
        )
        cost = (
            max(0.0, plant.summary[1] - 0.004) * 1000.0
            + max(0.0, 0.055 - min(x[1] for x in trace)) * 62.0
            + np.mean([x[2] for x in trace]) * 0.09
        )
        return [cost - merit, float(success), b - a, rise, position]
    return [0.0, 0.0, 0.0, 0.0, 0.0]


def score(job):
    p, (walls, runs) = job
    config = dict(kickoff.base, sweep=p)
    flight = np.mean([probe(config, x)[0] for x in runs])
    wall = np.mean([kickoff.score(config, x) for x in walls])
    return float(flight + wall * 0.80)


if __name__ == "__main__":
    args = options()
    prior = dict(settings("table1"), sweep=0.021, tip=0.005, curl=0.006, reach=0.049)
    bounds = dict(
        load=(3.1, 6.75),
        power=(2.55, 4.1),
        catch=(0.054, 0.081),
        stance=(0.63, 1.12),
        swing=(0.19, 0.91),
        brake=(0.010, 0.049),
        bias=(0.001, 0.010),
        level=(-0.12, 0.99),
        preload=(0.001, 0.012),
        fall=(1.67, 4.0),
        spring=(0.04, 0.75),
        hip=(0.09, 0.119),
        accel=(-0.023, 0.015),
        knee=(-0.092, -0.057),
        curve=(-0.039, 0.009),
        sweep=(0.003, 0.047),
        tip=(-0.01, 0.021),
        curl=(-0.008, 0.024),
        reach=(0.024, 0.078),
    )
    optimize(args, bounds, [prior[k] for k in bounds], score, make, init)
