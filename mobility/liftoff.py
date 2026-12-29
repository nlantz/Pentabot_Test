"""Isolate the yaw drive of a planted leg from its vertical push."""

import numpy as np
from .search import optimize, options
from .plant import Plant
from .pilot import settings
from workbench.driver import Command
from scipy.spatial.transform import Rotation


def planted(driver, age, sign, v):
    p = driver.params["liftoff"]
    leg = driver.gait
    r = driver.params["radius"]
    up = round(p["duration"])
    t = age + 1 - round(p["wind"])
    if t > up:
        return leg.ik(r * leg.radial + v * p["reach"], p["tuck"], sign)
    f = max(0.0, t / up)
    rate = f * (1 + p["bend"] * (1 - f))
    time = max(0.0, (t + p["anticipate"]) / (up + p["anticipate"]))
    thrust = (p["pre"] - time) * p["stroke"]
    # Rotate in place. Use only the radial component for changing reach.
    radius = r + p["spread"] * rate + p["radial"] * thrust * (leg.radial @ v)
    down = p["height"] + p["extension"] * rate
    angles = leg.ik(radius[:, None] * leg.radial, down, sign)
    angles[::3] = thrust * (leg.tangent @ v) / (r - leg.mount)
    return angles


def init():
    global base, plant
    base = settings("puppet7")
    plant = Plant()


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.uniform(0.36, 1.0),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-0.032, 0.032, 3),
            int(r.integers(15, 27)),
            r.uniform(0.002, 0.01),
        )
        for _ in range(n)
    ]


def episode(code, item):
    a, speed, noise, tilt, ticks, height = item
    plant.reset(
        code,
        pose=plant.w.neutral + noise,
        orientation=Rotation.from_rotvec(tilt).as_quat()[[3, 0, 1, 2]],
        clearance=height,
    )
    u = np.array([np.cos(a), np.sin(a)])
    trace = []
    data = plant.w.data
    for i in range(-ticks, 28):
        if i == 0:
            origin = data.qpos[:2].copy()
        cmd = Command(0.02 * (ticks + i), tuple(u * speed) if 0 <= i < 16 else (0.0, 0.0), jump=i == 0)
        plant.act(cmd)
        if i >= 0:
            trace.append(
                (
                    plant.summary[62:].reshape(-1, 3).copy(),
                    (data.qpos[:2] - origin) @ u,
                    data.qpos[2],
                    np.linalg.norm(data.qvel[3:5]),
                )
            )
    z = np.vstack([r[0] for r in trace])
    crossing = np.flatnonzero((z[:-1, 1] == 0) & (z[1:, 1] == 1) & (z[1:, 2] > 0)) + 1
    if not len(crossing):
        return 5.0
    i = crossing[0]
    j = next((k for k in range(i + 1, len(z)) if not z[k, 1]), len(z))
    rise = z[i:j, 0].max() - z[i - 1, 0]
    gain = trace[(j - 1) // 20][1]
    loss = max(0.0125 - rise, 0) * 100 + max(0.0, 95 - j + i) * 0.015 + max(0.016 - gain, 0) * 27
    loss += max(0, 0.057 - min(r[2] for r in trace)) * 85 + np.mean([r[3] for r in trace]) * 0.075
    loss += max(0, plant.summary[1] - 0.004) * 1000
    return float(loss - rise * 12 - min(0.042, gain) * 2.4)


def evaluate(job):
    p, items = job
    scores = np.sort([episode(dict(base, liftoff=p), item) for item in items])
    return float(np.mean(scores) + 0.20 * np.mean(scores[-3:]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        height=(0.078, 0.088),
        extension=(0.071, 0.109),
        duration=(4.6, 7.35),
        wind=(0.6, 2.7),
        stroke=(0.015, 0.056),
        pre=(-0.1, 0.35),
        anticipate=(-0.9, 2.2),
        spread=(-0.004, 0.01),
        radial=(-0.08, 0.76),
        bend=(-0.15, 0.26),
        tuck=(0.061, 0.094),
        reach=(0.01, 0.061),
    )
    optimize(
        args,
        bounds,
        [0.083, 0.0875, 6.0, 2.0, 0.033, 0.11, 0.42, 0.0028, 0.17, 0.0, 0.078, 0.039],
        evaluate,
        make,
        init,
    )
