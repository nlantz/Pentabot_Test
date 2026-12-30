"""Shape an angular extension around the measured push-off of the supported stance."""

import numpy as np
from .search import optimize, options
from .takeoff import make
from .plant import Plant
from .pilot import settings
from scipy.spatial.transform import Rotation
from workbench.driver import Command


def profile(d, age, sign, v):
    g = d.gait
    p = d.params["pulse"]
    r = d.params["radius"]
    h = d.params["height"]
    if age == 4 and "release_pitch" in p:
        pose = d.reference.reshape(5, 3).copy()
        lead = g.radial @ v
        # Sweep yaw back toward the landing direction as the loaded
        # knees fold. Decouple the instant of release from the catch.
        pose[:, 0] += p["release_yaw"] * (g.tangent @ v)
        pose[:, 1] -= sign * (p["release_pitch"] + p["release_time"] * lead)
        pose[:, 2] += sign * p["release_knee"]
        return pose.ravel()
    if age >= 4:
        return g.ik(r * g.radial + v * p["catch"], p["fold"], sign)
    # Relative pitch and knee position increments over the loading and
    # extension phases. The servo enforces the stock per-axis slew.
    q = min(3, age)
    u = age / 3.0
    along = p["sweep"] * (p["lead"] - u)
    neutral = g.ik(g.radial * (r + p["spread"] * u) + along * v, h + u * p["toe"], sign)
    pose = neutral.reshape(-1, 3)
    pose[:, 1] += sign * sum(p[f"hip{i}"] for i in range(q + 1))
    pose[:, 2] += sign * sum(p[f"knee{i}"] for i in range(q + 1))
    pose[:, 1] += sign * u * p["level"] * (g.radial @ v)
    return pose.ravel()


def init():
    global base, plant
    base = settings("puppet7")
    plant = Plant()


def batch(r, n):
    return [
        (a, r.uniform(0.37, 0.61), noise, tilt, delay, r.uniform(0.002, 0.009))
        for a, mag, noise, tilt, delay in make(r, n)
    ]


def test(code, item):
    a, mag, noise, tilt, delay, height = item
    orientation = Rotation.from_rotvec(tilt).as_quat()[[3, 0, 1, 2]]
    plant.reset(code, pose=plant.w.neutral + noise, orientation=orientation, clearance=height)
    u = np.array([np.cos(a), np.sin(a)])
    tr = []
    d = plant.w.data
    for j in range(-delay, 28):
        if not j:
            origin = d.qpos[:2].copy()
        plant.act(
            Command(0.02 * (j + delay), tuple(mag * u) if 0 <= j < 16 else (0.0, 0.0), jump=j == 0)
        )
        if j >= -1:
            tr.append(
                (
                    plant.summary[62:].copy().reshape(-1, 3),
                    d.qpos[2],
                    np.linalg.norm(d.qvel[3:5]),
                    (d.qpos[:2] - origin) @ u if j >= 0 else 0.0,
                )
            )
    z = np.vstack([r[0] for r in tr])[19:]
    air = z[:, 1] > 0
    starts = np.flatnonzero((~air[:-1]) & air[1:] & (z[1:, 2] > 0)) + 1
    if not len(starts):
        return 5.0
    i = starts[0]
    j = next((k for k in range(i + 1, len(z)) if not air[k]), len(z))
    rise = z[i:j, 0].max() - z[i - 1, 0]
    travel = tr[1 + (j - 2) // 20][3]
    loss = max(0.013 - rise, 0) * 175 + max(0.015 - travel, 0) * 28 + max(0, 90 + i - j) * 0.007
    loss += max(0, 0.057 - min(x[1] for x in tr)) * 80 + np.mean([x[2] for x in tr]) * 0.06
    loss += max(0, plant.summary[1] - 0.004) * 1000
    return float(loss - rise * 15)


def evaluate(job):
    p, items = job
    code = dict(base, pulse=p)
    scores = np.sort([test(code, x) for x in items])
    return float(0.8 * np.mean(scores) + 0.2 * np.mean(scores[-4:]))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        hip0=(-0.012, 0.023),
        hip1=(0.076, 0.12),
        hip2=(0.083, 0.12),
        hip3=(0.078, 0.12),
        knee0=(-0.014, 0.01),
        knee1=(-0.094, -0.045),
        knee2=(-0.095, -0.045),
        knee3=(-0.117, -0.06),
        sweep=(0.012, 0.036),
        lead=(-0.04, 0.42),
        spread=(-0.003, 0.005),
        toe=(-0.004, 0.004),
        level=(-0.017, 0.017),
        catch=(0.01, 0.067),
        fold=(0.064, 0.093),
    )
    mean = [
        0.0,
        0.10,
        0.10,
        0.099,
        0.0,
        -0.064,
        -0.075,
        -0.086,
        0.021,
        0.21,
        0.0014,
        -0.0007,
        0.0,
        0.051,
        0.074,
    ]
    optimize(args, bounds, mean, evaluate, batch, init)
