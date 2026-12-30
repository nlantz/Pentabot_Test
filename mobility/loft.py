"""Coordinate a bearing-dependent takeoff from the elevated inverted stance."""

import numpy as np
from .sequence import intervals
from .pilot import settings
from .plant import Plant
from .search import optimize, options
from workbench.driver import Command
from scipy.spatial.transform import Rotation


def aim(d, v, age, q):
    p = d.params["loft"]
    f = d.gait.radial @ v
    side = d.gait.tangent @ v
    t = min(3, age + 1)
    q[:, 0] -= side * (t * p["drive"] + max(0, age - 2) * p["return"])
    q[:, 1] += t * f * p["hip"]
    q[:, 2] += t * f * p["knee"]
    q[:, 1] += p["unload"] * max(0, age - 2)
    return q.ravel()


def init():
    global plant, base
    plant = Plant()
    base = settings("hinge3")


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.uniform(0.365, 0.78),
            int(r.integers(15, 44)),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-0.025, 0.025, 2),
            r.uniform(0.002, 0.009),
        )
        for _ in range(n)
    ]


def trial(p, item):
    a, strength, n, noise, tilt, z = item
    rot = Rotation.from_euler("ZYX", [0.0, tilt[1], np.pi + tilt[0]]).as_quat()[[3, 0, 1, 2]]
    v = np.array([np.cos(a), np.sin(a)])
    plant.reset(p, pose=plant.w.neutral + noise, orientation=rot, clearance=z)
    tr = []
    data = plant.w.data
    for t in range(-n, 15):
        if not t:
            origin = data.qpos[:2].copy()
            u = data.xmat[1].reshape(3, 3)[:2, :2] @ v
        plant.act(Command(0.02 * (n + t), tuple(v * strength) if t >= 0 else (0.0, 0.0), jump=t == 0))
        if t >= -1:
            tr.append(
                (
                    plant.summary[62:].copy().reshape(-1, 3),
                    data.qpos[:2].copy(),
                    np.linalg.norm(data.qvel[3:5]),
                )
            )
    z = np.vstack([r[0] for r in tr])[19:]
    for a, b in intervals(z[:, 1] > 0):
        if not a or z[a, 2] <= 0:
            continue
        rise = z[a:b, 0].max() - z[a - 1, 0]
        before = (b - 1) // 20
        travel = (tr[before][1] - origin) @ u
        cost = (
            180 * max(0.0, 0.01155 - rise)
            + 104 * max(0.0, 0.012 - travel)
            + max(0.0, 85.0 - (b - a)) * 0.017
        )
        return float(
            cost + max(0.0, plant.summary[1] - 0.004) * 1000.0 + 0.048 * np.mean([r[2] for r in tr])
        )
    return 5.0


def score(job):
    p, items = job
    code = dict(base, loft=p)
    costs = [trial(code, x) for x in items]
    return float(np.mean(costs) + 0.2 * max(costs))


if __name__ == "__main__":
    bounds = {
        "drive": (0.013, 0.051),
        "return": (-0.065, 0.02),
        "hip": (-0.012, 0.012),
        "knee": (-0.012, 0.012),
        "unload": (-0.022, 0.022),
    }
    optimize(options(), bounds, [0.024, 0.0, 0.0, 0.0, 0.0], score, make, init)
