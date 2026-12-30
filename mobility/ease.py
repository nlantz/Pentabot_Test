"""Adjust within-tick rates during braking while preserving commanded displacement."""

import numpy as np
from .pilot import settings
from .plant import Plant
from .search import optimize, options
from .sequence import intervals
from workbench.driver import Command


def profile(d, action):
    p = d.params["loading"]
    age = round((d.time - d.jumped) / 0.02)
    contact = np.array(d.samples["switches"]["value"])[:, None]
    sign = 1.0 if d.samples["imu"]["value"][2] < 0 else -1.0
    q = action.reshape(5, 3)
    moving = q[:, 1:2] * sign
    # Delay or advance part of each requested joint displacement,
    # accounting for loaded and unloaded legs. The final reference,
    # joint direction and maximum slew are unchanged.
    rise = np.clip((moving - 0.24) / 0.41, 0.0, 1.0)
    factor = np.full((5, 3), p["turn"])
    for i, name in enumerate(("hip", "knee"), 1):
        factor[:, i : i + 1] = (
            p[name]
            + rise * p[name + "_extend"]
            + contact * p[name + "_load"]
            + p[name + "_start"] * max(0.0, 1.0 - age * 0.5)
        )
    room = np.minimum(abs(q), 1.0 - abs(q))
    slope = np.clip(factor * q, -room, room)
    return (action + np.linspace(-1.0, 1.0, 20)[:, None] * slope.ravel()) / 20.0


def init():
    global plant, base
    plant = Plant()
    base = settings("drive2")


def make(r, n):
    batch = []
    for _ in range(n):
        a = r.uniform(-np.pi, np.pi)
        angle = r.choice([1.0, -1.0, 0.0, 0.0])
        speed = r.uniform(0.14, 0.38) if not angle or r.random() < 0.5 else 0.0
        batch.append(
            (
                angle,
                tuple(speed * np.array([np.cos(a), np.sin(a)])),
                int(r.integers(23, 77)),
                r.uniform(-0.018, 0.018, 15),
                r.uniform(0.002, 0.009),
            )
        )
    return batch


def trial(p, e):
    yaw, v, n, noise, gap = e
    plant.reset(p, pose=plant.w.neutral + noise, clearance=gap)
    events = []
    for i in range(-n, 27):
        plant.act(
            Command(0.02 * (i + n), v if i < 0 else (0.0, 0.0), yaw if i < 0 else 0.0, jump=i == 0)
        )
        if i >= -1:
            events.append(plant.summary[62:].copy().reshape(-1, 3))
    z = np.vstack(events)[19:]
    for a, b in intervals(z[:, 1] > 0):
        if a == 0 or a > 340 or z[a, 2] <= 0:
            continue
        rise = z[a:b, 0].max() - z[a - 1, 0]
        valid = b - a >= 60 and rise > 0.0001
        return float(
            1.5 * (not valid)
            + max(0.0, 0.0119 - rise) * 64.0
            + max(0.0, plant.summary[1] - 0.004) * 1000.0
        )
    return 2.3


def score(job):
    p, items = job
    code = dict(base, loading=p)
    return float(np.mean([trial(code, item) for item in items]))


if __name__ == "__main__":
    names = ["turn"] + [
        joint + key for joint in ("hip", "knee") for key in ("", "_extend", "_load", "_start")
    ]
    optimize(options(), {k: (-0.94, 0.94) for k in names}, np.zeros(len(names)), score, make, init)
