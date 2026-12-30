"""Load the current stance gradually before an explicit jump from a walking gait."""

import numpy as np
from . import kickoff, stride_press
from .pilot import settings
from .plant import Plant
from .search import optimize, options


def cushion(d, age, sign, pose):
    p = d.params["cushion"]
    q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    a = q[:, 1]
    b = a + q[:, 2]
    v = 0.15 * sign * (dq[:, 1] * np.cos(a) + (dq[:, 1] + dq[:, 2]) * np.cos(b))
    touch = np.asarray(d.samples["switches"]["value"])
    # The switch latches for a control period. Keep a memory of feet
    # loaded at the press, even if unloaded in the next sensor frame.
    offset = p[f"keep{age}"] * d.planted + p[f"drop{age}"] * (1.0 - d.planted)
    offset += p["rate"] * np.clip(v, -0.24, 0.24) + p["touch"] * (touch - d.planted)
    offset += p["level"] * (d.last_xy @ np.asarray(d.samples["imu"]["value"][:2]))
    pose[:, 1] += sign * np.clip(offset, -0.06, 0.06)
    return pose


def init():
    kickoff.base = settings("drive6")
    kickoff.plant = Plant()


def score(job):
    p, (walls, runs) = job
    policy = dict(kickoff.base, cushion=p)
    free = [stride_press.probe(policy, x) for x in runs]
    wall = [kickoff.score(policy, x) for x in walls]
    return float(np.mean([row[0] for row in free]) + 0.69 * np.mean(wall))


if __name__ == "__main__":
    bounds = dict(
        keep0=(-0.044, 0.008),
        drop0=(-0.028, 0.018),
        keep1=(-0.053, 0.009),
        drop1=(-0.05, 0.014),
        keep2=(-0.04, 0.012),
        drop2=(-0.032, 0.017),
        rate=(-0.087, 0.057),
        touch=(-0.032, 0.032),
        level=(-0.9, 1.3),
    )
    optimize(
        options(),
        bounds,
        [-0.017, -0.006, -0.018, -0.008, -0.009, -0.004, 0.0, 0.0, 0.0],
        score,
        stride_press.make,
        init,
    )
