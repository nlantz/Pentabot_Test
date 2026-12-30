"""Move off the elevated inverted rest while turning the shoulders under load."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from . import high
from .check import sustained
from workbench.driver import Command


def support(g, q, move, turn, samples):
    p = g.params["unroll"]
    knee = q[:, 2]
    k = knee - p["lead"]
    # Keep the toe below the elbow through the positive-knee posture.
    # Transfer the support to a near-constant tip depth around straight.
    guide = -np.arcsin(p["depth"] / np.maximum(0.54, np.cos(0.5 * k))) - 0.5 * k
    hip = np.minimum(-k - p["under"], guide)
    z = samples["imu"]["value"]
    access = 1.0 if any(samples["switches"]["value"]) else 0.0
    sweep = (g.tangent @ move) * p["move"] + p["yaw"] * turn + p["gyro"] * (turn - z[5])
    g.early_yaw = np.clip(
        p["decay"] * getattr(g, "early_yaw", 0.0) - 0.02 * access * sweep, -p["width"], p["width"]
    )
    q1 = hip + p["level"] * (g.radial @ z[:2])
    return np.column_stack((g.early_yaw, q1, knee - p["drive"])).ravel()


def compose(base, p):
    return dict(
        base,
        perch=settings("flip11"),
        unroll=p,
        roll_release=-p["release"],
        roll_guard=p["catch"],
        start=dict(base["start"], handoff=p["release"], decay=p["return"]),
    )


def init():
    high.plant = Plant()
    high.base = settings("drive3")


def trial(policy, item):
    speed, yaw, u, rot, noise, n = item
    h = high.plant
    h.reset(policy, pose=h.w.neutral + noise, orientation=rot)
    tr = []
    low = 1.0
    for i in range(-n, 68):
        h.act(
            Command(0.02 * (n + i), tuple(u * speed) if i >= 0 else (0.0, 0.0), yaw if i >= 0 else 0.0)
        )
        if i >= 0:
            low = min(low, h.w.data.qpos[2])
            tr.append(np.column_stack([h.summary[2:62].reshape(-1, 3), h.summary[63::3]]))
    z = np.vstack(tr)
    f = z[:, :2] @ u
    b = z[:, :2] @ (-u[1], u[0])
    spin = z[:, 2] - yaw
    onset = np.flatnonzero(f >= 0.3 * speed if speed else abs(spin) < 0.60)
    good = (abs(f - speed) < 0.19) & (abs(b) < 0.17) & (abs(spin) < 0.34) & (z[:, 3] == 0.0)
    lag = onset[0] if len(onset) else 1250
    loss = 4.0 * abs(f[500:] - speed).mean() + 3.0 * abs(b[500:]).mean() + 2.0 * abs(spin[500:]).mean()
    loss += (
        abs(spin.mean()) * 0.4 + abs(f.mean() - speed) * 1.5 + 0.003 * max(0.0, 590 - sustained(good))
    )
    loss += 0.006 * max(0.0, lag - 265) + 0.00045 * lag + z[450:, 3].mean() * 2.0
    return float(loss + max(0.0, h.summary[1] - 0.004) * 1000 + max(0.0, 0.052 - low) * 150.0)


def score(job):
    p, batch = job
    policy = compose(high.base, p)
    vals = [trial(policy, e) for e in batch]
    return float(np.mean(vals) + 0.2 * np.quantile(vals, 0.89))


if __name__ == "__main__":
    bounds = {
        "lead": (0.028, 0.19),
        "depth": (0.255, 0.42),
        "under": (-0.02, 0.08),
        "move": (2.5, 10.0),
        "yaw": (0.67, 2.5),
        "gyro": (-0.18, 1.1),
        "decay": (0.91, 1.0),
        "width": (0.19, 0.65),
        "level": (-0.76, 1.2),
        "drive": (0.19, 0.62),
        "release": (0.12, 0.99),
        "catch": (0.262, 0.385),
        "return": (0.46, 0.9),
    }
    optimize(
        options(),
        bounds,
        [0.092, 0.316, 0.029, 6.0, 1.42, 0.35, 0.987, 0.43, 0.31, 0.38, 0.44, 0.286, 0.66],
        score,
        high.make,
        init,
    )
