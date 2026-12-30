"""Launch from the current inverted footprint with the leg endpoints leveled."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from . import preload


def push(d, age, v):
    p = d.params["post"]
    g = d.gait
    n = round(p["wait"])
    if not age:
        q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        a, h, k = q.T
        span = 0.15 * (np.cos(h) + np.cos(h + k))
        z = -0.15 * (np.sin(h) + np.sin(h + k))
        d.post_origin = q
        d.post_rate = dq
        d.post_reference = d.reference.reshape(5, 3).copy()
        d.post_contact = np.asarray(d.samples["switches"]["value"])
        # Level in place and retain the incoming yaw angles.
        d.post_goal = q.copy()
        knee = 2 * np.arccos(np.clip(np.hypot(span, p["height"]) / 0.30, 0.5, 1.0))
        d.post_goal[:, 1] = -np.arctan2(p["height"], span) - knee * 0.5
        d.post_goal[:, 2] = knee
    if age < n:
        t = (age + 1) / n
        keep = d.post_contact * p["hold"] + (1.0 - d.post_contact) * p["free"]
        origin = (
            d.post_origin
            + p["lag"] * (d.post_reference - d.post_origin)
            + p["follow"] * d.post_rate * t * (1.0 - t)
        )
        goal = d.post_goal + (origin - d.post_goal) * ((1.0 - t) * keep[:, None])
        goal[:, 2] -= p["load"] * (1.0 - t)
        goal[:, 0] -= p["brake"] * (g.tangent @ g.velocity[:2] + g.velocity[2] * 0.23) * t * (2.0 - t)
        d.post_last = goal
        return goal.ravel()
    t = age + 1 - n
    q = d.post_last.copy()
    if t <= 3:
        q[:, 0] -= t * 0.022 * (g.tangent @ v)
        q[:, 1] += t * (p["hip"] + p["rise"] * (t - 2))
        q[:, 2] -= t * p["knee"]
    return q.ravel()


def init():
    preload.plant = Plant()
    preload.base = settings("drive5")


def cost(job):
    p, items = job
    policy = dict(preload.base, post=p)
    return float(np.mean([preload.trial(policy, x) for x in items]))


if __name__ == "__main__":
    bounds = dict(
        wait=(3.4, 7.5),
        height=(0.154, 0.179),
        hold=(0.54, 1.36),
        free=(0.16, 1.06),
        lag=(0.1, 1.2),
        follow=(-0.026, 0.071),
        load=(0.002, 0.046),
        brake=(0.005, 0.26),
        hip=(-0.009, 0.033),
        rise=(-0.015, 0.013),
        knee=(0.083, 0.12),
    )
    optimize(
        options(),
        bounds,
        [6.0, 0.167, 0.94, 0.62, 0.8, 0.014, 0.018, 0.121, 0.016, 0.002, 0.111],
        cost,
        preload.make,
        init,
    )
