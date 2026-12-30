"""Brake directly in the high stance before transferring to a vertical jump."""

import numpy as np
from workbench.driver import Command
from .pilot import settings
from .search import optimize, options
from .plant import Plant
from . import high
from .sequence import intervals


def prepare(d, age, v):
    from .hinge import stroke
    from .perch import crouch

    p = d.params["ready"]
    g = d.gait
    n = round(p["ticks"])
    if age >= n:
        return stroke(d, age - n, v)
    if not age:
        q, dq = np.array(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        d.ready_pose = q + p["lag"] * (d.reference.reshape(5, 3) - q)
        d.ready_rate = dq
        d.loaded_tips = np.array(d.samples["switches"]["value"])
    u = (age + 1) / n
    position = crouch(g, d.params["perch"]).reshape(5, 3)
    moving = d.ready_pose + d.ready_rate * p["lead"] * u * (1.0 - u)
    delay = (1.0 - u) ** p["fade"]
    hold = p["stance"] * d.loaded_tips + p["swing"] * (1.0 - d.loaded_tips)
    weight = np.clip(delay * hold, 0.0, 1.0)
    target = position + weight[:, None] * (moving - position)
    target[:, 0] -= (
        p["travel"] * np.sin(np.pi * u) * (g.tangent @ g.velocity[:2] + 0.24 * g.velocity[2])
    )
    target[:, 1] -= p["press"] * np.sin(np.pi * u)
    target[:, 2] -= p["load"] * (1.0 - u) + p["curl"] * np.sin(np.pi * u)
    return target.ravel()


def init():
    global plant, base
    plant = Plant()
    base = settings("drive5")


def make(r, n):
    return [(*e, int(r.integers(25, 74))) for e in high.make(r, n)]


def trial(policy, item):
    speed, yaw, u, rot, noise, n, m = item
    plant.reset(policy, pose=plant.w.neutral + noise, orientation=rot)
    tr = []
    for t in range(-n - m, 29):
        if -m <= t < 0:
            c = Command(0.02 * (t + n + m), tuple(speed * u), yaw)
        else:
            c = Command(0.02 * (t + n + m), jump=t == 0)
        plant.act(c)
        if t >= -1:
            tr.append(plant.summary[62:].copy().reshape(-1, 3))
    z = np.vstack(tr)[19:]
    for a, b in intervals(z[:, 1] > 0):
        if a == 0 or a > 340 or z[a, 2] <= 0:
            continue
        h = z[a:b, 0].max() - z[a - 1, 0]
        return float(
            max(0.0, 0.0116 - h) * 102.0
            + max(0, 84 - (b - a)) * 0.017
            + max(0.0, plant.summary[1] - 0.004) * 1000.0
        )
    return 2.74


def cost(job):
    p, batch = job
    code = dict(base, ready=p)
    return float(np.mean([trial(code, x) for x in batch]))


if __name__ == "__main__":
    bounds = dict(
        ticks=(3.1, 7.35),
        lag=(0.13, 1.02),
        lead=(-0.026, 0.064),
        fade=(0.57, 2.83),
        stance=(0.59, 1.38),
        swing=(0.21, 1.27),
        travel=(-0.11, 0.34),
        press=(-0.021, 0.034),
        load=(-0.021, 0.047),
        curl=(-0.026, 0.031),
    )
    optimize(
        options(),
        bounds,
        [6.0, 0.7, 0.021, 1.17, 1.0, 0.7, 0.15, 0.006, 0.018, 0.004],
        cost,
        make,
        init,
    )
