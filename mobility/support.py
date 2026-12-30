"""Optimize foot height through the exchange between diagonal pairs."""

import numpy as np
from .search import optimize, options
from .pilot import settings
from .plant import Plant
from .check import sustained
from workbench.driver import Command


def wave(p, prefix, size, phase):
    # Continuous cyclic cubic interpolation, shared between supports.
    values = np.array([p[prefix + str(k)] for k in range(size)])
    idx = np.floor(size * phase).astype(int)
    t = size * phase - idx
    a = values[(idx - 1) % size]
    b = values[idx % size]
    c = values[(idx + 1) % size]
    d = values[(idx + 2) % size]
    return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))


def path(g, p, axis, timing, near, phase, fore, xy, down):
    params = p["supports"]
    lift = wave(params, "z", 14, timing)
    lift += fore * wave(params, "arm", 5, timing)
    lift[near] = wave(params, "tip", 7, phase * 2.0)
    travel = wave(params, "v", 7, timing)
    travel[near] *= 0.34
    # Advance or retard the supporting feet as the load changes hands.
    xy = xy + axis * travel[:, None]
    down = down + lift
    if "bridge_swing" in p:
        from .bridge import exchange

        return exchange(g, p, axis, timing, near, phase, fore, xy, down)
    return xy, down


def init():
    global plant, base
    plant = Plant()
    base = settings("load1")


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.choice([1.0, 1.0, 1.0, 1.0, r.uniform(0.8, 0.99)]),
            r.uniform(-0.018, 0.018, 15),
        )
        for _ in range(n)
    ]


def trial(code, item):
    a, speed, noise = item
    plant.reset(code, pose=plant.w.neutral + noise)
    u = np.array([np.cos(a), np.sin(a)])
    move = tuple(u * speed)
    trace = []
    for i in range(-14, 72):
        plant.act(Command(0.02 * (14 + i), move if i >= 0 else (0.0, 0.0)))
        if i >= 22:
            trace.append(
                np.column_stack((plant.summary[2:62].reshape(-1, 3), plant.summary[62:].reshape(-1, 3)))
            )
    z = np.vstack(trace)
    err = z[:, :2] @ u - speed
    lateral = z[:, :2] @ (-u[1], u[0])
    yaw = abs(z[:, 2])
    air = z[:, 4] > 0
    block = air.reshape(-1, 20).any(axis=1)
    good = (abs(err) < 0.19) & (abs(lateral) < 0.17) & (yaw < 0.34) & ~air
    bad = 1.0 - good.mean()
    loss = air.mean() * 7.0 + block.mean() * 2.0 + max(0.0, z[:, 5].max()) * 140.0
    loss += 2.0 * bad - 0.003 * min(600, sustained(good)) - 0.0015 * min(640, sustained(~air))
    loss += abs(err.mean()) * 10.0 + max(0.0, abs(err.mean()) - 0.128) * 32.0 + np.std(err) * 4.0
    loss += (
        yaw.mean() * 3.0
        + yaw.max() * 0.38
        + abs(lateral).mean() * 4.0
        + max(0.0, plant.summary[1] - 0.004) * 1000.0
    )
    return float(loss)


def score(job):
    p, batch = job
    code = dict(base, supports=p)
    losses = [trial(code, x) for x in batch]
    return float(0.8 * np.mean(losses) + 0.2 * np.quantile(losses, 0.86))


if __name__ == "__main__":
    args = options()
    bounds = {
        key + str(i): (-width, width)
        for key, n, width in (("z", 14, 0.0055), ("arm", 5, 0.004), ("tip", 7, 0.009), ("v", 7, 0.008))
        for i in range(n)
    }
    optimize(args, bounds, np.zeros(len(bounds)), score, make, init)
