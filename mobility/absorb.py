"""Keep a loaded running foot sweeping until the other legs take the weight."""

import numpy as np
from . import momentum
from .pilot import settings
from .plant import Plant
from .search import optimize, options
from workbench.driver import Command
from .sequence import intervals


def absorb(d, pose, age, sign):
    p = d.params["absorb"]
    q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    hip, knee = q[:, 1], q[:, 2]
    arm = 0.15 * (np.cos(hip) + np.cos(hip + knee))
    end = 0.15 * np.cos(hip + knee)
    v = sign * (arm * dq[:, 1] + end * dq[:, 2])
    contact = np.asarray(d.samples["switches"]["value"])
    if age == 0:
        d.arrival = d.gait.radial @ d.move_at_press
    # Carry some of the measured shoulder/knee velocity through
    # braking. Relieve the lift of the previously loaded feet.
    keep = p["moving"] * d.push_stance + p["free"] * (1.0 - d.push_stance)
    weight = max(0.0, 1.0 - age / p["time"])
    predict = q + 0.02 * dq + p["lag"] * (d.reference.reshape(5, 3) - q)
    pose = pose + weight * keep[:, None] * (predict - pose)
    bias = p["plant"] * contact + p["fall"] * (1.0 - contact) + p["front"] * d.arrival
    bias += np.clip(v, -0.4, 0.4) * p["rate"]
    pose[:, 1] += sign * weight * (bias + p["heave"] * age)
    return pose


def init():
    momentum.plant = Plant()
    momentum.base = settings("drive6")


def trial(code, item):
    angle, speed, n, noise, yaw = item
    plant = momentum.plant
    plant.reset(code, pose=plant.w.neutral + noise)
    u = np.array([np.cos(angle), np.sin(angle)])
    tr = []
    for j in range(-n - 14, 23):
        move = tuple(u * speed) if -n <= j < 16 else (0.0, 0.0)
        plant.act(Command(0.02 * (j + 14 + n), move, yaw if j < 0 else 0.0, jump=j == 0))
        if j >= -1:
            tr.append(
                (
                    plant.summary[62:].reshape(20, 3).copy(),
                    plant.w.data.qpos[2],
                    np.linalg.norm(plant.w.data.qvel[3:5]),
                )
            )
    z = np.vstack([x[0] for x in tr])[19:]
    flights = [(a, b) for a, b in intervals(z[:, 1] > 0) if 0 < a <= 340 and z[a, 2] > 0.0]
    cost = max(0.0, plant.summary[1] - 0.004) * 1000.0 + max(0.0, 0.059 - min(x[1] for x in tr)) * 100.0
    cost += np.mean([x[2] for x in tr]) * 0.23
    if not flights:
        return cost + 5.0

    def quality(a, b):
        rise = z[a:b, 0].max() - z[a - 1, 0]
        return min(1.0, (b - a) / 80.0) + min(1.0, rise / 0.011) + float(rise >= 0.01 and b - a >= 60)

    # Reward maintaining load through the preparation, without giving
    # a late departure credit for the first one.
    a, b = flights[0]
    cost -= 1.8 * quality(a, b) + 0.6 * max(quality(i, j) for i, j in flights)
    cost -= min(a, 145) * 0.015
    cost += np.mean(z[1:152, 1]) * 3.6 + np.maximum(z[1:122, 2], 0.0).mean() * 500.0
    return float(cost)


def score(job):
    p, batch = job
    code = dict(momentum.base, absorb=p)
    return float(np.mean([trial(code, item) for item in batch]))


if __name__ == "__main__":
    bounds = dict(
        moving=(0.0, 1.2),
        free=(-0.12, 0.75),
        time=(1.05, 5.8),
        lag=(0.0, 1.15),
        plant=(-0.056, 0.044),
        fall=(-0.044, 0.06),
        front=(-0.032, 0.032),
        rate=(-0.116, 0.133),
        heave=(-0.03, 0.024),
    )
    optimize(
        options(),
        bounds,
        [0.44, 0.19, 3.0, 0.59, -0.013, 0.009, 0.0, -0.026, 0.004],
        score,
        momentum.make,
        init,
    )
