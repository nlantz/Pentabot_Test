"""An inverted resting stance with slightly bent knees before the first drive."""

import numpy as np
from .pilot import settings
from .plant import Plant
from .search import options, optimize
from .pivot import make
from scipy.spatial.transform import Rotation
from workbench.driver import Command


def rest(g, q, p):
    # Stop the knee just after the tips take weight from the elbows.
    target = np.zeros_like(q)
    target[:, 1] = -p["elbow"]
    target[:, 2] = p["knee"]
    return target.ravel()


def push(d, age, unit):
    p = d.params["rest"]
    q = d.launch_base.reshape(-1, 3).copy()
    t = max(0, age + 1 - round(p["wind"]))
    n = round(p["period"])
    up = min(t, n)
    down = max(0, t - n)
    q[:, 1] -= up * (p["extend"] + p["ramp"] * up / n) - down * p["fold"]
    q[:, 2] -= up * p["straight"] + down * p["bend"]
    q[:, 0] -= up * p["swing"] * (d.gait.tangent @ unit)
    # Preserve enough hip pitch to keep the body off the floor on return.
    q[:, 1] = np.minimum(q[:, 1], -p["catch"] - 0.5 * q[:, 2])
    return q.ravel()


def init():
    global plant, base
    plant = Plant()
    base = settings("puppet9")


def measure(code, item):
    tilt, ticks, noise, clearance = item
    quat = Rotation.from_euler("ZYX", [0.0, tilt[0], np.pi + tilt[1]]).as_quat()[[3, 0, 1, 2]]
    plant.reset(code, pose=plant.w.neutral + noise, orientation=quat, clearance=clearance)
    tr = []
    data = plant.w.data
    for i in range(-ticks, 40):
        plant.act(Command(0.02 * (ticks + i), jump=i == 0))
        if i == 0 and plant.driver.active != "launch":
            return 5.0
        tr.append(
            (plant.summary[62:].reshape(-1, 3).copy(), data.qpos[2], np.linalg.norm(data.qvel[3:5]))
        )
    z = np.vstack([r[0] for r in tr])[ticks * 20 - 1 :]
    air = z[:, 1] > 0
    starts = np.flatnonzero((~air[:-1]) & air[1:] & (z[1:, 2] > 0)) + 1
    if not len(starts):
        return 4.9
    a = starts[0]
    b = next((i for i in range(a + 1, len(z)) if not air[i]), len(z))
    rise = z[a:b, 0].max() - z[a - 1, 0]
    loss = max(0.013 - rise, 0) * 100 + max(0.0, 87 - b + a) * 0.016 - min(0.035, rise) * 14
    loss += max(0.0, 84 - a) * 0.004
    loss += max(0.054 - min(r[1] for r in tr), 0.0) * 90 + np.mean([r[2] for r in tr]) * 0.064
    loss += max(0, plant.summary[1] - 0.004) * 1000
    return float(loss)


def evaluate(job):
    p, batch = job
    code = dict(base, rest=dict(p, swing=0.021))
    loss = [measure(code, item) for item in batch]
    return float(np.mean(loss) + 0.1 * np.max(loss))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        elbow=(0.36, 0.6),
        knee=(0.045, 0.425),
        wind=(0.0, 4.0),
        period=(2.1, 5.5),
        extend=(0.043, 0.119),
        ramp=(-0.05, 0.05),
        straight=(-0.05, 0.12),
        fold=(0.054, 0.12),
        bend=(0.0, 0.12),
        catch=(0.168, 0.345),
    )
    mean = [0.44, 0.27, 2.0, 4.0, 0.095, 0.0, 0.025, 0.106, 0.06, 0.23]
    optimize(args, bounds, mean, evaluate, make, init)
