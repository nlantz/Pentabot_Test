"""Use three positive-knee supports while the opposing pair rolls into inversion."""

import numpy as np
from .search import optimize, options
from . import rest
from .plant import Plant
from .pilot import settings
from .pivot import make


def ready(g, q, p):
    # The tripod surrounds the center of mass. Hand back to the
    # regular roll once the two free knees are on the other side.
    if not hasattr(g, "tripod"):
        g.tripod = np.array([True, False, True, True, False])
    if np.max(q[~g.tripod, 2]) < -p["transfer"]:
        g.finished = True
    return not getattr(g, "finished", False)


def prepare(g, q, p):
    support = g.tripod
    k = q[:, 2]
    hip = np.maximum(
        -p["elbow"], -p["guide"] / np.maximum(np.cos(0.5 * k), 0.53) - 0.5 * (k - p["lead"])
    )
    goal = np.column_stack((np.zeros(5), hip, k - 0.36))
    goal[support, 1] = -p["elbow"]
    goal[support, 2] = p["elbow"] - p["lower"]
    return goal


def press(d, age, sign):
    g = d.gait
    p = d.params["tripod"]
    q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    anchor = g.tripod
    t = age + 1
    n = round(p["wait"])
    steps = round(p["power"])
    s = np.clip(t - n, 0, steps)
    target = prepare(g, q, p)
    # Keep the returning pair at the same commanded height as the
    # stationary tripod before extending all five supports.
    knee = q[:, 2]
    reach = np.sin(p["elbow"]) + np.sin(p["lower"])
    angle = np.arcsin(np.minimum(0.88, reach / (2 * np.cos(0.5 * knee))))
    pitch = -angle - 0.5 * (knee - p["forward"])
    target[~anchor, 1] = np.maximum(-p["elbow"], pitch[~anchor])
    target[anchor, 1] += s * p["pitch"]
    target[anchor, 2] -= s * p["rate"]
    target[~anchor, 1] -= s * p["push"]
    if t > n + steps:
        return g.ik(g.radial * d.params["radius"], d.params["height"], sign)
    return target.ravel()


def init():
    rest.plant = Plant()
    rest.base = settings("puppet9")


def score(job):
    p, batch = job
    policy = dict(rest.base, tripod=p)
    values = [rest.measure(policy, item) for item in batch]
    return float(np.mean(values))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        transfer=(0.99, 1.53),
        elbow=(0.39, 0.64),
        guide=(0.181, 0.32),
        lead=(0.01, 0.21),
        lower=(0.06, 0.2),
        wait=(1.0, 6.2),
        power=(2.5, 5.9),
        forward=(0.024, 0.195),
        pitch=(-0.035, 0.008),
        rate=(0.075, 0.12),
        push=(0.032, 0.099),
    )
    mean = [1.3, 0.475, 0.248, 0.17, 0.136, 4.0, 4.0, 0.12, -0.008, 0.113, 0.065]
    optimize(args, bounds, mean, score, make, init)
