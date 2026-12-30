"""Redistribute expected stance load via the vertical Jacobian and sampled attitude."""

import numpy as np


def distribute(g, p, samples, xy, down, sign, weight):
    a = p["pressure"]
    imu = np.asarray(samples["imu"]["value"])
    q, dq = np.asarray(samples["encoders"]["value"]).reshape(2, 5, 3)
    hip, knee = q[:, 1], q[:, 2]
    arm = 0.15 * (np.cos(hip) + np.cos(hip + knee))
    forearm = 0.15 * np.cos(hip + knee)
    speed = sign * (arm * dq[:, 1] + forearm * dq[:, 2])
    touches = np.asarray(samples["switches"]["value"])
    plan = (p["height"] - down) / max(0.005, p["lift"])
    gate = np.clip(1.0 - plan * 1.7, 0.0, 1.0)
    load = (1.0 - a["sense"]) * gate + a["sense"] * touches
    # Estimate local vertical speed from the two pitch encoders and
    # torso angular speed, without a simulator velocity channel.
    rate = sign * (xy[:, 0] * imu[4] - xy[:, 1] * imu[3])
    tilt = xy @ imu[:2]
    average = np.dot(speed + rate, touches) / max(1.0, touches.sum())
    demand = a["force"] * load + a["level"] * tilt + a["damp"] * rate + a["heave"] * average
    demand += a["toe_speed"] * (speed - average) * gate
    demand = np.clip(demand, -9.0, 9.0)
    # Virtual work maps the load request onto ordinary servo position
    # offsets. All torque is produced through the stock PD and power bus.
    offset = np.zeros((5, 3))
    offset[:, 1] = sign * demand * arm / 35.0
    offset[:, 2] = sign * demand * forearm / 35.0
    return weight * offset.ravel()


def make(r, n):
    return [
        (r.uniform(-np.pi, np.pi), r.choice([1.0, 1.0, 0.84, 1.0, 0.91]), r.uniform(-0.018, 0.018, 15))
        for i in range(n)
    ]


def init():
    from . import overlap
    from .pilot import settings

    overlap.init()
    overlap.base = settings("puppet9")


def compose(args):
    from .pilot import settings
    from .sprint import config

    p = args.copy()
    gait = settings("support1")
    gait["freq"] = 50.0 / round(p.pop("period"))
    for k in tuple(p):
        if k in gait:
            gait[k] = p.pop(k)
    return dict(config(settings("puppet9"), gait), pressure=p)


def score(job):
    from . import overlap

    p, items = job
    policy = compose(p)
    losses = [overlap.trial(policy, e) for e in items]
    return float(0.85 * np.mean(losses) + 0.15 * max(losses))


if __name__ == "__main__":
    from .search import optimize, options

    args = options()
    bounds = dict(
        period=(12, 17),
        height=(0.082, 0.113),
        radius=(0.247, 0.278),
        split=(-0.026, 0.104),
        lift=(0.009, 0.028),
        gain=(0.93, 1.12),
        splay=(0.44, 0.82),
        lead=(-0.10, -0.04),
        margin=(0.02, 0.073),
        duty=(0.48, 0.60),
        feed=(0.21, 0.65),
        tuck=(-0.002, 0.011),
        force=(-3.5, 5.5),
        sense=(0.01, 0.91),
        level=(-110.0, 148.0),
        damp=(-9.0, 17.0),
        heave=(-14.0, 14.0),
        toe_speed=(-7.0, 10.0),
    )
    mean = [
        14.0,
        0.095,
        0.259,
        0.012,
        0.019,
        0.99,
        0.61,
        -0.071,
        0.055,
        0.553,
        0.45,
        0.005,
        1.0,
        0.3,
        24.0,
        3.0,
        -0.2,
        0.4,
    ]
    optimize(args, bounds, mean, score, make, init)
