"""Drive on the inverted elbow-down IK solution without reversing the knees."""

import numpy as np
from scipy.spatial.transform import Rotation
from workbench.driver import Command
from .pilot import settings
from .plant import Plant
from .check import sustained
from .search import optimize, options


def walk(g, move, turn, samples):
    p = g.params["high"]
    imu = samples["imu"]["value"]
    u = np.r_[move, turn]
    g.velocity += p["filter"] * (u - g.velocity)
    speed = np.linalg.norm(g.velocity[:2])
    yaw = g.velocity[2]
    curve = 0.0
    if "curve_gait" in g.params and yaw and speed:
        from .high_arc import parameters

        p, curve = parameters(g.params, yaw, speed)
    active = min(1.0, (speed + 0.21 * abs(yaw)) / 0.12)
    g.bias = np.clip(0.95 * g.bias + 0.031 * (yaw - imu[5]), -0.4, 0.4) * active
    omega = yaw * p["turn"] + active * p["gyro"] * (yaw - imu[5]) + g.bias
    r = p["radius"]
    velocity = p["gain"] * g.velocity[:2] + r * omega * g.tangent
    phase = (g.phase + 0.4 * np.arange(5)) % 1.0
    g.phase = (g.phase + p["freq"] * 0.02) % 1.0 if active > 0.005 else 0.0
    duty = p["duty"]
    s = np.clip((phase - duty) / (1.0 - duty), 0.0, 1.0)
    s += p["blend"] * (s * s * (3.0 - 2.0 * s) - s)
    along = (duty * 0.5 - phase + s) * min(
        1.0 / p["freq"], 0.104 / max(0.01, np.max(np.linalg.norm(velocity, axis=1)) * duty)
    )
    xy = g.radial * r + velocity * along[:, None]
    z = (phase - duty + p["margin"] + p["lead"]) % 1.0
    lift = np.sin(np.pi * np.minimum(1.0, z / (1.0 - duty + 2.0 * p["margin"]))) ** p["curve"]
    down = p["height"] - active * p["lift"] * lift
    q = g.ik(xy, down, 1).reshape(-1, 3)
    # The positive knee solution needs the opposite hip angle, with
    # the upper link beyond vertical when the foot retracts.
    q[:, 1] = -q[:, 1] - q[:, 2]
    if curve:
        from .high_arc import adjust

        q[:, 0] += adjust(g, curve, phase[0], yaw, np.arctan2(g.velocity[1], g.velocity[0]))
    from .perch import crouch

    rest = crouch(g, g.params["perch"])
    pose = rest + active * (q.ravel() - rest)
    prev = getattr(g, "last_high", rest)
    g.last_high = pose.copy()
    return pose + p["feed"] * (pose - prev)


def init():
    global plant, base
    plant = Plant()
    base = settings("hinge2")


def make(r, n):
    batch = []
    for i in range(n):
        speed = r.uniform(0.215, 0.35) if i % 3 != 1 else 0.0
        yaw = r.choice([-1.0, 1.0]) if i % 3 else 0.0
        angle = r.uniform(-np.pi, np.pi)
        rot = Rotation.from_euler(
            "ZYX",
            [r.uniform(-np.pi, np.pi), r.uniform(-0.025, 0.025), np.pi + r.uniform(-0.025, 0.025)],
        ).as_quat()[[3, 0, 1, 2]]
        batch.append(
            (
                speed,
                yaw,
                np.array([np.cos(angle), np.sin(angle)]),
                rot,
                r.uniform(-0.018, 0.018, 15),
                int(r.integers(15, 26)),
            )
        )
    return batch


def trial(p, item):
    speed, yaw, u, rot, noise, n = item
    plant.reset(p, pose=plant.w.neutral + noise, orientation=rot)
    tr = []
    for i in range(-n, 67):
        plant.act(
            Command(0.02 * (n + i), tuple(u * speed) if i >= 0 else (0.0, 0.0), yaw if i >= 0 else 0.0)
        )
        if i >= 0:
            tr.append(np.column_stack([plant.summary[2:62].reshape(-1, 3), plant.summary[63::3]]))
    z = np.vstack(tr)
    forward = z[:, :2] @ u
    spin = z[:, 2] - yaw
    onset = np.flatnonzero(forward >= 0.3 * speed if speed else abs(spin) < 0.55)
    a = abs(forward[350:] - speed)
    b = abs(z[350:, :2] @ (-u[1], u[0]))
    c = abs(spin[350:])
    gap = z[350:, 3]
    good = (a < 0.185) & (b < 0.16) & (c < 0.336) & (gap == 0.0)
    loss = a.mean() * 7.0 + b.mean() * 6.0 + c.mean() * 2.5 + c.max() * 0.74 + gap.mean() * 5.0
    loss += 0.0015 * max(0, 540 - sustained(good)) + 0.004 * max(
        0, (onset[0] if len(onset) else 750) - 290
    )
    loss += max(0.0, plant.summary[1] - 0.004) * 1000.0
    return float(loss)


def evaluate(job):
    p, items = job
    code = dict(base, high=p)
    values = [trial(code, e) for e in items]
    return float(np.mean(values) + 0.19 * np.quantile(values, 0.9))


if __name__ == "__main__":
    bounds = dict(
        radius=(0.201, 0.248),
        height=(0.165, 0.197),
        freq=(2.35, 3.75),
        duty=(0.515, 0.68),
        lead=(-0.085, 0.016),
        curve=(0.65, 1.58),
        margin=(0.015, 0.075),
        lift=(0.009, 0.026),
        filter=(0.22, 0.56),
        turn=(0.96, 1.19),
        gyro=(-0.04, 0.144),
        gain=(0.99, 1.24),
        blend=(0.1, 0.72),
        feed=(-0.014, 0.32),
    )
    start = [
        0.227,
        0.178,
        2.82,
        0.61,
        -0.029,
        1.0,
        0.044,
        0.016,
        0.34,
        1.075,
        0.026,
        1.079,
        0.34,
        0.091,
    ]
    optimize(options(), bounds, start, evaluate, make, init)


def inverse(g, xy, down):
    """Recover the positive-knee solution used by the elevated inverted stance."""
    q = g.ik(xy, down, 1).reshape(-1, 3)
    q[:, 1] = -q[:, 1] - q[:, 2]
    return q.ravel()


def reach(d, direction, front):
    from .perch import crouch

    g = d.gait
    base = crouch(g, d.params["perch"]).reshape(5, 3)
    if not any(direction):
        return base.ravel()
    h = d.params["high"]
    xy = h["radius"] * g.radial + front[:, None] * direction * d.params["contact"]["reach"]
    q = inverse(g, xy, h["height"] - 0.026 * front).reshape(5, 3)
    return np.where((front > 0.0)[:, None], q, base).ravel()
