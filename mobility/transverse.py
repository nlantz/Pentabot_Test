"""Fast gait experiment. Drive four mostly transverse legs through yaw arcs."""

import numpy as np
from .search import optimize, options
from .sprint import config, make
from .plant import Plant
from .pilot import settings
from workbench.driver import Command


def sweep(g, p, v, omega, phase, sign):
    a = v / max(np.linalg.norm(v), 0.01)
    fore = g.radial @ a
    lateral = g.tangent @ a
    nearest = int(np.argmax(abs(fore)))
    old = getattr(g, "spare", nearest)
    if abs(fore[old]) + 0.021 >= abs(fore[nearest]):
        nearest = old
    g.spare = nearest
    order = (np.arange(5) - nearest) % 5
    # Alternate opposite pairs. Offset the touchdown of the two
    # feet in each pair to smooth out torso acceleration.
    timing = (phase + 0.5 * (order % 2) + p["gap"] * (order > 2)) % 1.0
    duty = p["duty"]
    swing = np.clip((timing - duty) / (1 - duty), 0.0, 1.0)
    path = (duty * 0.5 - timing + swing) / p["freq"]
    shift = np.arctan2(fore, abs(lateral)) * np.sign(lateral) * p["orient"]
    shift[nearest] = 0.0
    axis = g.radial * np.cos(shift[:, None]) - g.tangent * np.sin(shift[:, None])
    side = axis[:, ::-1] * [-1.0, 1.0]
    arm = p["radius"] - g.mount
    neutral = g.mount * g.radial + arm * axis
    velocity = p["gain"] * v + omega * neutral[:, ::-1] * [-1, 1]
    along = path[:, None] * velocity
    # Keep the load-bearing yaw swing separate from reach and height.
    yaw = np.sum(along * side, axis=1) / arm
    travel = np.sum(along * axis, axis=1)
    span = arm + p["axial"] * travel + p["extend"] * arm * (1 - np.cos(yaw))
    duration = 1.0 - duty + 2 * p["margin"]
    frac = ((timing - duty + p["margin"] + p["lead"]) % 1.0) / duration
    lift = np.sin(np.pi * np.minimum(1.0, frac)) ** p["curve"]
    down = p["height"] - p["lift"] * lift
    # The fifth leg is nearest the direction of travel. It sweeps
    # radially at reduced amplitude to avoid knee speed saturation.
    span[nearest] = arm + p["radial"] * travel[nearest]
    down[nearest] -= p["tuck"]
    down += p["balance_z"] * fore
    knee = 2 * np.arccos(np.clip(np.hypot(span, down) / 0.30, 0.51, 1))
    hip = np.arctan2(down, span) - 0.5 * knee
    return np.stack((yaw - shift, sign * hip, sign * knee), axis=1).ravel()


def init():
    global base, plant
    base = settings("puppet5")
    plant = Plant()


def variant(base, params):
    return config(base, dict(params, c2=0.0, s2=0.0, c3=0.0, s3=0.0))


def cost(job):
    p, items = job
    c = variant(base, p)
    scores = []
    for angle, speed, noise in items:
        plant.reset(c, pose=plant.w.neutral + noise)
        u = np.array([np.cos(angle), np.sin(angle)])
        tr = []
        for j in range(-12, 70):
            plant.act(Command(0.02 * (j + 12), tuple(u * speed) if j >= 0 else (0.0, 0.0)))
            if j >= 21:
                tr.append(np.column_stack([plant.summary[2:62].reshape(-1, 3), plant.summary[63::3]]))
        z = np.vstack(tr)
        v = z[:, :2] @ u
        l = z[:, :2] @ (-u[1], u[0])
        yaw = z[:, 2]
        loss = abs(v.mean() - speed) * 9 + np.mean(abs(l)) * 3 + np.mean(abs(yaw)) * 1.85
        loss += abs(yaw.mean()) * 2 + max(0.0, max(abs(yaw)) - 0.31) * 0.32
        loss += (
            5 * np.mean(z[:, 3])
            + np.mean((abs(v - speed) > 0.2) | (abs(l) > 0.18) | (abs(yaw) > 0.35)) * 1.4
        )
        loss += max(0, speed - 0.13 - v.mean()) * 12 + max(0, plant.summary[1] - 0.004) * 850
        scores.append(loss)
    return float(np.mean(scores) + 0.15 * np.max(scores))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(2.5, 4.6),
        lift=(0.004, 0.026),
        height=(0.07, 0.111),
        radius=(0.251, 0.317),
        gyro=(-0.11, 0.2),
        gain=(0.91, 1.3),
        duty=(0.435, 0.605),
        lead=(-0.117, 0.019),
        margin=(-0.062, 0.071),
        curve=(0.61, 2.5),
        feed=(-0.11, 0.6),
        orient=(0.64, 1.09),
        gap=(-0.14, 0.14),
        axial=(0.05, 1.1),
        extend=(-0.45, 1.2),
        radial=(0.22, 0.88),
        tuck=(0.0, 0.034),
        balance_z=(-0.006, 0.006),
    )
    mean = [
        3.43,
        0.013,
        0.096,
        0.289,
        0.012,
        1.06,
        0.51,
        -0.054,
        0.02,
        1.2,
        0.23,
        0.92,
        0.043,
        0.77,
        0.64,
        0.51,
        0.013,
        0.0,
    ]
    optimize(args, bounds, mean, cost, make, init)
