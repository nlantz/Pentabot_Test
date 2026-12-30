"""Brake the supporting feet progressively while lowering the returning feet."""

import numpy as np
from scipy.spatial.transform import Rotation
from workbench.driver import Command
from .plant import Plant
from .pilot import settings
from .search import optimize, options


def plant_feet(d, age, sign):
    g = d.gait
    cfg = d.params["mobile"] if getattr(d, "moving_press", False) else d.params["planting"]
    bend = round(cfg["wind"])
    push = round(cfg["push"])
    v = np.array(d.direction)
    r = d.params["radius"]
    if age >= bend + push:
        return g.ik(r * g.radial + v * cfg["reach"], cfg["tuck"], sign)
    if age == 0:
        joint = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        d.plant_pose = d.reference.reshape(5, 3).copy()
        d.plant_contact = np.asarray(d.samples["switches"]["value"]) > 0.5
        d.plant_speed = joint[1]
        d.plant_origin = joint[0]
    t = min(1.0, (age + 1) / bend)
    u = max(0, age + 1 - bend)
    # Predicted actuator lag, based on commanded and observed joint positions.
    anchor = d.plant_pose + cfg["spring"] * (d.plant_origin - d.plant_pose)
    anchor += cfg["coast"] * d.plant_speed * 0.02 * t * (2.0 - t)
    offset = (cfg["shift"] + cfg["pitch_out"] * u) * sign
    anchor[:, 1] += offset
    anchor[:, 2] += sign * cfg["load_knee"]
    # Absorb steering motion without changing the requested direction.
    path = (g.velocity[:2] + g.tangent * g.velocity[2] * r) * cfg["brake"]
    base = r * g.radial - path * t - v * cfg["sweep"] * (u / push)
    normal = g.ik(base, d.params["height"] + cfg["down"], sign).reshape(-1, 3)
    if u:
        normal[:, 1] += sign * u * cfg["pitch_out"]
    mix = np.where(d.plant_contact, cfg["hold"], cfg["swing"])
    mix = (mix * t + (1.0 - t)) * np.maximum(0.0, 1.0 - cfg["release"] * u / push)
    target = normal + (anchor - normal) * mix[:, None]
    target[:, 2] += sign * u * (cfg["curl"] + cfg["ramp"] * u / push)
    return target.ravel()


def init():
    global plant, base
    plant = Plant()
    base = settings("supported")


def make(r, n):
    return [
        (
            r.uniform(-np.pi, np.pi),
            r.choice([0.0, 0.2, 0.29, 0.35]),
            r.choice([-1.0, 0.0, 1.0]),
            int(r.integers(31, 83)),
            r.uniform(-0.018, 0.018, 15),
            r.uniform(-0.025, 0.025, 3),
            r.choice([0.0, 0.0, 0.0, 0.35]),
        )
        for i in range(n)
    ]


def episode(p, item):
    a, speed, yaw, ticks, noise, orientation, mag = item
    plant.reset(
        p,
        pose=plant.w.neutral + noise,
        orientation=Rotation.from_rotvec(orientation).as_quat()[[3, 0, 1, 2]],
    )
    u = np.array([np.cos(a), np.sin(a)])
    tr = []
    data = plant.w.data
    for j in range(-ticks, 33):
        if j < 0:
            cmd = Command(0.02 * (j + ticks), tuple(u * speed), yaw)
        else:
            cmd = Command(0.02 * (j + ticks), tuple(u * mag) if j < 16 else (0.0, 0.0), jump=j == 0)
        plant.act(cmd)
        if j == 0 and plant.driver.active != "launch":
            return 4.0
        if j >= -1:
            tr.append(
                (plant.summary[62:].copy().reshape(-1, 3), data.qpos[2], np.linalg.norm(data.qvel[3:5]))
            )
    z = np.vstack([x[0] for x in tr])[19:]
    air = z[:, 1] > 0
    starts = np.flatnonzero((~air[:-1]) & air[1:] & (z[1:, 2] > 0)) + 1
    if not len(starts):
        return 4.0
    a = starts[0]
    b = next((j for j in range(a + 1, len(z)) if not air[j]), len(z))
    rise = z[a:b, 0].max() - z[a - 1, 0]
    loss = max(0, 92 - b + a) * 0.017 + max(0.012 - rise, 0) * 67 - min(0.03, rise) * 14
    loss += max(0, 68 - a) * 0.003 + max(0, 0.056 - min(x[1] for x in tr)) * 63
    loss += np.mean([x[2] for x in tr]) * 0.14 + max(0, plant.summary[1] - 0.004) * 1000
    return float(loss)


def cost(job):
    p, batch = job
    config = dict(base, planting=p)
    loss = [episode(config, item) for item in batch]
    return float(np.mean(loss))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        wind=(2.0, 6.3),
        push=(1.7, 4.3),
        spring=(-0.25, 0.51),
        coast=(-0.62, 1.8),
        shift=(0.003, 0.084),
        pitch_out=(0.087, 0.12),
        load_knee=(-0.052, 0.018),
        brake=(-0.019, 0.045),
        sweep=(0.0, 0.039),
        down=(0.004, 0.027),
        hold=(0.08, 0.87),
        swing=(0.05, 0.76),
        release=(0.0, 0.88),
        curl=(-0.099, -0.05),
        ramp=(-0.023, 0.031),
        reach=(0.018, 0.091),
        tuck=(0.066, 0.083),
    )
    start = [
        5.0,
        2.0,
        0.0,
        0.0,
        0.047,
        0.104,
        -0.022,
        0.0,
        0.019,
        0.017,
        0.46,
        0.4,
        0.0,
        -0.083,
        0.0,
        0.051,
        0.074,
    ]
    optimize(args, bounds, start, cost, make, init)
