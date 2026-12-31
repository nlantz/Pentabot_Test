"""Adjust walking impedance for unexpected tip contact and angular motion."""

import numpy as np


def support(d, j):
    # Estimate relative foot height from the last encoder and IMU sample.
    g = d.gait
    speed = np.linalg.norm(d.move)
    if speed < 0.005:
        return
    q = np.asarray(d.samples["encoders"]["value"][:15]).reshape(5, 3)
    imu = np.array(d.samples["imu"]["value"])
    switches = np.array(d.samples["switches"]["value"])
    yaw, pitch, knee = q.T
    xy = g.radial * g.mount + 0.15 * (np.cos(pitch) + np.cos(pitch + knee))[:, None] * (
        np.cos(yaw)[:, None] * g.radial + np.sin(yaw)[:, None] * g.tangent
    )
    down = xy @ imu[:2] - imu[2] * 0.15 * (np.sin(pitch) + np.sin(pitch + knee))
    unexpected = np.clip((np.max(down) - down - j["threshold"]) / 0.011, 0.0, 1.0)
    load = np.max(unexpected * switches)
    roll = np.clip(np.linalg.norm(imu[3:5]) - 0.32, 0, 1)
    weight = min(1.0, speed / 0.24)
    damping = j["kd"] + roll * j["rate"] + load * j["contact_d"]
    stiffness = j["kp"] + roll * j["spring"] + load * j["contact_p"]
    d.power(
        1 + weight * max(0.0, j["boost"] + load * j["release"]),
        35 + weight * np.clip(stiffness, -19, 45),
        0.65 + weight * np.clip(damping, -0.45, 1.05),
    )


def measure(p, key, i):
    from .inversion import measure as walk
    from .wallstudy import measure as study

    if key.startswith("walk"):
        r = walk(p, key, i)
        r[0] = min(6.0, max(-5.0, r[0])) + 1
        return r
    code, row = study((p, key, i))
    passed = code == "ok"
    quality = (
        1.5 * min(1.0, row[8] / 80)
        + min(1.0, row[13] / 6)
        + min(1.0, row[14] / 0.37)
        + np.clip(row[15] / 0.05, -1, 1)
        + np.clip(row[16] / 0.15, -1, 1)
        - 2 * row[17]
        - 0.9 * min(1.0, row[5] / 0.1)
    )
    return np.array([quality, passed, *row[:13]], float)
