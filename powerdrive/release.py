"""Use joint feedback to spread takeoff load over the tips."""

import numpy as np


def balance(d, target, j):
    q, dq = np.array(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    pitch = q[:, 1]
    joint = pitch + q[:, 2]
    leg = d.gait.radial * np.cos(q[:, :1]) + d.gait.tangent * np.sin(q[:, :1])
    x = 0.15 * (np.cos(pitch) + np.cos(joint))
    y = 0.15 * np.cos(joint)
    xy = d.gait.mount * d.gait.radial + x[:, None] * leg
    gravity = np.array(d.samples["imu"]["value"][:3])
    down = xy @ gravity[:2] - 0.15 * gravity[2] * (np.sin(pitch) + np.sin(joint))
    down += d.sign * j["look"] * (x * dq[:, 1] + y * dq[:, 2])
    adjust = (down.mean() - down) * d.sign / (x * x + y * y + 0.003)
    prev = d.reference.reshape(5, 3)
    goal = target.reshape(5, 3)
    target = prev + (goal - prev) * j["mix"]
    target[:, 1] += j["pitch_bias"] + j["level"] * adjust * x
    target[:, 2] += j["knee_bias"] + j["level"] * adjust * y
    return target.ravel()
