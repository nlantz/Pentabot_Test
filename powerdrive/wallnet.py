"""Choose a stroke on a driver press using gravity, joint motion and tip switches."""

import numpy as np


def features(d):
    u = d.bearing
    nearest = int(np.argmax(d.front))
    tangent = np.array([-u[1], u[0]])
    # Mirror left and right and order the feet around the approach leg.
    side = 1 if d.gait.tangent[nearest] @ u >= 0 else -1
    order = (nearest + side * np.arange(5)) % 5
    q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    imu = np.asarray(d.samples["imu"]["value"])
    sw = np.asarray(d.samples["switches"]["value"])
    bearing = d.gait.tangent[nearest] @ u
    rows = np.column_stack((q[:, 0] * side, q[:, 1:], dq[:, 0] * side, dq[:, 1:], sw))
    return np.r_[
        d.time - d.jumped,
        abs(bearing),
        d.front[nearest],
        imu[:2] @ u,
        side * (imu[:2] @ tangent),
        imu[2],
        side * (imu[3:5] @ u),
        imu[3:5] @ tangent,
        side * imu[5],
        rows[order].ravel(),
    ]


def apply(d, config):
    x = np.clip((features(d) - config["center"]) / config["scale"], -5, 5)
    votes = []
    for model in config["nets"]:
        value = x
        for i, (matrix, offset) in enumerate(model):
            value = np.asarray(matrix) @ value + offset
            if i < len(model) - 1:
                value = np.tanh(value)
        votes.append(1.0 / (1 + np.exp(-np.clip(value, -40, 40))))
    score = np.mean(votes, axis=0)
    score[0] += config["margin"]
    return modify(d.j, config["options"][int(np.argmax(score))])


def modify(j, changes):
    return {**j, **{key: j[key] + delta for key, delta in changes.items()}}
