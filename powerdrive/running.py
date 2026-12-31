"""Shift each foot from its current gait phase into a loaded extension."""

import numpy as np


def extend(d, j, ref, k, amount):
    if k == 0:
        q, dq = np.array(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        pitch = q[:, 1]
        joint = pitch + q[:, 2]
        leg = d.gait.radial * np.cos(q[:, :1]) + d.gait.tangent * np.sin(q[:, :1])
        xy = d.gait.mount * d.gait.radial + 0.15 * (np.cos(pitch) + np.cos(joint))[:, None] * leg
        down = 0.15 * (np.sin(pitch) + np.sin(joint))
        gravity = np.array(d.samples["imu"]["value"][:3])
        height = xy @ gravity[:2] - gravity[2] * down
        gap = height.max() - height
        d.loaded = np.exp(-gap / j["band"])
        d.launch_q = q + j["momentum"] * 0.02 * dq
        d.launch_xy = xy
        d.launch_height = down * d.sign
    if k >= 2 and "withdraw" in j:
        # Keep following the initial swept path through the unloading
        # transition. Avoid driving an extended leg back into the ground.
        span = d.launch_xy - j["stroke"] * d.bearing
        down = d.launch_height + j["extend"] + j["roll"] * d.front
        goal = d.pose(span, down)
        return d.reference + j["withdraw"] * (goal - d.reference)
    if k >= 2:
        return d.pose(
            j["end"] * d.gait.radial - j["sweep"] * d.bearing, j["depth"] + j["bias"] * d.front
        )
    gain = j["swing"] + (1 - j["swing"]) * d.loaded
    delta = (j["burst"] + k * j["extra"]) * gain
    travel = j["step"] * (k + 1)
    q = d.pose(d.launch_xy - travel * d.bearing, d.launch_height + delta + d.front * j["trim"]).reshape(
        5, 3
    )
    q[:, 1] += j["bias_p"] * d.sign * gain
    q[:, 2] -= j["bias_k"] * d.sign * gain
    return (q + j["carry"] * (1.0 - k) * (d.launch_q - ref)).ravel()
