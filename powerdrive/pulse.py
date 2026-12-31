"""Front-load an extension while preserving bounded joint targets and rates."""

import numpy as np


def pressure(d, action):
    p = d.j
    # Build a waypoint early in the first 20 ms of a jump. The velocity
    # term follows the current swing. Support is estimated from relative
    # tip heights, including trunk tilt, and the existing switches.
    q, dq = np.array(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    pitch = q[:, 1]
    joint = pitch + q[:, 2]
    leg = d.gait.radial * np.cos(q[:, :1]) + d.gait.tangent * np.sin(q[:, :1])
    span = 0.15 * (np.cos(pitch) + np.cos(joint))
    distal = 0.15 * np.cos(joint)
    xy = d.gait.mount * d.gait.radial + span[:, None] * leg
    imu = d.samples["imu"]["value"]
    height = xy @ imu[:2] - 0.15 * imu[2] * (np.sin(pitch) + np.sin(joint))
    load = np.exp(np.minimum(0, (height - height.max()) / 0.014))
    n = int(np.clip(round(p["contact_ms"]), 2, 14))
    axis = span * span + distal * distal + 0.003
    reach = (p["first"] * load + p["other"] * (1 - load)) * d.sign / axis
    if "loading" in p:
        # Project the current tip velocity onto gravity, including body
        # rotation. Extend legs that are unloading before the next tick.
        contact = np.asarray(d.samples["switches"]["value"])
        falling = d.sign * (span * dq[:, 1] + distal * dq[:, 2] + xy[:, 0] * imu[4] - xy[:, 1] * imu[3])
        gap = np.minimum(0.05, height.max() - height)
        need = p["loading"] * contact + p["unload"] * np.clip(falling, -3, 3)
        need += p["nearby"] * gap + p["moving"] * load * (contact == 0)
        reach += d.sign * need / axis
    start = d.reference - action * d.config["slew"]
    target = start.reshape(5, 3)
    middle = target + p["lead_in"] * (q - target) + 0.001 * n * p["inherit_rate"] * dq
    middle[:, 0] -= n * 0.001 * p["yaw_speed"] * (d.gait.tangent @ d.bearing)
    middle[:, 1] += span * reach
    middle[:, 2] += distal * reach + p["bend"] * d.sign
    limit = 0.05 * d.config["slew"]
    waypoint = start + np.clip(np.clip(middle.ravel(), *d.limits.T) - start, -n * limit, n * limit)
    end = waypoint + np.clip(d.reference - waypoint, -(20 - n) * limit, (20 - n) * limit)
    steps = np.vstack(
        [np.tile((waypoint - start) / n, (n, 1)), np.tile((end - waypoint) / (20 - n), (20 - n, 1))]
    )
    d.reference = end
    return steps / d.config["slew"]
