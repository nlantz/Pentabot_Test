"""Move the leading and trailing feet sideways during a directed jump."""

import numpy as np


def tuck(d, j):
    g = d.gait
    v = d.bearing
    fore = d.front
    age = d.time - d.jumped
    blend = np.clip((age - j["delay"]) / j["ramp_time"], 0.0, 1.0)
    blend *= np.clip((j["finish_time"] - age) / j["ramp_time"], 0.0, 1.0)
    side = g.tangent @ v
    # Transverse yaw keeps the whole limb close to the shoulder's
    # projection onto the travel direction. Assign a side by proximity.
    angle = -np.arctan2(fore, abs(side)) * np.sign(side) * j["fold"]
    sweep = j["back"] * np.tanh((age - j["swing_at"]) / j["width"])
    angle += sweep * np.sign(side)
    if "level_tuck" in j:
        # Choose a side even when the command is exactly radial.
        angle = np.where(abs(side) < 1e-9, -fore * 1.5 * j["fold"] + sweep, angle)
        angle = np.clip(angle, -1.545, 1.545)
    else:
        angle = np.clip(angle, -1.47, 1.47)
    normal = np.cos(angle[:, None]) * g.radial + np.sin(angle[:, None]) * g.tangent
    xy = g.mount * g.radial + (j["spread"] - g.mount) * normal
    height = j["tuck_depth"] - fore * j["elevate"]
    if "level_tuck" in j:
        # A horizontal plane expressed in the body frame, from the IMU.
        # Limit the correction while the launch is still rotating.
        down = np.asarray(d.samples["imu"]["value"][:3])
        height -= j["level_tuck"] * np.clip(xy @ down[:2], -0.105, 0.105)
    body = d.pose(xy, height)
    straight = d.pose(
        j["rest"] * g.radial + j["reach"] * np.maximum(fore, 0)[:, None] * v,
        j["tuck_depth"] - np.maximum(fore, 0) * j["lift"],
    )
    return straight + (body - straight) * blend
