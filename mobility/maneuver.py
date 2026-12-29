"""Driver-directed contact maneuvers. No scene geometry, distances or surface labels."""

import numpy as np
from workbench.design import PERIOD
from workbench.driver import Command


def unit(v):
    return np.asarray(v) / max(1.0e-8, np.linalg.norm(v))


def command(d, cmd, sensors):
    # Only these configured samples are consumed. No ideal telemetry vector.
    d.samples = {k: v for k, v in sensors.inspect().items() if k in ("imu", "switches", "encoders")}
    contact = np.asarray(d.samples["switches"]["value"]) > 0.5
    d.support = bool(contact.any())
    if cmd.t < d.last_time:
        raise ValueError("driver clock moved backwards")
    d.time = d.last_time = cmd.t
    d.reason = ""
    previous = d.active
    cfg = d.config

    def record(skill, why=""):
        d.history.append(
            dict(t=d.time, skill=skill, status="rejected" if why else "accepted", reason=why)
        )
        if why:
            d.reason = why

    if cmd.cancel:
        d.jumped = d.pushed = -10.0
        d.airborne = False
        d.held = None
        cmd = Command(cmd.t)
        record("cancel")
    held = "climb" if cmd.climb else "brace" if cmd.brace else None
    if held != d.held:
        d.held = held
        if held:
            record(held)
            d.held_since = d.time
            d.jumped = d.pushed = -10.0
            d.airborne = False
    age = d.time - d.jumped
    in_air = previous in ("launch", "flight", "wall")
    if in_air and 0.04 <= age < cfg["launch_s"] + cfg["flight_s"] and not d.support:
        d.airborne = True
    facing = (d.gait.radial @ unit(d.direction)) > 0.4
    front_only = bool(d.support and np.any(facing & contact) and not np.any(~facing & contact))
    if cmd.jump:
        if d.held:
            record("launch", "release hold first")
        elif age < cfg["launch_s"] + cfg["flight_s"]:
            if (
                d.airborne
                and front_only
                and age >= 0.06
                and d.pushed < d.jumped
                and previous == "flight"
            ):
                d.pushed = d.time
                record("wall")
            else:
                record("wall", "needs airborne reach and sensed front support")
        elif d.support:
            d.jumped = d.time
            d.direction = cmd.move
            d.airborne = False
            d.pushed = -10.0
            age = 0.0
            record("launch")
        else:
            record("launch", "no sensed support")
    if held:
        d.active = held
    elif d.time - d.pushed < cfg["push_s"] and front_only:
        d.active = "wall"
    elif (in_air or age == 0) and age < cfg["launch_s"] and not d.airborne:
        d.active = "launch"
    elif in_air and age < cfg["launch_s"] + cfg["flight_s"] and (not d.support or front_only):
        d.active = "flight"
    else:
        d.active = "drive"
    if previous != d.active:
        d.history.append(dict(t=d.time, skill=d.active, status="active", ended=previous))
    d.move = np.asarray(cmd.move)
    d.yaw = cmd.yaw
    d.aim = cmd.aim
    if cmd.attack:
        record("attack", "not a locomotion command")
    return np.empty(0)


def reach(d):
    g = d.gait
    cfg = d.params["contact"]
    sign = 1 if d.samples["imu"]["value"][2] <= 0 else -1
    radius = d.params["radius"]
    down = d.params["height"]
    if d.active == "wall":
        direction = unit(d.direction)
        front = np.maximum(0.0, g.radial @ direction)
        xy = radius * g.radial + direction * front[:, None] * cfg["push"]
        return g.ik(xy, down, sign)
    if d.active == "flight":
        # Extend only toward the bearing of the first press. On first
        # sensed contact the motor bus coasts unless a second edge arrives.
        direction = unit(d.direction)
        front = np.maximum(0.0, g.radial @ direction)
        extra = cfg["reach"] * front if d.pushed < d.jumped else 0.0
        xy = radius * g.radial + np.asarray(extra).reshape(-1, 1) * direction
        return g.ik(xy, d.params["jump"]["tuck"], sign)
    # A held brace opens two supports around the requested direction.
    # With no stick, extend evenly. No approach or wall search is performed.
    direction = unit(d.move)
    if not direction.any():
        return g.ik(g.radial * cfg["spread"], down, sign)
    tangent = np.array([-direction[1], direction[0]])
    sides = np.sign(g.radial @ tangent)
    bearings = (direction + sides[:, None] * tangent) / np.sqrt(2)
    front = g.radial @ direction > 0.0
    xy = np.where(front[:, None], bearings * cfg["spread"], radius * g.radial)
    z = np.full(5, down)
    if d.active == "climb":
        contact = np.asarray(d.samples["switches"]["value"]) > 0.5
        z[front & contact] += cfg["stroke"]
        z[~front] = cfg["fold"]
    return g.ik(xy, z, sign)
