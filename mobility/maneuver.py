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

    if "release_hold" in d.params and previous in ("brace", "climb"):
        d.folding = True
        d.gait.velocity.fill(0.0)
        d.gait.prev = None
        d.gait.bias = 0.0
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
    recoil = d.params.get("rebound")
    facing = (d.gait.radial @ unit(d.direction)) > (recoil["facing"] if recoil else 0.4)
    front_only = bool(d.support and np.any(facing & contact) and not np.any(~facing & contact))
    manual = d.params.get("manual", False)
    if recoil and previous == "launch" and front_only and age >= recoil["begin"]:
        # A toe can meet the wall before the last ground toe leaves it.
        # This permits a driver-requested push without requiring a gap
        # in all five switches. It cannot itself request a push.
        d.airborne = True
        d.touched = True
    if manual and previous == "flight" and d.support:
        d.touched = True
    if cmd.jump:
        if d.held:
            record("launch", "release hold first")
        elif age < cfg["launch_s"] + cfg["flight_s"]:
            if (
                d.airborne
                and (front_only or (manual and not d.support and not d.touched))
                and age >= 0.06
                and d.pushed < d.jumped
                and (
                    previous == "flight" or (recoil and previous == "launch" and age >= recoil["begin"])
                )
            ):
                d.pushed = d.time
                record("wall")
            else:
                record("wall", "needs airborne reach and sensed front support")
        elif d.support:
            d.touched = False
            d.jumped = d.time
            d.direction = cmd.move
            if "mobile" in d.params:
                d.moving_press = bool(any(cmd.move) and np.linalg.norm(d.gait.velocity) > 0.1)
            d.airborne = False
            d.pushed = -10.0
            age = 0.0
            record("launch")
        else:
            record("launch", "no sensed support")
    if held:
        d.active = held
    elif (
        d.time - d.pushed < cfg["push_s"]
        and in_air
        and (
            front_only
            or ("spring_wall" in d.params and d.pushed >= d.jumped and d.airborne and not d.support)
        )
    ):
        d.active = "wall"
    elif (in_air or age == 0) and age < cfg["launch_s"] and not d.airborne:
        d.active = "launch"
    elif in_air and age < cfg["launch_s"] + cfg["flight_s"] and (not d.support or front_only):
        d.active = "flight"
    else:
        d.active = "drive"
    if d.active == "wall" and "unload" in d.params:
        d.loaded_at = d.pushed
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
    if d.params.get("manual") and d.active in ("brace", "climb"):
        return hold(d, sign)
    if "spring_wall" in d.params and d.pushed >= d.jumped and any(d.direction):
        from .second import extend

        return extend(d, sign)
    if "unload" in d.params and d.pushed >= d.jumped and any(d.direction):
        from .kickoff import catch

        return catch(d, sign)
    if (
        "rebound" in d.params
        and any(d.direction)
        and (not d.params.get("push_only") or d.pushed >= d.jumped)
    ):
        return front_reach(d, sign)
    if d.active == "wall" or (d.params.get("manual") and d.time - d.pushed < d.config["push_s"]):
        direction = unit(d.direction)
        front = np.maximum(0.0, g.radial @ direction)
        xy = radius * g.radial + direction * front[:, None] * cfg["push"]
        return g.ik(xy, cfg.get("push_down", down), sign)
    if d.active == "flight":
        # Extend only toward the bearing of the first press. On first
        # sensed contact the motor bus coasts unless a second edge arrives.
        direction = unit(d.direction)
        front = np.maximum(0.0, g.radial @ direction)
        extra = cfg["reach"] * front if d.pushed < d.jumped else 0.0
        xy = radius * g.radial + np.asarray(extra).reshape(-1, 1) * direction
        if "extend" in d.params and getattr(d, "moving_press", False) and d.pushed < d.jumped:
            p = d.params["extend"]
            xy = radius * g.radial + front[:, None] * (
                p["length"] * direction + p["straight"] * radius * (direction - g.radial)
            )
            target = g.ik(xy, p["rear"] - p["raise_tip"] * front, sign)
        else:
            target = g.ik(xy, d.params["jump"]["tuck"], sign)
        if "tripod" in d.params and sign < 0:
            g.finished = True
            k = np.asarray(d.samples["encoders"]["value"][2:15:3])
            cap = -0.255 - 0.5 * (k - 0.12)
            target[1::3] = np.where(k > -0.99, np.minimum(target[1::3], cap), target[1::3])
        if sign < 0 and d.params.get("elevated_reach") and not getattr(g, "stood_up", False):
            from .high import reach as high_reach

            return high_reach(d, direction, front)
        if "perch" in d.params and sign < 0 and not getattr(g, "stood_up", False):
            from .perch import crouch

            base = crouch(g, d.params["perch"])
            base[::3] += target[::3]
            return base
        if "rollout" in d.params and sign < 0:
            k = np.asarray(d.samples["encoders"]["value"][2:15:3])
            cap = -d.params["rollout"]["catch"] - 0.5 * (k - 0.12)
            target[1::3] = np.where(k > -0.99, np.minimum(target[1::3], cap), target[1::3])
        if "rest" in d.params and sign < 0:
            k = np.asarray(d.samples["encoders"]["value"][2:15:3])
            cap = -d.params["rest"]["catch"] - 0.5 * (k - 0.12)
            target[1::3] = np.where(k > -0.99, np.minimum(target[1::3], cap), target[1::3])
        if "pivot" in d.params and sign < 0:
            k = np.asarray(d.samples["encoders"]["value"][2:15:3])
            cap = -d.params["pivot"]["catch"] - 0.5 * (k - 0.12)
            target[1::3] = np.where(k > -0.99, np.minimum(target[1::3], cap), target[1::3])
        if "stroke" in d.params and sign < 0:
            k = np.asarray(d.samples["encoders"]["value"][2:15:3])
            cap = -d.params["stroke"]["brake"] - 0.5 * (k - 0.12)
            target[1::3] = np.where(k > -0.99, np.minimum(target[1::3], cap), target[1::3])
        if "unfold" in d.params and sign < 0:
            k = np.asarray(d.samples["encoders"]["value"][2:15:3])
            cap = -d.params["unfold"]["catch"] - 0.5 * (k - 0.12)
            target[1::3] = np.where(k > -0.99, np.minimum(target[1::3], cap), target[1::3])
        return target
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


def hold(d, sign):
    """Extend the two closest legs toward either side of the stick.
    Transfer load only on a deliberate hold with two sensed contacts.
    """
    cfg = d.params["contact"]
    g = d.gait
    direction = unit(d.move)
    if not direction.any():
        if "high_limit" in d.params and sign < 0 and not getattr(g, "stood_up", False):
            # The inverted spread stays on the active knee branch.
            xy = g.radial * d.params["release_hold"]["span"]
            q = g.ik(xy, d.params["high"]["height"], 1).reshape(-1, 3)
            q[:, 1] = -q[:, 1] - q[:, 2]
            return q.ravel()
        if "release_hold" in d.params:
            p = d.params["release_hold"]
            return g.ik(g.radial * p["span"], p["height"], sign)
        return g.ik(g.radial * cfg["spread"], d.params["height"], sign)
    tangent = np.array([-direction[1], direction[0]])
    a = cfg["opening"]
    bearings = direction * np.cos(a) + np.array([-1.0, 1.0])[:, None] * tangent * np.sin(a)
    legs = np.argmax(bearings @ g.radial.T, axis=1)
    if "transfer_wall" in d.params:
        from .corner import transfer

        return transfer(d, legs, bearings, sign)
    if "grip" in d.params:
        from .compliance import brace

        return brace(d, legs, bearings, sign)
    xy = d.params["radius"] * g.radial
    down = np.full(5, d.params["height"])
    contact = np.asarray(d.samples["switches"]["value"]) > 0.5
    if d.time == d.held_since:
        d.held_depth = 0.0
        d.climb_stroke = 0.0
    if contact[legs].all() and d.time - d.held_since > 0.1:
        d.held_depth = min(1.0, d.held_depth + 0.19)
        if d.active == "climb":
            d.climb_stroke = min(cfg["stroke"], d.climb_stroke + 0.013)
    else:
        d.held_depth *= 0.86
        d.climb_stroke *= 0.94
    down += d.held_depth * (cfg["fold"] - down)
    xy[legs] = cfg["spread"] * bearings
    down[legs] = cfg["wall_height"] + d.climb_stroke
    return g.ik(xy, down, sign)


def front_reach(d, sign):
    g = d.gait
    p = d.params["rebound"]
    # Only the second edge enables a thrust. After that attempt the
    # front legs return toward neutral as contact is released.
    pressed = d.pushed >= d.jumped
    push = pressed and d.time - d.pushed < d.config["push_s"]
    direction = unit(d.direction)
    forward = np.maximum(0.0, g.radial @ direction)
    selected = forward > p["facing"]
    length = p["push"] if push else p["reach"] if not pressed else 0.0
    r = d.params["radius"]
    xy = r * g.radial + forward[:, None] * length * direction
    if length:
        align = p["align"] * (direction - g.radial) * r
        xy[selected] += align[selected]
    down = np.full(5, p["hips"])
    if length:
        down[selected] = p["slope"] if push else p["high"]
    return g.ik(xy, down, sign)
