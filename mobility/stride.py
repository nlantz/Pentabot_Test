"""Body-relative five-foot coordination with a common closed-form leg inverse."""

import numpy as np
from workbench.design import PERIOD


class Stride:
    def __init__(self, w, params):
        self.params = params
        self.angle = np.arange(5) * 2 * np.pi / 5
        self.radial = np.stack((np.cos(self.angle), np.sin(self.angle)), axis=1)
        self.tangent = self.radial[:, ::-1] * [-1, 1]
        self.mount = (w.spec["robot"]["radius"] + w.spec["robot"]["offset"]) / 1000
        self.phase = 0.0
        self.velocity = np.zeros(3)
        self.bias = 0.0
        self.ticks = 0
        self.prev = None

    def ik(self, xy, down, sign):
        radial = np.sum(xy * self.radial, axis=1) - self.mount
        side = np.sum(xy * self.tangent, axis=1)
        span = np.hypot(radial, side)
        knee = 2 * np.arccos(np.clip(np.hypot(span, down) / 0.30, 0.51, 1))
        hip = np.arctan2(down, span) - 0.5 * knee
        return np.stack((np.arctan2(side, radial), sign * hip, sign * knee), axis=1).ravel()

    def target(self, move, yaw, samples):
        p = self.params
        imu = samples["imu"]["value"]
        sign = 1 if imu[2] <= 0 else -1
        self.ticks += 1
        start_offset = None
        if sign < 0 and p.get("flip"):
            # Roll through the straight-knee position with the elbows still
            # supporting the body. Use encoder angles, never the spawn pose.
            q = np.array(samples["encoders"]["value"][:15]).reshape(5, 3)
            if "high_limit" in p and np.linalg.norm(move) > p["high_limit"]:
                self.stood_up = True
            if "high" in p and not getattr(self, "stood_up", False):
                from .high import walk

                return walk(self, move, yaw, samples)
            if "tripod" in p:
                from .tripod import prepare, ready

                if any(move) or yaw:
                    self.finished = True
                if ready(self, q, p["tripod"]):
                    return prepare(self, q, p["tripod"]).ravel()
            if "perch" in p:
                if any(move) or yaw or np.mean(q[:, 2]) < -0.05:
                    self.stood_up = True
                if not getattr(self, "stood_up", False):
                    from .perch import crouch

                    return crouch(self, p["perch"])
            if "unroll" in p and np.mean(q[:, 2]) > p["roll_release"]:
                from .unroll import support

                return support(self, q, move, yaw, samples)
            if "rest" in p:
                if any(move) or yaw or np.mean(q[:, 2]) < -0.05:
                    self.stood_up = True
                if not getattr(self, "stood_up", False):
                    from .rest import rest

                    return rest(self, q, p["rest"])
            if "start" in p:
                a = p["start"]
                knee = np.mean(q[:, 2])
                if knee > -a["handoff"] and any(move) and any(samples["switches"]["value"]):
                    # Loaded tips can begin sweeping through shoulder yaw while
                    # the other axes finish reversing the knees.
                    sweep = (self.tangent @ move + yaw * 0.28) * PERIOD * a["gain"] / 0.27
                    self.early_yaw = np.clip(
                        getattr(self, "early_yaw", 0.0) - sweep, -a["width"], a["width"]
                    )
                elif hasattr(self, "early_yaw"):
                    self.early_yaw *= a["decay"]
                start_offset = getattr(self, "early_yaw", None)
            if np.mean(q[:, 2]) > p.get("roll_release", -0.97):
                if "pivot" in p:
                    from .pivot import turn_over

                    return turn_over(self, q, p["pivot"])
                k = q[:, 2] - 0.12
                hip = np.maximum(-0.46, -np.arcsin(0.31 / np.cos(k * 0.5)) - k * 0.5)
                shoulder = k * 0.0 if start_offset is None else start_offset
                return np.stack((shoulder, hip, k - p.get("roll_speed", 0)), axis=1).ravel()
        command = np.array([*move, yaw])
        rate = p.get("filter", 0.4)
        trim_rate = 0.0
        if "heading" in p:
            from .heading import observe

            if "gain_schedule" in p and (
                getattr(self, "tracking", False) or np.linalg.norm(move) > 0.38
            ):
                from .gains import schedule

                p = dict(p, heading=schedule(self, command))
            trim_rate = observe(self, p["heading"], command, imu[5])
            if np.linalg.norm(self.velocity[:2]) > 0.38 and np.linalg.norm(move) < 0.35:
                rate = p["heading"]["decel"]
        self.velocity += rate * (command - self.velocity)
        v = self.velocity[:2]
        turn = self.velocity[2]
        strength = np.linalg.norm(v) + abs(turn) * 0.25
        ratio = 0.0
        mix = 0.0
        if "handoff" in p:
            from .handoff import transition

            p, ratio, skew_gain = transition(self, p, np.linalg.norm(v))
        elif "fast" in p:
            ratio = np.clip((np.linalg.norm(v) - 0.365) / 0.29, 0, 1)
            p = {**p, **{key: ratio * x + (1 - ratio) * p.get(key, x) for key, x in p["fast"].items()}}
            if "speed_balance" in p:
                p["balance"] = (
                    np.asarray(p["balance"]) * (1 - ratio) + np.asarray(p["speed_balance"]) * ratio
                )
        if "middle" in p and ratio and "handoff" not in p:
            speed = np.linalg.norm(v)
            mix = min(1.0, (speed - 0.365) / 0.09, max(0.0, (0.735 - speed) / 0.13))
            if mix:
                mid = p["middle"]
                for k, x in mid["gait"].items():
                    current = p.get(k, 0.125 if k == "stride" else 0.0)
                    p[k] = current + mix * (x - current)
                p["balance"] += mix * (np.asarray(mid["balance"]) - p["balance"])
        if "walk_params" in p:
            weight = max(0.0, 1.0 - abs(turn)) * min(1.0, np.linalg.norm(v) / 0.20) * (1.0 - ratio)
            p = {**p, **{k: p[k] + weight * dv for k, dv in p["walk_params"].items()}}
        if "curve_params" in p:
            weight = abs(turn) * min(1.0, np.linalg.norm(v) / 0.18)
            p = {**p, **{k: p[k] + weight * dv for k, dv in p["curve_params"].items()}}
        if "speed_turn" in p and ratio and turn:
            # Fade out the slow arc correction as the paired supports take over.
            for key, delta in p["speed_turn"].items():
                p[key] = p.get(key, 0.0) + ratio * abs(turn) * (delta - p["curve_params"].get(key, 0.0))
            p["bank"] = np.sign(turn)
        if "curvature" in p and abs(turn) > 0.001:
            from .curvature import scale

            p = scale(p, v, turn, ratio)
        active = min(1.0, strength / 0.09)
        error = turn - imu[5]
        if "steer" in p and ratio:
            ctrl = p["steer"]
            # Integrate the yaw discrepancy across multiple steps. Keep
            # the requested turn, and clear windup when motion stops.
            self.bias = (
                np.clip(
                    (0.97 + ratio * (ctrl["memory"] - 0.97)) * self.bias
                    + (0.035 + ratio * (ctrl["ki"] - 0.035)) * error,
                    -0.55,
                    0.55,
                )
                * active
            )
            self.filtered = getattr(self, "filtered", 0.0) * (1 - ctrl["band"]) + ctrl["band"] * error
        else:
            self.bias = np.clip(0.97 * self.bias + error * 0.035, -0.35, 0.35) * active
            self.filtered = 0.0
        omega = turn * p.get("turn", 1.0) + active * p.get("gyro", 0.16) * error + self.bias
        if "steer" in p and ratio:
            omega += ratio * (ctrl["offset"] + ctrl["kp"] * self.filtered)
            v = v + ratio * ctrl["crab"] * np.array([-v[1], v[0]])
        omega += active * trim_rate
        radius = p.get("radius", 0.252)
        velocity = v * p.get("gain", 1.0) + omega * radius * self.tangent
        if "arc_balance" in p:
            velocity += p.get("arc_gain", 0.0) * v * abs(turn)
        amp = np.max(np.linalg.norm(velocity, axis=1))
        frequency = p.get("freq", 3.125)
        duty = p.get("duty", 0.55)
        phase = (self.phase + p.get("spacing", 0.4) * np.arange(5)) % 1.0
        self.phase = (self.phase + PERIOD * frequency) % 1 if active > 0.02 else 0.0
        swing = np.clip((phase - duty) / (1 - duty), 0.0, 1.0)
        extent = min(1 / frequency, p.get("stride", 0.125) / max(amp * duty, 1e-6))
        swing += p.get("blend", 0.0) * (swing * swing * (3 - 2 * swing) - swing)
        along = (duty * 0.5 - phase + swing) * extent
        xy = radius * self.radial + along[:, None] * velocity
        down = p.get("height", 0.09) - active * p.get("lift", 0.022) * np.sin(
            np.pi * np.clip((phase - duty + p.get("lead", 0.0)) / (1 - duty), 0.0, 1.0)
        )
        if "margin" in p:
            # Raise the toe before return motion and hold it up beyond
            # the reversal, so a loaded toe already sweeps backwards.
            duration = 1 - duty + 2 * p["margin"]
            fraction = ((phase - duty + p["margin"] + p["lead"]) % 1.0) / duration
            lift = np.sin(np.pi * np.minimum(1.0, fraction)) ** p["curve"]
            down = p["height"] - active * p["lift"] * lift
        if "wave" in p:
            angle = 2 * np.pi * phase
            travel = -(np.sin(angle) + p["wave"] * np.sin(2 * angle)) * extent / (2 * np.pi)
            xy = radius * self.radial + travel[:, None] * velocity
            z = np.clip((np.cos(angle + 2 * np.pi * p["lead"]) + 1) / 2, 0, 1)
            down = p["height"] - active * p["lift"] * (1 - z) ** p["shape"]
        if "skew" in p:
            # Smoothly rotate the swing plane toward a tangential sweep
            # as the command grows. No command-dependent world frame.
            m = v / max(0.01, np.linalg.norm(v))
            side = (self.tangent @ m) * (self.radial @ m)
            scale_skew = skew_gain if "handoff" in p else ratio
            xy += p["skew"] * scale_skew * side[:, None] * self.tangent
        if "trim_arm" in p:
            u = v / np.linalg.norm(v)
            axial = self.radial @ u
            xy -= p["trim_arm"] * (along * axial * np.linalg.norm(v))[:, None] * self.radial
            down -= p["trim_load"] * axial**2
        if "reduce" in p and ratio:
            # Orienting a stance arc across the requested direction moves
            # horizontal load off the knee and onto the yaw servo.
            m = v / max(0.01, np.linalg.norm(v))
            side = self.tangent @ m
            radial = self.radial @ m
            angle = -ratio * p["splay"] * np.arctan2(radial, np.abs(side)) * np.tanh(side * 5)
            axis = self.radial * np.cos(angle[:, None]) + self.tangent * np.sin(angle[:, None])
            xy += (radius - self.mount) * (axis - self.radial)
            # Reduce radial travel on the near-parallel leg and let the
            # other legs carry more load while it resets.
            weight = ratio * np.exp(-(((self.tangent @ m) / 0.43) ** 2))
            xy -= p["reduce"] * weight[:, None] * along[:, None] * v
            down -= p["relief"] * weight
        if "bend" in p and abs(turn) > 0.001:
            from .bend import paths

            weight = min(1.0, abs(turn)) * min(1.0, np.linalg.norm(v) / 0.16) * (1.0 - ratio)
            if weight:
                bent, drop = paths(self, p, v, omega, phase, weight)
                xy += weight * (bent - xy)
                down += weight * (drop - down)
        if "shorten" in p and ratio:
            from .trot import paired

            next_xy, next_down = paired(self, p, v, omega, phase[0], strength)
            xy += ratio * (1.0 - mix) * (next_xy - xy)
            down += ratio * (1.0 - mix) * (next_down - down)
        desired = self.ik(xy, down, sign)
        if "relay" in p and ratio and mix < 1.0:
            from .relay import relay

            legs = relay(self, p, v, omega, phase[0], sign)
            desired += ratio * (1.0 - mix) * (legs - desired)
        if "pressure" in p and ratio:
            from .pressure import distribute

            desired += distribute(self, p, samples, xy, down, sign, ratio * (1.0 - mix))
        if "oblique" in p and ratio:
            from .fan import reach

            legs = reach(self, p, v, omega, phase, sign)
            desired += ratio * (legs - desired)
        if "orient" in p and ratio:
            from .transverse import sweep

            legs = sweep(self, p, v, omega, phase[0], sign)
            desired += ratio * (legs - desired)
        if sign < 0 and "roll_guard" in p:
            k = q[:, 2]
            high = -p["roll_guard"] - 0.5 * (k - 0.12)
            desired[1::3] = np.where(k > -0.94, np.minimum(desired[1::3], high), desired[1::3])
        if "balance" in p:
            # A 72 degree direction change permutes the legs and advances
            # phase by two fifths. Keep only harmonics with this symmetry.
            z = np.asarray(p["balance"])
            offset = 0.0
            for k, (c, s) in zip((2, 3, 5, 7, 8), z.reshape(-1, 2)):
                arg = 2 * np.pi * phase[0] * k
                x = c * np.cos(arg) + s * np.sin(arg)
                y = -c * np.sin(arg) + s * np.cos(arg)
                offset += (
                    x * turn
                    if k == 5
                    else (x * v[0] + y * v[1] * ((2 * k) % 5 if k in (3, 8) else -1)) / 0.30
                )
            if "arc_balance" in p:
                coeff = np.asarray(p["arc_balance"][int(turn < 0)]).reshape(-1, 2)
                angle = np.arctan2(v[1], v[0])
                k = np.arange(1, len(coeff) + 1)
                order = (2 * k + 2) % 5 - 2
                angle = phase[0] * 2 * np.pi * k + order * angle
                offset += (
                    (coeff[:, 0] @ np.cos(angle) + coeff[:, 1] @ np.sin(angle))
                    * abs(turn)
                    * (1.0 - ratio if "speed_turn" in p else 1.0)
                    * min(1.0, np.linalg.norm(v) / 0.30)
                )
            desired[::3] += np.clip(offset, -0.035, 0.035)
        if start_offset is not None:
            mix = np.clip((np.mean(q[:, 2]) + 1.25) / 0.72, 0.0, 1.0)
            desired[::3] = desired[::3] * (1.0 - mix) + start_offset * mix
        if "heading" in p:
            from .heading import reaction

            reaction(self, p["heading"], desired)
        delta = 0 if self.prev is None else desired - self.prev
        self.prev = desired
        target = desired + p.get("feed", 0.0) * delta
        if "ripple" in p:
            from .ripple import correction

            target[::3] += correction(self, p["ripple"])
        if "paired_ripple" in p and ratio:
            from .ripple import correction

            target[::3] += correction(self, p["paired_ripple"])
        if "heave" in p and ratio:
            from .heave import apply

            apply(self, p["heave"], sign, target)
        if "damping" in p:
            from .damping import correct

            target[::3] += correct(self, p["damping"], samples)
        return target
