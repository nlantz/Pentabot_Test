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
        if sign < 0 and p.get("flip"):
            # Roll through the straight-knee position with the elbows still
            # supporting the body. Use encoder angles, never the spawn pose.
            q = np.array(samples["encoders"]["value"][:15]).reshape(5, 3)
            if np.mean(q[:, 2]) > p.get("roll_release", -0.97):
                k = q[:, 2] - 0.12
                hip = np.maximum(-0.46, -np.arcsin(0.31 / np.cos(k * 0.5)) - k * 0.5)
                return np.stack((k * 0.0, hip, k - p.get("roll_speed", 0)), axis=1).ravel()
        command = np.array([*move, yaw])
        self.velocity += p.get("filter", 0.4) * (command - self.velocity)
        v = self.velocity[:2]
        turn = self.velocity[2]
        strength = np.linalg.norm(v) + abs(turn) * 0.25
        if "fast" in p:
            ratio = np.clip((np.linalg.norm(v) - 0.365) / 0.29, 0, 1)
            p = {**p, **{key: ratio * x + (1 - ratio) * p.get(key, x) for key, x in p["fast"].items()}}
            if "speed_balance" in p:
                p["balance"] = (
                    np.asarray(p["balance"]) * (1 - ratio) + np.asarray(p["speed_balance"]) * ratio
                )
        active = min(1.0, strength / 0.09)
        error = turn - imu[5]
        self.bias = np.clip(0.97 * self.bias + error * 0.035, -0.35, 0.35) * active
        omega = turn * p.get("turn", 1.0) + active * p.get("gyro", 0.16) * error + self.bias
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
            xy += p["skew"] * ratio * side[:, None] * self.tangent
        desired = self.ik(xy, down, sign)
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
                    * min(1.0, np.linalg.norm(v) / 0.30)
                )
            desired[::3] += np.clip(offset, -0.035, 0.035)
        delta = 0 if self.prev is None else desired - self.prev
        self.prev = desired
        return desired + p.get("feed", 0.0) * delta
