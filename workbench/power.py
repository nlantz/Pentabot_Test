"""Illustrative output-side servos and non-regenerative electrical bus."""

from dataclasses import dataclass
import numpy as np

from physics import Servo
from .design import check, merge, DEFAULT


@dataclass(frozen=True)
class Motor(Servo):
    armature: float = 0.001
    damping: float = 0.025
    mass: float = 0.024
    efficiency: float = 0.8
    idle: float = 0.2
    stall_watts: float = 6

    def __post_init__(self):
        for key, value in vars(self).items():
            check(value >= 0 if key in ("idle", "mass", "damping", "stall_watts") else value > 0, key)
        check(self.efficiency <= 1, "efficiency")


def profile(power, name, axis=None):
    p = "power.profiles." + name
    base = merge(DEFAULT["power"]["profiles"]["stock"], power["profiles"][name], p)
    if axis in power["overrides"]:
        p = "power.overrides." + axis
        base = merge(base, power["overrides"][axis], p)
    try:
        return Motor(**base)
    except ValueError as error:
        raise ValueError(p + "." + str(error)) from error


class Bus:
    def __init__(self, axes, motors, watts, dt):
        self.axes, self.dt, self.watts = axes, dt, watts
        self.cfg = {k: np.array([getattr(m, k) for m in motors], float) for k in vars(motors[0])}
        self.room = watts - self.cfg["idle"].sum()
        self.clear()

    def clear(self):
        self.n = 0
        self.stats = {}
        self.applied = np.zeros(len(self.axes))

    def demand(self, target, d):
        n = len(self.axes)
        m = self.cfg
        v = self.speed = d.qvel[6 : 6 + n].copy()
        req = self.requested = m["kp"] * (target - d.qpos[7 : 7 + n]) - m["kv"] * v
        # Reversal gets full braking torque. Driving torque falls linearly to zero.
        limit = m["torque"] * (1 - np.clip(np.sign(req) * v / m["speed"], 0, 1))
        bounded = np.clip(req, -limit, limit)
        self.torque_limited = abs(req) > m["torque"]
        self.speed_limited = abs(bounded) < np.minimum(abs(req), m["torque"])
        linear = (np.maximum(bounded * v, 0) / m["efficiency"]).sum()
        quadratic = (m["stall_watts"] * (bounded / m["torque"]) ** 2).sum()
        # Positive root of loss*s² + mechanical*s = remaining watts.
        scale = 1.0
        if self.room < 0:
            scale = 0.0
        elif linear + quadratic > self.room:
            scale = (
                2 * self.room / (linear + np.sqrt(linear**2 + 4 * quadratic * self.room))
                if self.room
                else 0.0
            )
        self.power_limited = (scale < 1) & (bounded != 0)
        d.ctrl[:n] = bounded * scale

    def measure(self, d):
        self.n += 1
        m = self.cfg
        self.applied = d.actuator_force[: len(self.axes)].copy()
        work = self.applied * self.speed
        self.draw = (
            m["idle"]
            + np.maximum(work, 0) / m["efficiency"]
            + m["stall_watts"] * (self.applied / m["torque"]) ** 2
        )
        if self.room < 0:
            self.draw[:] = 0
        if not self.draw.sum() <= self.watts + 1e-8:
            raise FloatingPointError("actual actuator demand exceeds bus limit")
        values = dict(
            requested_Nm=self.requested,
            applied_Nm=self.applied,
            speed_rad_s=self.speed,
            W=self.draw,
            positive_J=np.maximum(work, 0),
            negative_J=np.minimum(work, 0),
            torque_s=self.torque_limited,
            speed_s=self.speed_limited,
            power_s=self.power_limited,
        )
        for name, v in values.items():
            if name.endswith("_s") and name != "speed_rad_s":
                overall = v.any()
            elif name in ("W", "positive_J", "negative_J"):
                overall = v.sum()
            else:
                overall = np.max(abs(v))
            a = np.empty(len(v) + 1)
            a[:-1], a[-1] = v, overall
            if name not in self.stats:
                self.stats[name] = np.zeros((3, len(a)))
            peak, total, squares = self.stats[name]
            np.maximum(peak, abs(a), out=peak)
            total += a
            squares += a * a

    def report(self):
        def row(i):
            out = {}
            for name, (peak, total, squares) in self.stats.items():
                if name.endswith("_J") or name in ("torque_s", "speed_s", "power_s"):
                    out[name] = float(total[i] * self.dt)
                else:
                    out.update(
                        {
                            name + "_peak": float(peak[i]),
                            name + "_mean": float(total[i] / self.n),
                            name + "_rms": float(np.sqrt(squares[i] / self.n)),
                        }
                    )
            return out

        return dict(
            row(-1),
            electrical_J=float(self.stats["W"][1, -1] * self.dt) if self.n else 0.0,
            shutdown=bool(self.room < 0),
            joints={name: row(i) for i, name in enumerate(self.axes)},
        )
