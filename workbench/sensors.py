"""Sampled channels are the only physics input to the trained controller."""

from collections import deque

import mujoco as mj
import numpy as np

from .design import vector, check

PRESETS = {
    "minimal": ["encoders"],
    "contact": ["encoders", "switches", "imu"],
    "instrumented": ["encoders", "imu", "force", "load", "rays"],
    "perfect": ["encoders", "switches", "imu", "perfect"],
}


def preset(name):
    return [
        dict(id=k, hz=1000 if k == "switches" else 50, latency_ms=0, noise=0, bias=0, dropout=0)
        for k in PRESETS[name]
    ]


class Sensors:
    def __init__(self, w):
        s = w.spec["sensing"]
        self.rays = [vector(v, "sensing.rays", True) for v in s["rays"]]
        self.tips = list(w.tips)
        n = len(w.axes)
        f = len(w.tips)
        descriptions = {
            "encoders": ("joint position rad then speed rad/s, local axis", [3.0] * n + [20.0] * n),
            "switches": ("latched tip compression, binary, no identity", [1.0] * f),
            "force": ("peak tip contact force per sample interval, body XYZ N", [100.0] * (3 * f)),
            "load": ("actuator torque Nm, joint axis", [5.0] * n),
            "imu": ("estimated down unit vector and gyro rad/s, body XYZ", [1.0] * 3 + [10.0] * 3),
            "rays": ("range m from centre along body rays, -1 for clear", [5.0] * len(self.rays)),
            "perfect": (
                "ideal world XYZ m, quaternion wxyz, world velocity m/s, wall gaps +X +Y -X -Y m, "
                "opponent present, XYZ m, rotation matrix, linear/angular world velocity, rotor rad/s",
                [5.0] * 3 + [1.0] * 4 + [5.0] * 7 + [1.0] + [5.0] * 3 + [1.0] * 9 + [5.0] * 6 + [20.0],
            ),
        }
        self.layout = []
        self.cfg = {}
        for i, c in enumerate(s["channels"]):
            k = c["id"]
            p = f"sensing.channels[{i}]"
            check(k in descriptions and k not in self.cfg, p + ".id", "unknown or duplicate")
            check(0 < c["hz"] <= 1 / w.dt, p + ".hz")
            for attr in ("latency_ms", "noise", "dropout"):
                check(c[attr] >= 0, p + "." + attr)
            check(c["dropout"] <= 1, p + ".dropout")
            self.cfg[k] = c
            label, scale = descriptions[k]
            self.layout.append(dict(c, description=label, scale=scale, metadata=["age_s", "valid"]))
        self.scale = {c["id"]: np.array(c["scale"]) for c in self.layout}

    def reset(self, w, seed):
        self.rng = np.random.default_rng(seed)
        self.clock = {k: 0 for k in self.cfg}
        self.buffer = {k: deque() for k in self.cfg}
        self.latest = {k: (0.0, False, np.zeros_like(scale)) for k, scale in self.scale.items()}
        self.peak = np.zeros((len(w.tips), 3))
        self.switch = np.zeros(len(w.tips))
        self.latch = self.switch.copy()
        self.tick(w)

    def read(self, w, k):
        m, d = w.model, w.data
        n = len(w.axes)
        R = d.xmat[1].reshape(3, 3)
        if k == "encoders":
            return np.concatenate((d.qpos[7 : 7 + n], d.qvel[6 : 6 + n]))
        if k == "imu":
            return np.concatenate((-R[2], d.qvel[3:6]))
        if k == "load":
            return w.bus.applied
        if k in ("force", "switches"):
            source = self.peak if k == "force" else self.switch
            result = source.flatten()
            source.fill(0)
            return result
        if k == "rays":
            groups = np.array([0, 1, 0, 0, 0, 0], np.uint8)
            return np.array(
                [mj.mj_ray(m, d, d.xpos[1], R @ v, groups, True, 1, None) for v in self.rays]
            )
        a = w.spec["arena"]
        x, y = d.qpos[:2]
        opponent = np.zeros(20)
        if w.enemy or w.scene == "target":
            bid = m.body("opponent").id
            velocity = np.empty(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, bid, velocity, 0)
            opponent = np.r_[
                1, d.xpos[bid], d.xmat[bid], velocity[3:], velocity[:3], d.qvel[-1] if w.enemy else 0.0
            ]
        return np.r_[
            d.qpos[:7],
            d.qvel[:3],
            a["width"] / 2 - x,
            a["depth"] / 2 - y,
            a["width"] / 2 + x,
            a["depth"] / 2 + y,
            opponent,
        ]

    def tick(self, w):
        self.now = w.data.time
        if round(self.now / w.dt) % w.steps == 1:
            self.latch.fill(0)
        for e in w.contacts:
            key = e["ids"][0]
            if key in w.tips and e["force"] > 0:
                i = self.tips.index(key)
                self.switch[i] = 1.0
                if "force" in self.cfg and e["force"] > np.linalg.norm(self.peak[i]):
                    self.peak[i] = w.data.xmat[1].reshape(3, 3).T @ e["vector"]
        for k, c in self.cfg.items():
            queue = self.buffer[k]
            if self.now + 1e-10 >= self.clock[k]:
                raw = self.read(w, k)
                valid = bool(self.rng.random() >= c["dropout"])
                value = (
                    raw + self.rng.normal(c["bias"], c["noise"], raw.size)
                    if valid
                    else np.zeros_like(raw)
                )
                queue.append((self.now, valid, value))
                self.clock[k] += 1 / c["hz"]
            while queue and queue[0][0] + c["latency_ms"] * 0.001 <= self.now + 1e-10:
                self.latest[k] = queue.popleft()
                if k == "switches" and self.latest[k][1]:
                    ts, ok, value = self.latest[k]
                    np.maximum(self.latch, value, out=self.latch)
                    self.latest[k] = ts, ok, self.latch.copy()

    def inspect(self):
        return {
            k: dict(age_s=self.now - t, valid=valid, value=v.tolist())
            for k, (t, valid, v) in self.latest.items()
        }

    def vector(self):
        return np.concatenate(
            [
                np.append(raw / self.scale[k], [self.now - t, float(ok)])
                for k, (t, ok, raw) in self.latest.items()
            ]
        ).astype(np.float32)
