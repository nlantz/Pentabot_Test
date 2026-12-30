"""Learn small displacement corrections in a leg-local task frame."""

import numpy as np
from .shared import LocalActor


class FootActor(LocalActor):
    def features(self, d, move, yaw, samples, update=False):
        x = super().features(d, move, yaw, samples, update)
        # Each local policy sees the phase of its own walking cycle.
        # Include the transition to diagonal pairs for higher commands.
        g = d.gait
        v = g.velocity[:2]
        near = int(np.argmax(abs(g.radial @ v)))
        phase = g.phase + g.params.get("spacing", 0.4) * np.arange(5)
        pair = g.phase + 0.5 * ((np.arange(5) - near) % 5 % 2)
        weight = np.clip((np.linalg.norm(v) - 0.605) / 0.13, 0, 1)
        times = np.exp(2j * np.pi * phase) * (1 - weight) + weight * np.exp(2j * np.pi * pair)
        x[:, 23] = times.real
        x[:, 24] = times.imag
        return x

    def prepare(self, d):
        speed = np.linalg.norm(d.move)
        mix = np.clip((speed - 0.365) / 0.095, 0.0, 1.0) * np.clip((0.735 - speed) / 0.11, 0.0, 1.0)
        obs = self.features(d, d.move, d.yaw, d.samples, update=True)
        self.previous = 0.36 * self.previous + 0.64 * mix * self.predict(obs)

    def correct(self, d, target):
        g = d.gait
        if np.max(abs(self.previous)) < 1e-6:
            return target
        sign = 1 if d.samples["imu"]["value"][2] <= 0 else -1
        if sign < 0 and d.params.get("positive_support") and not getattr(g, "stood_up", False):
            # The residual was trained only for the reversed knee solution.
            # Re-inverting a positive knee here would overturn the high stance.
            self.previous.fill(0.0)
            return target
        # Forward kinematics at the gait reference. A bounded local
        # translation is followed by the ordinary analytic inverse.
        yaw, hip, knee = target.reshape(5, 3).T
        span = 0.15 * (np.cos(hip) + np.cos(hip + knee))
        down = 0.15 * sign * (np.sin(hip) + np.sin(hip + knee))
        lateral, radial, height = (self.previous * [0.007, 0.005, 0.006]).T
        xy = (g.mount + span * np.cos(yaw) + radial)[:, None] * g.radial
        xy += (span * np.sin(yaw) + lateral)[:, None] * g.tangent
        return g.ik(xy, down + height, sign)


class RunActor(FootActor):
    """Compensate for a shorter double-support phase on the fast gait."""

    def prepare(self, d):
        mix = np.clip((np.linalg.norm(d.move) - 0.615) / 0.185, 0.0, 1.0)
        obs = self.features(d, d.move, d.yaw, d.samples, update=True)
        self.previous = 0.47 * self.previous + 0.53 * mix * self.predict(obs)
