"""The same normalized sensor history and bounded offsets for PPO and live driving."""

import numpy as np


class Residual:
    def __init__(self, weights=None):
        self.weights = [] if not weights else [(np.asarray(w), np.asarray(b)) for w, b in weights]
        self.previous = np.zeros(15)
        self.old = np.zeros(6)
        self.command = None

    def observe(self, g, move, yaw, samples):
        q = np.array(samples["encoders"]["value"]).reshape(2, 15)
        imu = np.array(samples["imu"]["value"])
        now = np.array([*imu[:2] * 10, imu[3], imu[4], imu[5] - yaw, yaw])
        phase = g.phase * 2 * np.pi
        angle = phase + np.arange(5) * 0.8 * np.pi
        v = np.asarray(move)
        intent = np.r_[v, yaw, g.velocity, g.radial @ v, g.tangent @ v]
        waves = np.r_[np.cos(angle), np.sin(angle), np.sin(2 * angle), np.cos(2 * angle)]
        obs = np.r_[
            q[0] / 2,
            q[1] / 6,
            samples["switches"]["value"],
            imu[2],
            now,
            self.old,
            intent,
            waves,
            self.previous,
        ]
        self.old = now
        return obs.astype(np.float32)

    def act(self, obs):
        if self.command is not None:
            action = self.command
        elif self.weights:
            x = obs
            for w, b in self.weights[:-1]:
                x = np.tanh(w @ x + b)
            w, b = self.weights[-1]
            action = np.clip(w @ x + b, -1.0, 1.0)
        else:
            action = np.zeros(15)
        self.previous = np.asarray(action)
        return np.tile([0.012, 0.008, 0.008], 5) * self.previous
