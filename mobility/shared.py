"""One leg-local actor used five times with IMU, encoder and switch history."""

import numpy as np

WIDTH = 30


class LocalActor:
    def __init__(self, weights):
        self.weights = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in weights]
        self.previous = np.zeros((5, 3))
        self.history = np.zeros((5, 4))
        self.command = None

    def features(self, d, move, yaw, samples, update=False):
        g = d.gait
        m = np.asarray(move)
        frame = np.asarray(samples["imu"]["value"])
        sign = 1 if frame[2] < 0 else -1
        joints = np.asarray(samples["encoders"]["value"]).reshape(2, 5, 3)
        flip = np.array([1.0, sign, sign])
        q, vel = joints * flip
        error = d.reference.reshape(5, 3) * flip - q
        contact = np.asarray(samples["switches"]["value"])
        radial, tangent = g.radial, g.tangent
        phase = 2 * np.pi * g.phase
        turn = frame[5] - yaw
        current = np.column_stack(
            [contact, radial @ frame[3:5], tangent @ frame[3:5], np.full(5, turn)]
        )
        features = np.column_stack(
            [
                q / 2,
                vel / 6,
                error * 5,
                current,
                self.history,
                radial @ m,
                tangent @ m,
                radial @ frame[:2] * 10,
                tangent @ frame[:2] * 10,
                np.broadcast_to([yaw, g.bias, np.cos(phase), np.sin(phase), np.linalg.norm(m)], (5, 5)),
                self.previous,
                np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            ]
        )
        if update:
            self.history = current
        return features.astype(np.float32)

    def predict(self, features):
        if self.command is not None:
            return np.asarray(self.command).reshape(5, 3)
        if not self.weights:
            return np.zeros((5, 3))
        x = features
        for w, b in self.weights[:-1]:
            x = np.tanh(x @ w.T + b)
        w, b = self.weights[-1]
        return np.clip(x @ w.T + b, -1.0, 1.0)

    def adjust(self, d):
        obs = self.features(d, d.move, d.yaw, d.samples, update=True)
        mix = np.clip((np.linalg.norm(d.move) - 0.59) / 0.2, 0.0, 1.0)
        self.previous = 0.54 * self.previous + 0.46 * mix * self.predict(obs)
        sign = 1 if d.samples["imu"]["value"][2] < 0 else -1
        return (self.previous * [0.052, sign * 0.04, sign * 0.045]).ravel()
