"""Command-conditioned temporal policy with shared weights across radial legs."""

import numpy as np

from locomotion import Locomotion, PERIOD
from pentabot import RESET, LEGS
from physics import radians


class DirectionalPolicy:
    def __init__(self, env: Locomotion, weights):
        self.weights = np.asarray(weights, dtype=float)
        if self.weights.shape not in ((LEGS + 9,), (LEGS + 11,)) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid directional weights")
        a = np.deg2rad([angle for angle, _ in env.robot.design.mounts()])
        self.radial = np.stack([np.cos(a), np.sin(a)], axis=1)
        self.tangent = self.radial[:, ::-1] * [-1, 1]
        self.reference = radians(RESET)
        self.slew = env.config["action_rad"]
        self.speed = max(env.config["speed_mps"])

    def action(self, obs, step):
        # Use the measured axes to express a world command at each shoulder.
        z, x = -obs[30:33], obs[33:36]
        vx, vy, yaw = obs[-3:]
        velocity = x[:2] * vx + np.cross(z, x)[:2] * vy
        radial = self.radial @ velocity / self.speed
        # Yaw induces a tangential speed and reverses in the inverted frame.
        turn = .255 * z[2] * yaw
        tangential = (self.tangent @ velocity + turn) / self.speed
        strength = min(1., np.linalg.norm(obs[-3:] * [1, 1, .255]) / .14)

        w = self.weights
        frequency = 2.3 + .8 * np.tanh(w[LEGS])
        phase = 2 * np.pi * step * PERIOD * frequency + w[:LEGS]
        basis = np.stack([np.cos(phase), np.sin(phase)], axis=1)
        response = basis @ w[LEGS+1:LEGS+9].reshape(2, 4)
        # Scale the search coordinates in radians. All signs, relative
        # phases and gains are learned, including the command-independent term.
        offset = np.stack([
            .18 * response[:, 0] * tangential,
            .08 * (strength * response[:, 1] + response[:, 2] * radial),
            .23 * response[:, 3] * radial,
        ], axis=1)
        target = (self.reference + offset.ravel()).reshape(LEGS, 3)
        side = -1 if z[2] < 0 else 1
        if w.size == LEGS + 11:
            # During recovery the knees can be well outside the moving
            # target envelope. Learn a correction from that joint error.
            error = target[:, 2] - side * obs[2:15:3]
            excess = error - np.clip(error, -.65, .65)
            target[:, 1:] += excess[:, None] * np.tanh(w[-2:])
        target[:, 1:] *= side
        return np.clip((target.ravel() - obs[47:62]) / self.slew, -1., 1.)
