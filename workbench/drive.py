"""Contact feedback for drive. All geometry is from the neutral design."""

import numpy as np

from .design import PERIOD


class Drive:
    def __init__(self, w, mirrored):
        self.neutral = w.neutral.copy()
        self.feet, self.leg, self.inverse = w.feet, w.leg_index, w.foot_inverse
        self.speed = w.spec["targets"]["drive"]["speed"]
        self.mirrored = np.asarray(mirrored)
        self.side = 1.0
        self.offset = np.zeros_like(self.feet)
        self.unload = np.zeros(len(self.feet), bool)
        xy = self.feet[:, :2]
        self.same_side = xy @ xy.T > 1e-6

    def relax(self):
        # Let old support references expire during flight and other skills.
        self.offset *= 0.8
        self.unload &= self.offset[:, 2] > 0.001

    def target(self, move, yaw, samples, action):
        imu = samples.get("imu")
        if imu and imu["valid"]:
            self.side = np.clip(-2 * imu["value"][2], -1, 1)
            if np.any(move) or yaw:
                # Dampen unexpected turning while following deliberate turns.
                yaw += np.clip(0.6 * (yaw - imu["value"][5]), -0.5, 0.5)
        sign = np.where(self.mirrored, self.side, 1.0)

        contact = np.zeros(len(self.feet), bool)
        sensed = False
        for key in ("switches", "force"):
            row = samples.get(key)
            if row and row["valid"]:
                sensed = True
                values = np.reshape(row["value"], (len(contact), -1))
                contact |= np.max(np.abs(values), axis=1) > 0.5
        if sensed:
            velocity = self.speed * move + yaw * self.feet[:, [1, 0]] * [-1, 1]
            self.support(contact, velocity)
        else:
            self.relax()

        correction = np.einsum("ij,ij->i", self.inverse, self.offset[self.leg])
        # Keep learned offsets comparable to the available stance travel.
        return sign * (self.neutral + np.clip(correction, -0.47, 0.47) + 0.24 * action)

    def support(self, contact, velocity):
        """A loaded tip opposes local motion while it has joint travel.

        Relieve a trailing tip near its travel limit. Only bring it forward
        once the sensor reports that it has unloaded. Legs have no assigned
        order or phase. The policy can change loading with every joint.
        """
        xy = self.offset[:, :2]
        speed = np.linalg.norm(velocity, axis=1)
        along = np.sum(xy * velocity, axis=1) / np.maximum(1e-6, speed)
        bend = np.einsum("ij,ij->i", self.inverse[:, :2], xy[self.leg])
        travel = np.sqrt(np.bincount(self.leg, weights=bend**2, minlength=len(xy)))
        self.unload &= along < 0.018
        # Lifting adjacent supports together can leave both pinned under the
        # body. Give the most stretched leg first access to load relief.
        waiting = (travel > 0.31) & (along < 0) & ~self.unload
        for i in np.argsort(-travel):
            if waiting[i] and (len(xy) < 4 or not (self.same_side[i] & self.unload).any()):
                self.unload[i] = True
        rate = np.zeros_like(speed)
        rate[contact & ~self.unload] = -0.42
        rate[~contact & self.unload] = 0.9
        xy *= 0.99
        xy += PERIOD * rate[:, None] * velocity
        xy *= np.minimum(1, 0.065 / np.maximum(1e-6, np.linalg.norm(xy, axis=1)))[:, None]
        # A loaded foot can remain pinned even after a lift request. Increase
        # relief gradually until contact clears, then settle it smoothly.
        z = self.offset[:, 2]
        # Preserve belly clearance as the load shifts onto fewer feet.
        stance = -0.016 * np.minimum(1, speed / 0.25) * contact
        z[:] = np.where(self.unload, np.minimum(0.040, z + 0.012), 0.45 * z + 0.55 * stance)
        stopped = speed < 0.01
        self.offset[stopped] *= 0.6
        self.unload[stopped] = False
