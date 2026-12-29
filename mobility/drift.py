"""Quantify accumulated gyro error and forward bias during long commands."""

from .plant import Plant
from .pilot import settings
from workbench.driver import Command
import numpy as np


def probe(plant, p, a, noise=0.0, seconds=2.3):
    plant.reset(p, pose=plant.w.neutral + noise)
    m = np.array([np.cos(a), np.sin(a)])
    tr = []
    for j in range(-18, round(seconds * 50)):
        plant.act(Command((j + 18) * 0.02, tuple(m) if j >= 0 else (0.0, 0.0)))
        if j >= 0:
            z = plant.summary[2:62].reshape(20, 3)
            v = z[:, :2] @ m
            side = z[:, :2] @ (-m[1], m[0])
            capture = plant.w.sensors.inspect()["imu"]["value"][5]
            tr.append(
                [
                    v.mean(),
                    side.mean(),
                    np.abs(side).mean(),
                    z[:, 2].mean(),
                    capture,
                    np.abs(z[:, 2]).mean(),
                    plant.driver.gait.bias,
                ]
            )
    return np.array(tr)


if __name__ == "__main__":
    import sys

    plant = Plant()
    for name in sys.argv[1:]:
        print(name, "speed, drift, abs lateral, yaw, sampled gyro, abs yaw, integral")
        for a in np.arange(8) * np.pi / 4:
            x = probe(plant, settings(name), a)
            print(round(a * 180 / np.pi), np.round(x[25:].mean(axis=0), 4), flush=True)
