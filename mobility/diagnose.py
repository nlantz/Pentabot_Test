"""Timing of gyro errors during a sustained command (training data)."""

from .plant import Plant
from .pilot import settings
from workbench.driver import Command
import numpy as np

plant = Plant()
p = dict(settings("walk1"), ramp=True, freq=2.5)
plant.reset(p)
for i in range(75):
    plant.act(Command(i * 0.02, (0.30, 0.0)))
    if i >= 55:
        print(
            round(plant.driver.gait.phase, 3),
            "".join(str(int(x)) for x in plant.w.sensors.inspect()["switches"]["value"]),
            np.round(plant.summary[2:62].reshape(20, 3)[[0, 5, 10, 15, 19], 2], 3),
            "yaw sum",
            round(plant.w.target[::3].sum(), 4),
        )
