"""A command shaper running open-loop between 50 Hz decisions."""

import numpy as np


def ramp(w):
    step = w.step

    def interpolate(action=None, sample=None, count=None):
        if action is None or count is not None:
            return step(action, sample, count)
        # Each substep uses the exact same power, slew, collision and sensor path.
        # No new observations, no preview of the next policy output.
        if np.ndim(action) == 2:
            increments = action
            if action.shape != (w.steps, len(w.axes)) or np.max(np.abs(action)) > 1 / w.steps + 1.0e-12:
                raise ValueError("outside the original servo slew envelope")
        else:
            increments = [np.clip(action, -1.0, 1.0) / w.steps] * w.steps
        events = []
        for increment in increments:
            step(increment, sample, count=1)
            events.extend(w.events)
        w.events = events

    w.step = interpolate
