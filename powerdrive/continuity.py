"""Carry the preceding servo velocity through the next command transition."""

import numpy as np

# A Hermite correction with zero displacement at both ends.
_X = np.arange(21, dtype=float) / 20
_START = np.diff(_X * (1 - _X) ** 2)
_END = np.diff(_X**2 * (_X - 1))


def smooth(d, p, action):
    prev = d.last_rate if d.prev_action is not None else action
    lead = prev - action
    # Extrapolate reference velocity across the second half of stance.
    lag = np.zeros_like(lead) if d.prev_action is None else action - d.prev_action
    end = p["exit"] * lag
    corr = np.outer(_START, p["match"] * lead) + np.outer(_END, end)
    # Bound slew everywhere while keeping the requested endpoint.
    room = np.maximum(1.0 - abs(action), 0) / 20
    blend = np.minimum(1.0, room / np.maximum(1.0e-8, np.abs(corr).max(axis=0)))
    inc = action / 20.0 + blend * corr
    q = d.reference + np.cumsum(inc, axis=0) * d.config["slew"]
    q = np.clip(q, *d.limits.T)
    d.path = np.diff(q, axis=0, prepend=d.reference[None, :]) / d.config["slew"]
    d.last_rate = d.path[-1] * 20
    d.prev_action = action.copy()
    d.previous = d.path.sum(axis=0)
    return d.previous.copy()
