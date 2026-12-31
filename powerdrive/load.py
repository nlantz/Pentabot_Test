"""Limit repetitive joint acceleration on sustained sprints using encoder samples alone."""

import math
import numpy as np


def measure(d):
    q = np.asarray(d.samples["encoders"]["value"][:15])
    delta = q - getattr(d, "last_angles", q)
    d.last_angles = q
    change = delta - getattr(d, "last_step", delta)
    d.last_step = delta
    cfg = d.p["limiter"]
    weight = 1.0 - math.exp(-0.02 / cfg["period"])
    d.filtered_accel_sq = (1.0 - weight) * getattr(d, "filtered_accel_sq", 0.0) + weight * np.mean(
        change**2
    )
    return np.clip((math.sqrt(d.filtered_accel_sq) - cfg["onset"]) / cfg["width"], 0.0, 1.0)


def limited(d, p):
    return dict(p, gain=p["gain"] * (1 - d.p["limiter"]["amount"] * d.strain))


def blend(d, p, command):
    """Reduce angular slew when the new bearing requires changing the support pair."""
    goal = command[:2]
    prior = d.gait.velocity[:2]
    turn = 0.0
    if min(np.linalg.norm(goal), np.linalg.norm(prior)) > 0.72:
        a = goal / np.linalg.norm(goal)
        b = prior / np.linalg.norm(prior)
        turn = np.clip((np.linalg.norm(a - b) - 0.18) / 0.68, 0.0, 1.0)
    cfg = d.p["change"]
    decay = math.exp(-0.02 / cfg["decay"])
    d.shift_weight = max(turn, decay * getattr(d, "shift_weight", 0.0))
    w = d.shift_weight
    return dict(
        p,
        gain=p["gain"] * (1.0 - w * cfg["stroke"]),
        kp=p["kp"] * (1.0 - w * cfg["spring"]),
        feed=p["feed"] * (1.0 - w * cfg["advance"]),
        accel=p["accel"] * (1.0 - w * cfg["smooth_turn"]),
    )
