"""Exogenous driver commands for the higher-power series. Commands stay normalized."""

from pathlib import Path
from copy import deepcopy
import json
import numpy as np
from mobility import benchmark, extra, suite

ROOT = Path(__file__).resolve().parent
RULES = json.loads((ROOT / "rules.json").read_text())
STOCK = deepcopy(benchmark.SPEC)
SPEED = RULES["target_speed_m_s"]
CASES = [*suite.CASES, *extra.CASES, *RULES["add"]]
PRIORITY = RULES["priority"]
FAST = {
    "run",
    "inverted_run",
    "running",
    "obstacle_running",
    "sprint",
    "inverted_sprint",
    "analog",
    "run_stop",
    "run_reverse",
    "run_change",
    "run_landing",
    "fast_arc",
    "inverted_fast_arc",
    "throttle",
}


def base(key):
    return RULES["add"].get(key, extra.CASES.get(key, key))


def seed_for(split, key, i):
    if not 0 <= i < RULES["trials"][split]:
        raise ValueError(i)
    return RULES["seeds"][split] + RULES["stride"] * CASES.index(key) + i


def schedule(s, key, seed):
    if key in extra.CASES:
        scene, spawn, parts = extra.schedule(s, key, seed)
    else:
        scene, spawn, parts = suite.plan(s, base(key), seed)
    if key in ("inverted_wall", "inverted_no_second"):
        spawn["orientation"] = suite.plan(s, "inverted", seed)[1]["orientation"]
        for _, _, cmd in parts:
            x, y = cmd["move"]
            cmd["move"] = (x, -y)
    if key in ("sprint", "inverted_sprint"):
        k, _, fields = parts[1]
        parts[1] = (k, int(np.random.default_rng(seed + 80).integers(48, 54)), fields)
    if key not in FAST:
        for _, _, cmd in parts:
            cmd["move"] = tuple(np.asarray(cmd["move"]) / SPEED)
    return scene, spawn, parts
