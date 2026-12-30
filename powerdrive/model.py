"""Create a separate powered simulator and scale user input to physical units."""

from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
from mobility.pilot import game as original
from .scenarios import ROOT, SPEED, STOCK


def profile(name):
    return (
        json.loads((ROOT / "profiles" / f"{name}.json").read_text()) if isinstance(name, str) else name
    )


def robot(p):
    s = deepcopy(STOCK)
    s["power"]["watts"] = p["watts"]
    s["targets"]["drive"]["speed"] = SPEED
    return s


def physical(cmd, cap=1.0):
    v = np.asarray(cmd.move) * SPEED
    return replace(cmd, move=tuple(v / max(1, np.linalg.norm(v) / cap)))


def attach(game, p):
    driver = game.driver
    if p["policy"] != "drive10":
        raise ValueError(p["policy"])
    request = driver.request
    driver.request = lambda cmd, sensors: request(physical(cmd), sensors)


def game(p, scene="empty", seed=42, inverted=False):
    g = original(robot(p), "drive10", scene, seed, inverted=inverted)
    g.policies["powered"] = p
    reset = g.reset

    def restart(seed=None):
        reset(seed)
        attach(g, p)

    g.reset = restart
    attach(g, p)
    return g
