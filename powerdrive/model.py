"""Scale the original voltage-limited torque curve in an isolated experiment."""

from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
from mobility.pilot import game as original, Puppet, settings
from .scenarios import ROOT, SPEED, STOCK


def profile(name):
    return (
        json.loads((ROOT / "profiles" / f"{name}.json").read_text()) if isinstance(name, str) else name
    )


def servo(voltage):
    # At constant motor constants and winding resistance both end points
    # scale with voltage. Copper watts per squared Nm stay constant.
    assert voltage >= 1
    return dict(speed=6.0 * voltage, torque=2.5 * voltage, stall_watts=6.0 * voltage**2)


def robot(p):
    s = deepcopy(STOCK)
    voltage = p.get("voltage", 1)
    s["power"]["watts"] = p["watts"]
    s["power"]["profiles"]["stock"].update(servo(voltage))
    s["control"]["slew"] *= voltage
    s["targets"]["drive"]["speed"] = SPEED
    return s


def physical(cmd, cap=1.0):
    v = np.asarray(cmd.move) * SPEED
    return replace(cmd, move=tuple(v / max(1, np.linalg.norm(v) / cap)))


def controller(w, p):
    if p["policy"] == "drive10":
        driver = Puppet(w, settings("drive10"))
        request = driver.request
        driver.request = lambda cmd, sensors: request(physical(cmd), sensors)
        return driver
    from .pilot import Powered

    return Powered(w, p)


def game(p, scene="empty", seed=42, inverted=False):
    g = original(robot(p), "drive10", scene, seed, inverted=inverted)
    g.policies["powered"] = p
    reset = g.reset

    def restart(seed=None):
        reset(seed)
        g.driver = controller(g.world, p)

    g.reset = restart
    g.driver = controller(g.world, p)
    return g
