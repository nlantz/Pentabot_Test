"""Transition through straight knees before launching from inverted support."""

import numpy as np


def stroke(driver, q, age):
    p = driver.params["stroke"]
    base = q.copy()
    t = age + 1
    # Slowly finish straightening the knees while maintaining a loaded pitch.
    # A change of -k/2 in the hip preserves the mean link angle.
    start = round(p["settle"])
    reach = round(p["reach"])
    dt = min(start, t)
    up = np.clip(t - start, 0, reach)
    back = max(0, t - start - reach)
    blend = dt / start
    k0 = base[:, 2]
    knee = k0 + dt * p["speed"] + up * p["fold"] - back * p["gather"]
    tilt = (1.0 - blend) * (base[:, 1] + 0.5 * k0) + blend * p["tilt"]
    # Smooth acceleration to takeoff. A two-lobed modulation permits
    # unequal loads without introducing a preferred translation axis.
    tilt += up * (p["slope"] + p["accel"] * (up / reach - 0.5))
    tilt += min(1.0, up) * p["stagger"] * np.cos(driver.gait.angle * 2)
    tilt = np.minimum(tilt + back * p["catch"], -p["brake"])
    base[:, 1] = tilt - 0.5 * knee
    base[:, 2] = knee
    return base.ravel()


def search():
    from .search import optimize, options
    from . import unfold

    args = options()
    bounds = dict(
        settle=(1.0, 4.4),
        reach=(2.6, 5.4),
        speed=(-0.12, -0.03),
        fold=(-0.12, 0.04),
        gather=(0.04, 0.12),
        tilt=(-0.39, -0.27),
        slope=(-0.144, -0.043),
        accel=(-0.05, 0.12),
        stagger=(-0.055, 0.055),
        catch=(0.07, 0.19),
        brake=(0.18, 0.34),
    )
    optimize(
        args,
        bounds,
        [2.0, 4.0, -0.09, -0.06, 0.12, -0.34, -0.103, -0.02, 0.014, 0.144, 0.277],
        unfold.evaluate,
        unfold.make,
        unfold.init,
    )


if __name__ == "__main__":
    search()
