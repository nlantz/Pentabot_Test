"""Jump from sensed support. No world data, future command or scene inputs."""

import numpy as np


def thrust(driver):
    g = driver.gait
    cfg = driver.params["jump"]
    if not any(driver.direction):
        cfg = driver.params.get("standing", cfg)
    age = round((driver.time - driver.jumped) / 0.02)
    sign = 1 if driver.samples["imu"]["value"][2] <= 0 else -1
    direction = np.asarray(driver.direction)
    size = np.linalg.norm(direction)
    v = direction / max(0.01, size) * min(1.0, size * 2.0)
    radius = driver.params.get("radius", 0.252)
    if sign < 0 and "roll_guard" in driver.params:
        # On a cold inverted start the knees may still be straightening.
        # Launch directly from that stance instead of snapping to a bent one.
        if age == 0:
            driver.launch_base = driver.reference.copy()
        q = driver.launch_base.reshape(-1, 3)
        if q[:, 2].mean() > -1.25 and not driver.airborne:
            target = q.copy()
            target[:, 1] += -0.12 * min(age + 1, 4) if age < 4 else 0.10
            return target.ravel()
    wind = round(cfg.get("wind", 3))
    duration = round(cfg.get("duration", 5))
    progress = np.clip((age - wind + 1) / duration, 0, 1)
    z = cfg.get("down", 0.078) + cfg.get("extension", 0.105) * progress
    shift = cfg.get("sweep", 0.045)
    offset = shift * (0.35 - progress)
    xy = (radius + cfg.get("bend", 0) * progress) * g.radial + v * offset
    if age >= wind + duration or driver.airborne:
        z = cfg.get("tuck", 0.081)
        xy = radius * g.radial + v * cfg.get("reach", 0.038)
    if "push" in cfg and age < wind + duration and not driver.airborne:
        # Build an extension around the ordinary stance. Start all feet
        # together and coordinate the angular sweep with the requested bearing.
        neutral = g.ik(g.radial * radius, driver.params["height"], sign)
        direct = g.ik(g.radial * radius + v * offset, driver.params["height"], sign)
        progress_ticks = duration * progress
        target = neutral.reshape(-1, 3).copy()
        target[:, 1] += sign * cfg["push"] * progress_ticks
        target[:, 2] += sign * (cfg["flex"] + cfg["curve"] * progress) * progress_ticks
        return target.ravel() + direct - neutral
    return g.ik(xy, z, sign)
