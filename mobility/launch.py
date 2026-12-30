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
    strength = min(1.0, size * 2.0)
    if "bearing_gain" in driver.params and np.linalg.norm(g.velocity) <= 0.1:
        # At rest the stick selects a bearing. The feet need enough
        # stroke to overcome sliding losses even at crawl speed.
        gain = driver.params["bearing_gain"]
        if driver.samples["imu"]["value"][2] > 0:
            gain = driver.params.get("inverted_gain", gain)
        strength = max(strength, min(gain, size * 10.0))
    v = direction / max(0.01, size) * strength
    radius = driver.params.get("radius", 0.252)
    if sign < 0 and "roll_guard" in driver.params:
        # On a cold inverted start the knees may still be straightening.
        # Launch directly from that stance instead of snapping to a bent one.
        if age == 0:
            driver.launch_base = driver.reference.copy()
        q = driver.launch_base.reshape(-1, 3)
        if q[:, 2].mean() > -1.25 and not driver.airborne:
            if "tripod" in driver.params and hasattr(g, "tripod") and not getattr(g, "finished", False):
                from .tripod import press

                return press(driver, age, sign)
            if "perch" in driver.params and not getattr(g, "stood_up", False):
                if "post" in driver.params and np.linalg.norm(g.velocity) > 0.1:
                    from .post import push as post_push

                    return post_push(driver, age, v)
                if "ready" in driver.params and np.linalg.norm(g.velocity) > 0.1:
                    from .preload import prepare

                    return prepare(driver, age, v)
                from .perch import pulse

                return pulse(driver, age, v)
            if "rollout" in driver.params:
                from .rollout import press

                return press(driver, q, age, v)
            if "rest" in driver.params:
                from .rest import push

                return push(driver, age, v)
            if "pivot" in driver.params:
                from .pivot import extend

                return extend(driver, q, age)
            if "stroke" in driver.params:
                from .backstroke import stroke

                return stroke(driver, q, age)
            if "unfold" in driver.params:
                return lifting(driver, q, age)
            target = q.copy()
            target[:, 1] += -0.12 * min(age + 1, 4) if age < 4 else 0.10
            return target.ravel()
    if "momentum" in driver.params and size:
        if age == 0:
            driver.move_at_press = v
            driver.from_run = np.linalg.norm(g.velocity[:2]) > 0.57
        if getattr(driver, "from_run", False):
            from .momentum import jump

            return jump(driver, age, sign)
    if "sweep" in driver.params and size and np.linalg.norm(g.velocity) > 0.1:
        from .stride_press import push

        return push(driver, age, sign, v)
    if "strategy" in driver.params and not size:
        if "settle" in driver.params:
            from .settle import jump as settle_jump

            if not age:
                driver.braking = np.linalg.norm(g.velocity) > 0.1
            if driver.braking:
                return settle_jump(driver, age, sign)
        from .braking import select, execute

        if age == 0:
            driver.method = select(driver) if np.linalg.norm(g.velocity) > 0.1 else None
        if driver.method is not None:
            return execute(driver, age, sign)
    if "table" in driver.params and not size and np.linalg.norm(g.velocity) > 0.1:
        from .table import transfer

        return transfer(driver, age, sign)
    if "gather" in driver.params and not size and np.linalg.norm(g.velocity) > 0.1:
        from .gather import push

        return push(driver, age, sign)
    if "coast" in driver.params and not size:
        if age == 0:
            driver.released_in_motion = np.linalg.norm(g.velocity) > 0.1
        if getattr(driver, "released_in_motion", False):
            from .coast import stop_jump

            return stop_jump(driver, age, sign)
    if "spring" in driver.params and size and np.linalg.norm(g.velocity) > 0.1:
        from .spring import extend

        return extend(driver, age, sign, v)
    if "planting" in driver.params and np.linalg.norm(g.velocity) > 0.1:
        from .planting import plant_feet

        return plant_feet(driver, age, sign)
    if "transfer" in driver.params and np.linalg.norm(g.velocity) > 0.1:
        return moving(driver, age, sign)
    if size and "pulse" in driver.params:
        from .pulse import profile

        return profile(driver, age, sign, v)
    if size and "liftoff" in driver.params:
        from .liftoff import planted

        return planted(driver, age, sign, v)
    if "inverted_vertical" in driver.params and sign < 0 and not size:
        from .vault import vertical

        return vertical(driver, age, sign, driver.params["inverted_vertical"])
    if "vault" in driver.params and not size:
        from .vault import vertical

        return vertical(driver, age, sign)
    wind = round(cfg.get("wind", 3))
    duration = round(cfg.get("duration", 5))
    progress = np.clip((age - wind + 1) / duration, 0, 1)
    z = cfg.get("down", 0.078) + cfg.get("extension", 0.105) * progress
    shift = cfg.get("sweep", 0.045)
    offset = shift * (cfg.get("lead", 0.35) - progress)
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
        if "ramp_up" in cfg:
            # Smooth take-up across the first half of the extension.
            progress_ticks *= 1 + cfg["ramp_up"] * (1 - progress)
            direct = g.ik(
                g.radial * (radius + progress * cfg["spread"]) + v * offset,
                driver.params["height"] + progress * cfg["toe"],
                sign,
            )
        target = neutral.reshape(-1, 3).copy()
        target[:, 1] += sign * cfg["push"] * progress_ticks
        target[:, 2] += sign * (cfg["flex"] + cfg["curve"] * progress) * progress_ticks
        return target.ravel() + direct - neutral
    return g.ik(xy, z, sign)


def lifting(driver, q, age):
    """Short extension relative to the current support on nearly straight knees."""
    p = driver.params["unfold"]
    lift = round(p["extension"])
    a = min(lift, age + 1)
    b = max(0, age + 1 - lift)
    target = q.copy()
    target[:, 1] += a * p["pitch"] + b * p["release"]
    target[:, 2] += a * p["knee"] + b * p["fold"]
    if b:
        target[:, 1] = np.minimum(target[:, 1], -0.15 - 0.5 * target[:, 2])
    return target.ravel()


def moving(driver, age, sign):
    """Blend from the measured leg cycle into a loaded extension."""
    g = driver.gait
    p = driver.params["transfer"]
    cfg = driver.params["jump"]
    wind = round(p["prepare"])
    duration = round(p["duration"])
    v = np.asarray(driver.direction)
    if age >= wind + duration:
        return g.ik(g.radial * driver.params["radius"] + unit_dir(v) * cfg["reach"], cfg["tuck"], sign)
    if age == 0:
        driver.transfer_anchor = driver.reference.reshape(5, 3).copy()
        driver.planted = np.array(driver.samples["switches"]["value"]) > 0.5
    progress = min(1.0, (age + 1) / wind)
    ticks = max(0, age + 1 - wind)
    phase = ticks / duration
    anchor = driver.transfer_anchor.copy()
    anchor[:, 1] += sign * p["load"]
    anchor[:, 2] += sign * p["drop"]
    end = g.ik(
        driver.params["radius"] * g.radial - p["travel"] * v * phase,
        driver.params["height"] + p["spread"],
        sign,
    ).reshape(5, 3)
    weight = np.where(driver.planted, p["keep"], p["follow"])[:, None]
    blend = (1.0 - weight) * progress
    q = anchor + blend * (end - anchor)
    q[:, 1] += sign * p["pitch"] * ticks
    q[:, 2] += sign * p["knee"] * ticks
    return q.ravel()


def unit_dir(v):
    return v / max(0.01, np.linalg.norm(v))
