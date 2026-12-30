"""Matched small-signal measurements on the training plant. No score or model selection."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import numpy as np

from .benchmark import SPEC
from .pilot import settings
from .plant import Plant, compile_backend
from .suite import plan, G
from .selection import verify
from workbench.driver import Command

METHODS = ("unchanged", "lower", "latched lower", "unlatched lower", "raise", "steer")
TRIALS = 512
BASE = 9500000
STEP = 0.008


def probe(driver, method):
    """Modify one gait reference at the original control rate, subject to original limits."""
    regular = driver.apply

    def action(outputs):
        normal = regular(outputs)
        change = np.zeros((5, 3))
        imu = driver.samples["imu"]["value"]
        if method == "steer":
            # Positive shoulder sweep against the floor opposes positive body spin.
            change[:, 0] = np.sign(imu[5]) * STEP
        else:
            latched = np.array(driver.samples["switches"]["value"]) > 0.5
            change[:, 1] = -np.sign(imu[2]) * STEP * (-1 if method == "raise" else 1)
            if method == "latched lower":
                change[~latched] = 0
            if method == "unlatched lower":
                change[latched] = 0
        slew = driver.config["slew"]
        ref = driver.reference
        target = np.clip(ref + normal * slew + change.ravel(), *driver.limits.T)
        driver.previous = np.clip((target - ref) / slew, -1, 1)
        return driver.previous.copy()

    driver.apply = action
    return regular


def init(name):
    global plant, config

    plant = Plant()
    config = settings(name)


def measure(job):
    inv, i = job
    seed = BASE + 10000 * inv + i
    scene, spawn, stages = plan(SPEC, "inverted_run" if inv else "run", seed)
    assert scene == "empty"
    noise = G["initial_joint_rad"]
    pose = plant.w.neutral + np.random.default_rng(seed + 7000000).uniform(-noise, noise, 15)
    tick = stages[0][1] + int(np.random.default_rng(seed + 31000).integers(25, 61))
    commands = [Command(0.02 * j, **stages[int(j >= stages[0][1])][2]) for j in range(tick + 10)]
    results = []
    for k, method in enumerate(METHODS):
        plant.reset(config, pose=pose, **spawn)
        driver = plant.driver
        for cmd in commands[:tick]:
            plant.act(cmd)
        if not k:
            before = plant.w.data.qpos.copy()
        else:
            np.testing.assert_array_equal(before, plant.w.data.qpos)
        start = plant.summary[0]
        frames = []
        for j, cmd in enumerate(commands[tick:]):
            if j == 0 and k:
                regular = probe(driver, method)
            plant.act(cmd)
            if j == 0 and k:
                driver.apply = regular
            assert np.max(np.abs(driver.previous)) <= 1
            motion = plant.summary[2:62].reshape(20, 3)
            speed = motion[:, :2] @ np.array(cmd.move)
            frames.append(np.stack([plant.summary[63::3], np.abs(motion[:, 2]), speed], axis=1))
        samples = np.concatenate(frames)
        gap, turn, speed = samples.T
        results.append(
            [
                gap[:20].sum(),
                gap.sum(),
                np.sum(turn > SPEC["targets"]["drive"]["yaw"]),
                turn.mean(),
                speed.mean(),
                plant.summary[0] - start,
                plant.summary[1],
            ]
        )
    return np.array(results)


def report(label, a):
    print(
        f"""## {label}

| Change | Gap first 20 ms | Gap full 200 ms | Yaw outside ms | Mean absolute yaw rad/s | Forward m/s | Energy J | Worst depth mm |
|---|---:|---:|---:|---:|---:|---:|---:|"""
    )
    for k, name in enumerate(METHODS):
        values = [f"{x:.3f}" for x in a[:, k, :6].mean(0)]
        print("| " + " | ".join([name, *values, f"{1000*a[:,k,6].max():.3f}"]) + " |")
    print(
        """
Paired mean changes relative to the unmodified controller. Intervals are
approximate pointwise 95% intervals across independent starts.

| Change | Gap first 20 ms | Gap full 200 ms | Yaw outside ms |
|---|---:|---:|---:|"""
    )
    for k, name in enumerate(METHODS[1:], 1):
        delta = a[:, k, :3] - a[:, 0, :3]
        mean = delta.mean(0)
        margin = 1.96 * delta.std(0, ddof=1) / np.sqrt(len(delta))
        vals = [f"{m:+.2f} [{m-r:+.2f}, {m+r:+.2f}]" for m, r in zip(mean, margin)]
        print("| " + " | ".join([name, *vals]) + " |")
    print(flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    name = verify()
    print(
        f"""# Support and yaw response to a single reference change

Training diagnostic for {name}. Each row uses 512 fresh random directions
and starting states at 1 m/s. Seeds 9500000–9500511 and 9510000–9510511.
The same approach is simulated from the beginning for every alternative.
Between 0.50 and 1.20 s after starting motion, one 50 Hz gait output
changes by up to 0.008 rad, then normal feedback continues. The chosen
instant is independent of contact and movement. All servo, power and
physics limits remain active. No state is copied back into the simulator.

Lower and raise refer to a hip pitch reference toward or away from the
floor using the IMU down direction. The two subsets use the previous
interval's tip latches. Steer moves the shoulders in the direction of the
measured yaw rate, aiming to oppose that rotation through ground contact.
Gap counts milliseconds without floor contact. Yaw outside counts time
above 0.35 rad/s in magnitude. Both include every 1 ms sample. Energy,
speed and yaw cover the following 200 ms. Depth covers the whole trial.
This uses the accelerated training plant and earns no benchmark credit.
""",
        flush=True,
    )
    start = monotonic()
    compile_backend()
    with get_context("fork").Pool(args.workers, init, (name,)) as pool:
        for inv, label in enumerate(("Upright", "Inverted")):
            samples = np.array(pool.map(measure, [(inv, i) for i in range(TRIALS)], 2))
            path = Path("runs/mobility/response")
            path.mkdir(exist_ok=True, parents=True)
            np.save(path / f"{name}-{inv}.npy", samples)
            report(label, samples)
    print(f"Elapsed {monotonic()-start:.1f} seconds with {args.workers} workers.")


if __name__ == "__main__":
    main()
