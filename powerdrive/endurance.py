"""Additional continuous keyboard sessions. No navigation, state feedback or scoring credit."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from workbench.play import tally
from mobility.window import SpeedKeys
from .model import game, profile
from .freeze import check


def schedule(seed, n):
    rng = np.random.default_rng(seed)
    moves = ["W", "WA", "A", "AS", "S", "SD", "D", "DW"]
    yield "", 0.30, 25, False
    for cycle in range(n):
        move = rng.choice(moves)
        speed = rng.choice([0.12, 0.3, 0.3, 0.6, 1.0, 2.0])
        if cycle % 3 == 0:
            yield "", 0.3, 40, True
            yield "J", 0.3, 3, False
            yield "", 0.3, 55, False
        yield move, speed, int(rng.integers(20, 54)), False
        yield move + "J", speed, 2, False
        yield move, speed, int(rng.integers(4, 13)), False
        if cycle % 2:
            yield move + "J", speed, 2, False
        yield rng.choice(moves), 0.30, int(rng.integers(54, 81)), False
        yield rng.choice(["Q", "E", "WE", "AQ"]), 0.30, int(rng.integers(24, 63)), False
        if cycle % 3 == 1:
            yield "B", 0.30, 9, False
        yield "X", 0.30, 2, False
        yield "", 0.30, int(rng.integers(16, 34)), False


def exercise(name, inverted, cycles, out):
    seed = 581975 + int(inverted)
    g = game(profile(name), seed=seed, inverted=inverted)
    keys = SpeedKeys()
    presses = 0
    prior = ""
    active = False
    pushed = False
    calls = Counter()
    for label, speed, duration, change in schedule(seed, cycles):
        if change:
            g.driver.set_height(not g.driver.high)
        for key in set(prior) - set(label):
            keys.button(key, False)
        for key in set(label) - set(prior):
            keys.button(key, True)
        prior = label
        keys.factor = speed / 2
        for _ in range(duration):
            cmd = keys.read(g.time)
            prev = len(g.driver.history)
            g.tick(cmd)
            presses += int(cmd.jump)
            for entry in g.driver.history[prev:]:
                if entry["status"] != "accepted":
                    continue
                skill = entry["skill"]
                calls[skill] += 1
                if skill == "launch":
                    assert cmd.jump
                    active = True
                    pushed = False
                if skill == "wall":
                    assert cmd.jump and active and not pushed
                    pushed = True
            if g.driver.active in ("drive", "brace", "climb"):
                active = pushed = False
            if g.driver.active == "wall":
                assert active and pushed
            if g.driver.active in ("brace", "climb"):
                assert getattr(cmd, g.driver.active)
    record = g.record()
    tally(record)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("keys-inverted.json.gz" if inverted else "keys-upright.json.gz")
    path.write_bytes(
        gzip.compress(
            json.dumps(record, separators=(",", ":"), default=lambda x: x.item()).encode(), mtime=0
        )
    )
    print(
        path.name,
        len(record["frames"]),
        g.time,
        presses,
        dict(calls),
        g.driver.active,
        round(record["power"]["W_peak"]),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--profile")
    cli.add_argument("--out", type=Path, default=Path("runs/powerdrive/keys"))
    cli.add_argument("--cycles", type=int, default=18)
    a = cli.parse_args()
    for inverted in (False, True):
        exercise(a.profile or check(), inverted, a.cycles, a.out)
