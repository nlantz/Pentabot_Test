"""Audit all initial geometries without stepping or running any controller."""

from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from workbench.world import World
from .benchmark import SPEC
from .suite import G, CASES, plan, seed_for
from .extra import RULES, schedule
from .endurance import route


def audit():
    scenes = {name: World(SPEC, name) for name in ("empty", "obstacle")}
    rows = defaultdict(list)

    def record(key, scene, spawn, noise):
        w = scenes[scene]
        w.reset(w.neutral + noise, **spawn)
        depth = max([0.0] + [-c.dist for c in w.data.contact])
        rows[key].append((spawn["seed"], float(depth)))

    for split in ("validation", "final"):
        for extra in (False, True):
            for j, key in enumerate(RULES["cases"] if extra else CASES):
                for i in range(G["trials"][split]):
                    seed = RULES["seeds"][split] + j * 10000 + i if extra else seed_for(split, key, i)
                    scene, spawn, _ = (schedule if extra else plan)(SPEC, key, seed)
                    width = G["initial_joint_rad"]
                    noise = np.random.default_rng(seed + 7000000).uniform(-width, width, 15)
                    record(split + (" additional" if extra else " main"), scene, spawn, noise)
    for group, seed in [
        ("endurance", 1354000),
        ("circuit v1", 8900000),
        ("additional circuits", 8910000),
    ]:
        for i in range(8):
            spawn, noise, _ = route(seed + i, 0)
            scene = "empty" if i % 4 < 2 else "obstacle"
            if group == "additional circuits" and scene == "obstacle":
                spawn["xy"][0] = np.random.default_rng(seed + i + 950000).uniform(-0.62, 0.09)
            record(group, scene, spawn, noise)
    print(
        """# Initial geometry audit

Each entry rebuilds the exact robot, scene and exogenous start, including
the joint noise, before the first motor decision. The maximum is the
deepest simultaneous contact in MuJoCo, including adjacent body surfaces.
The count uses a 0.000001 mm tolerance for floating-point roundoff at
tangent surfaces. This diagnostic has no effect on the scores.

| Set | Starts | Overlap | Max depth mm | Affected seeds |
|---|---:|---:|---:|---|"""
    )
    for label, values in rows.items():
        bad = [seed for seed, x in values if x > 1.0e-9]
        depth = 1000 * max(x for _, x in values)
        print(
            f"| {label} | {len(values)} | {len(bad)} | {depth:.8f} | {', '.join(map(str,bad)) or '—'} |"
        )
    Path("runs/mobility/spawns.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    audit()
