"""Exercise every distinct ordered command change with no reset within a route."""

import argparse
from collections import Counter
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import numpy as np

from workbench.driver import Command
from workbench.design import save
from workbench.metrics import Meter, verdict
from .benchmark import SPEC, drive_check
from .suite import G
from .pilot import game
from .endurance import route

CONFIG = json.loads(Path(__file__).with_name("circuits-v1.json").read_text())
MODES = CONFIG["modes"]


def circuit(r):
    # Every vertex has equal in- and out-degree. Shuffle each adjacency
    # list before joining cycles to make the route independent of state.
    edges = {k: [b for b in MODES if b != k] for k in MODES}
    for a in edges.values():
        r.shuffle(a)
    stack = [CONFIG["first"]]
    reverse = []
    while stack:
        v = stack[-1]
        if edges[v]:
            stack.append(edges[v].pop())
        else:
            reverse.append(stack.pop())
    order = reverse[::-1]
    assert Counter(zip(order, order[1:])) == Counter((a, b) for a in MODES for b in MODES if a != b)
    return order


def commands(seed):
    r = np.random.default_rng(seed + 12000)
    blocks = []
    t = 0
    for k in circuit(r):
        speed = {
            "idle": 0.0,
            "crawl": 0.12,
            "walk": 0.3,
            "run": 1.0,
            "turn": 0.0,
            "arc": r.uniform(0.17, 0.36),
            "fast_arc": r.uniform(0.75, 1.0),
            "jump": 0.0,
            "directional": r.choice([0.12, 0.3, 1.0]),
            "double": r.uniform(0.21, 0.53),
            "brace": 0.25,
            "climb": 0.25,
            "cancel": 0.0,
        }[k]
        yaw = r.choice([-1.0, 1.0]) if k in ("arc", "turn", "fast_arc") else 0.0
        angle = r.uniform(-np.pi, np.pi)
        v = tuple(speed * np.array([np.cos(angle), np.sin(angle)]))
        second = int(r.integers(2, 25))
        n = int(r.integers(*CONFIG["length_ticks"]))
        chunk = []
        for i in range(n):
            move = (0.0, 0.0) if (k == "directional" and i >= 16 or k == "double" and i >= 24) else v
            chunk.append(
                Command(
                    0.02 * t,
                    move,
                    yaw,
                    jump=(i == 0 and k in ("jump", "directional", "double"))
                    or (k == "double" and i == second),
                    brace=k == "brace",
                    climb=k == "climb",
                    cancel=k == "cancel" and i == 0,
                )
            )
            t += 1
        blocks.append((k, chunk))
    return blocks


def measure(key, rows, skills, dt):
    if key in ("brace", "climb"):
        return verdict(SPEC, key, rows)["passed"]
    if key in ("jump", "directional", "double"):
        v = verdict(SPEC, "launch", rows)
        if key == "double":
            return (
                v.get("air_s", 0.0) >= SPEC["targets"]["launch"]["air_s"]
                and verdict(SPEC, "wall", rows)["passed"]
            )
        ok = (
            v["reason"] == "controlled"
            and v["com"] >= G["jump_min_com_rise_m"]
            and v["takeoff_s"] <= G["jump_onset_s"]
        )
        if not ok:
            return False
        return (
            abs(v["progress"]) <= G["in_place_jump_drift_m"]
            if key == "jump"
            else v["progress"] >= G["directional_jump_progress_m"]
        )
    return (key != "cancel" or all(k == "drive" for k in skills)) and drive_check(rows, dt)["passed"]


def stress(job):
    name, i, additional = job
    seed = (8910000 if additional else CONFIG["seed"]) + i
    path = Path("runs/mobility/circuits") / name / f"{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    spawn, noise, _ = route(seed, 0)
    if additional and i % 4 >= 2:
        # Sample the starting position before creating the trial. The
        # obstacle's near face is at 0.46 m and full leg reach is 0.365 m.
        spawn["xy"][0] = np.random.default_rng(seed + 950000).uniform(-0.62, 0.09)
    blocks = commands(seed)
    g = game(SPEC, name, scene="empty" if i % 4 < 2 else "obstacle", seed=seed)
    w = g.world
    w.reset(w.neutral + noise, **spawn)
    if additional:
        assert all(c.dist >= -1e-9 for c in w.data.contact)
    step = w.step
    request = g.driver.request

    def observe():
        meter.sample()
        row = meter.rows[-1]
        row.y = float(w.data.qpos[1])
        row.tilt = float(np.degrees(np.arccos(min(1.0, abs(w.data.xmat[1, 8])))))
        row.spin = float(w.data.qvel[5])
        row.wobble = float(np.hypot(*w.data.qvel[3:5]))

    def observed(action, sample=None):
        return step(action, sample=observe)

    def read(cmd, sensors):
        result = request(cmd, sensors)
        meter.start(cmd, g.driver)
        return result

    w.step = observed
    g.driver.request = read
    previous = None
    mode = "drive"
    allowed = False
    result = []
    for key, chunk in blocks:
        meter = Meter(w)
        skills = []
        for cmd in chunk:
            g.tick(cmd)
            d = g.driver
            skills.append(d.active)
            if d.active == "launch" and mode != "launch":
                assert cmd.jump
            if d.active in ("drive", "brace", "climb", "launch"):
                allowed = False
            if d.pushed == cmd.t:
                assert cmd.jump and d.jumped < cmd.t
                allowed = True
            assert d.active != "wall" or allowed
            assert (d.active == "brace") == cmd.brace and (d.active == "climb") == cmd.climb
            assert not cmd.cancel or d.active == "drive"
            mode = d.active
        if previous:
            result.append(
                dict(
                    source=previous,
                    target=key,
                    ok=bool(measure(key, meter.rows, skills, w.dt)),
                    ticks=len(chunk),
                    keys=sorted(set(skills)),
                    peak=float(max(r.tilt for r in meter.rows)),
                )
            )
        previous = key
    out = dict(
        seed=seed,
        inverted=bool(i % 2),
        scene=w.scene,
        steps=len(g.frames),
        changes=result,
        seconds=monotonic() - started,
    )
    save(path, out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--workers", default=3, type=int)
    cli.add_argument(
        "--additional", action="store_true", help="Run eight separate starts outside obstacle geometry"
    )
    args = cli.parse_args()
    with get_context("fork").Pool(args.workers) as pool:
        results = pool.map(
            stress, [(args.name, i, args.additional) for i in range(CONFIG["routes"])], 1
        )
    print(f"# {args.name} · continuous command changes\n")
    if args.additional:
        print(
            "Separate audit using seeds 8910000–8910007. In the obstacle arena initial X is sampled uniformly between −0.62 and 0.09 m before the trial. All initial poses were verified free of overlap. The original eight trials and all their failures are preserved separately.\n"
        )
    else:
        print(
            "**Invalid initial geometry in one route.** Seed 8900003 started 89 mm inside the obstacle. It contributed zero successes in all 156 cells. Every failure is retained here. See the [initial geometry audit](SPAWNS.md) and [separate additional routes](ADDITIONAL.md).\n"
        )
    print(
        "Each row is the preceding command. Each column is the next input. Counts show how often that next input met its physical check in eight long drives, four starting upright and four inverted. The robot can be near a wall, far from one or already unstable. A double press in open terrain is still counted. Every change is included. These results give no credit in the independent benchmark. See the [frozen diagnostic definitions](circuits-v1.json).\n"
    )
    print("| From | " + " | ".join(MODES) + " |")
    print("|---|" + "---:|" * len(MODES))
    counts = Counter((x["source"], x["target"]) for r in results for x in r["changes"] if x["ok"])
    for src in MODES:
        print(
            "| "
            + src
            + " | "
            + " | ".join(str(counts[src, target]) if src != target else "—" for target in MODES)
            + " |"
        )
    print(
        "\n| Seed | Start | Scene | Simulated s | Changes | Peak tilt ° | Worker s |\n|---|---|---|---:|---:|---:|---:|"
    )
    for row in results:
        print(
            f"| {row['seed']} | {'inverted' if row['inverted'] else 'upright'} | {row['scene']} | {row['steps']*.02:.2f} | {len(row['changes'])} | {max(r['peak'] for r in row['changes']):.2f} | {row['seconds']:.1f} |"
        )
