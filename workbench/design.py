"""Version 1 experiments. Merge objects, replace ordered lists, resolve legs last."""

import hashlib
import json
import math
import re
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "examples/workbench/reference.json"
DEFAULT = json.loads(REFERENCE.read_text())
SKILLS = list(DEFAULT["targets"])
MODEL = "spider-2"
PERIOD = 0.02


def check(condition, path, why="invalid value"):
    if not condition:
        raise ValueError(f"{path}: {why}")


def fingerprint(value):
    raw = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    files = sorted((ROOT / "workbench").glob("*.py")) + [ROOT / "physics.py", REFERENCE]
    return dict(
        commit=result.stdout.strip() or "unknown",
        source=fingerprint({p.name: p.read_text() for p in files}),
    )


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def unique(pairs):
    obj = {}
    for key, value in pairs:
        check(key not in obj, key, "duplicate key")
        obj[key] = value
    return obj


def load(path=REFERENCE):
    return resolve(json.loads(Path(path).read_text(), object_pairs_hook=unique))


def merge(base, patch, path=""):
    if isinstance(base, dict):
        check(isinstance(patch, dict), path, "expected object")
        obj = deepcopy(base)
        for k, v in patch.items():
            key = (path + "." + k).strip(".")
            if key in ("robot.overrides", "power.overrides", "power.profiles"):
                check(isinstance(v, dict), key, "expected object")
                obj[k].update(deepcopy(v))
            else:
                check(k in obj, key, "unknown field")
                obj[k] = merge(obj[k], v, key)
        return obj
    if isinstance(base, list):
        check(isinstance(patch, list) and patch, path, "expected non-empty list")
        return [merge(base[0], v, f"{path}[{i}]") for i, v in enumerate(patch)]
    if isinstance(base, (str, bool)):
        check(type(patch) is type(base), path)
    else:
        check(type(patch) in (float, int) and math.isfinite(patch), path, "expected finite number")
    return patch


def vector(v, path, unit=False):
    check(len(v) == 3, path, "expected three coordinates")
    a = np.array(v, float)
    if unit:
        check(np.linalg.norm(a) > 1e-8, path, "zero axis")
        a /= np.linalg.norm(a)
    return a


def identifier(value, path):
    check(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", value), path, "invalid ID")


def legs(spec):
    r = spec["robot"]
    for i in range(r["count"]):
        id = f"L{i+1}"
        angle = 2 * np.pi * i / r["count"]
        pos = (r["radius"] + r["offset"]) * np.array([np.cos(angle), np.sin(angle), 0])
        base = dict(r["leg"], mount=pos.tolist(), rotation=[0, 0, np.rad2deg(angle)])
        p = f"robot.overrides.{id}"
        leg = merge(base, r["overrides"].get(id, {}), p)
        yield id, vector(leg["mount"], p + ".mount") * 0.001, np.deg2rad(
            vector(leg["rotation"], p + ".rotation")
        ), leg


def resolve(patch):
    check(isinstance(patch, dict) and patch.get("version") == 1, "version", "expected 1")
    s = merge(DEFAULT, patch)
    validate_settings(s)
    check(s["units"] == DEFAULT["units"], "units")
    r = s["robot"]
    check(type(r["count"]) is int and 0 < r["count"] <= 128, "robot.count")
    for k in ("mass", "radius"):
        check(r[k] > 0, "robot." + k)
    ids = set()
    joints = set()
    for id, _, _, leg in legs(s):
        ids.add(id)
        path = "robot.overrides." + id if id in r["overrides"] else "robot.leg"
        t = leg["tip"]
        check(t["type"] in ("spike", "rubber"), path + ".tip.type")
        vector(t["axis"], path + ".tip.axis", True)
        for k in ("mass", "reach", "radius"):
            check(t[k] >= 0 and (k != "radius" or t[k] > 0), path + ".tip." + k)
        check(t["type"] != "spike" or t["reach"] > 0, path + ".tip.reach", "spike needs reach")
        names = set()
        for i, b in enumerate(leg["stations"]):
            p = f"{path}.stations[{i}]"
            identifier(b["id"], p + ".id")
            check(b["id"] not in names, p + ".id", "duplicate")
            names.add(b["id"])
            for k in ("mass", "length", "radius"):
                check(b[k] > 0, p + "." + k)
            check(b["length"] > 2 * b["radius"], p + ".length", "too short for pivot clearance")
            axes = []
            for j, a in enumerate(b["axes"]):
                q = f"{p}.axes[{j}]"
                identifier(a["id"], q + ".id")
                name = id + "." + a["id"]
                check(name not in joints, q + ".id", "duplicate joint")
                joints.add(name)
                axes.append(vector(a["axis"], q + ".axis", True))
                check(np.linalg.matrix_rank(axes) == len(axes), q + ".axis", "dependent axes")
                limits = a["range"]
                check(len(limits) == 2 and limits[0] < limits[1], q + ".range")
                check(limits[0] <= a["neutral"] <= limits[1], q + ".neutral")
                check(a["actuator"] in s["power"]["profiles"], q + ".actuator", "unknown profile")
    for section, allowed in (("robot", ids), ("power", joints)):
        for key in s[section]["overrides"]:
            check(key in allowed, section + ".overrides." + key, "unknown ID")
    return s


def compare(a, b, path=""):
    if a == b:
        return {}
    if isinstance(a, dict) and isinstance(b, dict):
        return {
            p: v
            for k in sorted(a.keys() | b.keys())
            for p, v in compare(a.get(k), b.get(k), (path + "." + k).strip(".")).items()
        }
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return {
            p: v for i, (x, y) in enumerate(zip(a, b)) for p, v in compare(x, y, f"{path}[{i}]").items()
        }
    return {path: [a, b]}


def identities(spec, layout):
    parts = {k: fingerprint(v) for k, v in spec.items()}
    parts["interface"] = fingerprint([MODEL, layout])
    parts["physics"] = fingerprint(
        [parts[k] for k in ("robot", "power", "arena", "control", "sensing")]
    )
    return parts


def compatibility(old, new):
    if old["interface"] != new["interface"]:
        return "incompatible"
    if old["physics"] != new["physics"] or old["targets"] != new["targets"]:
        return "transfer only"
    if old["training"] != new["training"] or old["skills"] != new["skills"]:
        return "restart"
    if old["evaluation"] != new["evaluation"]:
        return "re-evaluate"
    return "compatible"


def manifest(world):
    from .driver import COMMAND

    s = world.spec
    layout = dict(
        command=COMMAND,
        previous=world.axes,
        reference=dict(axes=world.axes, scale="offset from neutral / joint travel"),
        strike_axes=world.axes,
        drive="bounded offsets with sensed stance and slew-limited tracking",
        bounds=[-1, 1],
        actions=list(zip(world.axes, world.motors)),
        limits=world.limits.tolist(),
        sensors=s["sensing"],
        channels=world.sensors.layout,
        frame=s["control"]["frame"],
    )
    return dict(
        model=MODEL,
        resolved=s,
        source=revision(),
        layout=layout,
        ids=identities(s, layout),
        mass_kg=world.mass,
        footprint_m=world.footprint.tolist(),
        travel_rad=world.travel.tolist(),
    )


def require_layout(stored, current, *, transfer=False):
    verdict = compatibility(stored["ids"], current["ids"])
    check(
        fingerprint(stored["layout"]) == fingerprint(current["layout"]) and verdict != "incompatible",
        "checkpoint.layout",
        "incompatible policy version, channels, normalization or axes. Start a fresh Train run.",
    )
    check(transfer or verdict != "transfer only", "checkpoint", "explicit transfer required")
    return verdict


def validate_settings(s):
    a, t, e, c = s["arena"], s["training"], s["evaluation"], s["control"]
    check(c["frame"] == "body", "control.frame")
    check(t["trainer"] == "PPO", "training.trainer")
    check(len(set(s["skills"])) == len(s["skills"]) and all(k in SKILLS for k in s["skills"]), "skills")
    check(
        s["targets"]["launch"]["metric"] in ("obstacle", "com", "body", "clearance"),
        "targets.launch.metric",
    )
    check(a["opponent"]["speed"] >= 0, "arena.opponent.speed")
    check(
        0 <= a["opponent"]["spin"] <= 50,
        "arena.opponent.spin",
        "expected 0–50 rad/s for substep detection",
    )
    check(
        a["opponent"]["behavior"] in ("idle", "straight", "patrol", "approach"),
        "arena.opponent.behavior",
    )
    for k in ("width", "depth", "height", "round_s"):
        check(a[k] > 0, "arena." + k)
    for k in ("span", "width"):
        check(a["obstacle"][k] > 0, "arena.obstacle." + k)
    for m, pairs in a["pairs"].items():
        for k, v in pairs.items():
            check(v >= 0, "arena.pairs." + m + "." + k)
    for k, v in c.items():
        if k != "frame":
            check(v > 0, "control." + k)
    for skill, target in s["targets"].items():
        for k, v in target.items():
            if k != "metric":
                check(
                    v >= 0 if k in ("received", "drag_s", "yaw", "lateral", "error") else v > 0,
                    f"targets.{skill}.{k}",
                )
    for k, v in t.items():
        if k != "trainer":
            check(
                (v >= 0 if k == "seed" else v > 0)
                and (k in ("learning_rate", "seconds") or type(v) is int),
                "training." + k,
            )
    check(t["rollout"] >= 2, "training.rollout")
    check(0 < e["success"] <= 1, "evaluation.success")
    check(type(e["trials"]) is int and e["trials"] > 0, "evaluation.trials")
    for k in ("timeout", "duration", "perturb", "yaw"):
        check(e[k] >= 0 if k in ("perturb", "yaw") else e[k] > 0, "evaluation." + k)
    for k in ("timing", "magnitude", "followup"):
        v = e[k]
        check(len(v) == 2 and 0 <= v[0] <= v[1] and (k != "magnitude" or v[1] <= 1), "evaluation." + k)
    seeds = [t["seed"], *e["seeds"].values()]
    check(
        all(type(v) is int and 0 <= v < 2**31 for v in seeds)
        and min(np.diff(sorted(seeds))) >= e["trials"],
        "evaluation.seeds",
        "use disjoint streams",
    )


def recipe(s, profile, skills=None):
    """Generate a separate editable experiment. Choosing a recipe never starts it."""
    s = deepcopy(s)
    if skills:
        s["skills"] = skills
    t, e = s["training"], s["evaluation"]
    if profile == "smoke":
        t.update(
            workers=1,
            rollout=16,
            epochs=2,
            budget=16 * len(s["skills"]),
            per_skill=16,
            seconds=90,
            validation_interval=1,
        )
        e.update(
            duration=0.36,
            trials=1,
            adverse=False,
            timing=[0.04, 0.08],
            followup=[0.08, 0.16],
            timeout=90,
        )
    elif profile == "serious":
        t.update(
            workers=4,
            rollout=256,
            epochs=5,
            per_skill=1048576,
            budget=1048576 * len(s["skills"]),
            seconds=172800,
            validation_interval=64,
            plateau=6,
        )
        e.update(duration=3.0, trials=12, adverse=True, timeout=7200)
    else:
        raise ValueError("profile must be smoke or serious")
    return resolve(s)
