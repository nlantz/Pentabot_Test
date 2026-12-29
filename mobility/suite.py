"""Seeded exogenous driver inputs. One spawn per trial, no state-dependent requests."""

import json
import numpy as np
from scipy.spatial.transform import Rotation
from .reproduce import ROOT

G = json.loads((ROOT / "gates.json").read_text())
MODES = ["idle", "straight", "turn", "arc"]
CASES = (
    G["drive"]
    + [f"walk{a}" for a in G["directions_deg"]]
    + G["maneuvers"]
    + [a + "_" + b for a in MODES for b in MODES if a != b]
)
WALL = {"wall", "wall_drive", "no_second", "early", "late"}
CORNER = {"brace", "climb", "brace_climb", "climb_brace", "jump_brace", "jump_climb", "release"}


def seed_for(split, case, i):
    if not 0 <= i < G["trials"][split]:
        raise ValueError(i)
    return G["seed_base"][split] + CASES.index(case) * 10000 + i


def plan(s, case, seed):
    r = np.random.default_rng(seed)
    u = r.uniform

    def unit(a):
        return np.array([np.cos(a), np.sin(a)])

    inv = case.startswith("inverted")
    theta = u(-np.pi, np.pi)
    tilt = u(-0.025, 0.025, 2)
    clearance = u(0.002, 0.009)
    xy = u(-0.25, 0.25, 2)
    scene = "empty"
    a = u(-np.pi, np.pi)
    if case == "recovery":
        # Free settling from a tilted, unloaded spawn. No external pushes.
        tilt = unit(a) * u(0.16, 0.42)
        clearance = u(0.018, 0.085)
    if case in WALL | CORNER:
        side = int(r.integers(4)) * np.pi / 2
        gap = u(0.287, 0.365, 2)
        xy = unit(side) * (s["arena"]["width"] / 2 - gap[0])
        xy += unit(side + np.pi / 2) * (
            s["arena"]["depth"] / 2 - gap[1] if case in CORNER else u(-0.8, 0.8)
        )
        a = side + (np.pi / 4 if case in CORNER else 0) - theta + u(-0.16, 0.16)
    if case.startswith("obstacle"):
        scene = "obstacle"
        xy = [u(-0.68, -0.36) if case.endswith("running") else u(-0.075, 0.04), u(-0.21, 0.21)]
        a = -theta + u(-0.12, 0.12)
    rot = Rotation.from_euler("ZYX", [theta, tilt[1], tilt[0] + np.pi * inv]).as_quat()[[3, 0, 1, 2]]
    stages = []

    def add(key, t, move=(0.0, 0.0), yaw=0.0, **buttons):
        stages.append((key, round(50 * t), dict(move=tuple(move), yaw=float(yaw), **buttons)))

    def drive(mode, angle=a, t=None):
        speed = {"idle": 0, "turn": 0, "straight": u(0.17, 0.36), "arc": u(0.17, 0.36)}[mode]
        yaw = r.choice([-1, 1]) if mode in ("arc", "turn") else 0
        add(mode, t or u(1.18, 1.46), speed * unit(angle), yaw)

    add("settle", u(0.30, 0.46))
    v = unit(a)
    if case in {"idle", "turn", "arc", "recovery", "inverted_turn"}:
        drive("turn" if case == "inverted_turn" else "idle" if case == "recovery" else case)
    elif case.startswith("walk"):
        add("walk", u(1.35, 1.8), unit(np.deg2rad(int(case[4:]))) * 0.30)
    elif case in {"analog", "crawl", "run", "inverted", "inverted_run"}:
        speed = {"crawl": u(0.08, 0.16), "analog": u(0.18, 0.96), "inverted": 0.30}.get(case, 1.0)
        add(case, u(1.42, 1.8), v * speed)
    elif case in {"reverse", "change", "stop"}:
        drive("straight")
        if case == "stop":
            drive("idle")
        else:
            drive("straight", a + (np.pi if case == "reverse" else r.choice([-1, 1]) * u(0.65, 2.25)))
    elif case == "session":
        for j in range(12):
            drive(r.choice(MODES), u(-np.pi, np.pi))
            if j in (2, 7):
                add("jump", 0.92, jump=True)
            if j in (4, 9):
                add("hold", u(0.13, 0.32), brace=True)
                add("cancel", 0.1, cancel=True)
    elif case in WALL | CORNER:
        add("approach", u(0.18, 0.37), v * u(0.21, 0.39))
        if case in WALL:
            delay = {"early": 0.04, "late": u(0.65, 0.79)}.get(case, u(0.14, 0.29))
            add("jump", delay, v * 0.35, jump=True)
            add("second", 0.55, v * 0.35, jump=case != "no_second")
            add("landing", 1.28, -v * 0.25 if case == "wall_drive" else (0.0, 0.0))
        else:
            if case.startswith("jump_"):
                add("jump", u(0.12, 0.27), v * 0.35, jump=True)
            for key in case.split("_"):
                if key != "jump":
                    add(
                        key,
                        u(0.66, 0.91),
                        v * 0.25,
                        brace=key in ("brace", "release"),
                        climb=key == "climb",
                    )
            add("landing", 1.32, -v * 0.25 if case == "release" else (0.0, 0.0))
    elif case in G["maneuvers"]:
        if "running" in case:
            add("approach", u(0.48, 0.75), v)
        move = (
            (0.0, 0.0)
            if case in ("standing", "inverted_jump", "cancel")
            else v * (1 if "running" in case else 0.48)
        )
        add("jump", 0.06 if case == "cancel" else 0.32, move, jump=True)
        if case == "cancel":
            add("cancel", 0.06, cancel=True)
        add("landing", 1.6, v * 0.3 if case == "landing_drive" else (0.0, 0.0))
    else:
        first, last = case.split("_")
        drive(first)
        drive(last, a + u(-2, 2))
    return scene, dict(xy=xy, orientation=rot, seed=seed, clearance=clearance), stages
