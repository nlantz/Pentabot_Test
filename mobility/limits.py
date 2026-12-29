"""Audit available mechanical work. These bounds do not change any verdict."""

from copy import deepcopy
import json
import argparse
import numpy as np
import mujoco as mj
from workbench.driver import Command
from .benchmark import SPEC, build
from .suite import seed_for, plan


def energy(w):
    # Recompute derived quantities on a detached data copy for this instant.
    snapshot = deepcopy(w.data)
    mj.mj_forward(w.model, snapshot)
    mj.mj_energyPos(w.model, snapshot)
    mj.mj_energyVel(w.model, snapshot)
    return snapshot.energy.copy(), float(snapshot.subtree_com[1, 2])


def audit(candidate, case, seed):
    scene, spawn, stages = plan(SPEC, case, seed)
    g = build(candidate, scene, seed)
    w = g.world
    noise = np.random.default_rng(seed + 7000000).uniform(-0.018, 0.018, len(w.axes))
    w.reset(w.neutral + noise, **spawn)
    for key, n, fields in stages:
        if key == "jump":
            break
        for _ in range(n):
            g.tick(Command(g.time, **fields))
    initial, com = energy(w)
    gravity = -float(w.model.opt.gravity[2])
    torque = w.bus.cfg["torque"]
    speed = w.bus.cfg["speed"]
    mechanical = float((torque * speed / 4).sum())
    launch = SPEC["control"]["launch_s"]
    work = mechanical * launch
    required = w.mass * gravity * SPEC["targets"]["launch"]["height"]
    prior = w.bus.report()["positive_J"]
    for step in range(round(launch / 0.02)):
        cmd = dict(fields, jump=step == 0)
        g.tick(Command(g.time, **cmd))
    actual = w.bus.report()["positive_J"] - prior
    end, _ = energy(w)
    m = SPEC["arena"]["pairs"]["rubber"]["wall0"]
    duration = SPEC["targets"]["brace"]["hold_s"]
    ratio = np.sqrt((1 - m * m) / 2) / m
    return dict(
        case=case,
        seed=seed,
        mass_kg=w.mass,
        com_m=com,
        gravity=gravity,
        initial_potential_J=float(initial[0]),
        kinetic_J=float(initial[1]),
        capacity_W=mechanical,
        max_positive_work_J=work,
        actual_positive_work_J=actual,
        energy_change_J=float(end.sum() - initial.sum()),
        target_potential_J=required,
        shortfall_J=required - float(initial.sum()) - work,
        best_case_com_m=(float(initial.sum()) + work) / (gravity * w.mass),
        corner_horizontal_per_vertical=float(ratio),
        corner_level_outgoing_change_m_s=float(gravity * ratio * duration),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    args = p.parse_args()
    items = []
    for key in ("obstacle_standing", "obstacle_running"):
        items.append(audit(args.name, key, seed_for("validation", key, 0)))
    print(json.dumps(items, indent=2))
