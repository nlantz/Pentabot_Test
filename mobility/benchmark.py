"""Independent, substep physical scorecard. Controllers never receive scores or scenario data."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
import time
import numpy as np

from workbench.driver import Command, advance
from workbench.design import load, PERIOD
from workbench.evaluate import predict
from workbench.metrics import Meter, verdict, longest, interval
from workbench.play import Round
from .suite import CASES, G, WALL, CORNER, plan, seed_for
from .reproduce import ROOT

SPEC = load(ROOT / "robot.json")


@lru_cache
def baseline():
    from workbench.train import restore

    return restore(ROOT / "original", SPEC)[0]


def build(candidate, scene, seed):
    if candidate == "original":
        return Round(SPEC, baseline(), scene, seed)
    from .pilot import game

    return game(SPEC, candidate, scene, seed)


def fraction(mask):
    return float(np.mean(mask))


def drive_check(rows, dt):
    goal = SPEC["targets"]["drive"]
    steady = rows[round(0.5 / dt) :]
    speed = steady[0].requested
    turning = abs(steady[0].yaw_error - steady[0].spin) > 0.01
    idle = speed < 0.001 and not turning
    eps = min(goal["error"], max(G["mean_speed_absolute_floor"], G["mean_speed_relative"] * speed))
    if idle:
        eps = G["idle_speed"]
    mean = lambda key: float(np.mean([abs(getattr(r, key)) for r in steady]))
    error = abs(np.mean([r.forward for r in steady]) - speed)
    yaw = G["idle_yaw"] if idle else G["mean_abs_yaw_error"]
    lat = G["idle_speed"] if idle else G["mean_lateral"]
    onset = next(
        (
            r.t - rows[0].t
            for r in rows
            if (
                r.forward >= speed * 0.3
                if speed
                else abs(r.yaw_error) < 0.6 if turning else np.hypot(r.forward, r.lateral) < 0.07
            )
        ),
        99,
    )
    sustain = longest(rows, lambda r: r.floor and r.tracking and not r.bad)
    drift = np.hypot(steady[-1].x - steady[0].x, steady[-1].y - steady[0].y)
    passed = (
        len(sustain) * dt >= goal["duration"]
        and error <= eps
        and mean("lateral") <= lat
        and mean("yaw_error") <= yaw
        and mean("wobble") <= G["mean_wobble"]
        and mean("slip") <= G["mean_slip"]
        and max(r.tilt for r in steady) <= G["max_tilt_deg"]
        and onset <= (G["stop_s"] if idle else G["response_s"])
        and (not idle or drift <= G["idle_drift"])
    )
    return dict(
        passed=bool(passed),
        speed=speed,
        forward=float(np.mean([r.forward for r in steady])),
        error=float(error),
        lat=mean("lateral"),
        yaw=mean("yaw_error"),
        wobble=mean("wobble"),
        slip=mean("slip"),
        drift=float(drift),
        response=float(onset),
        sustain=len(sustain) * dt,
    )


def score(case, rows, parts, game, impulse, poses, depth):
    w = game.world
    dt = w.dt
    t = SPEC["targets"]
    launch = t["launch"]
    joint = np.array(poses)
    bus = w.bus.report()
    loads = impulse / max(1e-9, sum(impulse))
    clip = np.mean([r["torque_s"] for r in bus["joints"].values()]) / (len(rows) * dt)
    limit = fraction(np.min(np.abs(joint[:, :, None] - w.limits), axis=-1) < 0.02)
    smooth = float(np.sqrt(np.mean(np.diff(joint, n=2, axis=0) ** 2)))
    drag = sum(r.drag for r in rows) * dt
    result = dict(
        leg_load=loads.tolist(),
        torque_clip=float(clip),
        limit=limit,
        second_diff=smooth,
        joules=bus["electrical_J"],
        watts=bus["W_mean"],
        depth=depth,
        drag=drag,
        tilt=max(r.tilt for r in rows),
        slip=fraction([r.slip for r in rows]),
        wobble=fraction([r.wobble for r in rows]),
        abs_yaw=fraction([abs(r.yaw_error) for r in rows]),
        lateral=fraction([abs(r.lateral) for r in rows]),
        power_limit=bus["power_s"],
        peak_speed=bus["speed_rad_s_peak"],
    )
    safe = (
        depth <= G["max_depth_m"]
        and not any(r.roof for r in rows)
        and smooth <= G["max_joint_second_difference_rms_rad"]
        and limit <= G["max_joint_limit_fraction"]
        and clip <= G["max_torque_clip_fraction"]
        and bus["W_mean"] <= G["max_power_mean_W"]
    )
    stable = lambda r: r.stable and r.tracking
    recovery = longest(rows, stable)
    result["recovery"] = recovery[0].t if recovery else None
    ok = False
    if case not in G["maneuvers"]:
        checks = [
            drive_check(segment, dt)
            for key, segment in parts
            if key not in ("settle", "hold", "cancel", "jump")
        ]
        result["segments"] = checks
        ok = all(item["passed"] for item in checks) and drag <= t["drive"]["drag_s"]
        if case == "recovery":
            ok &= verdict(SPEC, "drive", rows, variant="recovery")["passed"]
        if case == "session":
            ok &= all(
                verdict(SPEC, "launch", segment).get("reason") == "controlled"
                for key, segment in parts
                if key == "jump"
            )
            ok &= any(f["skill"] == "brace" for f in game.frames)
        if case not in ("idle", "recovery", "turn", "inverted_turn"):
            ok &= sum(loads >= G["hold_min_leg_load_share"]) >= G["min_participating"]
    else:
        landing = longest(parts[-1][1], stable)
        landed = bool(len(landing) * dt >= launch["settle_s"] and stable(rows[-1]))
        keys = [f["skill"] for f in game.frames]
        flight = verdict(SPEC, "launch", rows)
        result.update(launch=flight, landed=landed)
        airborne = flight.get("air_s", 0) >= launch["air_s"]
        jumped = bool(
            airborne
            and flight.get("reason") == "controlled"
            and flight.get("com", 0) >= G["jump_min_com_rise_m"]
            and flight["takeoff_s"] <= G["jump_onset_s"]
        )
        if case.startswith("obstacle"):
            ok = flight["passed"]
        elif case in CORNER:
            wants = [
                "brace" if k == "release" else k
                for k, segment in parts
                if k in ("brace", "climb", "release")
            ]
            for key in wants:
                result[key] = verdict(SPEC, key, rows)
            ok = landed and all(result[k]["passed"] for k in wants)
            if case.startswith("jump_"):
                ok &= airborne
            if case == "release":
                ok &= drive_check(parts[-1][1], dt)["passed"]
        elif case in WALL:
            result["wall"] = verdict(SPEC, "wall", rows)
            if case in ("no_second", "early", "late"):
                ok = (
                    "wall" not in keys
                    and "brace" not in keys
                    and "climb" not in keys
                    and keys.count("launch") <= round(SPEC["control"]["launch_s"] / PERIOD)
                )
                ok &= "launch" in keys and "flight" in keys
            else:
                ok = airborne and result["wall"]["passed"] and landed
                if case == "wall_drive":
                    ok &= drive_check(parts[-1][1], dt)["passed"]
        elif case == "cancel":
            ok = (
                "launch" in keys
                and all(k == "drive" for k in keys[keys.index("launch") + 3 :])
                and landed
            )
        else:
            ok = jumped
            if case in ("running", "directional"):
                ok &= flight.get("progress", 0) >= G["directional_jump_progress_m"]
            if case == "running":
                ok &= (
                    np.mean([r.forward for r in parts[1][1][-100:]])
                    >= t["drive"]["speed"] - t["drive"]["error"]
                )
            if case in ("standing", "inverted_jump"):
                ok &= abs(flight.get("progress", 0)) <= G["in_place_jump_drift_m"]
            if case == "landing_drive":
                ok &= (
                    drive_check(parts[-1][1], dt)["passed"]
                    and flight.get("recovery_s", None) is not None
                    and flight["recovery_s"] <= G["landing_drive_latency_s"]
                )
    return dict(result, passed=bool(ok and safe), safe=bool(safe))


def trial(candidate, case, seed, replay=None):
    scene, spawn, stages = plan(SPEC, case, seed)
    game = build(candidate, scene, seed)
    w = game.world
    d = game.driver
    noise = G["initial_joint_rad"]
    pose = w.neutral + np.random.default_rng(seed + 7000000).uniform(-noise, noise, len(w.axes))
    w.reset(pose, **spawn)
    game.initial = w.data.qpos.tolist()
    meter = Meter(w)
    ids = {key: i for i, key in enumerate(w.tips)}
    impulse = np.zeros(len(ids))
    poses = []
    depth = 0.0

    def measure():
        nonlocal depth
        meter.sample()
        sample = meter.rows[-1]
        sample.y = float(w.data.qpos[1])
        sample.tilt = float(np.degrees(np.arccos(min(1.0, abs(w.data.xmat[1, 8])))))
        sample.spin = float(w.data.qvel[5])
        sample.wobble = float(np.hypot(*w.data.qvel[3:5]))
        for e in w.contacts:
            if e["phase"] == "end":
                continue
            depth = max(depth, e["depth"])
            if e["ids"][1] == "floor" and e["ids"][0] in ids:
                impulse[ids[e["ids"][0]]] += e["impulse"]

    # Attach an observer around the unmodified live tick. It cannot write controls.
    step = w.step

    def observe(action, sample=None):
        assert sample is None
        return step(action, sample=measure)

    w.step = observe
    request = d.request

    def read(cmd, sensors):
        obs = request(cmd, sensors)
        meter.start(cmd, d)
        return obs

    d.request = read
    parts = []
    for key, n, fields in stages:
        start = len(meter.rows)
        for i in range(n):
            params = dict(fields)
            if i:
                params.update(jump=False, cancel=False)
            game.tick(Command(game.time, **params))
            poses.append(w.data.qpos[7 : 7 + len(w.axes)].copy())
        parts.append((key, meter.rows[start:]))
    result = score(case, meter.rows, parts, game, impulse, poses, depth)
    if replay:
        record = game.record()
        record["benchmark"] = dict(case=case, seed=seed, result=result)
        Path(replay).write_text(json.dumps(record, default=lambda x: x.item()))
    return result


def execute(job):
    candidate, case, seed, folder = job
    start = time.monotonic()
    path = folder / f"{case}-{seed}.json"
    if not path.exists():
        try:
            data = trial(candidate, case, seed)
        except FloatingPointError as error:
            data = dict(passed=False, error=str(error))
        data.update(case=case, seed=seed, seconds=time.monotonic() - start, candidate=candidate)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, default=lambda x: x.item(), allow_nan=False))
        tmp.replace(path)
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("--split", choices=G["trials"], default="validation")
    p.add_argument("--count", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = p.parse_args()
    count = args.count or G["trials"][args.split]
    folder = Path("runs/mobility") / args.candidate / args.split
    folder.mkdir(parents=True, exist_ok=True)
    if args.split == "final":
        assert Path("mobility/selection.txt").read_text().strip() == args.candidate
        assert count == G["trials"]["final"] and args.cases == CASES
    jobs = [
        (args.candidate, k, seed_for(args.split, k, i), folder)
        for i in range(count)
        for k in args.cases
    ]
    if args.candidate == "original":
        baseline()
    with get_context("fork").Pool(args.workers) as pool:
        totals = Counter()
        seen = Counter()
        for row in pool.imap_unordered(execute, jobs):
            k = row["case"]
            seen[k] += 1
            totals[k] += int(row["passed"])
            print(k, seen[k], totals[k], round(row["seconds"], 2), flush=True)
        print(
            "Passed",
            sum(totals[k] >= count * G["success_min"] for k in args.cases),
            "of",
            len(args.cases),
        )


if __name__ == "__main__":
    main()
