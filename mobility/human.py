"""Paired re-drive of recorded human commands. No pose playback or state resets."""

import argparse
import json
from pathlib import Path
import numpy as np
from workbench.driver import Command
from workbench.design import save
from .benchmark import build


def measure(name, record):
    g = build(name, record["scene"], record["seed"])
    if not np.allclose(g.initial, record["initial"]):
        raise ValueError("incompatible start")
    signed = []
    tilt = []
    support = []
    drift = []
    start = 0
    heading = []
    xy = []
    wall = []
    for index, frame in enumerate(record["frames"]):
        cmd = Command(**frame["cmd"])
        g.tick(cmd)
        w = g.world
        wall.append(any("wall" in e["roles"] and e["phase"] != "end" for e in w.events))
        data = w.data
        R = data.xmat[1].reshape(3, 3)
        heading.append(float(np.arctan2(R[1, 0], R[0, 0])))
        local = R[:2, :2].T @ data.qvel[:2]
        tilt.append(np.degrees(np.arccos(min(1, abs(R[2, 2])))))
        xy.append(data.qpos[:2].copy())
        v = np.array(cmd.move)
        speed = np.linalg.norm(v)
        if not speed:
            drift.append(np.linalg.norm(local))
            continue
        unit = v / speed
        lateral = abs(local @ (-unit[1], unit[0]))
        signed.append([local @ unit, lateral, abs(data.qvel[5] - cmd.yaw), abs(local @ unit - speed)])
        support.append(w.sensors.inspect()["switches"]["value"])
    avg = np.mean(signed, axis=0)
    path = np.array(xy)
    bus = w.bus.report()
    segments = []
    h = np.unwrap(heading)
    for i in range(1, len(h) + 1):
        if i == len(h) or record["frames"][i]["cmd"]["move"] != record["frames"][start]["cmd"]["move"]:
            cmd = record["frames"][start]["cmd"]
            if i - start >= 15 and any(cmd["move"]):
                segments.append(
                    dict(
                        move=cmd["move"],
                        ticks=i - start,
                        wall_ticks=sum(wall[start:i]),
                        start_xy=path[start].tolist(),
                        end_xy=path[i - 1].tolist(),
                        delta_deg=np.degrees(h[i - 1] - h[start]),
                        xy=(path[i - 1] - path[start]).tolist(),
                    )
                )
            start = i
    return dict(
        name=name,
        ticks=len(heading),
        wall_ticks=sum(wall),
        net_rotation=float(np.degrees(h[-1]-h[0])),
        speed=avg[0],
        lateral=avg[1],
        yaw_deg_s=np.degrees(avg[2]),
        mean_abs_error=avg[3],
        tilt_max=max(tilt),
        idle_speed=np.mean(drift),
        leg_contact=np.mean(support, axis=0).tolist(),
        watts=bus["W_mean"],
        torque_clip_s=bus["torque_s"],
        limit_power_s=bus["power_s"],
        segments=segments,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--trace", default="runs/round-1798580871910163413.json")
    args = cli.parse_args()
    record = json.loads(Path(args.trace).read_text())
    Path("runs/mobility/human").mkdir(exist_ok=True, parents=True)
    for name in args.names:
        data = measure(name, record)
        save(Path("runs/mobility/human") / (name + ".json"), data)
        print(name, {k: round(x, 4) for k, x in data.items() if isinstance(x, float)}, flush=True)
