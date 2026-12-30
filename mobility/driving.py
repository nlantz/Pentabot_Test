"""Random multi-command route probes. These do not grade or replace benchmark trials."""

import argparse, json
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from workbench.design import save
from workbench.driver import Command
from .plant import Plant, compile_backend
from .pilot import settings


def init():
    global plant
    plant = Plant()


def drive(job):
    name, i = job
    r = np.random.default_rng(1748000 + i)
    inv = i % 4 == 3
    motion = r.uniform(-np.pi, np.pi)
    heading = r.uniform(-np.pi, np.pi)
    pose = Rotation.from_euler(
        "ZYX", [heading, r.uniform(-0.024, 0.024), np.pi * inv + r.uniform(-0.024, 0.024)]
    )
    plant.reset(
        settings(name),
        pose=plant.w.neutral + r.uniform(-0.018, 0.018, 15),
        xy=r.uniform(-0.22, 0.22, 2),
        orientation=pose.as_quat()[[3, 0, 1, 2]],
        clearance=r.uniform(0.002, 0.009),
    )
    t = 0
    out = []
    # Paired out-and-back legs with varying turns and imperfect reversals.
    for j in range(10):
        if j % 2 == 0:
            motion += r.uniform(0.45, 2.6)
            speed = r.choice([1.0, 1.0, 0.3, r.uniform(0.47, 1.0)])
            duration = int(r.integers(21, 65))
        angle = motion if not j % 2 else motion + np.pi + r.uniform(-0.47, 0.47)
        yaw = 0.0 if i % 2 == 0 or r.random() < 0.52 else r.uniform(-1.0, 1.0)
        u = np.array([np.cos(angle), np.sin(angle)])
        latency = int(r.integers(-6, 7))
        commands = [(int(r.integers(0, 23)) if j else 28, 0.0, 0.0), (duration + latency, speed, yaw)]
        if j == 9:
            commands.append((35, 0.0, 0.0))
        for n, request, spin in commands:
            for k in range(n):
                plant.act(Command(0.02 * t, tuple(request * u), spin))
                t += 1
                v = plant.summary[2:62].reshape(-1, 3)
                w = plant.w.data
                out.append(
                    (
                        request,
                        spin,
                        (v[:, :2] @ u).mean(),
                        abs(v[:, :2] @ (-u[1], u[0])).mean(),
                        (v[:, 2] - spin).mean(),
                        abs(v[:, 2] - spin).mean(),
                        np.linalg.norm(v[:, :2], axis=1).mean(),
                        abs(w.xmat[1, 8]),
                        float(plant.walls.any()),
                        k,
                    )
                )
    z = np.array(out)
    moving = z[:, 0] > 0.01
    steady = moving & (z[:, 9] >= 16)
    stopped = (~moving) & (z[:, 9] >= 13)
    angle = np.degrees(np.cumsum(z[:, 4]) * 0.02)
    return dict(
        index=i,
        inverted=inv,
        turns=bool(i % 2),
        bias=float(angle[-1]),
        drift=float(abs(angle[-1])),
        peak=float(abs(angle).max()),
        rms=float(np.sqrt(np.mean(angle**2))),
        error=float(np.mean(abs(z[steady, 0] - z[steady, 2]))),
        lateral=float(z[steady, 3].mean()),
        yaw=float(np.degrees(z[moving, 5].mean())),
        residual=float(z[stopped, 6].mean()),
        watts=float(plant.summary[0] / (0.02 * t)),
        tilt=float(np.degrees(np.arccos(np.clip(z[:, 7].min(), 0, 1)))),
        walls=int(z[:, 8].sum()),
        ticks=t,
    )


def run():
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--count", type=int, default=36)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    path = Path("runs/mobility/routes")
    path.mkdir(parents=True, exist_ok=True)
    compile_backend()
    with get_context("fork").Pool(args.workers, init) as pool:
        fields = [
            "drift",
            "peak",
            "rms",
            "error",
            "lateral",
            "yaw",
            "residual",
            "watts",
            "tilt",
            "walls",
        ]
        print("name n", *fields, flush=True)
        for name in args.names:
            file = path / f"{name}.json"
            history = json.loads(file.read_text()) if file.exists() else []
            for item in pool.imap(drive, [(name, j) for j in range(len(history), args.count)], 1):
                history.append(item)
                save(file, history)
            print(
                name,
                args.count,
                *[round(np.mean([s[key] for s in history[: args.count]]), 4) for key in fields],
                flush=True,
            )


if __name__ == "__main__":
    run()
