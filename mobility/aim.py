"""Choose a minimum takeoff stroke over randomized stick magnitudes and bearings."""

from multiprocessing import get_context
import argparse
import numpy as np
from time import monotonic
from pathlib import Path
from workbench.driver import Command
from .plant import Plant, compile_backend
from .pilot import settings
from .sequence import intervals
from scipy.spatial.transform import Rotation
from workbench.design import save


def init():
    global plant, base
    plant = Plant()
    base = settings("drive7")


def probe(job):
    seed, inverted, gain = job
    rng = np.random.default_rng(seed)
    a = rng.uniform(-np.pi, np.pi)
    u = np.array([np.cos(a), np.sin(a)])
    speed = rng.uniform(0.10, 0.55)
    pose = plant.w.neutral + rng.uniform(-0.018, 0.018, 15)
    rotation = Rotation.from_euler(
        "ZYX",
        [
            rng.uniform(-np.pi, np.pi),
            rng.uniform(-0.025, 0.025),
            np.pi * inverted + rng.uniform(-0.025, 0.025),
        ],
    )
    plant.reset(
        dict(base, bearing_gain=gain),
        pose=pose,
        orientation=rotation.as_quat()[[3, 0, 1, 2]],
        clearance=rng.uniform(0.002, 0.009),
    )
    n = int(rng.integers(15, 39))
    data = plant.w.data
    trace = []
    for i in range(-n, 20):
        if i == 0:
            start = data.qpos[:2].copy()
            axis = data.xmat[1].reshape(3, 3)[:2, :2] @ u
        plant.act(Command((i + n) * 0.02, tuple(speed * u) if 0 <= i < 16 else (0.0, 0.0), jump=i == 0))
        if i >= -1:
            trace.append((plant.summary[62:].reshape(20, 3).copy(), data.qpos[:2].copy()))
    z = np.vstack([r[0] for r in trace])[19:]
    for a, b in intervals(z[:, 1] > 0):
        if a == 0 or z[a, 2] <= 0:
            continue
        travel = (trace[(b - 1) // 20][1] - start) @ axis
        rise = z[a:b, 0].max() - z[a - 1, 0]
        good = (
            travel >= 0.008 and rise >= 0.01 and b - a >= 60 and a <= 340 and plant.summary[1] <= 0.006
        )
        return [float(good), travel * 1000, rise * 1000, b - a]
    return [0.0, 0.0, 0.0, 0.0]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    start = monotonic()
    compile_backend()
    folder = Path("runs/mobility/aim")
    folder.mkdir(parents=True, exist_ok=True)
    with get_context("fork").Pool(args.workers, init) as pool:
        for gain in [0.0, 0.85, 0.9, 0.95, 1.0]:
            for inv in (False, True):
                rows = pool.map(probe, [(1801000 + i, inv, gain) for i in range(240)], 4)
                save(folder / f"{inv}-{gain}.json", np.asarray(rows).tolist())
                print(
                    gain,
                    inv,
                    np.round(np.mean(rows, axis=0), 4),
                    round(monotonic() - start, 1),
                    flush=True,
                )
