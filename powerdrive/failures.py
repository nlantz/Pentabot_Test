"""Relate missed ground departures to the previous walk and sensor state."""

from multiprocessing import get_context
import argparse
import numpy as np
from .launch_screen import measure
from .plant import backend
from .model import profile


def job(args):
    pressed = []

    def read(d):
        q, dq = np.array(d.samples["encoders"]["value"]).reshape(2, 5, 3)
        pitch = q[:, 1]
        joint = pitch + q[:, 2]
        height = 0.15 * (np.sin(pitch) + np.sin(joint))
        speed = 0.15 * (dq[:, 1] * np.cos(pitch) + (dq[:, 1] + dq[:, 2]) * np.cos(joint))
        pressed.append(
            [
                d.gait.phase,
                d.motion,
                np.mean(height),
                np.mean(speed),
                np.std(speed),
                np.linalg.norm(d.samples["imu"]["value"][3:5]),
                sum(d.samples["switches"]["value"]),
            ]
        )

    stats = measure(*args, read)
    return np.r_[stats, pressed[0]]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--count", type=int, default=360)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    p = profile(args.name)
    backend()
    with get_context("fork").Pool(args.workers) as pool:
        for k in ("wall", "inverted_wall", "walking_jump", "arc_jump"):
            r = np.array(pool.map(job, [(p, k, i + 70500) for i in range(args.count)], 1))
            bad = r[:, 1] == 0
            edges = np.arange(0, 101, 5)
            print(k, int(sum(bad)), len(r), "onset", np.histogram(r[bad, 12], edges)[0], flush=True)
            print("miss vs hit", np.round([r[bad, 15:].mean(axis=0), r[~bad, 15:].mean(axis=0)], 3))
            print(
                "phase bins",
                np.histogram(r[bad, 15], np.arange(0, 1.05, 0.1))[0],
                np.histogram(r[:, 15], np.arange(0, 1.05, 0.1))[0],
                flush=True,
            )


if __name__ == "__main__":
    main()
