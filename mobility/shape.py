"""Generate bounded open-loop servo increments from two consecutive decisions."""

import numpy as np


def increments(d, action):
    p = d.params["smooth"]
    weights = np.tile([p["yaw"], p["pitch"], p["knee"]], 5)
    # Each ramp is zero mean about the original increment. Limit its
    # amplitude before applying it so the integral cannot slip.
    times = np.linspace(-1.0, 1.0, 20)[:, None]
    scale = (
        np.clip((np.linalg.norm(d.move) - p["threshold"]) / 0.19, 0.0, 1.0)
        if d.active == "drive"
        else 0.0
    )
    diff = action - getattr(d, "last_increment", action)
    room = np.minimum(abs(action), 1.0 - abs(action))
    delta = np.clip(weights * diff * scale, -room, room)
    d.last_increment = action.copy()
    return (action + times * delta) / 20.0


def probe(q):
    from .pilot import settings
    from .check import measure

    name, scale, index = q
    code = dict(settings(name), smooth=dict(yaw=scale, pitch=scale, knee=scale, threshold=0.36))
    return measure((code, "run", index))["segments"][0]


if __name__ == "__main__":
    import argparse
    from multiprocessing import get_context
    from .check import init
    from .plant import compile_backend

    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="+")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--count", type=int, default=36)
    args = cli.parse_args()
    compile_backend()
    with get_context("fork").Pool(args.workers, init) as pool:
        for name in args.names:
            for scale in [0.0, 0.25, 0.5, 0.75, 1.0]:
                data = pool.map(probe, [(name, scale, 1930 + i) for i in range(args.count)], 1)
                print(
                    name,
                    scale,
                    np.round(
                        [
                            np.mean([d[k] for d in data])
                            for k in ("mean", "side", "spin", "peak", "air", "sustain")
                        ],
                        4,
                    ),
                    flush=True,
                )
