from .wave import evaluate, init
from .search import options, optimize, episodes
import numpy as np


def cost(job):
    p, commands = job
    return evaluate((dict(p, ramp=True), commands))


if __name__ == "__main__":
    args = options()
    bounds = dict(
        freq=(1.75, 3.55),
        lift=(0.006, 0.032),
        height=(0.069, 0.121),
        radius=(0.219, 0.264),
        gyro=(-0.16, 0.18),
        turn=(0.86, 1.38),
        gain=(0.90, 1.36),
        duty=(0.46, 0.73),
        filter=(0.20, 0.45),
        lead=(-0.075, 0.075),
        margin=(-0.045, 0.14),
        curve=(0.55, 2.8),
        feed=(-0.15, 0.35),
        blend=(0.0, 0.55),
    )
    optimize(
        args,
        bounds,
        [2.55, 0.014, 0.085, 0.236, 0.02, 1.1, 1.11, 0.57, 0.30, 0.0, 0.047, 1.0, 0.0, 0.18],
        cost,
        lambda r, n: episodes(r, args.kind, n),
        init,
    )
