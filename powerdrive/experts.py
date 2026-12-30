"""Learn which takeoff curve fits the current leg state at a running jump."""

from copy import deepcopy
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import numpy as np
from .model import profile
from .plant import backend
from .learn import screen
from .combine import selected


def features(d):
    phase = d.gait.phase * 2 * np.pi
    u = d.bearing
    g = d.gait
    angle = np.arctan2(u[1], u[0])
    q, dq = np.array(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    sw = np.array(d.samples["switches"]["value"])
    imu = np.array(d.samples["imu"]["value"])
    spare = int(getattr(g, "spare", np.argmax(abs(g.radial @ u))))
    # Express five limbs in cyclic order relative to the run stroke.
    axis = (np.arange(5) + spare) % 5
    leg = np.column_stack((q, dq * 0.04, sw, g.radial @ u, g.tangent @ u))
    clocks = np.array([phase, 2 * phase, angle, 5 * angle, 10 * angle])
    return np.r_[np.cos(clocks), np.sin(clocks), imu, leg[axis].ravel()]


def choose(d, experts):
    x = np.clip((features(d) - experts["center"]) / experts["scale"], -5.0, 5.0)
    logits = 0
    for model in experts["nets"]:
        out = x
        for i, (weight, bias) in enumerate(model):
            out = np.array(weight) @ out + bias
            if i + 1 < len(model):
                out = np.tanh(out)
        logits += out
    return experts["curves"][np.argmax(logits)]


def curves(n, seed):
    rng = np.random.default_rng(seed)
    group = [selected(f"running1/g{i:04}")["running"] for i in (35, 15, 20, 25, 30, 40)]
    limits = json.loads(Path("powerdrive/recipes/running.json").read_text())["ranges"]
    while len(group) < n:
        x = deepcopy(group[int(rng.integers(6))])
        strength = rng.uniform(0.38, 1.45)
        for k, (_, sigma, a, b) in limits.items():
            x[k] = float(np.clip(x[k] + rng.normal() * sigma * strength, a, b))
        group.append(x)
    return group[:n]


def job(args):
    p, key, i = args
    observations = []
    out = screen(p, key, i, lambda d: observations.append(features(d)))
    return observations[0], out


def collect(args):
    folder = Path("runs/powerdrive/experts") / args.name
    folder.mkdir(exist_ok=True, parents=True)
    p = profile(args.parent)
    recipe = folder / "curves.json"
    if not recipe.exists():
        config = dict(parent=p, curves=curves(args.size, args.seed))
        recipe.write_text(json.dumps(config, indent=2))
    else:
        config = json.loads(recipe.read_text())
        assert config["parent"] == p and len(config["curves"]) == args.size
    backend()
    start = monotonic()
    with get_context("fork").Pool(args.workers) as pool:
        for k in range(args.count):
            path = folder / f"{k:06}.npz"
            if path.is_file():
                continue
            key = ["running", "run_landing"][k % 2]
            group = pool.map(
                job, [(dict(p, running=c), key, 45000 + k // 2) for c in config["curves"]], 1
            )
            x, y = map(np.array, zip(*group))
            np.testing.assert_allclose(x, x[:1].repeat(len(x), axis=0))
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, x=x[0], y=y)
            tmp.replace(path)
            if k % 40 == 39:
                scores = read(folder)[1][:, :, 1]
                print(
                    k + 1,
                    round(monotonic() - start),
                    round(scores.mean(axis=0).max(), 3),
                    round(scores.max(axis=1).mean(), 3),
                    flush=True,
                )


def read(folder):
    pairs = []
    for f in sorted(folder.glob("??????.npz")):
        with np.load(f) as d:
            pairs.append((d["x"], d["y"]))
    return tuple(map(np.array, zip(*pairs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--parent", default="liftoff")
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=4309)
    parser.add_argument("--workers", type=int, default=3)
    collect(parser.parse_args())
