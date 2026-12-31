"""Estimate stroke success from the sensed state at the driver press."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from .fit import learn
from .presets import save
from .pairing import setup
from .model import profile


def predict(x, y, seed, options):
    center, scale, models = learn(x, y, seed, 5)

    def weights(layer):
        return [np.round(t.detach().numpy().astype(float), 6).tolist() for t in layer.parameters()]

    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        options=options,
        nets=[[weights(l) for l in list(m)[::2]] for m in models],
    )


def check(ensemble, x, y, strikes, margin):
    z = np.clip((x - ensemble["center"]) / ensemble["scale"], -5.0, 5.0)
    preds = []
    for model in ensemble["nets"]:
        values = z
        for i, (w, b) in enumerate(model):
            values = values @ np.array(w).T + b
            if i + 1 < len(model):
                values = np.tanh(values)
        preds.append(1.0 / (1.0 + np.exp(-np.clip(values, -40, 40))))
    est = np.mean(preds, axis=0)
    est[:, 0] += margin
    idx = np.argmax(est, axis=1)
    pos = np.arange(len(y))
    print(
        "margin",
        margin,
        "n",
        len(y),
        "prior",
        int(y[:, 0].sum()),
        "predicted",
        int(y[pos, idx].sum()),
        "any",
        int(y.max(axis=1).sum()),
        "changed",
        int(sum(idx != 0)),
        "strikes",
        int(strikes[pos, 0].sum()),
        int(strikes[pos, idx].sum()),
    )


def train(parent, count, seed, first, inverted=False):
    path, _, options = setup(first, inverted)
    folder = Path("runs/powerdrive") / path / parent
    meta = json.loads((folder / "setup.json").read_text())
    assert meta["parent"] == profile(parent) and meta["options"] == options
    batches = []
    for start in range(0, count, 100):
        with np.load(folder / f"{start:06d}.npz") as f:
            batches.append((f["x"], f["y"], f["bad"]))
    x, y, strikes = map(np.concatenate, zip(*batches))
    # Colliding with the floor after the push is particularly costly.
    labels = 0.14 + 0.86 * y - 0.14 * strikes
    n = int(len(x) * 0.8)
    prior = predict(x[:n], labels[:n], seed, options)
    for margin in (0.0, 0.025, 0.08, 0.15):
        check(prior, x[n:], y[n:], strikes[n:], margin)
    return predict(x, labels, seed, options)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out")
    cli.add_argument("--parent", default="veer2")
    cli.add_argument("--count", type=int, default=2400)
    cli.add_argument("--seed", type=int, default=99523)
    cli.add_argument("--margin", type=float, default=0.025)
    cli.add_argument("--first", action="store_true")
    cli.add_argument("--inverted", action="store_true")
    args = cli.parse_args()
    args.first |= args.inverted
    _, section, _ = setup(args.first, args.inverted)
    torch.set_num_threads(1)
    p = profile(args.parent)
    t = monotonic()
    if args.first:
        p[section].update(hip_feed=0.0, knee_feed=0.0)
    p[section]["begin_options" if args.first else "push_options"] = dict(
        train(args.parent, args.count, args.seed, args.first, args.inverted), margin=args.margin
    )
    save(args.out, p)
    print("elapsed", monotonic() - t)
