"""Fit a bank of state-conditioned preferences using paired physical trials."""

import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from .experts import read
from .scenarios import ROOT


def fit(x, y, seed, epochs=100):
    torch.manual_seed(seed)
    nn = torch.nn
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64), nn.Tanh(), nn.Linear(64, 40), nn.Tanh(), nn.Linear(40, y.shape[1])
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    state = torch.tensor(x, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    for epoch in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            out = model(state[batch])
            loss = nn.functional.binary_cross_entropy_with_logits(out, labels[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def learn(x, y, seed, count):
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(0.01)
    state = ((x - center) / scale).clip(-5.0, 5.0)
    nets = [fit(state, y, seed + i, 48 + 16 * i) for i in range(count)]
    return center, scale, nets


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("out")
    cli.add_argument("--size", type=int, default=512)
    cli.add_argument("--seed", type=int, default=2971)
    args = cli.parse_args()
    torch.set_num_threads(1)
    t = monotonic()
    folder = Path("runs/powerdrive/experts") / args.name
    cfg = json.loads((folder / "curves.json").read_text())
    x, y = read(folder)
    assert len(x) >= args.size
    x, y = x[: args.size], y[: args.size]
    labels = 0.88 * y[:, :, 1] + 0.12 * np.clip(y[:, :, 0] / 13.0, 0.0, 1.0)
    n = len(x) * 4 // 5
    center, scale, nets = learn(x[:n], labels[:n], args.seed, 4)
    test = torch.tensor(((x[n:] - center) / scale).clip(-5.0, 5.0), dtype=torch.float32)
    with torch.no_grad():
        preds = sum(model(test) for model in nets).numpy().argmax(axis=1)
    val = y[n:, :, 1]
    default = y[:n, :, 1].mean(axis=0).argmax()
    print(
        "train-only split",
        len(val),
        "fixed, predicted, any available",
        val[:, default].sum(),
        val[np.arange(len(val)), preds].sum(),
        val.max(axis=1).sum(),
    )
    center, scale, nets = learn(x, labels, args.seed, 4)

    def export(layer):
        return [np.round(t.detach().numpy().astype(float), 6).tolist() for t in layer.parameters()]

    config = cfg["parent"]
    config["experts"] = dict(
        center=center.tolist(),
        scale=scale.tolist(),
        curves=cfg["curves"],
        nets=[[export(layer) for layer in list(net)[::2]] for net in nets],
    )
    path = ROOT / "profiles" / (args.out + ".json")
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Please choose a new export name")
    path.write_text(json.dumps(config, separators=(",", ":")) + "\n")
    print("seconds", round(monotonic() - t, 2))


if __name__ == "__main__":
    main()
