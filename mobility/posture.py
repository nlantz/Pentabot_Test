"""Predict braking outcomes using measured leg position, motion and load proxies."""

import argparse
import time
from pathlib import Path
import numpy as np
from workbench.design import save
from .pilot import settings


def expand(x):
    """Tip reach and velocity in the phase-leading leg frame, from the encoders."""
    j = x[:, 10:].reshape(-1, 5, 11)
    a, h, k, da, dh, dk, ea, eh, ek, contact, material = j.transpose(2, 0, 1)
    angle = a + np.arange(5) * 2.0 * np.pi / 5.0
    r = 0.15 * (np.cos(h) + np.cos(h + k))
    z = 0.15 * (np.sin(h) + np.sin(h + k))
    dz = 6.0 * (r * dh + 0.15 * np.cos(h + k) * dk)
    dr = -6.0 * (z * dh + 0.15 * np.sin(h + k) * dk)
    gap = z + r * (np.cos(angle) * x[:, 3, None] + np.sin(angle) * x[:, 4, None])
    gap -= gap.max(axis=1, keepdims=True)
    # Approximate load and unloading, using position lag and velocity damping.
    lag = r * (eh - 0.65 * 54.0 / 35.0 * dh) + 0.15 * np.cos(h + k) * (ek - 0.65 * 54.0 / 35.0 * dk)
    slip = dr + np.cos(angle) * x[:, 0, None] + np.sin(angle) * x[:, 1, None]
    cross = (
        r * (da * 6.0 + x[:, 2, None]) - np.sin(angle) * x[:, 0, None] + np.cos(angle) * x[:, 1, None]
    )
    legs = np.stack([gap, dz, lag, slip, cross], axis=-1)
    pressure = legs * contact[:, :, None]
    return np.column_stack(
        (
            x,
            np.linalg.norm(x[:, :2], axis=1),
            abs(x[:, 2]),
            contact.sum(axis=1),
            legs.reshape(len(x), -1),
            pressure.sum(axis=1),
            legs.min(axis=1),
            legs.max(axis=1),
        )
    )


def infer(x, net):
    x = np.clip((expand(x) - net["center"]) / net["scale"], -4.0, 4.0)
    scores = []
    for model in net["ensemble"]:
        h = x
        for w, b in model[:-1]:
            h = np.tanh(h @ np.asarray(w).T + b)
        w, b = model[-1]
        scores.append(h @ np.asarray(w).T + b)
    return np.mean(scores, axis=0)


def fit(x, y, test, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 80), nn.Tanh(), nn.Linear(80, 40), nn.Tanh(), nn.Linear(40, 4)
    )
    train = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = np.inf
    for i in range(90):
        for idx in (torch.randperm(len(x) - test) + test).split(128):
            features = x[idx]
            loss = nn.functional.mse_loss(net(features + 0.05 * torch.randn_like(features)), y[idx])
            train.zero_grad()
            loss.backward()
            train.step()
        with torch.no_grad():
            out = net(x[:test])
            score = nn.functional.mse_loss(out, y[:test]).item()
            if score < best - 1.0e-4:
                last = i
                best = score
                weights = [
                    (m.weight.tolist(), m.bias.tolist()) for m in net if isinstance(m, nn.Linear)
                ]
            elif i - last >= 10:
                break
    print(seed, "epoch", last, "loss", round(best, 5), flush=True)
    return weights


def main():
    import torch

    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("sets", nargs="+")
    args = cli.parse_args()
    start = time.monotonic()
    sets = []
    for key in args.sets:
        path = Path("runs/mobility/choices") / key
        rows = [np.load(f) for f in sorted(path.glob("[0-9][0-9][0-9].npz"))]
        sets.append((np.vstack([r["x"] for r in rows]), np.vstack([r["y"] for r in rows])))
    # Identical randomized driver seeds across data sets. Keep the same
    # first 512 drivers out of every source for early stopping.
    test = 512
    x, y = [np.vstack([sets[0][i][:test]] + [s[i][test:] for s in sets]) for i in [0, 1]]
    probes = expand(x)
    center = probes[test:].mean(axis=0)
    scale = probes[test:].std(axis=0).clip(0.002)
    samples = torch.tensor(np.clip((probes - center) / scale, -4.0, 4.0), dtype=torch.float32)
    values = torch.tensor(y, dtype=torch.float32)
    models = [fit(samples, values, test, seed) for seed in (83, 129, 511)]
    strategy = dict(center=center.tolist(), scale=scale.tolist(), ensemble=models)
    est = infer(x[:test], strategy)
    selected = y[np.arange(test), est.argmax(axis=1)]
    print(
        len(y),
        "mse",
        np.mean((est - y[:test]) ** 2),
        "success",
        (selected > 0).mean(),
        "10mm",
        (selected > 1.19).mean(),
        "seconds",
        time.monotonic() - start,
    )
    save(
        Path("mobility/controllers") / (args.name + ".json"),
        dict(settings(args.sets[0]), strategy=strategy),
    )


if __name__ == "__main__":
    main()
