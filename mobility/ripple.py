"""Identify a causal servo response and fit a periodic gait correction on training data."""

import json
import time
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from workbench.design import save
from workbench.driver import Command
from .plant import Plant, compile_backend
from .pilot import settings
from .search import options
from .check import sustained


def basis(g, mode):
    x, y, turn = g.velocity
    v = np.hypot(x, y)
    if mode == "pair":
        # Pair order is referenced to the most radial leg. Express
        # the error in that frame, retaining a marker for L1.
        u = np.asarray([x, y]) / max(0.01, v)
        near = getattr(g, "spare", 0)
        axial = g.radial[near] @ u
        lateral = g.tangent[near] @ u
        markers = np.zeros(5)
        markers[-near] = 1.0
        phase = np.arange(1, 7) * 2.0 * np.pi * g.phase
        shape = np.r_[
            1.0, axial, lateral * 4.0, axial * lateral * 4.0, 0.7 * markers, axial * 0.5 * markers
        ]
        gate = np.clip((v - 0.625) / 0.225, 0.0, 1.0) * max(0.0, 1.0 - abs(turn))
        return gate * np.outer(shape, np.r_[np.cos(phase), np.sin(phase)]).ravel()
    if mode == "curve":
        weight = min(v / 0.265, 1.0) * min(1.0, abs(turn)) * np.clip((0.405 - v) / 0.045, 0.0, 1.0)
        speed = np.clip((v - 0.29) / 0.085, -1.5, 1.5)
    else:
        weight = (
            np.clip((v - 0.365) / 0.07, 0.0, 1.0)
            * np.clip((0.605 - v) / 0.064, 0.0, 1.0)
            * max(0.0, 1.0 - abs(turn))
        )
        speed = np.clip((v - 0.49) / 0.079, -1.5, 1.5)
    phase = 2.0 * np.pi * g.phase
    bearing = np.arctan2(y, x)
    k = np.arange(1, 10)
    order = (2 * k + 2) % 5 - 2
    # Include the second spatial alias and weak non-symmetric terms
    # to account for the different material on the first leg.
    a = phase * k + order * bearing
    b = a - np.where(order > 0.0, 5.0, -5.0) * bearing
    c = phase * k
    features = np.concatenate(
        [
            np.cos(a),
            np.sin(a),
            speed * np.cos(a),
            speed * np.sin(a),
            0.46 * np.cos(b),
            0.46 * np.sin(b),
            0.27 * np.cos(c),
            0.27 * np.sin(c),
        ]
    )
    return weight * features


def correction(g, model):
    x = basis(g, model["mode"])
    index = int(g.velocity[2] < 0.0) if model["mode"] == "curve" else 0
    return np.clip(x @ model["coef"][index], -0.014, 0.014)


def init():
    global plant
    plant = Plant()


def collect(job):
    code, stream, noise_level, mode = job
    rng = np.random.default_rng(stream)
    prev = rng.uniform(-np.pi, np.pi)
    angle = rng.uniform(-np.pi, np.pi)
    speed = rng.uniform(0.17, 0.36) if mode == "curve" else rng.uniform(0.385, 0.562)
    if mode == "pair":
        speed = rng.choice([1.0, 1.0, 1.0, rng.uniform(0.77, 1.0)])
    yaw = rng.choice([-1.0, 1.0]) if mode == "curve" else 0.0
    duration = int(rng.integers(60, 79))
    warm = int(rng.integers(14, 48))
    initial = rng.choice([0.0, 0.0, 0.24, 0.34])
    first = rng.choice([-1.0, 0.0, 0.0, 1.0])
    move = tuple(np.array([np.cos(angle), np.sin(angle)]) * speed)
    entry = tuple(np.array([np.cos(prev), np.sin(prev)]) * initial)
    plant.reset(code, pose=plant.w.neutral + rng.uniform(-0.018, 0.018, 15))
    g = plant.driver.gait
    forward = g.target
    # The training rig identifies the mapping from tiny shoulder target
    # changes to gyro error. Both rollouts start from the initial spawn.
    signal = rng.choice([-1.0, 1.0], size=duration) * noise_level

    def action(v, omega, samples):
        q = forward(v, omega, samples)
        if i >= 0:
            q[::3] += signal[i]
        return q

    g.target = action
    values = []
    history = []
    for i in range(-warm, duration):
        plant.act(Command(0.02 * (i + warm), *((entry, first) if i < 0 else (move, yaw))))
        if i >= 0:
            trace = plant.summary[2:62].reshape(20, 3)
            values.append(np.column_stack((trace[:, 2] - yaw, plant.summary[63::3])))
            history.append(basis(g, mode))
    z = np.vstack(values)
    # Use four substep samples per action to identify phase and peak
    # error. Score on the full millisecond series.
    return np.array(history), signal, z[:, 0].reshape(-1, 20)[:, 4::5], z[:, 0], z[:, 1], int(yaw < 0.0)


def delays(x, n):
    return np.stack([np.roll(x, j, axis=0) for j in range(n)], axis=1)


def estimate(before, perturbed):
    n = 7
    samples = np.vstack([delays(r[1], n)[16:] for r in perturbed])
    response = np.vstack([(r[2] - b[2])[16:] for b, r in zip(before, perturbed)])
    h = np.linalg.lstsq(samples, response, rcond=1.0e-6)[0]
    fit = 1.0 - np.mean((samples @ h - response) ** 2) / np.mean(response**2)
    return h, fit


def gradient(before, kernel, side):
    blocks = []
    targets = []
    for row in before:
        if row[-1] != side:
            continue
        jac = np.einsum("ijk,jl->ilk", delays(row[0], len(kernel)), kernel)[16:]
        y = row[2][16:]
        w = np.sqrt(0.1 + np.minimum(abs(y) / 0.29, 1.6) ** 4)
        blocks.append((jac * w[:, :, None]).reshape(-1, jac.shape[2]))
        targets.append((w * y).ravel())
    x = np.vstack(blocks)
    y = np.concatenate(targets)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * len(y) * 12.0, -x.T @ y)


def costs(rows):
    scores = []
    success = 0
    for row in rows:
        yaw = abs(row[3][320:])
        good = (yaw <= 0.35) & (row[4][320:] == 0)
        success += int(sustained(good) >= 500)
        scores.append(
            yaw.mean()
            + 0.84 * yaw.max()
            + 0.45 * max(0.0, yaw.max() - 0.31)
            + 0.23 * (1.0 - good.mean())
            + 0.00023 * max(0.0, 610 - sustained(good))
        )
    return float(np.mean(scores) + 0.2 * np.quantile(scores, 0.91)), success


def train(args):
    mode, name = args.kind.split("/")
    base = settings(name)
    path = Path("runs/mobility/search") / args.name
    path.mkdir(parents=True, exist_ok=True)
    coef = np.zeros((2 if mode == "curve" else 1, 168 if mode == "pair" else 72))
    compile_backend()
    stagnation = 0
    with get_context("fork").Pool(args.workers, init) as pool:
        for i in range(args.generations):
            checkpoint = path / f"{i:03}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                coef = np.asarray(saved["coef"])
                stagnation = saved["stagnation"]
                continue
            start = time.monotonic()

            def policy(z):
                if mode == "pair":
                    return dict(base, paired_ripple=dict(mode=mode, coef=z.tolist()))
                return dict(base, ripple=dict(mode=mode, coef=z.tolist()))

            def batch(z, level):
                p = policy(z)
                return pool.map(
                    collect,
                    [(p, args.seed + args.trials * i + j, level, mode) for j in range(args.trials)],
                    2,
                )

            original = batch(coef, 0.0)
            rolled = batch(coef, 0.00125)
            h, fit = estimate(original, rolled)
            delta = np.stack([gradient(original, h, k) for k in range(len(coef))])
            opts = [0.0, 0.25, 0.55, 0.92, 1.5]
            results = [costs(original)] + [costs(batch(coef + k * delta, 0.0)) for k in opts[1:]]
            pick = int(np.argmin([r[0] for r in results]))
            coef += opts[pick] * delta
            stagnation = 0 if pick else stagnation + 1
            save(path / "best.json", policy(coef))
            data = dict(
                args=vars(args),
                coef=coef.tolist(),
                response=h.tolist(),
                fit=float(fit),
                results=results,
                stagnation=stagnation,
                seconds=time.monotonic() - start,
            )
            save(checkpoint, data)
            print(
                i,
                np.round(results, 4).T.tolist(),
                "choice",
                pick,
                "fit",
                round(fit, 3),
                "s",
                round(data["seconds"], 2),
                flush=True,
            )
            if stagnation >= args.patience:
                break


if __name__ == "__main__":
    train(options())
