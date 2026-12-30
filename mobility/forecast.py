"""Offline observability experiment. No predictor is connected to the robot."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.stats import rankdata

from . import benchmark
from .selection import verify

SEED = 9400000
N = 512
TRAIN = 384
HISTORY = 4
HORIZONS = (0, 1, 2)
TARGET = benchmark.SPEC["targets"]["drive"]["yaw"]


def observe(job):
    name, inverted, index = job
    seed = SEED + inverted * 10000 + index
    path = Path("runs/mobility/forecast") / name / f"{seed}.npz"
    if path.exists():
        with np.load(path) as values:
            return dict(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    build, score = benchmark.build, benchmark.score
    inputs = []
    result = {}

    def listen(*args):
        game = build(*args)
        driver = game.driver
        request = driver.request

        def capture(cmd, sensors):
            # Only past/internal controller signals and the current allowed sample.
            phase = driver.gait.phase * (2 * np.pi)
            samples = sensors.inspect()
            inputs.append(
                [
                    *cmd.move,
                    np.cos(phase),
                    np.sin(phase),
                    *samples["switches"]["value"],
                    *samples["imu"]["value"],
                    *samples["encoders"]["value"],
                ]
            )
            return request(cmd, sensors)

        driver.request = capture
        return game

    def outcomes(case, rows, parts, game, impulse, poses, depth):
        actual = score(case, rows, parts, game, impulse, poses, depth)
        assert len(rows) == len(inputs) * 20
        # Preserve every physical sample, including tiny intermittent losses.
        gap = np.array([not r.floor for r in rows]).reshape(-1, 20)
        yaw = np.array([abs(r.yaw_error) > TARGET for r in rows]).reshape(-1, 20)
        # Fixed 500 ms startup exclusion as in the steady driving measurements.
        first = len(parts[0][1]) // 20 + 25
        x = np.array(inputs)
        times = np.arange(first, len(inputs) - max(HORIZONS))
        y = np.stack([gap.any(1), yaw.any(1)], axis=1)
        result.update(
            x=x[times[:, None] - np.arange(HISTORY)],
            y=y[times[:, None] + HORIZONS],
            previous_gap=gap[times - 1].any(1),
            previous_end=gap[times - 1, -1],
            previous_yaw=yaw[times - 1].any(1),
        )
        return actual

    try:
        benchmark.build = listen
        benchmark.score = outcomes
        benchmark.trial(name, "inverted_run" if inverted else "run", seed)
    finally:
        benchmark.build, benchmark.score = build, score
    result["seconds"] = monotonic() - started
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **result)
    path.with_suffix(".tmp").replace(path)
    return result


def predict(x, y, n):
    import torch
    from torch import nn

    torch.manual_seed(28481)
    torch.set_num_threads(1)
    X = torch.tensor(x.reshape(len(y), -1), dtype=torch.float32)
    X = (X - X[:n].mean(0)) / X[:n].std(0).clamp_min(0.001)
    Y = torch.tensor(y.reshape(len(y), -1), dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(X.shape[1], 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, Y.shape[1])
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(20):
        for idx in torch.randperm(n).split(256):
            optimizer.zero_grad()
            loss(model(X[idx]), Y[idx]).backward()
            optimizer.step()
    with torch.no_grad():
        return model(X[n:]).sigmoid().numpy().reshape(y[n:].shape)


def study(name, orientation, runs):
    n = sum(len(r["y"]) for r in runs[:TRAIN])
    concat = lambda key: np.concatenate([r[key] for r in runs])
    x, y = concat("x"), concat("y")
    switches = x[n:, 0, 4:9].any(1)
    gap = concat("previous_gap")[n:]
    end = concat("previous_end")[n:]
    yaw = concat("previous_yaw")[n:]
    missed = np.abs(x[n:, 0, 14]) <= TARGET
    print(
        f"""## {name} · {orientation}

Across {len(gap):,} test decisions, {gap.sum():,} preceding intervals
had at least one unsupported millisecond. A tip was still latched for
{(gap & switches).sum():,} of those. At {end.sum():,} decision boundaries
the last millisecond lacked support, including {(end & switches).sum():,}
with a latched tip. Of {yaw.sum():,} preceding intervals with a yaw
violation, {(missed & yaw).sum():,} ended with a gyro reading inside the bound.

| Inputs | Gap AUC now / +20 / +40 ms | Gap skill % | Yaw AUC now / +20 / +40 ms | Yaw skill % |
|---|---|---|---|---|""",
        flush=True,
    )
    for label, channels in [
        ("request and phase", x[:, 0, :4]),
        ("plus tip switches", x[:, 0, :9]),
        ("plus IMU", x[:, 0, :15]),
        ("plus encoders", x[:, 0]),
        ("all four samples", x),
    ]:
        pred = predict(channels, y, n)
        truth = y[n:]
        ref = y[:n].mean(axis=0)
        skill = 1 - ((pred - truth) ** 2).mean(0) / ((ref - truth) ** 2).mean(0)
        cols = [label]
        for k in range(2):
            values = []
            for h in range(len(HORIZONS)):
                ok = truth[:, h, k]
                count = ok.sum()
                auc = (rankdata(pred[:, h, k])[ok].sum() - count * (count + 1) / 2) / (
                    count * (len(ok) - count)
                )
                values.append(f"{auc:.3f}")
            cols.extend([" / ".join(values), " / ".join(f"{s:.1f}" for s in 100 * skill[:, k])])
        print("| " + " | ".join(cols) + " |", flush=True)
    print()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    name = verify()
    print(
        """# Can the controller see a loss of support coming?

Offline prediction only. The driver holds a random body-relative 1 m/s
request. Each outcome covers a full 20 ms interval, starting now, 20 ms
or 40 ms later. A single millisecond without floor contact or with yaw
error above 0.35 rad/s counts for the respective outcome. We keep the
original robot and sample times. The tip switches latch any loaded tip
during the preceding control interval. They cannot report duration.

Use independent simulation seeds 9400000–9400511 and 9410000–9410511.
The first 384 drives of each orientation train a separate fixed network
for each input set. Test on the last 128 complete drives. Discard the
first half second of motion and the last two decisions from prediction.
All models use the same two hidden widths of 96 and 64, SiLU, AdamW at
0.002, batch size 256, 20 epochs and seed 28481. Normalize from training
only. Four samples include the current decision and the preceding three.

AUC measures event ranking, with random ranking at 0.5. Skill is percent
reduction in mean squared probability error over using the training event
frequency. Negative skill means the constant prediction was better.
Samples within a drive are correlated. A useful forecast does not show
whether there is enough actuator authority to correct the event.
""",
        flush=True,
    )
    seconds = 0.0
    with get_context("fork").Pool(args.workers) as pool:
        groups = []
        for inv in range(2):
            runs = pool.map(observe, [(name, inv, i) for i in range(N)], 1)
            groups.append(runs)
            seconds += sum(float(r["seconds"]) for r in runs)
    start = monotonic()
    for label, runs in zip(("upright", "inverted"), groups):
        study(name, label, runs)
    print(
        f"Live simulations consumed {seconds:.0f} worker seconds. Fitting and scoring took {monotonic()-start:.1f} seconds."
    )


if __name__ == "__main__":
    main()
