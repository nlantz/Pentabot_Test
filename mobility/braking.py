"""Choose a braking motion at the instant a loaded leg receives a jump command."""

import argparse
from pathlib import Path
from multiprocessing import get_context
import time
import numpy as np
from workbench.driver import Command
from workbench.design import save
from .plant import compile_backend, Plant
from .pilot import settings
from .sequence import intervals


def features(d):
    g = d.gait
    imu = np.asarray(d.samples["imu"]["value"])
    q, dq = np.asarray(d.samples["encoders"]["value"]).reshape(2, 5, 3)
    feet = np.asarray(d.samples["switches"]["value"])
    sign = 1 if imu[2] < 0 else -1
    flip = np.array([1.0, sign, sign])
    angles = (g.phase + 0.4 * np.arange(5)) % 1.0
    start = np.argmin(angles)
    # Express the input in the frame of the next leg in the moving
    # phase pattern. Keep a separate flag for the low-friction tip.
    axis = g.radial[start]
    local = np.stack((axis, axis[::-1] * [-1, 1]))
    joint = np.column_stack(
        (
            q * flip,
            dq * flip / 6.0,
            (d.reference.reshape(5, 3) - q) * flip * 9.0,
            feet,
            np.arange(5) == 0,
        )
    )
    state = np.r_[
        local @ g.velocity[:2],
        g.velocity[2],
        local @ imu[:2],
        local @ imu[3:5],
        imu[5],
        angles[start],
        g.bias,
    ]
    return np.r_[state, np.roll(joint, -start, axis=0).ravel()]


def select(d):
    net = d.params["strategy"]
    x = features(d)
    if "ensemble" in net:
        from .posture import infer

        return int(np.argmax(infer(x[None, :], net)))
    x = np.clip((x - net["center"]) / net["scale"], -4.0, 4.0)
    for w, b in net["weights"][:-1]:
        x = np.tanh(np.asarray(w) @ x + b)
    w, b = net["weights"][-1]
    return int(np.argmax(np.asarray(w) @ x + b))


def execute(d, age, sign):
    if d.method == 1:
        from .table import transfer

        return transfer(d, age, sign)
    if d.method == 2:
        from .coast import stop_jump

        return stop_jump(d, age, sign)
    if d.method == 3:
        from .gather import push

        return push(d, age, sign)
    from .planting import plant_feet

    return plant_feet(d, age, sign)


def combine(base, network):
    return dict(
        base,
        strategy=network,
        table=settings("table1"),
        gather=settings("gather1"),
        coast=settings("coast1"),
    )


def init(name):
    global plant, policies
    plant = Plant()
    base = settings(name)
    policies = [
        base,
        dict(base, table=settings("table1")),
        dict(base, coast=settings("coast1")),
        dict(base, gather=settings("gather1")),
    ]


def sample(seed):
    rng = np.random.default_rng(seed)
    from scipy.spatial.transform import Rotation

    tilt = rng.uniform(-0.024, 0.024, 2)
    ori = Rotation.from_euler("ZYX", [rng.uniform(-np.pi, np.pi), *tilt]).as_quat()[[3, 0, 1, 2]]
    pose = plant.w.neutral + rng.uniform(-0.018, 0.018, 15)
    clearance = rng.uniform(0.002, 0.009)
    cmds = []
    for j in range(2):
        speed = rng.uniform(0.135, 0.38) if rng.random() < 0.74 else 0.0
        yaw = (
            0.0
            if speed and rng.random() < 0.52
            else rng.choice([-1.0, 1.0]) * rng.choice([1.0, 1.0, rng.uniform(0.25, 1.0)])
        )
        a = rng.uniform(-np.pi, np.pi)
        u = tuple(speed * np.array([np.cos(a), np.sin(a)]))
        for _ in range(int(rng.integers(12, 26) if j == 0 else rng.integers(29, 84))):
            cmds.append(Command(len(cmds) * 0.02, u, yaw))
    outcomes = []
    for i, policy in enumerate(policies):
        plant.reset(policy, pose=pose.copy(), orientation=ori, clearance=clearance)
        for cmd in cmds:
            plant.act(cmd)
        if i == 0:
            plant.driver.samples = {
                k: plant.w.sensors.inspect()[k] for k in ("imu", "switches", "encoders")
            }
            x = features(plant.driver)
        trace = [plant.summary[62:].reshape(-1, 3).copy()]
        lowest = 0.16
        for j in range(28):
            plant.act(Command((len(cmds) + j) * 0.02, jump=j == 0))
            lowest = min(lowest, plant.w.data.qpos[2])
            trace.append(plant.summary[62:].reshape(-1, 3).copy())
        z = np.vstack(trace)[19:]
        flight = next(((a, b) for a, b in intervals(z[:, 1] > 0) if a > 0 and z[a, 2] > 0), None)
        if flight:
            a, b = flight
            rise = z[a:b, 0].max() - z[a - 1, 0]
            valid = (
                b - a >= 60
                and rise > 0.0001
                and a <= 340
                and plant.summary[1] < 0.0055
                and lowest > 0.051
            )
            outcomes.append(
                float(valid) * (1.0 + 0.18 * np.clip(rise / 0.013, 0.0, 1.0) + 0.19 * (rise >= 0.01))
            )
        else:
            outcomes.append(0.0)
    return x, outcomes


def learn(path, name, probes, values):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(45)
    n = len(values)
    # Hold out the same training subset for every data-size comparison.
    test = min(512, n // 5)
    center = probes[test:].mean(axis=0)
    scale = probes[test:].std(axis=0).clip(0.008)
    x = torch.tensor(np.clip((probes - center) / scale, -4.0, 4.0), dtype=torch.float32)
    y = torch.tensor(values, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 72), nn.Tanh(), nn.Linear(72, 40), nn.Tanh(), nn.Linear(40, 4)
    )
    train = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = np.inf

    def rate(data):
        return np.round((data > 0).mean(axis=0), 3)

    print(
        n, "methods", rate(values[:test]), "best possible", rate(values[:test].max(axis=1)), flush=True
    )
    for j in range(64):
        for idx in (torch.randperm(n - test) + test).split(128):
            loss = nn.functional.mse_loss(net(x[idx]), y[idx])
            train.zero_grad()
            loss.backward()
            train.step()
        with torch.no_grad():
            est = net(x[:test])
            score = nn.functional.mse_loss(est, y[:test]).item()
            selected = values[np.arange(test), est.argmax(dim=1).numpy()]
            if score < best - 1.0e-4:
                best = score
                last = j
                weights = [
                    (v.weight.tolist(), v.bias.tolist()) for v in net if isinstance(v, nn.Linear)
                ]
                save(
                    path / "best.json",
                    combine(
                        settings(name),
                        dict(weights=weights, center=center.tolist(), scale=scale.tolist()),
                    ),
                )
                print("epoch", j, "mse", round(score, 4), "rate", rate(selected), flush=True)
            elif j - last >= 9:
                break


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("base")
    cli.add_argument("name")
    cli.add_argument("--batches", type=int, default=96)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    path = Path("runs/mobility/choices") / args.name
    path.mkdir(parents=True, exist_ok=True)
    compile_backend()
    with get_context("fork").Pool(args.workers, init, (args.base,)) as pool:
        for i in range(args.batches):
            file = path / f"{i:03}.npz"
            if file.exists():
                assert str(np.load(file)["base"]) == args.base
                continue
            t = time.monotonic()
            batch = pool.map(sample, range(1812000 + 64 * i, 1812064 + 64 * i), 1)
            x, y = map(np.array, zip(*batch))
            tmp = path / "next.npz"
            dt = time.monotonic() - t
            np.savez_compressed(tmp, x=x, y=y, seconds=dt, base=args.base)
            tmp.replace(file)
            print(
                i,
                np.round((y > 0).mean(axis=0), 2),
                round((y.max(axis=1) > 0).mean(), 2),
                round(dt, 1),
                flush=True,
            )
    data = [np.load(path / f"{i:03}.npz") for i in range(args.batches)]
    learn(path, args.base, np.vstack([d["x"] for d in data]), np.vstack([d["y"] for d in data]))


if __name__ == "__main__":
    main()
