"""Re-drive actual key timings on both controllers and plot motion in world coordinates."""

import argparse
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from .benchmark import SPEC, build
from .evidence import read
from .selection import verify
from workbench.design import PERIOD
from workbench.driver import Command


ROOT = Path(__file__).parent
REPLAYS = ROOT / "replays"


def run(name, scale, source):
    if name == "straight":
        from .walking_pilot import experiment

        game = experiment(source["scene"])
        game.reset(source["seed"])
    else:
        game = build(name, source["scene"], source["seed"])
    np.testing.assert_allclose(source["initial"], game.initial)
    assert np.allclose(game.initial[:7], [0, 0, game.initial[2], 1, 0, 0, 0])
    movement = []
    velocity = []
    contacts = []
    for frame in source["frames"]:
        fields = frame["cmd"].copy()
        assert not fields["yaw"]
        move = np.array(fields["move"]) * scale
        fields["move"] = tuple(move)
        movement.append(move)
        game.tick(Command(**fields))
        w = game.world
        velocity.append(w.data.xmat[1].reshape(3, 3)[:2, :2].T @ w.data.qvel[:2])
        contacts.append(any("wall" in e["roles"] and e["phase"] != "end" for e in w.events))
    record = game.record()
    if scale == 1:
        old = read(REPLAYS / f"{name}-human.json.gz")
        assert len(record["frames"]) == len(old["frames"])
        for new, saved in zip(record["frames"], old["frames"]):
            for field in ("qpos", "velocity", "action"):
                np.testing.assert_allclose(new[field], saved[field], atol=1e-7, rtol=0)
    elif name != "original":
        path = REPLAYS / f"{name}-human-key2.json.gz"
        if not path.exists():
            record["candidate"] = name
            path.write_bytes(gzip.compress(json.dumps(record, separators=(",", ":")).encode(), mtime=0))
        else:
            old = read(path)
            assert len(old["frames"]) == len(record["frames"])
            for new, saved in zip(record["frames"], old["frames"]):
                assert json.loads(json.dumps(new["cmd"])) == saved["cmd"]
                for field in ("qpos", "action", "velocity"):
                    np.testing.assert_allclose(new[field], saved[field], atol=1e-7, rtol=0)
    state = np.array([game.initial] + [f["qpos"] for f in record["frames"]])
    axes = Rotation.from_quat(state[:, [4, 5, 6, 3]]).as_matrix()
    yaw = np.degrees(np.unwrap(np.arctan2(axes[:, 1, 0], axes[:, 0, 0])))
    target = np.cumsum(np.vstack([np.zeros(2), movement]), axis=0) * PERIOD
    v = np.array(movement) / scale
    active = np.linalg.norm(v, axis=1) > 0
    forward = np.sum(v * np.array(velocity), axis=1)[active]
    side = np.sum(v[:, ::-1] * [-1, 1] * np.array(velocity), axis=1)[active]
    print(
        f"| {name} | {scale:.2f} | {forward.mean():.3f} | {np.mean(abs(side)):.3f} | {np.max(abs(yaw)):.2f} | {yaw[-1]:+.2f} | {sum(contacts)} |",
        flush=True,
    )
    return target, state[:, :2], yaw, np.flatnonzero(contacts) + 1


def plot(data, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    colors = ["#a44f1d", "#006a73"]
    ink = "#162e44"
    labels = ["Original", name.capitalize()]
    fig, panels = plt.subplots(2, 2, figsize=(11, 8), height_ratios=[2.5, 1], layout="constrained")
    arena = SPEC["arena"]
    w, h = arena["width"] / 2, arena["depth"] / 2
    for j, scale in enumerate(data):
        path, rot = panels[:, j]
        target = data[scale][0][0]
        path.add_patch(Rectangle((-w, -h), 2 * w, 2 * h, fc="#f3f7f8", ec="#a6b4be", zorder=0))
        path.set_aspect("equal")
        path.plot(*target.T, color="#586475", linewidth=1.6, ls="--", label="Request without walls")
        path.set_title(
            f"Key {2+j}     /     {scale:.2f} m/s", loc="left", fontweight="bold", color=ink, pad=12
        )
        path.set_xlabel("World X (m)")
        path.set_ylabel("World Y (m)")
        path.set_xlim((-1.5, 1.2) if j == 0 else (-3.8, 2.7))
        path.set_ylim((-0.85, 1.15) if j == 0 else (-2.65, 2.65))
        rot.axhline(0, color="#586475", linestyle="--", lw=1)
        rot.set_xlabel("Time (s)")
        rot.set_ylabel("Heading (degrees)")
        rot.set_xlim(0, (len(target) - 1) * PERIOD)
        for k, (_, xy, angle, hits) in enumerate(data[scale]):
            color = colors[k]
            path.plot(*xy.T, color=color, label=labels[k], lw=1.8)
            path.scatter(*xy[-1], color=color, marker="s", edgecolor="white", s=54, zorder=5)
            if hits.size:
                path.scatter(*xy[hits].T, color="#a5284c", s=10, zorder=4, label="Wall contact")
            rot.plot(np.arange(len(angle)) * PERIOD, angle, color=color, lw=1.5)
        path.scatter(0, 0, color=ink, edgecolor="white", s=46, zorder=6)
        path.legend(loc="upper right", fontsize=8, framealpha=0.92)
        for ax in (path, rot):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#a6b4be")
            ax.grid(color="#d5dfe3", alpha=0.5, linewidth=0.7)
            ax.tick_params(colors=ink)
    fig.suptitle(
        "Same six movement inputs, two keyboard speeds", fontsize=18, color=ink, fontweight="bold"
    )
    fig.savefig(ROOT / "route.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--straight", action="store_true", help="Record or verify the optional key 2 pilot"
    )
    args = parser.parse_args()
    start = monotonic()
    name = verify()
    source = read(REPLAYS / "driving-input.json.gz")
    if args.straight:
        run("straight", 0.30, source)
        return
    print(
        """# Re-driving the keyboard input

All four simulations start at the original recording's initial state.
Key 3 reproduces the actual commands and is checked against both saved
trajectories. Key 2 is a new experiment with the same key timings and
directions at 30% speed. No turns were requested. No resets or corrections
between the six moves. The mean speeds use all moving inputs including
acceleration. Contact counts 20 ms ticks with any wall contact.

| Controller | Request m/s | Forward m/s | Absolute lateral m/s | Peak heading error ° | Ending heading ° | Wall ticks |
|---|---:|---:|---:|---:|---:|---:|"""
    )
    data = {scale: [run(model, scale, source) for model in ("original", name)] for scale in (0.30, 1.0)}
    plot(data, name)
    print(
        f"""
![Paths in the arena and heading over time](route.png)

The top panels use different scales. The dot marks the common start
and squares mark end positions. Dashes integrate the desired motion
with a fixed heading and no wall constraint. The 1 m/s input leaves
the arena on paper. This is a driver comparison with a physical wall,
not a test of autonomous path following. Heading comes from the projected
body axis, sampled at 50 Hz. The [recorded input table](HUMAN.md)
also measures angular speed directly from the gyro.

View the slower run with
`./drive-spider --replay mobility/replays/{name}-human-key2.json.gz`.
Regenerate with `python -m mobility.route` using Matplotlib.
Elapsed time was {monotonic()-start:.1f} seconds."""
    )


if __name__ == "__main__":
    main()
