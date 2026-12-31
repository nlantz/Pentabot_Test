"""Reproduce a selected two-press wall jump from the live pilot's standard start."""

from pathlib import Path
import gzip
import json
import numpy as np

from mobility.evidence import read
from powerdrive.freeze import check
from powerdrive.model import game, profile
from workbench.driver import Command
from workbench.metrics import Meter, verdict

REPLAY = Path(__file__).with_name("wall-recovery.json.gz")


def inputs():
    # Predefined driver commands only. No wall, position or timing feedback.
    yield 24, 0.0, False
    yield 329, 0.30, False
    yield 26, 0.0, False
    yield 16, 0.50, True
    yield 12, 0.50, True
    yield 46, 0.0, False
    # Preset 3 and W after landing trigger the inverted stride transition.
    yield 26, 1.0, False
    yield 16, 0.0, False


def run():
    g = game(profile(check()))
    w = g.world
    meter = Meter(w)
    request, step = g.driver.request, w.step

    def observe(cmd, sensors):
        result = request(cmd, sensors)
        meter.start(cmd, g.driver)
        return result

    def measure(action, sample=None):
        assert sample is None
        return step(action, sample=meter.sample)

    g.driver.request, w.step = observe, measure
    poses = []
    for count, speed, press in inputs():
        for i in range(count):
            cmd = Command(g.time, (speed / 2, 0.0), jump=press and i == 0)
            g.tick(cmd)
            # Last point tracks the physical top of the 50 mm radius body.
            top = w.data.xpos[1] + 0.05 * w.data.xmat[1].reshape(3, 3)[:, 2]
            poses.append(
                (
                    np.vstack((w.data.xpos[1:12], w.data.site_xpos[:5], top)),
                    cmd.jump,
                    g.driver.active,
                )
            )
    rows = meter.rows
    wall = verdict(w.spec, "wall", rows)
    launch = verdict(w.spec, "launch", rows)
    loaded = [r.low for r in rows if r.push and r.walls and not r.floor]
    result = dict(wall=wall, launch=launch, contact_clearance=min(loaded, default=0.0))
    record = g.record()
    edges = [i for i, (_, pressed, _) in enumerate(poses) if pressed]
    frames = record["frames"][edges[0] :]
    stride = [i for i, f in enumerate(frames) if f["cmd"]["move"][0] == 0.5]
    knees = np.degrees([f["qpos"][9::3] for f in frames])
    assert np.all(knees[stride[0] - 1] > 80) and np.all(knees[-5:] < -95)
    result.update(
        drive_start=stride[0], drive_end=stride[-1] + 1, knee_deg=knees.mean(axis=1).tolist()
    )
    record["showcase"] = result
    return record, (poses, edges, result)


def validate(data):
    poses, edges, r = data
    assert r["wall"]["passed"] and r["launch"]["reason"] == "controlled"
    assert r["launch"]["clearance"] >= 0.5 and r["contact_clearance"] >= 0.5
    assert len(edges) == 2 and not any(skill == "wall" for _, _, skill in poses[: edges[1]])
    assert poses[edges[0] - 1][0][-1, 2] - poses[edges[0] - 1][0][0, 2] > 0.049
    assert all(p[-1, 2] - p[0, 2] < -0.049 and skill == "drive" for p, _, skill in poses[-15:])
    # Confirm that all five knees have lifted clear and the tips are planted.
    for p, _, _ in poses[-5:]:
        assert np.all(p[2:11:2, 2] > 0.14) and np.all(p[11:16, 2] < 0.01)


def trajectory():
    expected = read(REPLAY)
    record, data = run()
    validate(data)
    assert record["showcase"] == expected["showcase"]
    for fresh, saved in zip(record["frames"], expected["frames"], strict=True):
        assert fresh["skill"] == saved["skill"]
        np.testing.assert_allclose(fresh["qpos"], saved["qpos"], rtol=0, atol=1e-8)
    # Only trim the approach in the animation. The downloadable replay retains it all.
    poses, edges, result = data
    start = edges[0] - 10
    return poses[start:], [i - start for i in edges], result


if __name__ == "__main__":
    record, data = run()
    validate(data)
    print({k: v for k, v in record["showcase"].items() if k != "knee_deg"})
    raw = json.dumps(record, separators=(",", ":"), default=lambda x: x.item()).encode()
    REPLAY.write_bytes(gzip.compress(raw, mtime=0))
