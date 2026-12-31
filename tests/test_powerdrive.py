import numpy as np
import pytest
from powerdrive.model import game, profile, robot, physical
from powerdrive.plant import Plant
from powerdrive.scenarios import CASES, STOCK, SPEED, schedule, seed_for
from workbench.driver import Command
from powerdrive.window import DEFAULT


def test_frozen_goals_and_disjoint_population():
    assert len(set(CASES)) == len(CASES) == 78
    assert SPEED == 2
    p = profile("pulse")
    s = robot(p)
    assert s["robot"] == STOCK["robot"] and s["arena"] == STOCK["arena"]
    assert STOCK["targets"]["drive"]["speed"] == 1
    assert s["targets"]["drive"]["speed"] == 2
    assert s["sensing"] == STOCK["sensing"]
    ranges = sorted(
        (seed_for(split, k, 0), seed_for(split, k, n - 1))
        for k in CASES
        for split, n in [("validation", 16), ("train", 100000), ("final", 100)]
    )
    assert all(a[1] < b[0] for a, b in zip(ranges, ranges[1:]))
    for k, expected in [
        ("run", 2.0),
        ("sprint", 2.0),
        ("meter", 1.0),
        ("walk0", 0.30),
        ("inverted", 0.30),
    ]:
        c = Command(0, **schedule(s, k, 100)[2][1][-1])
        assert np.linalg.norm(physical(c, 2).move) == pytest.approx(expected)


@pytest.mark.parametrize("name", ["stock", "pulse", "burst0", "selectjump", DEFAULT])
def test_training_matches_live(name):
    p = profile(name)
    sim = Plant(p, "empty")
    sim.reset(p, seed=42)
    g = game(p)
    energy = 0.0
    for i in range(46):
        cmd = Command(0.02 * i, (0.135, 0.05), jump=i in (16, 25))
        sim.act(cmd)
        g.tick(cmd)
        energy += sim.trace[:, 0].sum() * 0.001
        np.testing.assert_allclose(sim.w.data.qpos, g.world.data.qpos, rtol=0, atol=1e-10)
        np.testing.assert_allclose(sim.w.sensors.vector(), g.world.sensors.vector(), atol=1e-7)
        assert sim.d.active == g.driver.active
        assert sim.trace[-1, 7] == pytest.approx(g.world.clearance())
        assert sim.trace[-1, 18] == 0 or sim.trace[-1, 1] > 0
    assert g.world.bus.report()["electrical_J"] == pytest.approx(energy)
    assert g.world.bus.report()["W_peak"] <= p["watts"] + 1e-8


def test_single_press_cannot_push_or_hold():
    p = profile("pulse")
    s = Plant(p, "empty")
    s.reset(p, xy=(2.158, 0))
    active = set()
    for i in range(60):
        s.act(Command(i * 0.02, (0.145, 0), jump=i == 17))
        active.add(s.d.active)
        assert set(s.d.samples) == {"encoders", "switches", "imu"}
    assert active == {"drive", "launch", "flight"}
    assert s.d.active == "drive"


def test_powered_keyboard_and_hud(tmp_path):
    import os
    import sys
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from PySide6.QtTest import QTest
from powerdrive.window import DEFAULT, QApplication, PoweredWindow, Qt, game, profile
app=QApplication([])
v=PoweredWindow(game(profile(DEFAULT)),Path(sys.argv[1])/"powered.json")
v.timer.stop()
v.renderer.stop()
v.reader.disconnect()
v.reader.poll=lambda:False
v.show()
app.processEvents()
w=v.windowHandle()
assert not v.game.driver.high
QTest.keyClick(w, Qt.Key_H)
assert v.game.driver.high
assert not v.game.frames
QTest.keyPress(w,Qt.Key_W)
for k,speed in [(None,.30),(Qt.Key_4,2.),(Qt.Key_3,1.),(Qt.Key_1,.12),(Qt.Key_Plus,.17)]:
    if k: QTest.keyClick(w,k)
    v.next_step=0
    v.tick()
    assert tuple(v.game.frames[-1]["cmd"]["move"])==(speed/2.,0.)
    v.last_draw=0
    v.draw()
    assert f"Requested {speed:.2f} m/s" in v.hud.text()
QTest.keyRelease(w,Qt.Key_W)
for key,expected in [(Qt.Key_A,(0,1)),(Qt.Key_S,(-1,0)),(Qt.Key_D,(0,-1))]:
    QTest.keyPress(w,key)
    v.next_step=0
    v.tick()
    assert tuple(v.game.frames[-1]["cmd"]["move"])==tuple(.085*x for x in expected)
    QTest.keyRelease(w,key)
QTest.keyClick(w,Qt.Key_2)
for _ in range(25):
    v.next_step=0
    v.tick()
QTest.keyPress(w,Qt.Key_J)
v.next_step=0
v.tick()
assert v.game.frames[-1]["cmd"]["jump"]
assert v.game.driver.active=="launch"
v.next_step=0
v.tick()
assert not v.game.frames[-1]["cmd"]["jump"]
QTest.keyRelease(w,Qt.Key_J)
v.close()
""",
            str(tmp_path),
        ],
        timeout=60,
        check=True,
        env=dict(os.environ, MUJOCO_GL="egl", QT_QPA_PLATFORM="offscreen"),
    )


@pytest.mark.parametrize("inverted", [False, True])
def test_jump_height_is_driver_selected(inverted):
    p = profile(DEFAULT)
    peaks = []
    for high in (False, True):
        sim = Plant(p, "empty")
        sim.reset(p, orientation=(0, 1, 0, 0) if inverted else (1, 0, 0, 0))
        sim.d.set_height(high)
        peak = 0
        for i in range(85):
            sim.act(Command(i * 0.02, jump=i == 22))
            if i == 23:
                sim.d.set_height(not high)
            assert sim.d.active not in ("wall", "brace", "climb")
            if i < 22:
                assert sim.d.active == "drive"
            peak = max(peak, sim.trace[:, 7].max())
        peaks.append(peak)
        assert sim.d.active == "drive"
    assert 0.25 < peaks[0] < 0.55
    assert 1.0 < peaks[1] < 1.22


def test_live_second_press_and_coast():
    from powerdrive.plant import episode

    p = profile(DEFAULT)

    def run(key):
        presses = 0
        push = False
        for stage, c, s in episode(p, key, 5000):
            presses += int(c.jump)
            if s.d.active == "wall":
                assert presses == 2
                push = True
            assert s.d.active not in ("brace", "climb")
        return push

    assert not run("no_second")
    assert run("wall")


@pytest.mark.parametrize("name", sorted({"glide", "slide", DEFAULT}))
def test_full_speed_to_jump_and_recovery_in_both_plants(name):
    p = profile(name)
    sim = Plant(p, "empty")
    sim.reset(p, seed=42)
    g = game(p)
    energy = 0.0
    for i in range(105):
        move = (0.0, 0.0) if i < 20 or i >= 78 else (0.8, 0.6) if i < 66 else (0.24, 0.18)
        cmd = Command(0.02 * i, move, jump=i == 50)
        sim.act(cmd)
        g.tick(cmd)
        energy += sim.trace[:, 0].sum() * 0.001
        assert sim.d.active == g.driver.active
        np.testing.assert_allclose(sim.w.data.qpos, g.world.data.qpos, atol=1e-9, rtol=0)
        np.testing.assert_allclose(sim.w.data.qvel, g.world.data.qvel, atol=1e-8, rtol=0)
    assert g.world.bus.report()["electrical_J"] == pytest.approx(energy)
    assert g.world.bus.report()["W_peak"] <= p["watts"] + 1e-8
    assert any(f["skill"] == "launch" for f in g.frames)
    assert all(f["skill"] not in ("wall", "brace", "climb") for f in g.frames)
    assert sim.d.active == "drive"


def test_cancel_also_clears_fast_input_for_one_tick():
    p = profile(DEFAULT)
    s = Plant(p, "empty")
    s.reset(p)
    for i in range(29):
        s.act(Command(i * 0.02, (1.0, 0.0) if i > 13 else (0.0, 0.0)))
    assert s.d.racing
    s.act(Command(0.58, (1.0, 0.0), jump=True, cancel=True))
    assert s.d.active == "drive" and not s.d.racing
    assert not any(s.d.input.move)
    s.act(Command(0.60, (1.0, 0.0)))
    assert s.d.racing


@pytest.mark.parametrize("name,inverted", [("poised", False), ("under", True)])
def test_stroke_selector_matches_live_and_waits_for_second_edge(name, inverted):
    p = profile(name)
    sim = Plant(p, "empty")
    g = game(p, inverted=inverted)
    pose = g.world.data.qpos.copy()
    sim.reset(p, seed=42, xy=pose[:2], orientation=pose[3:7])
    for i in range(68):
        cmd = Command(0.02 * i, (0.15, 0) if i >= 20 else (0, 0), jump=i in (40, 50))
        sim.act(cmd)
        g.tick(cmd)
        np.testing.assert_allclose(sim.w.data.qpos, g.world.data.qpos, atol=1e-9, rtol=0)
        assert sim.d.active == g.driver.active
        if i == 40:
            assert sim.d.active == "launch" and "begin_options" in sim.d.j
        if i < 50:
            assert sim.d.active != "wall"
    assert any(f["skill"] == "wall" for f in g.frames)
