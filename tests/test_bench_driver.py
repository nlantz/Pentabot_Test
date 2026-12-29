import numpy as np
import pytest
from workbench.design import load
from workbench.world import World
from workbench.driver import Command, Controller
from workbench.devices import Device, mapping


@pytest.mark.parametrize("name", ["Xbox", "PlayStation", "Generic", "Keyboard"])
def test_virtual_pad(name):
    pad = Device(name)
    p = pad.profile
    a = p["buttons"]["jump"]
    pad.button(a, True)
    pad.button(a, False)
    pad.axis(p["axes"]["forward"], -0.7)
    pad.axis(p["axes"]["left"], -0.7)
    first = pad.read(0.0)
    assert first.jump and first.move[0] == pytest.approx(first.move[1])
    assert 0 < first.move[0] < 0.71
    assert not pad.read(0.02).jump
    pad.button(a, True)
    assert pad.read(0.04).jump
    pad.button(a, True)
    assert not pad.read(0.06).jump
    pad.clear()
    assert pad.read(0.08) == Command(0.08)
    pad.profile["buttons"]["jump"] = 99
    pad.button(99, True)
    assert pad.read(0.1).jump


def test_flight_and_attack():
    w = World(load("examples/workbench/mixed.json"))
    d = Controller(w, w.spec["skills"])
    d.request(Command(0.0, move=(0.3, 0.4), jump=True, attack=True, aim=(1, 0)), w.sensors)
    assert d.striking and d.active == "launch"
    a = d.apply({"attack": np.ones(len(w.axes)), "launch": np.zeros(len(w.axes))})
    assert (a[:3] > 0).all() and not a[3:].any()
    d.request(Command(0.02, jump=True), w.sensors)
    assert "early" in d.reason
    d.request(Command(0.26), w.sensors)
    assert d.active == "flight"
    assert np.linalg.norm(d.apply({})) > 0
    d.request(Command(0.28, jump=True), w.sensors)
    assert "support" in d.reason
    d.request(Command(0.3, cancel=True), w.sensors)
    assert not d.striking and d.active == "drive"


@pytest.mark.parametrize("x", [2.09, 2.10])
def test_identical_live_approach(x):
    from workbench.driver import advance

    paths = []
    for mode in ["none", "wall", "brace"]:
        s = load()
        s["control"]["launch_s"] = 0.06
        w = World(s)
        w.reset(xy=(x, 2.10), clearance=0.09)
        w.data.qvel[:3] = [1.0, 1.0, 0.8]
        d = Controller(w, s["skills"])
        poses = []
        wall = landed = False
        for i in range(25):
            cmd = Command(
                i * 0.02,
                move=(0.8, 0.6),
                jump=i == 1 or (i == 5 and mode == "wall"),
                brace=5 <= i < 10 and mode == "brace",
            )
            d.request(cmd, w.sensors)
            advance(w, d, {})
            poses.append(w.data.qpos.copy())
            wall |= any(e["roles"][1] == "wall" for e in w.events)
            landed |= any(e["roles"][1] == "floor" for e in w.events)
            if i == 5:
                assert d.active == ("flight" if mode == "none" else mode)
                if mode == "none":
                    assert not w.bus.applied.any()
        assert wall and landed and w.data.time == pytest.approx(0.5)
        paths.append(poses[:5])
    np.testing.assert_allclose(paths[0], paths[1])
    np.testing.assert_allclose(paths[0], paths[2])
