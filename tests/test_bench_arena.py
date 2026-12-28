from workbench.design import load, resolve
from workbench.world import World
import pytest
import numpy as np


@pytest.mark.parametrize("scene", ["vertical", "horizontal", "shell"])
def test_weapon(scene):
    w = World(load(), scene)
    w.reset(xy=(0.86, 0))
    w.step()
    assert any(e["received"] for e in w.events)
    assert w.data.time == pytest.approx(0.02)
    w.reset(xy=(0.65, 0))
    w.step()
    assert not any(e["received"] for e in w.events)


def test_tip_pairs():
    w = World(resolve(dict(version=1, arena=dict(pairs=dict(rubber=dict(floor=0.1, wall0=0.22))))))
    assert w.model.pair("L1.tip-wall0").friction[0] == 0.22
    assert w.model.pair("L1.tip-wall1").friction[0] == 0.55
    w.step(count=80)
    assert any(c.friction[0] == pytest.approx(0.1) for c in w.data.contact)


def test_slip_release():
    distance = []
    for mu in [0.1, 0.9]:
        w = World(resolve(dict(version=1, arena=dict(pairs=dict(rubber=dict(floor=mu))))))
        w.step(count=100)
        w.data.qfrc_applied[0] = 6
        w.step(count=150)
        distance.append(w.data.qpos[0])
        w.data.qvel[2] = 3
        w.step()
        assert all("floor" not in pair for pair in w.log.active)
    assert distance[0] > 0.02 and distance[1] < 0.002


def test_real_impact_and_chatter():
    s = load()
    s["robot"]["overrides"] = {"L1": dict(tip=dict(type="spike", axis=[0.4226, 0, 0.9063], reach=40))}
    w = World(resolve(s), "target")
    for attack in [True, False]:
        w.reset(xy=(0.87, 0))
        w.data.qvel[0] = 1
        w.attack = attack
        w.step(count=40)
        assert w.log.counts["hit"] == int(attack)


def test_trade_jam_and_reengage():
    w = World(load(), "horizontal")

    def contact(role="spike", other="chassis", speed=1):
        return dict(
            ids=[role, other],
            roles=[role, other],
            force=40.0,
            impulse=0.04,
            own=speed,
            closing=1.0,
            axial=1.0,
        )

    def tick(*rows):
        w.data.time += w.dt
        return w.log.score(w, list(rows))

    w.attack = True
    for a, b in [
        ("shaft", "chassis"),
        ("rubber", "chassis"),
        ("body", "chassis"),
        ("spike", "wall"),
        ("spike", "shaft"),
    ]:
        assert not tick(contact(a, b))[0]["hit"]
    assert not tick(contact(speed=0))[0]["hit"]
    tick()
    for _ in range(50):
        tick(contact(), contact("spike", "weapon"), contact("body", "weapon"))
    assert w.log.counts == dict(hit=1, received=1, jam=1, trade=1)
    assert tick()[0]["phase"] == "end"
    for _ in range(20):
        tick()
    assert tick(contact())[0]["hit"]


def test_fast_sweep():
    w = World(load(), "horizontal")
    w.reset(xy=(0.875, 0))
    w.data.qpos[-1] = -0.4
    w.data.qvel[-1] = 45
    w.step()
    assert w.log.counts["received"] == 1
    assert not any("hazard" in k for k in w.log.active)
    assert any(e["active"] and e["phase"] == "end" for e in w.events)


def test_vertical_nose_approaches_instead_of_retreating():
    w = World(load(), "vertical")
    start = w.data.body("opponent").xpos[0]
    w.step(count=100)
    assert w.data.body("opponent").xpos[0] < start - 0.005
