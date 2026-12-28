import numpy as np
import pytest
from workbench.design import resolve
from workbench.world import World


def trial(watts, speed=0, dt=0.001):
    w = World(resolve(dict(version=1, power=dict(watts=watts), control=dict(dt=dt))))
    w.data.qvel[6:] = speed
    w.target += 0.8

    def verify():
        p = w.bus
        assert p.draw.sum() <= watts + 1e-8
        np.testing.assert_allclose(w.data.actuator_force, p.applied, atol=1e-10)
        assert (abs(p.applied) <= 2.5 + 1e-10).all()
        assert ((p.applied * p.speed <= 0) | (abs(p.speed) < 6)).all()

    w.step(count=1, sample=verify)
    return w, verify


def test_bus():
    weak, _ = trial(6)
    strong, v = trial(600)
    assert weak.mass == strong.mass
    assert weak.bus.draw.sum() == pytest.approx(6)
    assert 0 < weak.bus.applied[0] < strong.bus.applied[0] == 2.5
    assert strong.bus.draw.sum() == pytest.approx(93)
    assert np.all(trial(2)[0].bus.applied == 0)
    assert np.all(trial(600, 6)[0].bus.applied == 0)
    back, _ = trial(600, -20)
    assert back.bus.draw.sum() > 3 and back.data.qvel[6] < -6
    assert back.bus.report()["negative_J"] < 0
    reverse, _ = trial(600, 20)
    reverse.target -= 1.6
    reverse.step(count=1)
    assert (reverse.bus.applied < 0).all()
    strong.step(count=50, sample=v)
    assert strong.bus.report()["positive_J"] > 0


def test_motor_mass():
    w = World(resolve(dict(version=1, robot=dict(includes_motors=False))))
    assert w.mass == pytest.approx(2 + 15 * 0.024)


def test_launch_energy():
    results = []
    for dt in [0.001, 0.0005]:
        w = World(resolve(dict(version=1, control=dict(dt=dt))))
        for _ in range(4):
            w.step()
        w.bus.clear()
        for _ in range(6):
            w.step(np.tile([0, 1, -1], 5))
        p = w.bus.report()
        print(dt, p["electrical_J"], p["positive_J"], p["negative_J"], w.data.subtree_com[1, 2])
        assert p["electrical_J"] >= p["positive_J"] / 0.8
        results.append(p["electrical_J"])
    assert results[0] == pytest.approx(results[1], rel=0.05)
