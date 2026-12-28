import numpy as np
import pytest
from workbench.world import World
from workbench.design import resolve, load, manifest, require_layout


def suite(*ids, **kwargs):
    return resolve(dict(version=1, sensing=dict(channels=[dict(id=k, **kwargs) for k in ids])))


def test_delay_drop_and_seed():
    w = World(suite("encoders", latency_ms=10, hz=100, noise=0.1))

    def sample():
        w.reset(seed=38)
        w.step(count=9)
        assert not w.sensors.inspect()["encoders"]["valid"]
        w.step(count=1)
        return w.sensors.vector()

    a = sample()
    assert w.sensors.inspect()["encoders"]["age_s"] == pytest.approx(0.01)
    np.testing.assert_array_equal(a, sample())
    w = World(suite("imu", dropout=1))
    assert not w.sensors.inspect()["imu"]["valid"]


def test_minimal_opponent_and_perfect():
    for spec in [
        load("examples/workbench/quad.json"),
        suite("encoders", "imu", "switches", "force", "load", "rays", "perfect"),
    ]:
        a, b = World(spec), World(spec, "vertical")
        assert len(b.axes) == len(a.axes) == b.model.nv - 10
        b.reset(xy=(0, 1), orientation=(0, 1, 0, 0))
        if len(spec["sensing"]["channels"]) == 1:
            np.testing.assert_array_equal(a.sensors.vector(), b.sensors.vector())
        else:
            assert not np.array_equal(a.sensors.vector(), b.sensors.vector())
        b.step()
        assert np.isfinite(b.sensors.vector()).all()


def test_normalization():
    w = World(load())
    m = manifest(w)
    m["layout"]["channels"][0]["scale"][0] = 123
    with pytest.raises(ValueError, match="layout"):
        require_layout(m, manifest(w))


def test_no_hidden_state_dispatch():
    from workbench.driver import Controller, Command

    spec = suite("encoders")
    worlds = World(spec), World(spec, "shell")
    worlds[1].reset(xy=(1, 1), orientation=(0, 1, 0, 0))
    drivers = [Controller(w, {"drive", "launch"}) for w in worlds]
    for i in range(8):
        outputs = []
        for w, d in zip(worlds, drivers):
            obs = d.request(Command(i * 0.02, move=(0.27, 0.6), jump=i == 1), w.sensors)
            outputs.append((d.active, d.apply({"drive": np.sin(obs[:15]), "launch": np.cos(obs[:15])})))
        assert outputs[0][0] == outputs[1][0]
        np.testing.assert_array_equal(outputs[0][1], outputs[1][1])


def test_substep_switch_latches_until_control():
    spec = suite("switches", hz=1000)
    spec["robot"]["overrides"] = {
        "L1": dict(tip=dict(type="spike", axis=[0.4226, 0, 0.9063], reach=40))
    }
    w = World(resolve(spec), "target")
    w.reset(xy=(0.87, 0), clearance=0.03)
    w.data.qvel[0] = 1
    w.step()
    assert w.sensors.inspect()["switches"]["value"][0] == 1
    assert any(e["phase"] == "end" and "L1.tip" in e["ids"] for e in w.events)
    w.reset()
    assert w.sensors.inspect()["switches"]["value"][0] == 0
