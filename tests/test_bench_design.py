import numpy as np
import pytest
from workbench.design import load, save, resolve, compare
from workbench.world import World
from physics import Robot


@pytest.mark.parametrize("name,n", [("reference", 15), ("quad", 8), ("mixed", 15)])
def test_round_trip(tmp_path, name, n):
    spec = load(f"examples/workbench/{name}.json")
    save(tmp_path / "export.json", spec)
    restored = load(tmp_path / "export.json")
    assert not compare(restored, spec)
    w = World(restored)
    assert len(w.axes) == w.model.nu == n
    assert np.all(w.model.body_inertia[1:] > 0)
    w.step()
    assert w.data.time == pytest.approx(0.02)
    assert np.isfinite(w.data.qvel).all()


def test_mixed_tips_only_change_material():
    reference = World(load())
    mixed = World(load("examples/workbench/mixed.json"))
    assert mixed.axes == reference.axes
    for field in ("body_mass", "body_inertia", "geom_pos", "geom_size", "geom_quat", "site_pos"):
        np.testing.assert_allclose(getattr(mixed.model, field), getattr(reference.model, field))
    np.testing.assert_allclose(mixed.feet, reference.feet)
    for i in range(1, 6):
        tip = f"L{i}.tip"
        material = "spike" if i == 1 else "rubber"
        assert mixed.parts[tip] == ("player", material, material)
        friction = mixed.model.pair(tip + "-floor").friction[0]
        assert friction == mixed.spec["arena"]["pairs"][material]["floor"]


def test_explicit_extra_axis_is_independent_of_material():
    from copy import deepcopy

    spec = load()
    stations = deepcopy(spec["robot"]["leg"]["stations"])
    knee = stations[-1]["axes"][0]
    stations[-1]["axes"].append(dict(knee, id="roll", axis=[1, 0, 0], neutral=0))
    spec["robot"]["overrides"]["L3"] = dict(stations=stations)
    w = World(resolve(spec))
    assert w.model.nu == 16 and "L3.roll" in w.axes
    w.step()
    assert np.isfinite(w.data.qvel).all()


def test_reference_pose():
    old = Robot()
    w = World(load("examples/workbench/reference.json"))
    assert w.mass == pytest.approx(2)
    for quat in [(1, 0, 0, 0), (0, 1, 0, 0)]:
        for pose in [np.zeros(15), np.tile([0.15, -0.2, 1.2], 5), w.neutral]:
            from pentabot import Angles

            old.reset([Angles(*a) for a in np.rad2deg(pose.reshape(-1, 3))], orientation=quat)
            w.reset(pose, orientation=quat)
            np.testing.assert_allclose(w.data.site_xpos, old.data.site_xpos, atol=1e-8)
            np.testing.assert_allclose(w.data.subtree_com[1], old.data.subtree_com[1], atol=1e-8)
            np.testing.assert_allclose(w.data.xanchor, old.data.xanchor, atol=1e-8)
            np.testing.assert_allclose(w.data.xaxis, old.data.xaxis, atol=1e-8)
            np.testing.assert_allclose(w.model.body_inertia, old.model.body_inertia, atol=1e-8)
            np.testing.assert_allclose(w.limits, old.model.jnt_range[1:])
    assert w.axes[3] == "L2.yaw"
    assert w.model.actuator(3).name == "L2.yaw"


def test_overrides_interference_and_identity():
    from workbench.design import legs, manifest, compatibility

    a = load()
    b = resolve(dict(version=1, robot=dict(overrides={"L1": {"tip": {"mass": 0.1}}})))
    assert [leg[-1] for leg in legs(a)][1:] == [leg[-1] for leg in legs(b)][1:]
    w = World(a)
    pose = w.neutral.copy()
    pose[0] = np.pi / 2
    w.reset(pose)
    assert any(set(pair) == {"L1.lower", "L2.upper"} for pair in w.interference())
    pose[0], pose[2] = 0, 2.6
    w.reset(pose)
    assert any("L1.lower.proximal" in pair for pair in w.interference())
    ids = manifest(World(a))["ids"]
    a["sensing"]["channels"].reverse()
    assert compatibility(ids, manifest(World(a))["ids"]) == "incompatible"
    a["sensing"]["channels"].reverse()
    a["robot"]["leg"]["stations"][0]["axes"][0]["actuator"] = "agile"
    assert compatibility(ids, manifest(World(a))["ids"]) == "incompatible"
    with pytest.raises(ValueError, match="stations"):
        resolve({"version": 1, "robot": {"leg": {"stations": [{"length": float("nan")}]}}})


def test_load_guard():
    from workbench.design import manifest, require_layout

    w = World(load())
    for field in ["sensors", "actions"]:
        saved = manifest(w)
        if field == "sensors":
            saved["layout"][field]["channels"].reverse()
        else:
            saved["layout"][field].reverse()
        with pytest.raises(ValueError, match="layout"):
            require_layout(saved, manifest(World(load())))
