"""Mechanical and command-authority contracts, separate from the movement gates."""

import json
from pathlib import Path
import numpy as np
import pytest
from mobility.benchmark import SPEC
from mobility.pilot import game, settings
from mobility.suite import CASES, G, seed_for, plan
from mobility.reproduce import ROOT
from workbench.driver import Command


def test_streams_and_physical_inputs():
    assert len(set(CASES)) == len(CASES)
    ranges = []
    for split in G["trials"]:
        for key in CASES:
            ranges.append((seed_for(split, key, 0), seed_for(split, key, G["trials"][split] - 1)))
    for a, b in zip(sorted(ranges), sorted(ranges)[1:]):
        assert a[1] < b[0]
    assert SPEC["targets"]["drive"]["speed"] == 1
    assert SPEC["targets"]["launch"]["height"] == 1
    assert SPEC["power"]["watts"] == 90
    assert SPEC["robot"]["overrides"]["L1"] == dict(tip=dict(type="spike"))
    assert G["success_min"] >= 0.95


@pytest.mark.parametrize("name", ["puppet2", "best", "gyro1"])
def test_device_authority_and_no_ideal_telemetry(name):
    base = game(SPEC, name)
    altered = game(SPEC, name)
    real = altered.world.sensors.inspect

    def scrub():
        values = real()
        values["perfect"]["value"] = [999.0] * 34
        return values

    altered.world.sensors.inspect = scrub
    for j in range(86):
        cmd = Command(
            j * 0.02,
            (0.24, 0) if j < 58 else (0.8, -0.6),
            jump=j == 17,
            brace=45 <= j < 49,
            cancel=j == 47,
        )
        for g in (base, altered):
            before = g.world.target.copy()
            g.tick(cmd)
            assert np.max(abs(g.world.target - before)) <= 0.12000001
            assert g.world.bus.draw.sum() <= 90 + 1e-8
            assert "perfect" not in g.driver.samples
            assert g.driver.active != "wall"
            assert g.driver.active != "climb"
            assert (g.driver.active == "brace") == (cmd.brace and not cmd.cancel)
            assert np.all(g.world.data.qfrc_applied == 0)
        np.testing.assert_array_equal(base.world.data.qpos, altered.world.data.qpos)


def test_live_and_training_plant_agree_during_support_and_launch():
    from mobility.plant import Plant

    fast = Plant()
    fast.reset(settings("puppet2"))
    live = game(SPEC, "puppet2")
    for i in range(85):
        cmd = Command(
            i * 0.02, (0.0, 0.0) if i < 39 else (0.25, 0.1), yaw=0.35 if i > 64 else 0.0, jump=i == 17
        )
        fast.act(cmd)
        live.tick(cmd)
        np.testing.assert_allclose(fast.w.data.qpos, live.world.data.qpos, rtol=0, atol=1.0e-9)
        np.testing.assert_allclose(
            fast.w.sensors.vector(), live.world.sensors.vector(), rtol=0, atol=1.0e-7
        )
    assert fast.summary[0] == pytest.approx(live.world.bus.report()["electrical_J"], abs=1.0e-8)


@pytest.mark.parametrize("name", ["puppet2", "best", "gyro1"])
def test_contact_requires_explicit_second_edge(name):
    g = game(SPEC, name)
    d = g.driver
    g.world.sensors.latest["switches"] = (0.0, True, np.ones(5))
    d.request(Command(0.0, (1, 0), jump=True), g.world.sensors)
    assert d.active == "launch"
    g.world.sensors.latest["switches"] = (0.12, True, np.zeros(5))
    d.request(Command(0.12), g.world.sensors)
    assert d.active == "flight"
    g.world.sensors.latest["switches"] = (0.2, True, np.array([1.0, 0, 0, 0, 0]))
    d.request(Command(0.2), g.world.sensors)
    assert d.active == "flight"
    d.request(Command(0.22, jump=True), g.world.sensors)
    assert d.active == "wall"
    d.request(Command(0.24, cancel=True), g.world.sensors)
    assert d.active == "drive"


def test_inverted_spawn_is_a_fresh_drive_and_stays_inverted():
    g = game(SPEC, "supported", inverted=True)
    initial = g.initial.copy()
    for i in range(43):
        g.tick(Command(i * 0.02))
    assert g.world.sensors.inspect()["imu"]["value"][2] > 0.9
    assert g.time > 0.8
    assert len(g.frames) == 43
    g.reset()
    assert g.initial == initial and g.time == 0 and not g.frames


def test_keyboard_speeds_leave_direction_turn_and_edges_intact():
    from mobility.window import SpeedKeys

    keys = SpeedKeys()
    keys.factor = 0.45
    for k in ("W", "A", "Q", "J"):
        keys.button(k, True)
    request = keys.read(0.0)
    np.testing.assert_allclose(request.move, [0.45 / np.sqrt(2)] * 2)
    assert request.yaw == 1.0 and request.jump
    assert not keys.read(0.02).jump
    keys.button("J", False)
    keys.button("J", True)
    assert keys.read(0.04).jump


def test_profile_preserves_slew_and_live_motor_response():
    from mobility.plant import Plant

    p = dict(settings("puppet9"), smooth=dict(yaw=0.42, pitch=0.77, knee=0.52, threshold=0.36))
    live = game(SPEC, p)
    fast = Plant()
    fast.reset(p)
    for i in range(65):
        cmd = Command(0.02 * i, (0.0, 0.0) if i < 13 else (0.8, -0.6) if i < 43 else (-0.4, 0.5))
        before = live.world.target.copy()
        fast.act(cmd)
        live.tick(cmd)
        np.testing.assert_allclose(
            (live.world.target - before) / 0.12, live.driver.previous, atol=1.0e-11
        )
        np.testing.assert_allclose(live.world.data.qpos, fast.w.data.qpos, atol=1.0e-9, rtol=0.0)
        np.testing.assert_allclose(live.world.target, fast.w.target, atol=1.0e-11)


def test_uncommanded_wall_contact_coasts():
    from workbench.driver import advance

    g = game(SPEC, "best")
    d = g.driver
    sensors = g.world.sensors
    for t, contact in [(0.0, np.ones(5)), (0.14, np.zeros(5)), (0.18, np.eye(5)[0])]:
        sensors.latest["switches"] = (t, True, contact)
        d.request(Command(t, (0.35, 0), jump=t == 0), sensors)
    assert d.active == "flight"
    advance(g.world, d, {})
    assert not g.world.enabled.any()
    assert not d.reaching
    assert not any(event["skill"] == "wall" for event in d.history)


def test_hand_off_finishes_and_does_not_hunt_inside_speed_band():
    from mobility.handoff import transition

    g = game(SPEC, "switch1").driver.gait

    def fractions(speed):
        return [transition(g, g.params, speed)[1] for _ in range(5)]

    assert fractions(0.31) == [0.0] * 5
    assert fractions(0.56) == [0.0] * 5
    assert fractions(0.64)[-1] == 1.0
    assert fractions(0.56) == [1.0] * 5
    assert fractions(0.52)[-1] == 0.0


def test_policy_physics_parity_at_speed_after_restart():
    from mobility.plant import Plant

    fast = Plant()
    live = game(SPEC, "best")
    for j in range(2):
        live.reset()
        fast.reset(settings("best"))
        for i in range(98):
            move = [(0.0, 0.0), (0.72, 0.61), (-0.25, 0.48), (0.1, -0.29), (0.0, 0.0)][i // 20]
            cmd = Command(i * 0.02, move, 0.83 if 40 <= i < 60 else 0.0)
            fast.act(cmd)
            live.tick(cmd)
            np.testing.assert_allclose(fast.w.data.qpos, live.world.data.qpos, rtol=0, atol=1.0e-9)
            assert np.max(abs(live.driver.previous)) <= 1.0
        assert fast.summary[0] == pytest.approx(live.world.bus.report()["electrical_J"], abs=1.0e-8)


def test_supplemental_schedules_include_real_inverted_starts_and_disjoint_seeds():
    from mobility.extra import CASES as extra, RULES, schedule

    ranges = set()
    for split, first in RULES["seeds"].items():
        for i in range(len(extra)):
            block = (first + 10000 * i) // 10000
            assert block not in ranges
            ranges.add(block)
    assert min(RULES["seeds"].values()) > max(G["seed_base"].values()) + len(CASES) * 10000
    for i, key in enumerate(extra):
        seed = RULES["seeds"]["train"] + i * 10000
        scene, spawn, parts = schedule(SPEC, key, seed)
        assert parts[0][0] == "settle"
        assert all(length > 0 for name, length, fields in parts)
        assert scene == "empty"
        q = spawn["orientation"]
        assert (1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2) < 0) == (
            key.startswith("inverted_") or key == "warm_inverted"
        )
        if key == "warm_inverted":
            assert sum(bool(fields.get("jump")) for _, _, fields in parts) == 1
            assert parts[1][-1]["move"] == (0.0, 0.0)


def test_upright_release_and_inverted_directional_launch_use_the_same_physics_as_live():
    from mobility.plant import Plant

    fast = Plant()
    for inv in [False, True]:
        code = settings("drive5")
        live = game(SPEC, code, inverted=inv)
        fast.reset(code, **({"orientation": (0.0, 1.0, 0.0, 0.0)} if inv else {}))
        for j in range(90):
            if inv:
                move = (0.48, 0.0) if 21 <= j < 38 else (0.3, 0.0) if j >= 38 else (0.0, 0.0)
            else:
                move = (0.23, 0.17) if 12 <= j < 46 else (0.0, 0.0)
            cmd = Command(j * 0.02, move, jump=j == (21 if inv else 46))
            live.tick(cmd)
            fast.act(cmd)
            assert fast.driver.active == live.driver.active
            assert not live.driver.held
            assert live.driver.active != "wall"
            np.testing.assert_allclose(live.world.data.qpos, fast.w.data.qpos, rtol=0.0, atol=1.0e-9)
            if inv:
                assert min(live.world.target[2::3]) > 0.0
        assert any(r["skill"] == "launch" for r in live.frames)
        if not inv:
            assert live.driver.method in range(4)
        assert fast.summary[0] == pytest.approx(live.world.bus.report()["electrical_J"], abs=1.0e-8)


def test_press_in_free_flight_only_enables_one_deliberate_push():
    g = game(SPEC, "drive5")
    d = g.driver
    sensors = g.world.sensors
    for t, contact, jump, mode in [
        (0.0, np.ones(5), True, "launch"),
        (0.14, np.zeros(5), False, "flight"),
        (0.16, np.zeros(5), True, "wall"),
        (0.18, np.eye(5)[0], False, "wall"),
        (0.2, np.eye(5)[0], True, "wall"),
        (0.3, np.zeros(5), False, "flight"),
    ]:
        sensors.latest["switches"] = (t, True, contact)
        d.request(Command(t, (0.3, 0.0), jump=jump), sensors)
        assert d.active == mode
    assert d.pushed == pytest.approx(0.16)
    assert sum(e["status"] == "accepted" and e["skill"] == "wall" for e in d.history) == 1


def test_contact_velocity_log_matches_reference_vector_product():
    from workbench.contact import velocity

    g = game(SPEC, "best")
    w = g.world
    contacts = 0
    for j in range(72):
        g.tick(Command(j * 0.02, (0.3, -0.17), yaw=0.83))
        for c in w.data.contact:
            for gid in c.geom:
                body = w.model.geom_bodyid[gid]
                expected = np.zeros(3)
                if body:
                    speed = w.data.cvel[body]
                    r = c.pos - w.data.subtree_com[w.model.body_rootid[body]]
                    expected = speed[3:] + np.cross(speed[:3], r)
                    contacts += 1
                np.testing.assert_array_equal(velocity(w, gid, c.pos), expected)
    assert contacts > 100


def test_experimental_steering_matches_development_controller_across_resets():
    from mobility.slow_heading import Straight
    from mobility.walking_pilot import experiment

    alt = experiment()
    direct = game(SPEC, "drive10")
    for seed in (42, 43):
        if seed != 42:
            alt.reset(seed)
            direct.reset(seed)
        assert alt.record()["policies"]["steering"] == "straight"
        assert "steering" not in direct.record()["policies"]
        assert not isinstance(direct.driver.gait, Straight)
        direct.driver.gait = Straight(direct.world, direct.params)
        for i in range(46):
            cmd = Command(0.02 * i, (0.3, 0.0), 1.0 if i >= 36 else 0.0)
            alt.tick(cmd)
            direct.tick(cmd)
            assert alt.driver.gait.tracking == (i < 36)
            np.testing.assert_array_equal(alt.world.data.qpos, direct.world.data.qpos)
            assert alt.frames[-1]["skill"] == "drive"
