"""Exercise the policy interface with the same command stream as live play."""

import numpy as np
import pytest

from workbench.design import load, manifest, require_layout
from workbench.driver import Command, Controller, advance
from workbench.metrics import Sample, verdict
from workbench.scenario import scenario
from workbench.world import World


def test_drive_practice_keeps_the_stick_and_reverses():
    s = load()
    for seed in range(20):

        def practice(variant):
            return scenario(s, "drive", variant, seed, local=True, training=True).commands

        run = practice("run")
        assert all(any(c.move) for c in run)
        reverse = practice("reversal")
        assert any(reverse[0].move)
        np.testing.assert_allclose(reverse[-1].move, -np.asarray(reverse[0].move))
        assert not any(reverse[len(reverse) // 2].move) and reverse[len(reverse) // 2].yaw == 0
        assert all(not any(c.move) and not c.yaw for c in practice("recovery"))
    magnitudes = [
        np.linalg.norm(scenario(s, "drive", "run", seed, training=True).commands[0].move)
        for seed in range(40)
    ]
    assert sum(np.isclose(magnitudes, 1)) >= 15 and min(magnitudes) < 0.95


def test_drive_targets_are_bounded_and_return_without_integrating_bias():
    w = World(load())
    d = Controller(w, {"drive"})
    for i in range(32):
        d.request(Command(i * 0.02), w.sensors)
        before = w.target.copy()
        advance(w, d, {"drive": np.full(len(w.axes), 0.35 if i < 16 else 0.0)})
        assert np.max(np.abs(w.target - before)) <= w.spec["control"]["slew"] + 1e-9
        assert np.max(np.abs(w.target - w.neutral)) < 0.5
    np.testing.assert_allclose(w.target, w.neutral, atol=0.001)


def test_stance_uses_selected_contacts_and_releases_on_stop():
    w = World(load())
    d = Controller(w, {"drive"})
    zero = np.zeros(len(w.axes))
    move = np.array([1.0, 0.0])
    no_switch = {"switches": dict(valid=False, value=[1.0] * len(w.tips))}
    np.testing.assert_array_equal(d.drive.target(move, 0, no_switch, zero), w.neutral)
    switch = {"switches": dict(valid=True, value=[1.0] + [0.0] * (len(w.tips) - 1))}
    for _ in range(24):
        target = d.drive.target(move, 0, switch, zero)
    assert d.drive.unload[0] and not d.drive.unload[1:].any()
    np.testing.assert_array_equal(target[w.leg_index != 0], w.neutral[w.leg_index != 0])
    before = d.drive.offset[0, 0]
    switch["switches"]["value"][0] = 0
    d.drive.target(move, 0, switch, zero)
    assert d.drive.offset[0, 0] > before
    for _ in range(24):
        target = d.drive.target(np.zeros(2), 0, switch, zero)
    np.testing.assert_allclose(target, w.neutral, atol=1e-5)


def test_air_strike_leaves_non_striking_legs_unpowered_while_coasting():
    w = World(load("examples/workbench/mixed.json"))
    d = Controller(w, {"launch", "attack"})
    d.request(Command(0, jump=True), w.sensors)
    d.request(Command(0.45, aim=(1, 0), attack=True), w.sensors)
    advance(w, d, {"attack": np.ones(len(w.axes))})
    assert d.active == "flight" and d.striking
    np.testing.assert_array_equal(w.enabled, d.limb)
    assert not w.bus.applied[~d.limb].any()


def test_drive_progress_before_passing_ignores_peaks_and_scraping():
    s = load()
    rows = [Sample(i * 0.02, requested=1.0, forward=0.25, floor=True) for i in range(40)]
    good = verdict(s, "drive", rows)
    assert not good["passed"] and not good["sustained"]
    assert good["mean_forward"] == pytest.approx(0.25)
    for r in rows:
        r.drag = True
    assert verdict(s, "drive", rows)["quality"] < good["quality"]
    for r in rows:
        r.drag = False
        r.forward = 0.0
    rows[0].forward = 5.0
    assert verdict(s, "drive", rows)["quality"] < good["quality"]


def test_legacy_action_semantics_rejected_even_with_same_joint_count():
    current = manifest(World(load()))
    legacy = dict(current, model="spider-1", ids=dict(current["ids"], interface="spider-1"))
    with pytest.raises(ValueError, match="incompatible.*fresh"):
        require_layout(legacy, current)
