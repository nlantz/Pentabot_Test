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


def test_device_authority_and_no_ideal_telemetry():
    base = game(SPEC, "puppet2")
    altered = game(SPEC, "puppet2")
    real = altered.world.sensors.inspect

    def scrub():
        values = real()
        values["perfect"]["value"] = [999.0] * 34
        return values

    altered.world.sensors.inspect = scrub
    for j in range(58):
        cmd = Command(j * 0.02, (0.24, 0), jump=j == 17, brace=45 <= j < 49, cancel=j == 47)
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


def test_contact_requires_explicit_second_edge():
    g = game(SPEC, "puppet2")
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
