import pytest

pytest.importorskip("gymnasium")
import numpy as np

from evaluate import summarize
from locomotion import CONFIG


def test_standing_and_sustained_body_contact_cannot_pass():
    motion = np.tile([.16, 0., 0.], (400, 1))
    contact = np.zeros(400, dtype=bool)
    assert summarize(motion, motion, contact, CONFIG)["passed"]
    assert not summarize(motion, motion * 0, contact, CONFIG)["passed"]
    contact[200:225] = True
    assert not summarize(motion, motion, contact, CONFIG)["passed"]


def test_stages_keep_earlier_skills_and_stress_separate():
    from evaluate import scenario
    cases = [scenario(1, s, CONFIG)[0][0, 0] for s in CONFIG["evaluation_seeds"]]
    assert len(set(cases)) == 5 and min(cases) < 0 < max(cases)
    combined, _ = scenario(3, 20271, CONFIG)
    assert np.any((combined[:, 2] != 0) & (combined[:, :2] == 0).all(axis=1))
    assert np.all(combined[-1] == 0)
    starts = [scenario(4, s, CONFIG)[1] for s in CONFIG["evaluation_seeds"]]
    assert any("inverted" in start for start in starts)
    assert any("collapsed" in start for start in starts)
    assert any("orientation" in start for start in starts)
    assert scenario(6, 20271, CONFIG)[0][0, 0] > max(CONFIG["speed_mps"])
