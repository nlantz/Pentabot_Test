import json

import pytest

pytest.importorskip("gymnasium")
import numpy as np

from evaluate import Controller
from locomotion import CONFIG


def test_directional_checkpoint_responds_to_lateral_commands_without_ppo(tmp_path):
    weights = np.ones(14)
    run = dict(stage=2, seed=42, config=CONFIG, directional=weights.tolist())
    (tmp_path / "run.json").write_text(json.dumps(run))
    controller = Controller(tmp_path)
    env = controller.env
    targets = []
    for vy in (0., .2, -.2):
        env.reset(options=dict(command=[0., vy, 0.]))
        before = env.robot.data.ctrl.copy()
        env.step(controller.action())
        delta = env.robot.data.ctrl - before
        assert np.abs(delta).max() <= CONFIG["action_rad"] + 1e-7
        targets.append(delta)
    np.testing.assert_allclose(targets[0], 0., atol=1e-7)
    assert np.linalg.norm(targets[1] - targets[2]) > .05


def test_advancement_requires_every_stage_and_complete_trials():
    from evaluate import criteria_met

    rows = [dict(controller="policy", seed=seed, stage=stage, passed=True)
            for stage in range(1, 6) for seed in CONFIG["evaluation_seeds"]]
    rows.append(dict(controller="policy", seed=20271, stage=6, passed=False))
    assert criteria_met(rows, 5, CONFIG)
    assert not criteria_met(rows[1:], 5, CONFIG)
    rows[0]["passed"] = False
    assert criteria_met(rows, 5, CONFIG)
    rows[1]["passed"] = False
    assert not criteria_met(rows, 5, CONFIG)
