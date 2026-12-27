from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
from evaluate import Controller
from jump import Jump

WALKING = Path(__file__).parents[1] / "examples" / "walking"


def test_stationary_leg_targets_and_initial_drop_do_not_count_as_jumping():
    c = Controller(WALKING)
    c.env.reset(options=dict(command=[0., 0., 0.]))
    c.env.robot.reset(clearance=.15)
    skill = Jump(c, np.zeros((8, 2)))
    skill.request()
    for _ in range(120):
        skill.step(np.zeros(3))
        if not skill.busy:
            break
    assert not skill.busy
    assert not skill.result()["passed"]
    assert skill.result()["clearance_m"] < .01


def test_takeoff_and_landing_are_separate_training_gates():
    from train_jump import passes

    bounce = dict(clearance_m=.075, airtime_s=.18, com_rise_m=.03, passed=False,
                  resumed=False)
    assert passes(1, bounce)
    assert not passes(2, bounce)
    assert not passes(3, dict(bounce, airtime_s=.049))
    landed = dict(bounce, passed=True)
    assert passes(4, landed)
    assert not passes(5, landed)
    assert passes(5, dict(landed, resumed=True))


def test_finer_controls_preserve_learned_jump_before_refinement():
    weights = np.random.default_rng(12).uniform(-1, 1, (8, 2))
    trajectories = []
    for control in (weights, np.repeat(weights, 2, axis=0)):
        c = Controller(WALKING)
        c.env.reset(options=dict(command=np.zeros(3)))
        skill = Jump(c, control)
        skill.request()
        positions = []
        while skill.busy:
            skill.step(np.zeros(3))
            positions.append(c.env.robot.data.qpos.copy())
        trajectories.append(positions)
    np.testing.assert_allclose(*trajectories)


def test_jump_progress_in_monitor(tmp_path):
    from monitor import status
    (tmp_path / "progress.csv").write_text(
        "stage,generation,population_mean,selection_score,clearance_mm\n4,21,.25,.4,73.23\n")
    text = status(tmp_path)
    assert "jump stage 4" in text and "generation 21" in text and "73.2 mm" in text


def test_stage_reports_are_json_serializable():
    from train_jump import Trial, trial
    import json

    weights = json.loads((WALKING / "jump.json").read_text())["weights"]
    result = trial(Trial(WALKING, np.array(weights), 1, False, 183))
    assert json.loads(json.dumps(result))["stage_passed"]
