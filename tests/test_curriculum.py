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


def test_resume_retries_failed_stage_and_stops_after_five(tmp_path):
    from curriculum import next_stage

    run = dict(stage=5, seed=42, config=CONFIG, directional=np.ones(14).tolist())
    (tmp_path / "run.json").write_text(json.dumps(run))
    assert next_stage(tmp_path) == 5
    results = tmp_path / "evaluation" / "results.json"
    results.parent.mkdir()
    reports = [dict(controller="policy", seed=seed, stage=stage, passed=True)
               for stage in range(1, 6) for seed in CONFIG["evaluation_seeds"]]
    results.write_text(json.dumps(reports))
    assert next_stage(tmp_path) is None
    run["stage"] = 3
    (tmp_path / "run.json").write_text(json.dumps(run))
    assert next_stage(tmp_path) == 4


def test_recovery_feedback_handles_large_knee_errors(tmp_path):
    def first_action(weights, inverted):
        run = dict(stage=4, seed=42, config=CONFIG, directional=weights)
        (tmp_path / "run.json").write_text(json.dumps(run))
        controller = Controller(tmp_path)
        controller.env.reset(options=dict(command=[.2, 0., 0.], inverted=inverted))
        return controller.action()

    base = [0.] * 14
    with_feedback = base + [1., 0.]
    np.testing.assert_allclose(first_action(base, False), first_action(with_feedback, False))
    assert not np.allclose(first_action(base, True), first_action(with_feedback, True))


def test_training_monitor_reports_search_cost_and_generations(tmp_path):
    from monitor import status

    log = tmp_path / "progress.csv"
    log.write_text("checkpoint,stage,generation,time/total_timesteps,time/fps,population_cost,selection_cost\n"
                   "stage-2-try-1,2,10,10920,2000,0.12,0.08\n")
    line = status(tmp_path)
    assert "stage-2-try-1" in line
    assert "generation 10" in line
    assert "0.080" in line
    assert "mean return" not in line


def test_bundled_policy_tracks_after_an_opposing_push():
    from pathlib import Path
    from evaluate import summarize

    checkpoint = Path(__file__).parents[1] / "examples" / "walking"
    controller = Controller(checkpoint)
    env = controller.env
    env.reset(options=dict(command=[.24, .14, 0.]))
    event = 100
    history = []
    for i in range(CONFIG["episode_steps"]):
        if i == event:
            env.robot.push(-CONFIG["force_n"])
        history.append(env.step(controller.action())[-1])
    report = summarize(np.tile(env.command, (len(history), 1)),
                       np.array([r["velocity"] for r in history]),
                       np.array([r["body"] for r in history]), CONFIG, event)
    assert report["passed"]
    assert report["longest_body_s"] == 0
