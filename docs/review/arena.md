# Arena review

The review covered the changes after `e059f53` through `474aa1f`.
The findings below describe that revision. The follow-up changes address
all six findings. See the [arena guide](../arena.md) for controls, results
and limitations.

## Standards

No documented standard violations were identified. Four maintainability
concerns called for judgment.

- **Duplicated exit timing.** Live play checked `self.ticks >= 40` and
  `self.ticks == 65`. Prediction and training repeated the same values.
  Both now use `TRACK_FROM` and `EXIT_STEPS` in `wall_skill.py` so a
  change to the tracking window applies to both.
- **Repeated move selection.** Placement, alignment and training each
  branched on `("running", "single")` and then on `"running"`.
  `WALL_COUNT` now determines which distances matter for each maneuver.
- **Simulation state ownership.** The arena copied the environment's
  mutable motion and robot data fields. `Locomotion.snapshot()` now
  isolates that state for prediction.
- **Duplicated eligibility check.** Evaluation and export separately
  checked `min(distances) < .288` and the upper distance limits. Both
  now call `valid_launch`.

## Spec

The review found two errors and no unrelated scope changes.

- **Simultaneous corner diagonal rebound.** The verifier could pass a
  sequence with separated loads and three milliseconds of unloaded
  overlap. It also allowed a return toward the first wall after the last
  release. It now requires simultaneous lower-leg loading and checks
  both velocity components at final release. The practice corner retained
  11 ms of overlap. The varied-start check passed 19 of 20.
- **Practice controls in a configurable cage.** At 1.75 m depth, key 1
  launched a single-wall attempt and key 2 selected a double. Explicit
  practice requests now preserve the requested move. Live J still
  selects a move using the measured ranges. Both cases have regression
  tests.

The standards review found four concerns, with inconsistent exit timing the highest risk. The spec review found two errors, with false corner credit the highest risk.
