# CPU training and playback

From the repository root, use the local Python environment in the
[Ubuntu setup](../README.md#ubuntu-setup). The optional requirements include
CPU PyTorch and Stable-Baselines3. Run the first stage with

```sh
.venv/bin/python -m pip install -r requirements-rl.txt
.venv/bin/python train.py --benchmark
.venv/bin/python train.py --out runs/first
```

The benchmark runs 1,000 random control frames per worker without rendering.
The first T480 run (i7-8650U) measured 499, 723 and 1,138 aggregate control
steps/s with one, two and four workers. Actual PPO throughput depends on CPU
load, temperature and update cost. Four workers are the default on Ubuntu.
Use `--workers 1` to leave more CPU available. Training is headless and uses
one PyTorch thread. No network service or cloud credentials are required.

## Stage 5 results

The [bundled controller](../examples/walking/run.json) is identical to
`runs/curriculum/stage-5-try-1/run.json`. The four attempts used seeds
123 through 126 and took 199,200, 48,400, 36,560 and 58,800 control steps
respectively, including selection. Every stage passed on its first attempt.
The runner stopped after the final evaluation.

```sh
.venv/bin/python simulate.py --policy examples/walking
traces=runs/curriculum/stage-5-try-1/evaluation
.venv/bin/python simulate.py --replay "$traces/policy-5.npz"
.venv/bin/python simulate.py --replay "$traces/policy-4-inverted.npz"
.venv/bin/python simulate.py --replay "$traces/policy-3.npz"
```

Use **P** for a push, **I** to invert and **Space** to pause in live
mode. The display shows world velocity and yaw rate averaged over the
last half-second. The Stage 5 recording marks the push at 3 s. Run
`.venv/bin/python evaluate.py examples/walking` on a fresh checkout to
regenerate the reports and traces under `examples/walking/evaluation/`.

The final checkpoint scored as follows on the five configured seeds.
Recovery is the start of the first two consecutive successful intervals,
relative to the disturbance for Stage 5. Errors include recovery intervals.

| Stage | Trials | Good intervals | Translation error (m/s) | Yaw error (rad/s) | Slowest recovery (s) | Mean joint power (W) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 Translation | 5/5 | 100% | 0.0054 | 0.0028 | 0 | 5.47 |
| 2 Planar and stop | 5/5 | 100% | 0.0061 | 0.0076 | 0 | 4.10 |
| 3 Turning | 5/5 | 100% | 0.0126 | 0.0323 | 0 | 6.43 |
| 4 Recovery | 5/5 | 95% | 0.0152 | 0.0189 | 1.0 | 9.37 |
| 5 Push | 5/5 | 93.75% | 0.0164 | 0.0220 | 0.5 | 8.44 |

Across all 25 trials the controller met both tolerances in 391/400
intervals. No body contact was recorded at the 50 Hz sampling rate.
Fixed targets and untrained PPO each passed 0/25, averaging 0.209 and
0.211 m/s translation error respectively. Mean normalized squared torque
was 0.062 for the trained controller. Torque reached 2.5 N·m. The peak
sampled joint speed of 6.82 rad/s occurred during Stage 4. Impacts can
back-drive a joint beyond its 6 rad/s driven limit. Total absolute joint
power peaked at 68.4 W. The separate 3 m/s request failed with 2.61 m/s
error. See `policy-6.npz` for that stress case.

The five standard push trials repeat two distinct motions because the
seed parity sets both travel and force direction. For a broader check,
90 more eight-second trials used random travel bearings at 0.30 m/s.
All 30 inverted starts, 30 random orientations and 30 varied pushes
passed. Push times varied from 1.5 to 4.5 seconds in 0.5 s increments
excluding 3 s. The force sign varied independently of travel direction.
The maximum continuous body contact was 0.02 s. Local per-trial results
are in `runs/curriculum/stage-5-try-1/broader.json`. These are simulated
flat-ground results with ideal sensing.

## Automatic stages 2 through 5

Start from a coordinated Stage 1 checkpoint with a passing evaluation, or a
stalled coordinated Stage 2 checkpoint. This run used the last passing
Stage 1 checkpoint. From the repository root run

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python curriculum.py \
  --resume runs/stride/step-002085888 --out runs/curriculum
```

Choose a fresh output directory for each invocation. The runner evaluates
every earlier stage, the current stage and one separate unreachable command.
It repeats a failed stage with a new search seed and advances on a pass.
It stops when Stage 5 and all four retained stages pass together.
The acceptance criteria are [unchanged](#advancement-and-evaluation).
A missing trial blocks advancement.

```sh
.venv/bin/python monitor.py runs/curriculum
```

The monitor shows the latest attempt, generation, simulated control steps
within that attempt and best selection cost. Lower cost is better. The log
pauses during evaluation, which prints results in the training terminal.
Each attempt saves its own `run.json`, scores and replays. The root
`progress.csv` and `learning.png` distinguish population cost on changing
commands from best cost on a fixed selection set. Compare within one stage.
The curve refreshes after each search and on manual evaluation.

Press Ctrl+C in the trainer to finish the current generation or evaluation.
To continue, give `curriculum.py` the latest attempt directory as
`--resume` and choose a new `--out`. It restores the selected controller,
starts a fresh search and rechecks the last saved report to decide where to
resume. It does not restore a partially explored CMA-ES distribution.
The original `train.py` remains available for PPO checkpoints.

### What changed after Stage 2 stalled

At 2,993,152 PPO steps the planar run passed 0/5 Stage 2 trials and retained
1/5 Stage 1 trials. Its learned coordination scaled only with world X.
On a lateral request of 0.175 m/s, mean drift from the requested velocity
over the lateral segment was 0.173 m/s. The stop worked.

The new policy transfers the learned pitch phases and frequency parameter
from positive X translation. It refits these parameters and learns eight
shared response coefficients using CMA-ES in MuJoCo. This replaces the PPO
residual for the directional checkpoints. The learned weights fit in
`run.json`. The policy uses fixed input scales and needs no running
normalization.

The policy projects commanded velocity onto radial and tangential axes
from the shared shoulder mounts. A yaw command adds tangential velocity
with a 0.255 m/rad scale. Measured world axes keep the command consistent
when turning or inverted. The two periodic features per leg have learned
timing, amplitudes and signs. The controller mirrors pitch and knee targets
through the body plane on inversion. It has no foot order or upright reward.
Stage 4 learns two extra feedback gains from large knee errors while
retaining the earlier coordination. Stage 5 searches around the complete
controller with randomly timed pushes in both X directions.

The search minimizes velocity and yaw errors over overlapping half-second
windows, variation in those errors, body contact and a small effort cost.
Selection uses eight bearings independently of the evaluation seeds. It keeps
the incoming controller if no candidate scores better. The command increment
bound is 0.11 rad per 20 ms for these checkpoints (5.5 rad/s). The servo
model retains its 6 rad/s driven speed and 2.5 N·m torque limits. The same
Stage 2 weights tested at the original 0.05 rad increment still passed,
with 0.0113 m/s mean error versus 0.0057 m/s at the new bound.

## Stage 1 after the plateau

Use the local passing checkpoint to watch the robot or reproduce the
earlier PPO experiment.
All checkpoints under `runs/` stay local.

```sh
ckpt=runs/stride/step-002085888
.venv/bin/python simulate.py --policy "$ckpt"
.venv/bin/python train.py --resume "$ckpt" --stage 2 --out runs/planar --steps 131072
```

The policy at 2,069,504 steps slowed down late in the episode. Limiting
accumulated target error alone still failed both directions. Even holding
still earned 201 points on a +0.164 m/s command. Use the [evaluation
criteria](#advancement-and-evaluation) to judge progress.

New runs use [learned coordination weights](../examples/translation.json).
A CPU CMA-ES search explored whole sequences on the two stage 1 training
commands, ±0.16 m/s. It fit one frequency and two coefficients per joint
for each direction. This adds a periodic bias to exploration. The phase,
amplitude, leg relationships and resulting foot contacts were learned
without specifying a foot sequence. The search scored overlapping windows
of velocity error, contact and the existing reward. It reranked candidates
over eight seconds and refined them to reduce bursts of error. Search
simulations are separate from the PPO step counter.

The controller combines these time features with feedback from PPO. The
periodic part starts relative to the episode's initial targets, scales with
world X speed up to the training speed, and vanishes for zero vx. It has
no direct Y or turn response. PPO can correct every joint across its range
with finer resolution near zero. The same final slew, torque and speed
limits apply. A zero PPO correction follows the learned component. The
fixed-target and untrained evaluation baselines receive no learned weights.

Resuming preserves the controller stored in the checkpoint. Older runs retain
the original incremental actions. To convert an old stage 1 policy once,
use the following command with a fresh output directory.

```sh
.venv/bin/python train.py --resume runs/next5/step-002069504 \
  --coordination examples/translation.json --out runs/reproduce --steps 16384
```

Conversion keeps the learned hidden layers, critic and normalization. It
resets the actor output layer, exploration scale and optimizer state for
the new action meaning. It uses a 0.00003 learning rate and 0.01 target KL
to limit disruptive updates. The learned weights are embedded in the new
checkpoint's run.json. Pass `--plain` for a new incremental PPO run.
To repeat the search independently of PPO, install the RL requirements
and run

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python coordination.py --out runs/search/initial.json
OPENBLAS_NUM_THREADS=1 .venv/bin/python coordination.py --refine runs/search/initial.json --out runs/search/refined.json
```

### Measured results

| Five stage 1 trials | Original 2,069,504 | Converted 2,085,888 |
| --- | ---: | ---: |
| Trials passed | 0 / 5 | 5 / 5 |
| Successful half-second intervals | 37.5% | 93.75% |
| Mean translation error | 0.102 m/s | 0.037 m/s |
| Mean yaw error | 0.099 rad/s | 0.123 rad/s |
| Body contact time | 1.6% | 0% |
| Mean absolute mechanical joint power | 3.2 W | 11.4 W |

The second controller also passed five fresh stage 1 seeds (90451–90455)
with 0.036 m/s mean error. It passed three of four extended 20-second
checks. At +0.16 m/s only 72.5% of intervals passed over 20 seconds.
The 3 m/s stress request remained unreachable. Higher power and yaw error
need attention. These historical tests cover translation from reset.

## Watch progress

In a second terminal run `.venv/bin/python monitor.py` from the project root.
It follows the most recently updated training CSV every five seconds. To
follow only one run, pass its output directory, for example
`.venv/bin/python monitor.py runs/next`. Add `--once` for a single reading.
Ctrl+C in the monitor terminal leaves training alone.

For PPO, watch for increasing total steps and a recently updated log. The displayed
speed and mean episode return are the last logged values and remain visible
after training stops. Higher returns can indicate improvement. Use held-out
evaluation to judge actual tracking.

## PPO checkpoint workflow

The default run requests 65,536 control steps. PPO updates after 256 steps
per worker, so budgets and save intervals round up to full rollouts.
Checkpoints appear under the new output directory every 16,384 steps and
at the end. Each includes policy and optimizer state, observation normalization,
configuration, seed, stage and parent checkpoint. Monitor `progress.csv` for
mean episode return and update statistics. Ctrl+C during learning requests
a checkpoint after the current update and exits. Wait for the saved path.

Use only trusted locally generated checkpoints. The following commands
assume the first run completed. Substitute the actual printed path if paused.

```sh
ckpt=runs/first/step-000065536
.venv/bin/python evaluate.py "$ckpt"
.venv/bin/python simulate.py --policy "$ckpt"
.venv/bin/python simulate.py --replay "$ckpt/evaluation/policy-1.npz"
.venv/bin/python train.py --resume "$ckpt" --out runs/more --steps 131072
```

A resumed run starts fresh episodes with a seed offset by the checkpoint's
total steps. It does not reproduce the exact interrupted trajectory. Use
a new output directory each time. Preserve the project revision, environment,
checkpoint folder and run CSV together when transferring to another CPU.
The local `runs/` tree is ignored by Git.

Live playback starts at rest. Hold **W/S** for world X motion, **A/D** for
world Y motion or **Q/E** to turn. Release to stop. Use **X** to clear commands,
**P** to push, **I** for an inverted reset, **R** for a normal reset and
**Space** to pause. The bundled policy supports [jumping with J](jumping.md).
Walking-only checkpoints can still be loaded without a jump file.
Trace playback shows the saved poses without recomputing the policy, ends
at the last frame, and supports **R**, **L** for slow motion and **Space**.

## What the policy sees

The 80 observations use SI units. World +Z stays vertical even upside down.
The body frame follows the CAD axes. The fixed world X and Y axes define
commands with no preferred body heading. Positive yaw is right-handed about
world +Z. The gyro projects onto that axis to score yaw without Euler angles.

| Input | Count | Potential hardware source |
| --- | ---: | --- |
| Joint angles and velocities | 30 | Encoders and filtered differences |
| Unit gravity and world +X in body coordinates | 6 | IMU attitude estimator with heading reference |
| World linear velocity and body angular velocity | 6 | Contact-aided inertial odometry and gyroscope |
| Rounded foot contacts | 5 | Foot switches, load cells or inferred contact |
| Position targets and previous actions | 30 | Controller memory |
| vx, vy, yaw-rate command | 3 | Operator or navigation input |

The simulator gives ideal velocity, attitude and contact measurements.
Heading drift, slip, noise and latency remain unmodeled. `Locomotion.observe`
is the boundary for later sensor substitutions. Body contact, penetration
diagnostics, torque and power stay outside the observation vector.

Every 20 ms the 15 bounded actions increment the held servo targets by up
to 0.05 rad for PPO or 0.11 rad for the directional policy. In plain mode zero action holds existing targets. The reward tracks an
exponentially smoothed planar velocity and yaw rate together. It subtracts
small normalized torque and action-change costs and a penalty ramping up
with consecutive body contact. The reward specifies no gait, side preference,
foot order or fall termination. Episodes last eight seconds. Numerical
warnings abort the run instead of supplying a training reward.

## Advancement and evaluation

[training.json](../training.json) sets the command ranges, timing, test seeds
and criteria. A checkpoint retains its own copy. The [automatic runner](#automatic-stages-2-through-5)
uses the results below to advance. For manual PPO training, supply the
next stage on resume only when the current report passes. Later stages
retain all earlier evaluation suites.

1. Translate along either sign of world X at 0.16 m/s from reset. Held-out
   commands vary by up to 10% around this speed.
2. Change planar direction and speed up to 0.25 m/s, including stops.
3. Combine up to 0.30 m/s and ±0.70 rad/s, including pure turning.
4. Add collapsed, inverted and random starts.
5. Add 100 ms horizontal pushes of 30 N.

Evaluation uses five held-out seeds per stage, a fixed-target hold and a
fresh untrained PPO controller. A separate 3 m/s stress request is excluded
from advancement. Each 0.5 s interval must average within 0.08 m/s and
0.25 rad/s of the command and have no body contact to count as successful.
A trial requires 80% successful intervals, no continuous body contact of
0.4 s or longer, and two consecutive successful intervals beginning within
2 s of the start or push. At least four of five trials must pass for **each**
stage evaluated. The PPO CLI permits explicit stage selection for experiments.

See `evaluation/results.json` for per-trial mean errors, tracking fraction,
contact duration, time to regain tracking, effort and peak loads.
`learning.png` in the run directory plots the logged return. Each controller
saves a representative trace per scenario, with suffix 6 for stress.
Torque and speed peaks are sampled across all joints at 50 Hz. Mechanical
power sums absolute torque × velocity across joints. It excludes electrical
losses and can miss peaks between samples. These values describe the current
policy and cannot size hardware for a successful gait yet.

## First translation experiment (historical)

On the T480, seed 42 ran for 65,536 steps and resumed twice for 131,072
additional steps each. All three checkpoints were scored against the same
five distinct requests near ±0.16 m/s. Every controller failed the stage.
The fraction column counts half-second intervals meeting all criteria.

| Controller | Translation error (m/s) | Yaw error (rad/s) | Successful intervals | Body contact time |
| --- | ---: | ---: | ---: | ---: |
| Fixed targets | 0.163 | 0.000 | 0% | 0% |
| Untrained PPO | 0.163 | 0.011 | 0% | 0% |
| 65,536 | 0.140 | 0.085 | 3.75% | 2.3% |
| 196,608 | 0.125 | 0.094 | 25% | 0.2% |
| 327,680 | 0.113 | 0.113 | 25% | 0% |

At 327,680 steps the policy moved in the requested direction for part of
each trial. On seed 20271 the target was −0.145 m/s along X. It reached
−0.63 m in eight seconds against a requested −1.16 m. Several joints
approached their stops and it lost forward motion in the last second.
The separate 3 m/s probe had 2.983 m/s mean error. Keep training at stage 1.

The five nominal trials at 327,680 steps reached the torque cap of 2.5 N·m
and a sampled speed peak of 5.06 rad/s. Total absolute joint power averaged
2.12 W and peaked at 21.43 W. Larger speeds under impact occurred at earlier
checkpoints. For a feasibility review, check saturation duration, thermal
load, estimator drift and contact assumptions again after sustained locomotion.

The local checkpoint and replay from this experiment are available with

```sh
ckpt=runs/translation/step-000327680
.venv/bin/python simulate.py --policy "$ckpt"
.venv/bin/python simulate.py --replay "$ckpt/evaluation/policy-1.npz"
.venv/bin/python train.py --resume "$ckpt" --out runs/next --steps 131072
```
