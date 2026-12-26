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

## Stage 1 after the plateau

Use the local passing checkpoint to watch the robot or start stage 2.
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
need attention. These tests cover translation from reset. Arbitrary planar
commands, turns and recovery still need training.

## Watch progress

In a second terminal run `.venv/bin/python monitor.py` from the project root.
It follows the most recently updated training CSV every five seconds. To
follow only one run, pass its output directory, for example
`.venv/bin/python monitor.py runs/next`. Add `--once` for a single reading.
Ctrl+C in the monitor terminal leaves training alone.

Watch for increasing total steps and a recently updated log. The displayed
speed and mean episode return are the last logged values and remain visible
after training stops. Higher returns can indicate improvement. Use held-out
evaluation to judge actual tracking.

## Checkpoint workflow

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

Live playback starts with positive world X translation. Use **W/S** to adjust
vx, **A/D** to adjust vy, **Q/E** to adjust yaw rate, **X** for a stop command,
**P** to push, **I** for an inverted reset, **R** for a normal reset and
**Space** to pause. Commands are requests. A weak policy can ignore them.
Trace playback shows the saved poses without recomputing the policy, ends
at the last frame, and supports **R** and **Space**.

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
to 0.05 rad. In plain mode zero action holds existing targets. The reward tracks an
exponentially smoothed planar velocity and yaw rate together. It subtracts
small normalized torque and action-change costs and a penalty ramping up
with consecutive body contact. The reward specifies no gait, side preference,
foot order or fall termination. Episodes last eight seconds. Numerical
warnings abort the run instead of supplying a training reward.

## Advancement and evaluation

[training.json](../training.json) sets the command ranges, timing, test seeds
and criteria. A checkpoint retains its own copy. Train the same stage until
the held-out report passes, then supply `--stage 2` on resume and continue
in order. Later stages retain all earlier evaluation suites.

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
stage evaluated. Check the result before advancing. The CLI permits explicit
stage selection for experiments.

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
