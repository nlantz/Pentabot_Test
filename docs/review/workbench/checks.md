# Workbench verification

These checks exercise the software. No full training profile was started.
See the [reproduction commands](../../workbench.md#headless-commands) and
[owner recipes](../../workbench.md#owner-recipes-for-serious-training).

## Environment and scope

- Ubuntu 24.04.4, Intel Core i7-8650U, Python 3.12, MuJoCo 4.2.0,
  PyTorch 2.16.0 CPU and Stable-Baselines3 2.9.2. The clean local clone
  used the existing pinned virtual environment and no previous run artifacts.
- Training seed 42, validation seed 20000, held-out seed 40000, pilot seed 42.
  One seed per smoke case is a wiring check. A 360 ms trial is shorter than
  the default 500 ms sustained-speed gate. The run does not measure mastery.
- Test inputs were synthetic. The Qt checks ran offscreen through EGL. No
  physical controller, monitor latency or physical robot was tested.
- The trial data, checkpoints, reports and replay files are regenerated under
  the requested output directory. They are excluded from version control.

## Software checks by issue

| Issue | Evidence |
| --- | --- |
| #8 | `test_bench_design.py` compares the original 2 kg model at zero, neutral and moved poses on both sides, tests 8/15/16 axes, override isolation, interference, layout rejection and round trips. |
| #9 | `test_bench_power.py` checks actual actuator forces, stall, reversal, backdrive, no load, simultaneous demand, mass, brownout and timestep sensitivity. |
| #10 | `test_bench_arena.py` covers physical hazard contacts and misses, nose direction, fast sweep, spike impulse, rubber slip and release. Synthetic contact rows test jam, trade, legal roles and re-engagement. |
| #11 | `test_bench_sensors.py` checks minimal and perfect layouts, hidden-transform invariance, dropout, latency, latching and normalization. `test_bench_training.py` compares identical driver histories through training, evaluation and pilot inference. |
| #12 | `test_bench_driver.py` uses virtual layouts, tap/hold/remap and disconnect clearing. Two initialized in-flight corner approaches reach contact and land. Identical pre-command poses split into coasting, second press and brace. |
| #13 | `test_bench_preflight.py` tests the 0.55, equality and above-one friction cases, all-spike, no-spike, roof, speed, perfect sensing, validation paths and unchanged warned rollout. |
| #14 | `test_bench_metrics.py` uses synthetic substep traces. A 310 mm crossing passes the 304.8 mm goal, a 304.79 mm sample fails. It checks bypass, fall, interrupted flight, roof, stricter goals, passive bounce, climb and timeout accounting. Repeated idle evaluations agree. |
| #15 | `test_bench_training.py` runs real updates on two designs and checks interruption, optimizer restore, deterministic replay, frozen dependencies, stale artifacts, adverse rewards and the unreachable-goal stop. |
| #16 | `test_bench_desktop.py` checks editor changes, feet conversion, invalid field and saved round trip. A separate automated desktop walkthrough captured the screenshots. The background trainer interrupted at step 16, resumed to step 32, then the editor compared the runs. |
| #17 | `test_bench_play.py` checks pause, rematches, no contact and tally logic. Short PPO rounds against each spinner, the target and empty cage replay from saved poses and re-simulate from commands. |
| #18 | `workbench smoke` combines a matched 90 W and 6 W pair, a mixed design, checkpoint loading, command checks, evaluation, candidate export, comparison and replay. |

## Interpretation

The mixed example uses perfect information explicitly. The other two use
encoders only and deliberately request 100 m/s. Both have the same two
eight-step batches and interruption schedule. The mixed set uses one
16-step batch for each of drive, launch, wall, brace, climb and attack.
The smoke run records each task's actual request counts in `smoke.json`.
In particular, an airborne strike scenario means the driver requested a
jump followed by a strike. Only measured airborne impact can qualify.

The short rounds started far enough apart to produce no weapon contacts.
The hazard and trade tests above provide independent scoring evidence.
No successful learned obstacle clearance, wall jump, climb or attack
is claimed. A physical bound would need independent analysis under the
actual design assumptions.


## Recorded results

The clean checkout at `2e9b02e` passed 193 tests in 43.05 s. The legacy
subset passed 141 tests alone. Two existing Gymnasium warnings concern the
legacy observation space's unbounded limits. Loading CAD and running PPO in
one interpreter also produced nanobind teardown warnings, so the test runner
now starts the five [PPO checks](../../../tests/ppo_checks.py) in a separate
process, as the desktop does. The isolated run passed all 189 top-level
tests in 45.28 s, including that five-check subprocess. The native cleanup
warning did not recur.

The integrated smoke command took 36.9 s with 128 PPO training steps.
The 90 W and 6 W runs each completed 16 steps including a boundary restart.
Both passed one recovery case out of three drive trials. Neither sustained
the implausible speed. The mixed controller received the following results.

| Skill | Dispatched training steps in the batch | Held-out successes / eligible cases | Excluded probes or diagnostics |
| --- | ---: | ---: | ---: |
| Drive | 16 | 1 / 3 | 0 |
| Launch | 12 | 0 / 1 | 1 |
| Wall | 1 | 0 / 1 | 2 |
| Brace | 9 | 0 / 1 | 0 |
| Climb | 9 | 0 / 1 | 0 |
| Attack | 16 | 0 / 2 | 2 |

All five 20-frame replays agreed with their scores, actions and poses.
Observed headless real-time factors ranged from 0.69× to 1.04× and
mean dispatch plus inference took 0.74–0.93 ms per frame by scene.
The offscreen Qt walkthrough measured 10.6 rendered frames/s, 0.21×
real time including startup, replay and camera changes, and 3.0 ms mean
synthetic key callback to control tick. These brief measurements include
host load. They do not predict physical input-to-screen latency.
