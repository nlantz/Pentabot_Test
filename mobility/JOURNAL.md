# Locomotion lab

Start 2026-12-29 22:01 UTC. Stop new work by 2026-12-30 22:01 UTC. Local CPU only.
The original robot, settings, spider-3 weights, benchmark source and gates are pinned at
`9790aa6`. Training, validation and final seed streams are disjoint. The final set
is reserved for a single selected candidate. A two-trial sweep is diagnostic only.
Every listed failure counts. Probes measure dispatch behavior separately from jumps.
The before column uses the best saved drive preview. That checkpoint had no other
skills. Its original sensor vector includes the configured ideal telemetry channel.
New controllers read only encoder, gyro/gravity and tip-switch samples.

## E00 · Original

Twice ran `.venv/bin/python -m mobility.reproduce`. Identical 2 s straight requests
gave 0.294 and 0.259 m/s in forward and reverse, 0.269 and 0.308 rad/s mean absolute
turning. The two-seed sweep passed 2 of 54 categories, idle and recovery. The first
full-speed validation trial averaged 14.28 W with no bus clipping. Torque requests
exceeded stall on 0.66% of joint samples. The 2 kg model has a 90 W bus, 6 rad/s
no-load speed, 2.5 Nm stall torque and 150 mm links. Current L1 geometry matches
the others, with floor friction 0.28 versus 0.9. Body-frame XY projection, leg
mounts and encoder position-then-speed ordering agreed. IMU samples are raw rad/s
in inspect and divided by ten in the policy vector. No physics edits.

## E01 · Isolate the reference

Run `.venv/bin/python -m mobility.probe original zero sweep ik0`. Each cell used
105 control ticks, including 15 idle ticks. Compare the last 65. Hypothesis was
that the 0.42 stance gain and asynchronous returns, more than neural offsets,
limited travel. Sweep scales the complete local request by 2.38 including returns.

| Candidate | 0.30 request | 1 rad/s turn | Full forward | Full yaw SD | Wobble | W |
|---|---:|---:|---:|---:|---:|---:|
| Saved shared PPO | .093 | .348 | .306 | .313 | 1.163 | 14.73 |
| Zero residual | .094 | .351 | .301 | .339 | 1.158 | 14.72 |
| Faster sweep | .231 | .834 | .467 | .607 | 1.077 | 18.77 |
| Coordinated IK | .239 | .844 | .553 | .477 | .571 | 21.30 |

Ablation supports the hypothesis. Faster returns alone increased rotation.
Test a common periodic gait with leg-local inverse kinematics, commanded angular
velocity at each foot and gyro feedback. Controller references track actual initial
encoder positions because reset offsets otherwise persist in the incremental servo.
No mass, power, material or joint limit changes.

## E02 · Tune walking and running independently

Training uses the same compiled MuJoCo model. `python -m mobility.plant` compares
the accelerated inner loop against the live trajectory and sensor vector every tick.
100 ticks agreed including 46.139737 J electrical use. Accelerated search results
never substitute for the live benchmark. See each search's numbered generation
files in `runs/mobility/search` for population, objective, random state, elapsed
seconds and resumable state. Fixed training probes are distinct from validation.

`python -m mobility.search walk1` and `python -m mobility.search fast1 --kind fast`
each evaluated 15 generations of 20 configurations on 4 randomized inputs plus
two candidates on 8 fixed inputs per generation (110,880 control ticks each).
The lower-is-better training objective dropped from 1.019 to .737 and from 5.593
to 3.571 respectively. Walk1 delivered .315 m/s forward at .30 but only .151 s
of continuous tracking. The fast blend reached .89 forward and .805 left in
training probes. Peak yaw error exceeded 1.8 rad/s. Retain speed as a lead only.
Body drag on the first cold inverted validation fell from .408 s to zero by
keeping elbows down while the knee reverses. The inverted tracking gate still failed.

## E03 · Jump and touchdown

`python -m mobility.hop hop1 --workers 2` trained 15 generations of 20 on 4
requests, with two fixed checks of 8 per generation. The resulting hop looks
promising at 50 Hz but the independent substep test found the first departure
lasted only 25 ms, with negligible COM gain. Crouching too quickly breaks contact.
Hypothesis for hop2 is that a loaded launch and explicit first-air measurement
can eliminate this. Keep the original benchmark untouched.

## E04 · Tracking spikes

At 0.3 m/s the gyro changed from -0.086 to -0.451 rad/s on touchdown. Test
smoother sinusoidal paths (wave1), then vary how early a foot finishes returning
before it lands (toe1). Linear interpolation of each requested servo increment
over its existing 20 substeps improved the turn probe from 138 to 1080 ms
continuous tracking with pair1. Straight commands still missed. No extra policy
decisions or observations were added. Output slew stays within 0.12 rad/tick.

## E05 · A common correction for yaw

The contact timing search reduced typical error but still left .48 rad/s peak
error at .3 m/s. Fit common, small yaw-joint corrections as functions of command
and leg phase. The harmonics follow the cyclic leg permutation. No table of
scenario timings or direction-specific steering is involved. Each finite-difference
update tests 25 configurations on six training inputs for 82 ticks. Both bal1
and bal2 stopped after three iterations, 36,900 ticks each, when line search
stopped improving. The worst steady yaw errors on three translation probes
went to .239, .257 and .187 rad/s with bal1. A combined turn still hit .366.
The first bal1 validation trial in each of eight walking directions passed.
The screen on 12 independent training inputs per case for puppet2 showed
12/12 sustained periods for turns and axis walking but 8/12 for arcs.
Next fit the remaining mixed-command yaw terms and test transfer to changes.

## E06 · Residual PPO comparison

`python -m mobility.train early residual1 --stage 0`. A central 96/64 tanh network
gets commands, phase, leg-local direction, encoders, switches, IMU and history.
Actions are small additive joint offsets. PPO used 512-step rollouts, 128 samples
per batch, five epochs, 0.0003 learning rate. Across ten fixed training checks
the reference scored .79461, the best residual .79503 after 4096 ticks and the
last .79092. Stopped at 28,672 ticks after six non-improving checks, about 230 s.
This did not justify deployment. Retain the checkpoint under
`runs/mobility/ppo/residual1/policy-1.zip`. Prefer the lower-error analytical
correction. PPO still remains available for alternative action representations.

## E07 · Launch and inversion

Use the same pitch and knee slew limits to keep the elbows below the body during
inversion, then limit hip pitch until the knees pass through straight. Early
release alone caused 72 ms of drag, over the 60 ms limit. The guarded version
passed three initial inverted walk and turn trials. With smooth servo targets,
the longer leg-extension path passed standing jumps but missed directional COM
rise. A coordinated angular push reversed that tradeoff. Preserve both based
on the driver's jump vector. Puppet3 passed 3/3 standing and 3/3 directional
probes, 2/3 landing-drive and 0/3 cold inverted jumps. It is provisional.

## Reproduce and resume

Run from the repository root using the venv, with OPENBLAS_NUM_THREADS=1.
Rerun exactly the same search command to load its last generation. The parameter
files live in mobility/controllers. Validation writes individual atomic JSON
records and skips completed seeds. Never reuse a candidate name after an edit
that changes its behavior. The original and the fully scored finalists should
be compared using the same validation seeds. A command with --count 2 is a
screen. The final set requires a frozen selection in mobility/selection.txt.

```sh
export OPENBLAS_NUM_THREADS=1
source .venv/bin/activate
python -m mobility.benchmark original
python -m mobility.hop hop2 --workers 2 --kind precise --trials 5 --generations 12
python -m mobility.wave wave1 --generations 22 --population 24 --trials 6
python -m mobility.landing toe1 --generations 22 --workers 3 --trials 4
python -m mobility.hop hop3 --workers 2 --kind smooth --trials 4 --generations 12
python -m mobility.hop hop4 --workers 2 --kind angular --generations 15 --population 24
python -m mobility.takeoff hop5 --workers 2 --population 24 --trials 6 --generations 14
python -m mobility.balance bal1 early --workers 2
python -m mobility.balance bal2 pair2 --workers 2
python -m mobility.assemble puppet3 --guard .285 --standing hop3
python -m mobility.arc arc1 puppet3 --workers 2
python -m mobility.sprint run1 --workers 3 --population 32 --trials 6 --generations 22
python -m mobility.benchmark puppet3
python -m mobility.report original puppet3
```
