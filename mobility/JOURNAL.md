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

## E08 · High-speed tracking and steering

The first high-speed search tuned yaw harmonics and stroke geometry separately.
Twenty training probes at full stick with sprint1 averaged .848 m/s forward and
.243 rad/s mean absolute yaw. They spent 384 ms per 1.2 s window off the floor.
No continuous half-second passes. Splaying the legs toward a transverse stroke
(sprint2) brought this to .878 m/s and 283 ms of flight but .556 rad/s absolute
yaw on 24 probes. Reject that tradeoff. Test alternating opposing foot pairs
with the least favorable leg taking a shorter stroke (trot1). Keep all original
gates, even when an airborne interval contributes speed.

The human recording is a development input. Re-drive with
`python -m mobility.human original puppet3 puppet5`. Use the last velocity at
each 20 ms tick for this comparison. The original commands were issued under
different weights. The before column re-simulates the saved spider-3 preview.

| Controller | Speed | Mean absolute lateral | Mean absolute yaw °/s | Peak tilt ° | Mean W |
|---|---:|---:|---:|---:|---:|
| Original | .256 | .055 | 14.88 | 5.78 | 12.80 |
| Puppet3 | .799 | .068 | 36.21 | 9.55 | 19.53 |
| Puppet5 | .788 | .077 | 17.22 | 9.95 | 20.87 |

Puppet5 reduced oscillation but drifted 28.5° during a long left input.
`python -m mobility.drift puppet5` showed mean sampled IMU rates consistent
with substep yaw. The feedback integrator leaked 3% per tick. Test a slower
leak and stronger rejection of persistent turn bias during fast translation.

## E09 · Wall, corner and transitions

Add tip load, slip and local motor work to the training recorder only. Fit the
front reach after a deliberate second press (wall1) and separately try two
outward supports on an explicit hold (corner1). A press during flight starts
a push attempt within the configured push window. Power to an already loaded
front foot requires that second edge. Coast after a sensed touch with no edge.
Puppet5 achieved .668 Ns, .128 J and .504 m/s outgoing on one wall-drive input,
but the first flight measured 1 ms. The overall movement failed. Two-wall
support lasted only 8 ms in a jump-to-brace example. The static force
constraint in LIMITS.md motivates reporting dynamic contact separately.

The cold inverted trajectory hit brief contact gaps during knee extension.
Changing the transient pulse (flip1) plateaued at 1.80 loss after improving
from 2.15. Do not deploy. In the 20-heading training screen, the first flight
of puppet3 cleared the time and rise checks in 20 standing trials, 14
directional trials, 12 landing-drive trials and zero running and cold inverted
trials. Puppet4 improved the two middle counts to 16 and 14. These are partial
diagnostic checks. Test a smoother loaded press and a different transfer
from already-moving joints. The combined turn search adds separate harmonic
corrections for both turn signs. An arc1 training screen sustained only
27/32, mainly from brief yaw spikes and floor contact gaps. Tune vertical
timing and steering for the combined input while preserving the standalone
walk and turn.

```sh
python -m mobility.sprint run2 --kind splay --workers 2 --population 24 --trials 5 --generations 22
python -m mobility.sprint trot1 --kind trot --workers 3 --population 28 --trials 6 --generations 25
python -m mobility.surfaces wall1 --kind wall --workers 2 --population 14 --generations 9 --trials 8
python -m mobility.surfaces corner1 --kind corner --workers 2 --population 14 --generations 9 --trials 8
python -m mobility.unfold flip1 --workers 2 --population 18 --generations 12 --trials 8
python -m mobility.press hop6 --workers 2 --population 20 --generations 18 --trials 12
python -m mobility.coupled curve1 --workers 2 --population 16 --trials 10 --generations 14
python -m mobility.assemble puppet5 --base arc1 --guard .285 --standing hop3 --speed run1 --jump hop5 --wall wall1 --corner corner1
python -m mobility.steer steer1 --workers 2 --population 14 --trials 6 --generations 12
python -m mobility.transfer approach1 --workers 2 --population 20 --trials 9 --generations 15
python -m mobility.train puppet5 residual2 --stage 3 --patience 8 --rounds 36
```

## E10 · High-speed follow-up and flight measurements

Puppet6 slowed bias decay and increased proportional tracking. The long human
recording reached .765 m/s, .067 m/s lateral and 19.71°/s mean absolute yaw.
The speed and angular speed regressed relative to puppet5. Reject steer1.
The paired-leg high-speed gait averaged .902 m/s in 24 probes but .339 rad/s
yaw and 373 ms without floor contact per command, with 0/24 sustained passes.
Test a compensating vertical oscillation (support1), then independent yaw
and reach trajectories for transverse leg pairs (cross1).

The second PPO search used 57,344 steps in 551 s and terminated after eight
non-improvements. Its best stage 3 score was −.09887 at 24,576 steps versus
−.11236 at the starting gait. Evaluate that checkpoint under the original
physical gates. No extra network inputs.

| First flight reaches rise and duration thresholds on 28 training inputs | Directional | Landing-drive | Running | Wall approach |
|---|---:|---:|---:|---:|
| Puppet5 | 23 | 20 | 0 | 5 |
| Puppet6 | 26 | 26 | 0 | 4 |
| Puppet7 | 26 | 26 | 0 | 14 |

This diagnostic omits landing and wall work, and the 10 mm rise check is
unnecessary for wall jumps. No impact on the actual verdicts. A moving launch
using approach1 blends loaded and raised legs differently. It extended wall
approach flights but did little for running. An inverted press with nearly
straight knees briefly left the floor before takeoff and landed on the body.
Test a staggered knee sweep with a shorter catch (flip2). For drive transitions
tune timing to reduce the longest interruption after incoming random commands.

The compute ledger is regenerated by `python -m mobility.ledger > mobility/COMPUTE.md`.

```sh
python -m mobility.assemble puppet6 --base arc1 --guard .285 --standing hop3 --speed run1 --jump hop6 --wall wall1 --corner corner1 --curve curve1 --steer steer1
python -m mobility.assemble puppet7 --base arc1 --guard .285 --standing hop3 --speed run1 --jump hop6 --wall wall1 --corner corner1 --curve curve1 --transfer approach1
python -m mobility.jump_screen puppet5 puppet6 puppet7 --count 28 --workers 2 --cases running directional landing_drive wall
python -m mobility.sprint support1 --kind support --workers 2 --population 26 --generations 30 --trials 6 --patience 6
python -m mobility.backstroke flip2 --workers 2 --population 28 --generations 32 --trials 10 --patience 8
python -m mobility.transverse cross1 --workers 2 --population 32 --trials 9 --generations 42 --patience 8
```

## E11 · Intermediate speed and loading

On 32 paired random training probes the PPO correction changed mean speed by
+.001 m/s and mean absolute yaw by −.001 rad/s. It still had 0 sustained full-speed
and 6 analog passes. On the longer recording it regressed to .744 m/s and 20.73°/s
mean yaw. Preserve the weights for reproduction, exclude them from the main controller.
The support1 gait reached .928 m/s, .053 m/s mean absolute lateral speed and
.237 rad/s mean absolute yaw on 36 randomized full-speed requests. It spent
356 ms per request without ground contact. Speed tracking held on 20/36, yaw
on 3/36, support on 0/36. Test the full gait on real command changes and try a
dedicated intermediate-speed branch (mid1). Analog control at .49 m/s otherwise
saw .73 rad/s peak yaw error and 76 ms airborne.

The second inversion extension stopped at 9 generations. The first departure
averaged only 1.33 ms on 36 cold inverted jumps. This suggests an issue during
the knee reversal before the press. Inspect that transition independently.

```sh
python -m mobility.refine walk2 --kind walk --workers 2 --trials 14 --population 26 --generations 32 --patience 8
python -m mobility.refine curve2 --kind curve --workers 2 --trials 14 --population 26 --generations 32 --patience 8
python -m mobility.liftoff hop7 --workers 2 --trials 14 --population 30 --generations 35 --patience 8
python -m mobility.middle mid1 --workers 2 --population 32 --trials 12 --generations 40 --patience 8
```

## E12 · Simultaneous loss of support

Training checks used 1.4 s at constant speed across eight bearings. Puppet7 at
.30 m/s never lost ground contact. At .50 m/s it lost 53 ms on average, with
.05 mm peak clearance. At 1.0 m/s it lost 330 ms, with 1.27 mm peak clearance.
Supported lost 254 ms at full speed, with 110 ms in gaps below .1 mm. Even
these short losses break continuous tracking. Test staggered support and a
distinct fifth-leg phase (stagger1). Include every gap.

Supported on the human recording averaged .840 m/s, .060 lateral, 20.61°/s yaw,
8.14° maximum tilt and 18.43 W. The long left input ended with 2.1° drift and
no wall ticks. The final reverse rotated −29.8° and contacted a wall on 16 of
110 ticks. All commands remain in the averages. The 2-seed validation screen
passed 36/54 categories twice. Uninterrupted run tracking averaged just 91 ms
even at a mean of .973 m/s. High speed and reliable control differ substantially.

## E13 · Separate first departure from later motion

The controller with approach1 produced enough airtime on 37 of 60 randomized
wall inputs. It executed a push on 12, with only 5 sufficient work measurements
during the first flight. On 36 jump commands during longer driving sessions,
25 first flights reached 60 ms. The longest departure would have yielded 36.
The first departure remains the one scored. Full-speed takeoffs lost contact
a median of 8 ms after the button and the later push averaged 5.2 mm rise. Test
a switch- and velocity-conditioned transition instead of a fixed interception
of the moving pose (approach2).

Attempting to roll more gently onto the feet when inverted (flip3) led to
0/16 inverted jump successes. A first 1 ms departure occurred in 80/80 training
probes. A later 192 ms flight averaged 28.3 mm gain. Reject the change. Also
reject the decoupled yaw sweep (hop7). It missed the 10 mm rise requirement in
most trials and passed 0/16 directional and 1/16 landing-drive live trials.
Test a sequence of joint increments around hop6 with additional emphasis on
worst-case rise (hop8). Hop6 cleared the flight subtest on 77/80 directional
and 70/80 landing-drive training inputs. Tests retain the actual landing gate.

## E14 · Command changes

Walk2 ended on a plateau after 16 generations. Curve2 stopped after 10. In a
paired 36-trial training comparison, sustained movement on the reversal's
second leg improved from 34 to 36 and the direction change went from 35 to
36. An arc starting from idle improved from 32 to 35 overall. Turn-to-arc
improved from 33 to 34. Arc-to-turn had 33 acceptable incoming arcs versus
32 previously. Recheck all movements in the live benchmark (puppet8).
The offscreen pilot test exercised speed presets, two decreases, one increase
and a held jump. It caught a wrong scene property in the HUD, fixed before
the successful retest. A fresh inverted start retained its orientation while
settling. UI feedback is observational and does not change the controller.

```sh
python -m mobility.loading puppet7 supported
python -m mobility.sequence puppet7 supported --count 60 --cases wall running inverted_jump --workers 2
python -m mobility.sequence puppet7 --count 18 --cases session --workers 2
python -m mobility.pivot flip3 --workers 2 --population 32 --generations 38 --trials 12 --patience 9
python -m mobility.overlap stagger1 --workers 2 --population 36 --trials 10 --generations 45 --patience 9
python -m mobility.planting approach2 --workers 2 --population 28 --trials 15 --generations 36 --patience 9
python -m mobility.pulse hop8 --workers 3 --trials 20 --population 30 --generations 44 --patience 9
python -m mobility.check puppet8 --count 36 --workers 2 --cases arc reverse change stop turn_arc arc_turn idle_arc arc_straight inverted
```

## E15 · Full baseline, command authority and speed

Original completed all 864 validation episodes, passing idle and recovery in
16/16 and failing every other movement on every trial. The early Puppet3
controller completed 22 categories at 16/16 including all eight walk headings,
standing jumps, stopping and turning. The first three trials per category
of Puppet8 passed 37 categories. See DEVELOPMENT.md for individual counts.

Cross1 reached .926 m/s forward on 36 randomized heading requests with .356 rad/s
yaw, 407 ms unsupported and no sustained runs. It did worse on both rotation
and contact time than support1. Reject that variant. Mid1 reached 8/16 live
analog passes and still 0/16 runs. The two most promising options are mid1 for
intermediate speeds and support1 for full-speed movement. Test them together.
To reduce speed demands on individual actuators, also test orienting all five
legs obliquely, including the one closest to the stick direction (fan1).

Test another PPO action representation. A shared 48/32 network produces three
filtered offsets per leg. Each leg sees encoders, angular velocity and down
direction, commanded movement in its local frame, tip switch, phase, contact and
IMU history and its own last offsets. The critic receives the entire concatenation.
Use 1024-tick rollouts, batch 128, 5 epochs, 0.00045 learning rate and stop after
12 fixed training checks without a gain of .0005. Verify each plain export against
the PyTorch actor. Checkpoints and results live in runs/mobility/ppo/legs1.

## E16 · Hold, press and landing

Start1 begins shoulder sweeps from existing loaded feet while the knee reversal
finishes. The 80 inverted walking probes all sustained tracking and averaged
38 ms to initial response. Hop8 shapes four separate pitch and knee increments.
Its physical validation passed 15/16 directional inputs and 16/16 landing-drive.
One departure at 84 ms lasted only 1 ms. First-flight duration and rise on 80
development probes succeeded 76 times for directional and 79 for landing-drive.
Combining approach2 with the paired stance raised wall flight duration passes
from 38 to 44 of 60. Only 7 of those 60 generated adequate push work during
the first flight. Running starts still suffer early takeoff gaps. Try sensing
a front-only reach when one foot meets the wall before the others leave the
floor. Do not energize a wall push without a fresh edge. For held commands,
regulate extension based on measured toe position and the contact switch
instead of always setting full span.

```sh
python -m mobility.compliance corner2 --workers 2 --population 26 --generations 26 --trials 16 --patience 7
python -m mobility.fan fan1 --population 44 --workers 3 --trials 12 --generations 56 --patience 10
python -m mobility.train_shared supported legs1
python -m mobility.rebound wall2 --workers 3 --population 32 --trials 24 --generations 30 --patience 8
python -m mobility.firststep start1 --workers 2 --population 16 --trials 16 --generations 19 --patience 6
python -m mobility.compose puppet9 --speed support1 --middle mid1 --pulse hop8 --start start1 --planting approach2
python -m mobility.benchmark puppet9 --workers 3
```

## E17 · Sustained motion, release and steering

The full validation run of Puppet8 passed 27/54 categories. The remaining
arc interruptions recur near the full 372 ms gait period at the high end
of the familiar walk speeds. Test the exact circular trajectory of a planted
foot in the rotating body frame, then shorten the stance of whichever leg
is moving fastest (bend1). Fan1 reached .938 m/s but .410 rad/s yaw on
48 run probes. Stagger1 reduced unsupported time on the eight-heading check
to 165 ms per 1.4 s, yet increased mean yaw from .245 to .319 rad/s. Neither
passed sustained runs. Reject both as full replacements for support1.

A fourth experiment on inversion held a ready stance near straight knees
before motion, to let tip loading settle. No takeoff reached 60 ms on 80
probes. The held posture regressed inverted turns from 16 to 10/16. Reject.
The early shoulder sweep (start1) passed inverted walk and turn 16/16,
running and inverted jumping 0/16. Keep it for ordinary inverted responses.

Puppet9 on the human recording reached .852 m/s, .055 m/s lateral, 18.26°/s
yaw, 7.49° peak tilt and 18.12 W. The net heading change was +49.2° despite
no requested yaw or wall contacts. About 36° accumulated during neutral
intervals. Angle estimated from the 50 Hz gyro agreed within 2° per segment.
Test yaw damping through the return to neutral and heading-error feedback
using short mixed commands and random durations (heading1).

## E18 · Landing and inputs

In contact probes the shorter release pulse (hop9) reached duration and rise
on 159/160 directional trials and 158/160 landing-drive trials versus 155 and
156 with hop8. Live validation gave 16/16 and 15/16 versus 15/16 and 16/16.
Keep both to compare on larger independent development samples. The contact
regulated hold (corner2) increased the longest two-wall stance from 2 to 22 ms
during 16 brace trials. The configured minimum is 240 ms. None of the seven
corner categories passed in any of the 112 live trials. The maximum measured
rise on the simultaneous two-wall climb trial was 0.26 mm.

Rebound1 gave 1/16 wall-drive but regressed directional jumps to 2/16.
Applying the changed reach only on the second deliberate jump command plus
the newly trained transition and release pulse restored directional jumps to
16/16 and produced 1/16 wall, 5/16 wall-drive, 16/16 in each negative probe.
There were zero push activations across 300 additional training probes with
early, late or missing presses. For 100 regular wall probes 55 produced a
push. Only 22 reached the impulse threshold within the first flight.
Some releases coincided with ground contact even after strong impulses.
Test ending the push earlier and coordinating landing height with the IMU.

## E19 · Continuous sessions

Long sessions with Puppet9 had up to 104 ms of body contact. The neutral-stick
brace spread all five feet to .329 m and returning pitch joints outran the
knees. Keep the hold, use a .275 m spread without a direction, slow the leading
axes to the speed of the limiting joint and clear the old *command filter*
on release. Fold1 eliminated body drag in 16 sessions and passed 5. The
remaining failures involve first departures and curved motion. Test braking
the actual stride before a jump requested with no stick deflection (coast1).
With a deflected stick, leave the directional launch alone.

```sh
python -m mobility.release hop9 --workers 3 --population 18 --trials 48 --generations 24 --patience 7 --seed 1107345
python -m mobility.rest flip4 --workers 2 --population 26 --generations 32 --trials 12 --patience 8
python -m mobility.bend bend1 --workers 3 --population 26 --generations 34 --trials 18 --patience 8 --seed 1105821
python -m mobility.inspect_session puppet9 --validation --indices 0 1 2 3
python -m mobility.retract fold1 --population 14 --trials 12 --workers 2 --generations 18 --patience 5
python -m mobility.heading heading1 --workers 3 --population 26 --trials 12 --generations 35 --patience 9 --seed 1108317
python -m mobility.kickoff unload1 --population 24 --workers 3 --trials 32 --generations 26 --patience 8 --seed 1112220
python -m mobility.coast coast1 --workers 3 --population 24 --generations 26 --trials 18 --seed 1102843 --patience 7
```

## E20 · Servo interpolation and measured load

Tested zero-mean, monotone acceleration ramps within the existing 20 ms
servo increment. Verified the original per-axis endpoint, rate limit, live
joint state and native rollout agreement. On 32 full-speed paired headings
the best mean uninterrupted tracking interval rose from 83.5 to 90.8 ms,
while unsupported time changed from 344 to 342 ms. The fanned stance
regressed in contact time. This does not justify deploying the shaping.
Try setting hip and knee targets using estimated vertical Jacobians and
stance-dependent motor loads, aided by gyro and encoder velocities.
Use an integer number of decisions per gait cycle to reduce timing variation.

```sh
python -m mobility.shape puppet9 fanned overlap1 --workers 2 --count 32
python -m mobility.pressure load1 --workers 3 --population 38 --trials 14 --generations 42 --patience 9
```

## E21 · Retain the common gait as a reference

The complete Puppet9 validation passed all 16 trials in 29 of 54 categories.
Rebound3 tested whether a shorter release after a deliberate wall press would
improve separation. Wall remained at 1/16 and wall-drive fell from 5 to 4.
Keep Rebound2 available for comparison. At 458,752 steps the shared leg PPO
on the paired running gait improved 36 training runs from .928 to .942 m/s
and reduced mean absolute yaw from .237 to .204 rad/s. The time without
support fell from 356 to 350 ms. Zero sustained passes. Test transfer after
further training. On the human trace its mean absolute yaw was 18.91°/s.

A cold inverted launch probe (training index 5712) showed the knees still
turning at the press. Body vertical speed was −.326 m/s, then +.512 m/s
60 ms later. Intermittent loss of all support broke the first departure
even though the subsequent body peak reached 164 mm. Try a controlled
extension referenced to the measured pitch plus half-knee angle, with
angular-rate compensation and separate leveling on the loaded toes.
Test mid-speed heading correction independently on a randomized set
of commands between .40 and .61 m/s. Each iteration uses 22 settings
over 16 commands of 82 ticks. Full validating runs always use the live plant.

```sh
python -m mobility.harmonics trim1 --kind puppet9 --seed 1114811 --generations 12 --workers 2 --trials 16
python -m mobility.rollout flip5 --seed 1113495 --population 30 --generations 36 --trials 18 --workers 2 --patience 9
```

## E22 · Braking, intermediate speeds and cornering

Heading1 reduced the net angle on the recorded drive from 49.17° to 3.50°.
Mean absolute angular rate rose from 18.26 to 24.66°/s, with speed falling
from .852 to .805 m/s and more lateral slip. Retain for further experiments
only. Trim1 stopped after six finite-difference iterations. Loss on the 16
fit commands fell from 1.412 to 1.326. The 150 training probes from index
4050 declined from 45 to 43 sustained analog passes, with mean absolute yaw
changing from .173 to .172 rad/s. Reject it. Bend1 only passed two of the
seven arc categories on all 16 trials. In the reference data, a combined
movement often dropped out of tracking once per cycle at .34 m/s and above.
Try adapting the step rate and stride length to combined demand. For fast
motion, test a smooth reversal and double frequency on the leg most closely
aligned with the command to cover the gaps between pairs.

```sh
python -m mobility.relay relay1 --seed 1116255 --workers 3 --population 44 --trials 16 --generations 55 --patience 10
python -m mobility.curvature curvature1 --seed 1118420 --workers 3 --population 32 --trials 21 --generations 42 --patience 9
```

## E23 · Random driving, inverted extension and jump preparation

Coast1 achieved a long first flight on 46/72 presses, compared with 71/72
if later flights were included. Only first departures count. Session score
4/16 versus 5/16 for Return1. Reject. Test returning the feet through a
cubic deceleration with separate gains for loaded and returning legs.
Flip5 resulted in 100/100 longer hops averaging 23.9 mm of COM rise, preceded
by 1 ms first departures averaging .223 mm. Zero valid jumps. At training
index 5712 the first loss of contact occurred 36 ms after the press, with
19.7 micrometers of clearance and +.16 m/s body velocity. Multiple tips
were loaded again by 40 ms. Test an alternative inverted idle stance that
keeps the lower leg nearly horizontal and extends the knee under a bent
upper leg, avoiding the almost straight leg during the initial impulse.

The tied leg actor stopped improving after 60 rounds, with 12 more rounds
as a plateau check. Its 589,824 training steps ended with best fixed
score −.39994. The 36-trial upright run check improved to .942 m/s,
.205 rad/s and 343.5 ms total loss of support, still 0 sustained passes.
A single command trace can give a misleading picture of net yaw. The
new random route test issues ten commands with varied brakes and reversals,
including turns and inverted starts. Over 48 drives without any wall touches,
mean absolute endpoint heading errors were 29.95° (Puppet9), 4.97° (Braked),
5.71° (Stabilized), 32.65° (Legs-first), 4.34° (Cloud) and 4.87° (Bracedlegs).
Cloud used the earlier tied actor and 40% feedback strength. Its steady
speed error was .112 m/s vs .107 for Puppet9. Try the later PPO checkpoint
with several feedback strengths. These are development probes only.

```sh
python -m mobility.gather gather1 --workers 2 --population 26 --trials 18 --seed 1114362 --generations 30 --patience 7
python -m mobility.driving puppet9 braked stabilized legs-first cloud bracedlegs --count 48 --workers 2
python -m mobility.driving legs1 ppo3 gyro1 gyro2 gyro3 --count 48 --workers 2
python -m mobility.perch flip6 --seed 1119823 --workers 2 --population 26 --trials 20 --generations 32 --patience 8
```

## E24 · Combining learned and classical steering

The 60th PPO checkpoint combined with Rebound2 (PPO3) reduced steady route
speed error to .097 m/s. With 24%, 45% and 71% of the additional heading
feedback (Gyro1, Gyro2, Gyro3), the endpoint errors fell from 29.2° to
6.0°, 4.4° and 4.4° respectively. The 24% variant had .107 m/s speed error
and a 7.43° mean peak tilt, with no wall touches in 48 drives. On the user
recording it gave .858 m/s with 5.88° net yaw, versus .826 and 5.38° at 45%.
Use the 24% candidate in a complete validation. In the 64-command run screen
it achieved .925 m/s but still had 338 ms mean total loss of support and
0/64 sustained passes. Gather1 achieved 35/72 first departures over 60 ms
and 3/16 live sessions. Reject it. Try an earlier push on deflected-stick
jumps. A separate shared PPO experiment corrects foot placement at intermediate
speeds, progressing from .405–.545 m/s to .405–.700 m/s over 32 rounds.
The inverted and upright training probes use the full range throughout.

```sh
python -m mobility.benchmark gyro1 --workers 4
python -m mobility.train_shared gyro1 feet1 --mode feet --rounds 160 --patience 18
python -m mobility.spring spring1 --workers 3 --population 36 --trials 24 --seed 1111265 --generations 48 --patience 9
```

## E25 · Speed handoff and support

Adaptive1 tracked 92 of 96 training arcs continuously but only passed 1/7
arc categories in all 16 live trials. Flip6 passed 16/16 inverted walks
but only 3/16 inverted turns and 0/16 jumps. Its longer flight averaged
5.89 mm rise. Reject the changed rest posture and check jumps in a warm
continuous drive as a separate diagnostic. Relayed reduced peak yaw to
.682 rad/s at speed but lost contact for 382 ms per trial. Load1's vertical
load compensation reduced unsupported time to 291 ms and mean yaw to
.192 rad/s while reaching .946 m/s. No sustained passes. On the human
trace its yaw rate rose to 25.2°/s, so keep it out of the default.

Speed-binned analysis of 150 commands revealed a severe dip. Between .63 and
.695 m/s, Puppet9 averaged .397 m/s with 1.271 rad/s mean peak yaw. The
controller was indefinitely averaging different phase patterns. Switch1
uses a timed handoff with hysteresis and a single pattern once settled.
On these 13 commands it reached .633 m/s and reduced mean peak yaw to
.565 rad/s. Air time rose from 195 to 253 ms. Overall across 150 probes
the count with continuous forward and lateral tracking rose from 113 to
133, but only 48 held all bounds versus 45 before. Try fitting the middle
gait separately. Investigate a transfer of support from the rear feet to
the contacted walls during an explicit climb, while brace has its own
smaller stroke. The expanded 14-test device, physics and control suite passed.

```sh
python -m mobility.check switch1 --workers 2 --count 150 --start 4050 --cases analog
python -m mobility.handoff middle2 --seed 1124783 --workers 2 --population 42 --trials 18 --generations 52 --patience 10
python -m mobility.corner corner3 --seed 1120234 --population 30 --trials 24 --workers 3 --generations 40 --patience 9
python -m mobility.warm gyro1 --workers 2 --count 32
```

## E26 · Mixed-command validation and first departure

Gyro1 passed 29/54 categories in all 16 trials. All eight walking directions,
inverted walking and turning, reversals and stops passed. Sessions passed 5/16,
wall-drive 5/16, wall 1/16 and landing-drive 15/16. The human trace included 23
wall-contact ticks on Gyro1 versus none on Puppet9. The 48 route probes did
not have wall contact and support the drift finding independently. Set Gyro1
as the development default. It combines Rebound2 and the best saved Legs1
shared actor. Scale Heading1 correct, speed, brake, damp and spring by .24.
Interpolate decel by .24 from the base command filter to Heading1 decel.
Use `python -m mobility.pilot rebound2` to compare the previous default.

Spring1 increased first-flight duration passes from 59 to 72 on 100 wall
probes but only seven cleared 10 mm COM rise. Validation wall-drive regressed
to 2/16, wall to 0/16. Reject it. A warm inverted stance yielded only 2/32
controlled jumps after idle and 26/32 after driving. The live sample for
training index 6450 showed no contact force at 161 ms, but the lowest point
was still 1.24 micrometers below ground. At 162 ms it was 4.34 micrometers
above ground. The frozen flight test requires loss of floor force and positive
clearance on the same step. It correctly remains a recorded failure under
that definition. Investigate greater launch speed and a cleaner release.
For the cold start, test three stationary supports while two free legs reverse.

```sh
python -m mobility.vault vault1 --workers 3 --population 22 --trials 20 --generations 35 --seed 1125573 --patience 8
python -m mobility.tripod flip7 --seed 1123195 --workers 2 --population 30 --trials 16 --generations 40 --patience 9
```

## E27 · Warm jumps, wall forces and trajectory correction

The 14 control and plant tests passed again on Gyro1. Five recordings,
including failed runs and obstacle jumps, reproduced tick-for-tick.
Changing the shoulder and knee pulse (Vertical1) increased mean COM rise
from 10.87 to 12.73 mm on 16 standing trials. After an inverted start
and ordinary settling, the separate warm jump probe improved from 2 to 30
of 32 controlled departures. After driving it improved from 26 to 31. The
cold inverted jump still failed 16/16, and full sessions dropped from 5 to 4.
Retain the new pulse for inverted jumps after the knee roll. Flip7
retained both inverted walking and turning at 16/16, yet failed every cold
jump. The longer secondary flight averaged just 52.5 ms. Reject that roll.

Weightshift increased mean two-wall hold from 5.5 to 19.9 ms on Climb,
peak from 16 to 54 ms and maximum rise from .26 mm to 6.35 mm against
180 mm requested. No successful corner trials. Check a stronger reach
bound including the measured incoming momentum. Feet1 plateaued at
327,680 PPO steps with best fixed score .269 versus .161. It achieved
53 sustained trials of 150 analog training probes from index 4050.
Test earlier entry to a slower pair gait tuned at .58 to .80 m/s.
Investigate a shared displacement actor on the pressure-compensated
fast gait using a reward that includes uninterrupted tracking duration.
Test a shoulder response model identified using small commanded reference
changes. Finally try landing all five toes at a common height without
first returning them to neutral when braking for a jump.

```sh
python -m mobility.cruise cruise1 --workers 3 --seed 1126287 --population 42 --trials 16 --generations 52 --patience 9
python -m mobility.ripple ripple1 --kind curve/gyro1 --workers 3 --trials 168 --generations 15 --patience 4 --seed 1751262
python -m mobility.train_shared load1 race1 --mode race --rounds 135 --patience 16
python -m mobility.table table1 --workers 3 --seed 1128367 --trials 20 --population 32 --generations 41 --patience 9
python -m mobility.cone weightshift --workers 2
```

## E28 · Keeping speed through the handoff

Switch2 raised analog sustained tracking to 56/150 and speed plus lateral
tracking to 136/150 on the development probes from index 4050. At .435 to
.500 m/s it held all bounds on 6/7, and from .500 to .565 on 8/16. The
slower pair gait (Cruising) reduced total unsupported time per analog
trial from 149 to 92 ms but only 97/150 held speed and lateral bounds.
Its 48-route mean heading error was 40.5°. Test combinations with the learned
gyro correction and independent foot actor. Table1 improved the first
departure count to 53/72 during mixed sessions and matched the reference
5/16 complete sessions. No session regressions justify adding this branch
without further evidence.

A phase trace at full speed on Load1 showed .55 and .70 fractions of
unsupported samples in two successive handoffs of 20 ms each. During one
exchange, body speed changed from 1.13 to .88 m/s and yaw from −.28 to
+.30 rad/s in 60 ms. Test cyclic height curves for each pair with a separate
short sweep for the fifth leg. In parallel, Ripple1's identified response
explained .80 to .83 of the yaw variance caused by small shoulder reference
changes. Across 96 development arcs it sustained heading on all 96 but
combined tracking on 93. During Arc to Turn that fell to 87. Test optimizing
continuous support around this controller. Compare a new moving launch trained
on both open ground and deliberate wall presses.

```sh
python -m mobility.stride_jump contact1 --workers 3 --trials 48 --population 38 --generations 48 --seed 1134162 --patience 10
python -m mobility.coverage coverage1 --workers 3 --population 28 --trials 39 --generations 37 --seed 1136284 --patience 9
python -m mobility.support flow1 --workers 3 --population 56 --trials 20 --generations 70 --patience 11 --seed 1138812
python -m mobility.assemble_drive unify1 --arcs ripple1 --wall corner3 --inverse vault1
python -m mobility.assemble_drive unify2 --base unify1 --mid middle2
python -m mobility.assemble_drive unify3 --base unify2 --feet feet1
python -m mobility.assemble_drive unify4 --base unify2 --cruise cruise1
python -m mobility.driving unify1 unify2 unify3 unify4 --count 48 --workers 2
```

## E29 · Assessing carry-over

Moving3 passed 2/16 wall jumps and 3/16 wall-to-drive, with 0 powered pushes
on the three negative live inputs over 16 trials each. This reduced wall-to-drive
success versus 5/16, so leave it out. Ripple1 passed 15/16 on single arcs,
14/16 on turn-to-arc and 15/16 on arc-to-turn. Unify2 cut multi-command mean
steady speed error from .107 to .097 m/s with endpoint heading error 6.12°
versus 5.71° on Unify1. The first foot PPO changed that to .097 and 6.26°
on Unify3. Cruising gait interpolation worsened it to .102 and 7.47°.
Race1 improved mean absolute yaw to .188 rad/s on 96 full-speed probes and
reduced mean unsupported time to 272 ms. Still zero sustained passes, and
33.75° mean absolute endpoint error on the 48 randomized routes. The recorded
human inputs alone gave a misleading .61° net error. Check the effect of
steering this controller with the same feedback, independent of the recording.

In a session probe, Table1 sustained the first jump after 17 of 18 turns,
9 of 20 straight commands, and 7 of 13 arcs. Coast1 managed 12, 11 and
3 respectively. Try a hierarchical policy predicting the relative success
of the four brakes from the measured posture and leg phase at the press.
Every training example begins at spawn, with the same commands re-driven
separately through each brake. The model has no access to future commands
or to simulation data beyond the same IMU, encoders and switches.

```sh
python -m mobility.braking unify2 choose1 --workers 3 --batches 96
python -m mobility.ripple ripple2 --kind medium/switch2 --workers 2 --trials 130 --generations 12 --patience 3 --seed 1758491
```

## E30 · Selecting a brake from live measurements

Choose1 learned from 6,144 driven starts and four responses per start in
3,724 seconds. On the first 512 drivers reserved for early stopping, the best
individual response gave 74.2% usable first departures. Some response worked
in 94.9%. The model selected a working one in 85.9% (epoch 47). The 84 other
training sessions gave 144/168 first departures of at least 60 ms, up from
124 on Unify2. Complete live sessions passed 8/16 versus 5/16 on Gyro1.
Try more samples and a comparison with three predictors using encoder-derived
tip velocity, gap and joint lag. Select based on live outcomes. The approach
is for a jump command without a stick deflection while already moving.

## E31 · Changing the steering correction with speed

Coverage1 retuned the low-speed curved stroke with Ripple1 applied. It stopped
at the plateau rule after 28 generations. Covered passed 111/112 validation
arc trials, missing one arc-to-straight, and 4/16 complete sessions. Drive1
carries these corrections into Unify3. The additional fast arcs failed on
both sides of the body, but the half turn and inverted slow arc, stop and
reverse each passed 16/16. A fast approach, then stop, passed the stop
segment 16/16 but never passed the entire case. Keep both gates. Race2
gave .771 m/s with 25.91°/s yaw error on the recorded commands, and .908 m/s
and .211 rad/s on 120 randomized straight runs without a sustained pass.
48 multi-command routes gave .102 m/s mean tracking error and 5.07° mean
absolute final heading error, compared with .099 and 5.68° without its
PPO residual. Neither route result establishes reliable full speed.

Hypothesis for Bank1 is that independently loading and phasing the inside
and outside legs will reduce yaw excursions in fast curves. Ripple3 checks
whether the small perturbation model can predict yaw with paired strides.
Fastjump1 checks whether continuing the existing sweep can improve departure
height. Measure both first and largest departures and keep all early losses
in the actual score. The independent supplemental inputs were pinned at
`44eda5c` before these experiments.

```sh
python -m mobility.coverage coverage1 --workers 3 --population 28 --trials 39 --generations 37 --patience 9 --seed 1136284
python -m mobility.assemble_drive drive1 --base unify3 --arcs covered
python -m mobility.benchmark drive1 --workers 4
python -m mobility.extra drive1 --workers 2
python -m mobility.extra original --workers 2
python -m mobility.ripple ripple3 --kind pair/drive1 --workers 2 --trials 144 --generations 11 --patience 3 --seed 1761513
python -m mobility.braking drive1 choose2 --batches 192 --workers 3
python -m mobility.posture sense1 choose1
python -m mobility.momentum fastjump1 --workers 3 --population 36 --trials 18 --generations 40 --patience 9 --seed 1142156
python -m mobility.turning bank1 --workers 3 --population 44 --generations 46 --trials 22 --seed 1151862 --patience 9
```

## E32 · Driving and launching after a speed change

Drive1 passed 35/54 development categories including all walk directions,
all 16 arcs, 15/16 arc-to-straight, 9/16 analog, 4/16 sessions and
15/16 landing-to-drive. The landing failure came from 1 ms without contact,
with a 0.497 mm first rise and .248 s to recover. The additional tests
gave 16/16 warm inverted launches but 0/16 cold ones, 4/16 walking
launches, 8/16 curved launches and 10/16 turning launches. On the recorded
driver inputs, speed was .849 m/s with 19.78°/s mean yaw error. On 48
randomized routes speed error averaged .0964 m/s and net heading error 6.43°.

Sense1 reduced the selection MSE to .2182 in 63 seconds using the same
recorded outcomes. First flight duration passed 149/168 versus 144 for
Choose1 and full sessions stayed at 8/16. Runner1's largest physical jump
rose 11.94 mm on average compared with 8.18, reaching 10 mm in 126/128
versus 17/128. The first departure averaged 1.69 ms and 0.011 mm. Zero
first departures succeeded and running and obstacle-running jumps both
failed all 16 live trials. Retain for the larger physical jump, with no
claim of satisfying the requested jump. Do not ignore early separation.

## E33 · Inverted rest, load transfer and the gait switch

In a sampled cold inverted start the knee was moving at −5.11 rad/s after
320 ms. An inverted rest near −.50 hip and .45 knee gave quiet support
by 300 ms. Test elbow extension while the lower leg stays nearly level.
Flip8 stopped after 26 generations and averaged 50.4 ms flight and 3.03 mm
first rise on 100 training probes. The live result was 0/16 inverted jump,
16/16 inverted translation, 12/16 turn. Reject. Sweep1 blends from measured
joint locations into a bearing-dependent push. Its wall result was 3/16
and wall-to-drive 1/16, down from 5/16. All 48 negative probes stayed clean.

The paired Ripple3 fit explained very little variance in gyro response
(roughly 2%). However, the human trace gave .857 m/s and 17.68°/s, and
48 routes gave .0957 m/s speed error, 20.81°/s yaw error and 6.07° net
error. The full-speed probe still averaged 351 ms unsupported, no passes
in 120. Flowing cut this to 246 ms in 96 trials, but had 33.75° average
net route error. Test its foot curves while retaining Drive1 steering,
then coordinate the fifth foot at double rate during load transfer.

Ripple3 held 40/41 straight training commands below .52 m/s but 4/14 at
.52–.58 and 0/65 above .58. Try a longer five-beat gait with reduced
radial load before handing off to diagonal supports. In parallel measure
an integrated controller with the faster launch and brake selector.

```sh
python -m mobility.lever flip8 --seed 1167155 --population 36 --trials 14 --generations 44 --workers 3 --patience 9
python -m mobility.stride_press sweep1 --workers 3 --population 38 --trials 24 --generations 38 --seed 1155124 --patience 9
python -m mobility.bridge overlap2 --workers 3 --population 48 --trials 20 --generations 53 --patience 10 --seed 1162188
python -m mobility.jog jog1 --workers 4 --population 46 --trials 22 --generations 52 --seed 1165173 --patience 10
python -m mobility.assemble_drive drive2 --base ripple3 --brake sense1 --running fastjump1
python -m mobility.benchmark drive2 --workers 3
python -m mobility.extra drive2 --workers 3
```

## E34 · Separate launch quality and driving quality

Drive2 retained 35/54 categories and passed 10/16 complete driving sessions.
All six failed sessions passed each drive section. Echoing the commanded turn
on the inside and outside supports (Bank1) cut mean absolute yaw error from
.279 to .245 rad/s on 168 fast turns, with no sustained passes and increased
mean absolute net turn discrepancy (.140 to .195 rad). Reject. Mixflow gave
less time unsupported during full-speed probes (222 ms) with .926 m/s mean
travel. The 48 routes gave .0881 m/s error and 5.48° mean net heading error.
The recorded driver was less successful at .795 m/s and 25.37°/s yaw error.
Wait for a matched test of the double-rate support pattern.

The moving Sweep1 improved walking jumps 4 to 11 and curved jumps 8 to 12
out of 16. Try a new second-press response with a separate extension and
unloading phase. With no second press, leave the falling and coasting
behavior alone. Choose2 learned on 12,288 driven approaches. It reached
85.2% accurate brake selection by the departure criterion and produced 163
of 184 qualifying first flights versus 143 for Drive1, with 9/16 complete
sessions. Combining the training data gave 87.5% on the same 512 reserved
drivers in Sense2 (67 s). Check whether small changes to the timing of the
same servo displacement can reduce brief losses of contact on the first
and last loaded steps. Separately test whether an independent unloading
stroke improves the .446 m/s peak vertical body velocity seen in the
earlier Flip6 trial.

```sh
python -m mobility.posture sense2 choose2 choose1
python -m mobility.second push1 --workers 3 --population 28 --trials 31 --generations 33 --seed 1176512 --patience 8
python -m mobility.ease ease1 --workers 3 --trials 46 --population 21 --generations 29 --patience 7 --seed 1184127
python -m mobility.hinge flip9 --workers 2 --population 32 --trials 12 --generations 41 --seed 1179343 --patience 8
```

## E35 · Measuring what carries over

In 128 sessions, the modified timing gave 217/256 flight durations versus
225 for Drive2. It managed 11/16 live sessions versus 10, insufficient to
justify the regression on the larger probe. Sense2 gave 165/184 first
durations versus 163 for Choose2, 10/16 complete sessions. On Drive2
the additional inverted sessions were 10/16, and turning jumps improved
from 10 to 15/16. Jog1 held 85/180 analog driver inputs, but the 48-route
error increased to .101 m/s and net heading error reached 7.4°. Retain
the original handoff. The double-rate support (Crossing) gave 4.50° net
route error and .0774 m/s mean error. It was slower on the human recording
(.804 m/s) with 26.52°/s yaw error. The control-tick probe showed large
velocity variation and short floor gaps at the exchange of support.

Drive3 combines this gait, Sense2 and Fastjump1. Of 180 full speed probes
173 sustained velocity without considering yaw or floor contact. Mean
speed .933 m/s, yaw error .194 rad/s, 178 ms unsupported. None sustained
all three. The largest subsequent rises passed 10 mm on 127/128 running
launches. No first departures passed. First duration in sessions improved
to 228 of 256. Check a joint refinement of the supporting pairs and
pressure feedback around the new short stroke. Compare with another
response fit and PPO.

## E36 · Reaching higher upside down

Flip9 stabilized the first flight in 96/96 cold inverted presses at a mean
7.91 mm. The elbow was against the search boundary. Increasing that angle
to 1.37 rad (Flip10) yielded 9.22 mm over the same 96 trials. Neither met
10 mm. Switching back to the other knee configuration at the first move
also regressed the inverted turn to 0/16. The measured body velocity peaked
at .54 m/s after three loading ticks and was down to .50 at the fourth.
Test an earlier release. Also attempt to walk directly in the alternate
IK solution, with a more vertical upper link. Do not replace the existing
inverted controller without validating both steering and the new launch.

```sh
python -m mobility.assemble_drive drive3 --base crossing --brake sense2 --running fastjump1
python -m mobility.benchmark drive3 --workers 4
python -m mobility.extra drive3 --workers 4
python -m mobility.ripple ripple4 --kind pair/crossing --workers 3 --trials 136 --generations 12 --patience 3 --seed 1782584
python -m mobility.quickstep sync1 --workers 4 --population 42 --trials 22 --generations 42 --patience 9 --seed 1191822
python -m mobility.train_shared crossing race3 --steps 8192 --rounds 60 --patience 12 --mode race
python -m mobility.vertical_shin flip10 --workers 3 --population 32 --trials 12 --generations 36 --seed 1188364 --patience 9
python -m mobility.high tall1 --workers 3 --trials 18 --population 34 --generations 36 --seed 1183122 --patience 9
python -m mobility.unweight flip11 --workers 2 --population 28 --trials 10 --generations 36 --seed 1195844 --patience 9
```

## E37 · Inverted launch and knee selection

Flip11 changed to a three-tick extension before unloading. First rises
averaged 11.39 mm. Of 96 training presses, 95 met both duration and rise.
All 16 cold and 16 warm live development presses passed. Tall1 uses the other
inverse kinematics solution, retaining the positive knee angles. Tall1 on
the Flip10 stance passed inverted walking and turning 16/16, with 90/90
sustained probes each. It gave only .455 m/s in inverted running, so test
transitioning to the lower, faster stance on a fast request. Compare that
with a slower controlled reversal of the knee while steering. Loft1 changed
the pitch and knee balance for inverted directional jumps, regressing 7/16
to 2/16 on the old landing. Reject it. Refine the entire three-tick
extension and optimize braking in the high stance independently.

Drive4 combines Tall1 with Flip11 and switches to the low inverted gait
above .535 m/s. On landing, the mid-speed foot residual called the inverse
solver again, always choosing negative knees. After six driving ticks the
body was falling at .724 m/s. Drive5 disables this secondary inversion while
on positive knees. The same command reached .380 m/s and vertical speed
−.032 m/s, with 13/16 inverted landing-to-drive passes. Preserve the
original learned residual on its trained posture.

## E38 · Fast support and wall push

The second-button change passed 4/16 wall jumps and 2/16 wall-to-drive,
with 48/48 early, late and missing-button probes. Compare with 1/16 and
5/16 previously. It preserves the improved walking jump at the expense of
some wall-to-drive cases. Sync1 improved straight speed to .947 m/s but
retained 184 ms of unsupported motion and .194 rad/s mean yaw error.
Race3 used 237,568 PPO steps, stopped at the plateau rule, and gave
.927 m/s and .192 rad/s. Ripple4 gave .932 and .174 rad/s with a peak
of .653 rad/s, improving the recorded yaw error from 26.52 to 22.54°/s
compared with Crossing. No full-speed sustain passes for any of these.
Test changing shoulder stiffness by measured contact and spin history.

```sh
python -m mobility.unroll flip12 --workers 4 --population 34 --trials 15 --generations 39 --patience 9 --seed 1196521
python -m mobility.loft loft1 --workers 3 --trials 19 --population 24 --generations 25 --seed 1197467 --patience 7
python -m mobility.package drive4
python -m mobility.package drive5 --positive
python -m mobility.bearing loft2 --workers 3 --trials 20 --population 34 --generations 37 --seed 1204463 --patience 10
python -m mobility.preload prepare1 --workers 3 --population 26 --trials 23 --generations 33 --seed 1207492 --patience 8
python -m mobility.damping damp1 --workers 3 --trials 22 --population 25 --generations 27 --patience 7 --seed 1201356
```

## E39 · Full high-stance driving

Drive4 passed 36/54 development categories. Drive5 fixed the landing branch
and gave 13/16 inverted landing-to-drive, 7/16 inverted directional, 11/16
inverted arcs and 16/16 stops and reversals. No full inverted sessions
passed. Only 7/16 passed all movement sections. The remainder included
short sustained intervals (.19 to .41 s) at low yaw error. Bend2 trained
the transfer on elevated arcs and added common phase compensation. All
16 arcs, stops and reversals passed in separate tests. Pulling the feet
back to the high stance (Prepare1) raised complete sessions to 1/16.
The alternative (Post1) that levels and brakes in place reached 6/16.
The shoulder damper at speed (Damp1) slightly improved full-speed mean yaw
to .168 rad/s but worsened the human recording to .803 m/s and 23.67°/s.
The controlled knee reversal (Flip12) reached .729 m/s on inverted runs,
.346 rad/s mean absolute yaw and just 8/16 inverted walks. Reject both.

## E40 · Directional launch and return

Loft2 improved landing to 14/16 but reduced inverted directional success
to 3/16. The original yaw sweep alone gave just 3 to 5 mm travel
in lateral pushes. With a coordinated hip sweep (Loft3), the inverted
directional result increased to 12/16, landing 11/16. Keeping the
airborne wall reach on the same knee branch changed that to 9/16 and
11/16. Loft4 retuned extension and unloading, reaching 16/16 directional
and 10/16 landing before integration. Use the high knee solution for
directional holds, reaching, pushing and driving while in that stance.
In four 56-segment stress drives, the robot responded to missing, early,
repeated or conflicting commands without an unauthorized push or hold.
Maximum depth was 2.46 mm. That check confers no benchmark credit.

Integrate the double-rate fifth support and paired phase correction,
selected brake, deliberate launch and wall stroke, and new inverted
controllers. Try modifying the load on L1 during takeoff and adjusting
steering on random routes. Use the live sweep and continuous drives for
selection. The final seeds remain unopened.

```sh
python -m mobility.high_arc bend2 --workers 3 --population 31 --trials 17 --generations 32 --seed 1209957 --patience 8
python -m mobility.post post1 --workers 3 --population 23 --trials 18 --generations 28 --patience 8 --seed 1216293
python -m mobility.tangent loft3 --workers 3 --population 24 --trials 18 --generations 32 --patience 8 --seed 1217764
python -m mobility.extension loft4 --workers 4 --population 32 --trials 33 --generations 31 --seed 1222347 --patience 8
python -m mobility.endurance elevated --count 4 --segments 56 --workers 2
python -m mobility.package drive6 --positive --curve bend2 --post post1 --tangent loft4 --elevated
python -m mobility.benchmark drive6 --workers 4
python -m mobility.extra drive6 --workers 3
python -m mobility.departure loft5 --workers 3 --population 25 --trials 44 --generations 24 --seed 1228653 --patience 7
python -m mobility.steering direct1 --workers 3 --trials 15 --population 24 --generations 27 --seed 1237993 --patience 7
```

## E41 · Integrated elevated support and deliberate wall stroke

Hypothesis. Paired supports and the high inverted stance should coexist
without reducing upright drive reliability. Drive6 passed 36 of 54 main
development rows with 16/16 each, up from 2 for the original and 29 for
Gyro1. It averaged .930 m/s, .033 m/s lateral, .179 rad/s absolute yaw
error and .059 m/s slip at full upright speed. It took .173 s to respond.
The mean longest tracked period was .128 s against .500 required. A cold
inverted run averaged .697 m/s, .372 rad/s and .113 s sustained.

Analog passed 9/16. All seven misses were above .57 m/s. Upright landing
back into motion and arc to straight each scored 15/16, sessions 10/16,
wall 4/16 and wall to drive 2/16. The deliberate stroke improved wall
from 1 but reduced wall to drive from 5. Both runs, running jumps,
obstacle clearances and every corner hold or climb failed. The later
flight in the Drive4 running experiment reached 10 mm on 126/128 training
approaches, averaging 12.00 mm at the largest flight. The first flight
missed duration on all 128. Keep the first departure rule.

Extra validation gave 16/16 for partial turns, inverted arcs, stops,
reversals, warm jumps and directional jumps. Inverted landing scored 10,
inverted sessions 9, walking jumps 11, turns into jumps 15 and arcs
into jumps 12. Fast arcs in both orientations, run to stop, reverse,
direction change, throttle sweeps and running landings scored zero.
Tilt4 with Loft5 load adjustment retained 16 inverted directional jumps
but reduced landing to 9. Reject it.

Drive6 averaged .813 m/s on the 1,039 human commands, .052 lateral,
22.54°/s absolute yaw, 1.53° net rotation, 19.13 W and 4.71° peak tilt.
Gyro1 was faster (.858) with less instantaneous yaw (18.57°/s) but
5.9° net rotation and 23 wall ticks. In 48 shuffled routes Drive6
averaged 5.42° drift, 25.15° peak, .0967 m/s speed error, .0367 lateral
and 20.86°/s yaw. Check revised steering, then experiment with using
sensed knee position and yaw rate to start the inverted run sooner.
Test whether fitting the phase-dependent vertical response can improve
continuous ground contact without losing speed.

```sh
python -m mobility.audit drive6 --workers 3
python -m mobility.roll_run shift1 --workers 4 --population 34 --trials 15 --generations 36 --seed 1246041 --patience 9
python -m mobility.heave heave1 --workers 3 --trials 104 --generations 23 --seed 1253331 --patience 5
```

## E42 · Steering tradeoff and support response

The audit reproduced stored joules and verdicts. All 16 upright sessions
met every driving gate, but 6/32 jumps had early departures. All 16
running jumps came in above .8 m/s, yet the initial positive-clearance
departure lasted just 1–2 ms. Of 16 runs, 15 met the velocity bounds for
500 ms and none held either contact or yaw long enough. Of 174.5 ms
unsupported on average, 94.8 ms were in gaps below 0.1 mm and 3.9 ms in
gaps over 1 mm. Inverted runs averaged 347.2 ms unsupported. These are
gaps in measured support even when clearance is tiny. No filtering or
minimum-duration exception was applied to the measurements.

Direct1 on Drive6 (Ahead) improved drift on 48 routes from 5.42° to
4.05° and peak drift from 25.15° to 22.55°. Speed error rose to .1027 m/s
and yaw error to 21.85°/s. On the user's recording it reached .814 m/s,
.049 lateral, 20.69°/s, .24° net rotation, 19.05 W and 5.47° peak tilt.
It retained 9/16 analog and failed both full speed directions of gravity.
Consider for integration because of lower drift while driving.

Heave1 estimates the response of the phase-averaged contact, clearance,
velocity and yaw signals to changes in hip angle via paired central
differences. It stopped after five unchanged rounds. Level1 averaged
.935 m/s and .177 rad/s over 120 running training probes, still with 187 ms
unsupported and no 500 ms contact periods. Development analog stayed at
9/16. Recorded yaw rose to 24.09°/s and net rotation to 2.55°. Reject it.

Next check a smaller, switch-dependent initial pitch change when jumping
during a walk, short deceleration while preparing low-confidence jumps,
and continuing shoulder motion on the loaded legs of a running jump.
All start at the actual press. Check the first departure, including
millisecond losses, and preserve later flight measurements separately.

```sh
python -m mobility.softstep soft1 --workers 3 --trials 23 --population 24 --generations 31 --patience 8 --seed 1259903
python -m mobility.settle drive6 --workers 2 --batches 18
python -m mobility.absorb catch1 --workers 3 --trials 16 --population 22 --generations 25 --patience 7 --seed 1266107
```

## E43 · Approach, lift and inverted acceleration

The settling experiment used 648 new approaches, with ten trials from each
physical start and 1,536 elapsed seconds over two workers. The baseline had
560 outcomes below .3 on the Coast loss. Every confidence threshold and
duration regressed, with 398–558 below .3. This screen tests height,
duration, tilt and clearance before landing. Retain the immediate brake.

Soft1 parameter search (saved as cushion_param to preserve the previous
Soft1 controller) on Drive6 produced Cushion1. On 128 training approaches
per wall case, the first duration target was reached 82 and 85 times,
versus 82 and 89. Work thresholds were reached 28 and 28 times versus
34 and 29. Development wall and wall to drive changed from 4 and 2 to
3 and 3. Walking and arc jumps declined by one each to 10 and 11 of
16. Turn jumps stayed at 15/16. Reject.

Catch1 with load-dependent braking (Catchrun) produced 0 qualifying first
departures in 160 training runs. Largest subsequent flights above 10 mm
declined from 158 to 152 and mean peak went from 11.98 to 11.90 mm.
Running launch, running obstacle and running landing each failed 16/16.
Reject.

The Shift1 inverted transfer (Shifted) increased speed from .697 to .726
m/s, reduced yaw error from .372 to .322 rad/s and halved latency from
98 to 50 ms on validation. Tracking was still only .119 s with zero
passes. Inverted walking, turning, jumping and arcs retained 16/16.
Inverted landing remained 10/16. Net route drift rose from 5.42° to
5.63°. Integrate with Direct1 to address drift. Drive7 achieved 4.06°
mean route drift at .1018 m/s error, with identical results to Ahead
on the original upright commands.

## E44 · Handoff and feedback scheduling

Experiment with switching to alternating supports at .570, .642, .707
and .760 m/s. In 320 mixed straight and turning approaches per threshold
between .571 and .748 m/s, 0, 9, 15 and 12 held all three instantaneous
limits for .5 s. Mean unsupported time fell from 62.7 ms to 16.9 ms
at the cost of speed errors increasing from .035 to .126 m/s. The
1,280 rollouts used 382 seconds. Retain the original threshold. Test
strong feedback during command changes and reduced gains during steady
driving, conditional on gyro history. Require lower drift without
sacrificing tracking or wall avoidance in the comparison.

```sh
python -m mobility.package drive7 --positive --curve bend2 --post post1 --tangent loft4 --elevated --roll shift1 --heading direct1
python -m mobility.benchmark drive7 --workers 5
python -m mobility.extra drive7 --workers 2
python -m mobility.crossover drive7 --workers 2 --count 320
python -m mobility.gains
python -m mobility.driving adapt1 adapt2 adapt3 adapt4 --count 48 --workers 3
python -m mobility.human adapt1 adapt2 adapt3 adapt4
```

## E45 · Selection and independent checks

None of the four variable-gain variants reduced average drift on the
48 matched routes. The closest, Adapt1, gave 4.0635° versus 4.0633° for
Drive7 and reduced speed on the original drive from .814 to .809 m/s.
Adapt4 raised that speed to .819 m/s but increased route drift to 4.89°.
Reject them. Drive7 and Drive6 had identical pass and fail outcomes
on all 1,152 development trials. Select Drive7 for lower route drift,
improved inverted acceleration and lower lateral error and net rotation
on the human recording. Record the tradeoffs. Absolute full-speed
upright yaw rose from .179 to .193 rad/s. Upright speed fell from .930
to .927 m/s. Average tilt on the recording rose from 4.71° to 5.47°.

The [matched removal tests](ABLATION.md) used 945 elapsed seconds.
Without heading control, mean drift rose from 6.08° to 26.82° across
48 new drives. Removing shared joint PPO increased unsupported time from
186.5 ms to 198.0 ms. Removing the foot residual reduced analog tracking
from 68/144 to 64. Removing the fifth foot's separate support stroke
increased unsupported time to 238.5 ms. None solved the run. The
[contact analysis](FAILURES.md) reproduced stored pass counts and energy.
The [eight long drives](ENDURANCE.md) had no unauthorized pushes or
holds. One inverted obstacle drive reached 25.9° peak tilt. No maneuver
passes are inferred from this stress test.

The offscreen Qt drive advanced just 3.20 simulated seconds in 6.80 wall
seconds under its original display schedule. Profiling identified repeated
generic NumPy axis handling for the same 3D vector calculation in the foot
contact log. Expand that cross product with the same arithmetic and check
equality against the old formula at each sampled contact. No change to
physics, controller information or scoring. Bound timer slippage and skip
display frames when rendering is late. Use single-sample offscreen rendering.
A repeat measured 6.48 simulated seconds in 6.61 wall seconds with 94 draws.
Performance depends on the display and CPU load. The original repro still
failed at .294 and .259 m/s with the same measured contact fractions.

```sh
python -m mobility.ablate drive7 --workers 3 --count 144
python -m mobility.endurance drive7 --count 8 --segments 128 --workers 3
python -m mobility.audit drive7 --workers 3
python -m mobility.constraints drive7 --workers 3
python -m mobility.saturation original drive7 --workers 5
python -m mobility.recording original drive7
python -m mobility.evidence drive7 walk90 standing run inverted inverted_jump running obstacle_standing landing_drive wall_drive climb arc --verify
python -m mobility.evidence drive7 wall_drive --index 6 --verify
python -m mobility.evidence drive7 session --index 1 --verify
python -m mobility.evidence drive7 session --index 0 --verify
```

## E46 · Keyboard launch strength

An additional real input check changed the selection. Simultaneous
movement and jump from rest at the three keyboard settings yielded 0, 17
and 32 successes out of 32 upright, and 0, 3 and 30 inverted. Low speed
scaled down the stroke and failed to produce 8 mm of directional travel.
Test a minimum stroke for a deliberate directional jump from rest. Preserve
the requested velocity, the jump edge, and the existing running and moving
launches. A centered stick continues to request a vertical jump.

The first training export encountered a NumPy integer serialization error.
Repeat all five paired strength levels with JSON-compatible counts.
For 240 random training bearings and magnitudes in each orientation, the
first-flight screen produced the following rates over 2,400 physical trials
in 49.9 s. It measures takeoff before the full landing check.

| Minimum | Upright | Inverted |
|---|---:|---:|
| Previous | 62.9% | 47.5% |
| .85 | 97.5% | 88.8% |
| .90 | 98.3% | 89.6% |
| .95 | 97.9% | 87.5% |
| 1 | 99.2% | 92.1% |

Drive8 with full stroke retained 16/16 directional and improved landing to
16/16. It improved inverted landing to 15/16 but regressed inverted
directional from 16 to 14. Drive9 at .90 passed 31, 32 and 32 keyboard
launches upright and 30 at every inverted speed. Test Drive10 with a full
minimum stroke upright and .90 inverted. This leaves analog travel speed
unchanged. A final running experiment redistributes the shoulder corrections
using encoder speed and the known motor curve. At 1 m/s the speed-dependent
torque envelope reduced shoulder demand in 31.6% of samples and the
electrical bus never clipped. Compare with Drive7 on independent approaches.

```sh
python -m mobility.buttons drive7 --workers 3 --count 32
python -m mobility.aim --workers 6
python -m mobility.package drive8 --positive --curve bend2 --post post1 --tangent loft4 --elevated --roll shift1 --heading direct1 --bearing-gain 1
python -m mobility.package drive9 --positive --curve bend2 --post post1 --tangent loft4 --elevated --roll shift1 --heading direct1 --bearing-gain .90
python -m mobility.buttons drive8 --workers 3 --count 32
python -m mobility.buttons drive9 --workers 4 --count 32
python -m mobility.package drive10 --positive --curve bend2 --post post1 --tangent loft4 --elevated --roll shift1 --heading direct1 --bearing-gain 1 --inverted-gain .90
python -m mobility.benchmark drive10 --workers 5
python -m mobility.extra drive10 --workers 3
python -m mobility.headroom torque1 --workers 3 --trials 14 --population 18 --generations 21 --patience 6 --seed 1270897
```

## E47 · Lock for the held-out evaluation

Assist1 with Torque1 reduced running yaw on 144 probes from .196 to
.187 rad/s, with 184 ms unsupported and zero sustained runs. Route drift
increased from 4.06° to 4.26° and user drive speed fell to .806 m/s with
7.02° tilt. Reject. Drive10 passed 37/54 main rows and 6/18 supplemental
rows on development. The only pass change relative to Drive7 across
1,152 live development trials was an additional successful landing into
drive. Only directional, obstacle standing and landing to drive changed
electrical work. Retain Drive10, with separate upright and inverted
minimum stroke settings and unchanged steering and motor envelope.

Freeze before opening the final trials. Use all 100 unseen seeds per
movement and the original gates. Keep final data out of optimization.
If interrupted, run the same commands to resume missing trials.

```sh
python -m mobility.selection
python -m mobility.benchmark drive10 --workers 7 --split final
python -m mobility.extra drive10 --workers 7 --split final
```

## E48 · Continuous inputs and overlap audit after lock

The additional transition experiment pinned in eda47d5 tests every
distinct ordered change among 13 inputs over 156 changes per route.
It scores only the following input and confers no official credit. On
the first eight [circuits](CIRCUITS.md) the inverted obstacle route
8900003 failed all changes. Its sampled initial X was 0.501 m, inside
the obstacle at 0.500 m. The [geometry audit](SPAWNS.md) found 89.005 mm
overlap at spawn. This is an invalid physical start. All failures are
preserved. The separate 8,352 official development and final starts
and the eight shorter stress routes had no overlap beyond roundoff.

On eight [additional circuits](ADDITIONAL.md) sample new starts at
seeds 8910000–8910007. In the obstacle scene sample initial X from
−0.62 to +0.09 m before constructing each route. This leaves full
reach outside the obstacle at spawn. No repositioning during any drive.
All 1,248 changes ran without an uncommanded launch or hold. Idle and
cancel passed after all preceding modes, walking after a run passed
6/8 and no runs or fast arcs passed. Moving jumps, repeated presses
and immediate release from a hold were particularly unreliable. Peak
tilt reached 25.19°. Do not pool these outcomes with the official tests.

To distinguish a short tracking interval from long straight driving,
test 13 requested speeds in both orientations over 64 random headings.
Also measure recovery from a timed collision approach with no external
force. Pin the inputs separately. Leave the selected policy unchanged.

```sh
python -m mobility.circuits drive10 --workers 2
python -m mobility.spawns
python -m mobility.circuits drive10 --additional --workers 2
python -m mobility.range_test drive10 --workers 6
python -m mobility.range_test drive10 --impact --workers 6
```

## E49 · Independent evaluation

Hypothesis before scoring was that the integrated controller would retain
low-speed tracking, directional launch and inverted support outside the
development set. No changes to the selected model after 94b8f84. Ran E47
as written with seven workers, 17:47:33–19:42:39 UTC, 47,993 worker
seconds. The [matrix](MATRIX.md) records all 7,200 trials, including the
additional suite. No simulation exceptions, unsafe scores or initial
overlaps. Deepest measured dynamic contact was 2.72 mm. These checks
do not imply safe operation on hardware.

43 of 72 rows met the observed 95% threshold, including four driver
authority checks. 33 reached 100/100. Only those 33 have individual 95%
Wilson lower bounds over 95%. Walking passed all eight bearings, and all
ordered changes between idle, walking, turning and arcs met the threshold.
Drive10 gained the arc-to-straight and turn-to-jump rows relative to its
development threshold and lost delayed inverted and inverted directional
jumping. Mixed upright sessions passed 82/100, inverted 52/100. Standing
launch averaged 10.62 mm COM rise, directional 12.31 mm. Neither cleared
the configured obstacle. A wall jump passed 25/100, all corner moves failed.

The 1 m/s request produced 0.928 m/s upright with just 130 ms of sustained
tracking on average. Inverted running achieved 0.723 m/s with 112 ms.
Running jumps lasted 1.1 ms on the first loss of contact. No credit for a
later hop. The [physical results](PHYSICAL.md) include all attempts.
The final set is spent. Keep it out of all training and selection.
Further measurements will test reproducibility and the causes of support
loss using separate inputs. Any future replacement needs a new holdout.

## E50 · Reproducibility, controls and support sensing

The hypothesis is that the 50 Hz decisions hide short breaks in support
and peaks in yaw. Compare forecasts from command and phase alone, then
add latched contacts, IMU, encoders and three earlier measurements.
Use an offline classifier trained on 384 separate drives per orientation
and tested on 128 new drives each. Start at 9400000 and 9410000. No final
inputs and no connection from the estimator to the controller.

Independently verify the reported validation outcomes, including the original
before the log optimization. Replay all 2,304 archived development inputs in
fresh simulations with the current logger and compare every scored field.
Test keyboard presets, plus and minus, forward movement and held jump edges
in the offscreen Qt window. Exercise the recorded-state viewer through all
frames of the sideways walk, failed wall drive, successful continuous session,
inverted hop and both versions of the recorded human inputs. All six loaded
and advanced through their final frames.

```sh
python -m mobility.recheck --workers 4
python -m mobility.forecast --workers 2
python -m pytest -q --tb=short
```

All 219 tests passed in 284.64 s with two Gymnasium warnings for infinite
bounds. The manifest verified 171 files. No change to the frozen robot,
code for either benchmark, score configuration or controller. The 192
additional keyboard jump tests took 516 s with two workers. Each upright
speed passed 32/32 and each inverted speed passed 30/32. The eight long
[stress drives](ENDURANCE.md) completed 1,024 input segments across 897.12
simulated seconds. Maximum tilt was 25.9° after mixed inputs in the
inverted obstacle scene. These drives test authority, never earn score
credit and do not imply all maneuvers worked.

## E51 · Local response of the running gait

If contact loss is caused simply by retracting the toes too far, a small
increase in downward reference should reduce gaps without disrupting yaw.
Compare that response on all legs, legs with a latched switch and the
complement. Also measure raising the reference, and a shoulder sweep
against sensed rotation. Use 512 separate approaches per orientation and
the same randomized intervention timing in each matched group. One 8 mrad
reference adjustment within existing limits, then return to ordinary
feedback. No settings will be selected from this sensitivity measurement.
Use the training plant, never the final test inputs.

```sh
python -m mobility.response --workers 1
```

## E52 · Recovery after driving into a wall

The tilted-settling test may overstate how well the robot recovers from
real impacts. Use the fixed approach timing and release or reverse inputs
in [the extended rules](range-v1.json). 400 trials, six workers and
4,656 worker seconds. In the [impact results](IMPACT.md), upright
release met the criterion 96/100, reverse 88/100. Inverted release passed
70/100, reverse 66/100. Every drive ended on the starting side. The slow
inverted transition matters. Only 70/100 inverted approaches made loaded
tip contact on each timed route, and the missed impacts count as failures.
Of those that hit, 70/70 stopped and 66/70 backed away as requested.
Do not pool the two outcomes or count missed contacts as recoveries.

The [actuator reruns](SATURATION.md) found shoulder speed limiting on
31.597% of upright run samples, knee speed limiting on 35.890% of
inverted run samples and no bus limiting on either set of runs. The
battery budget does not explain the repeated losses of support. Next
compare the small-signal response with the prediction results.

## E53 · Driver timing and low-speed drift

Does the small final rotation on the user's recording hide a problem on
longer walks? [Re-drive all six movements](ROUTE.md) from the original
start with the same button timings at both key 2 and key 3. Four full
live runs took 278.8 s. Key 3 reproduced both saved records. At key 2
the selected controller averaged 0.285 m/s, including startups and
reversals, without wall contact. Its peak heading error of 7.60° was
smaller than the original's 10.53°, but it accumulated −7.24° rotation
versus the original's +2.71°. This is a regression on net drift.

The integrated yaw correction normally engages only above a 0.38 m/s
request. Test the same parameters from the start of the drive, using
128 new ten-movement training routes, the key 2 recording, and all
1,152 development inputs. Look for lower peak and ending heading error
without degrading velocity or any already passing movement. No fitting.
This comparison uses no final inputs and cannot replace the locked
controller or receive a final score.

```sh
python -m mobility.route
python -m mobility.slow_heading --workers 4
```

## E54 · Support sensing and response results

The [E50 prediction test](FORECAST.md) took 7,651 worker seconds for
1,024 live approaches, plus 90 s of fitting and scoring. In every one of
1,542 upright control intervals with a contact gap, a tip switch still
reported contact. Of 2,212 intervals exceeding the yaw bound, 1,295 ended
back within it. The same issues occur upside down. Nevertheless, on
separate test drives the four-sample classifier predicted a contact gap
40 ms ahead with AUC 0.967 upright and 0.974 inverted. Its corresponding
yaw AUCs were 0.927 and 0.941. This is predictive discrimination under a
fixed 1 m/s command. These models were never used in the pilot.

In the [E51 response study](RESPONSE.md), 6,144 training runs took
3,063 s on one worker. Lowering all legs reduced the first 20 ms of
unsupported time by 0.07 ms upright and 0.34 ms inverted. The 200 ms
changes were +0.18 and +0.05 ms. Lowering only the latched legs increased
the 200 ms total by 0.47 ms upright. The simple steering correction did
not consistently reduce time outside the yaw bound. Reject the idea that
one common downward adjustment resolves this. A future experiment should
distribute support over the incoming and outgoing feet through a whole
handoff, predict the resulting yaw and verify that the correction itself
does not cause the next contact gap.

## E55 · Yielding to deliberate turns

E53 so far shows lower ending error in 127/128 long walks, 5.93° to
0.82° on average. But one of 16 arc trials regressed. Test the hypothesis
that the integrated feedback should be reserved for straight translation
at walking speed. Clear the accumulated error on intentional low-speed
turns. Keep the measured gains unchanged. Test 128 new paired routes
starting at 9700000 plus all 1,152 matched development trials. Require
preservation of every previously passing movement and report individual
regressions. Keep the selected controller unchanged.

```sh
python -m mobility.slow_heading --straight --workers 6
```

## E56 · Fixed-speed steering and independent routes

[Longer requests](SPEED.md) consumed 25,397 worker seconds across
1,920 live trials with six workers. Upright drives passed 64/64 at
each tested speed from 0.05 to 0.40 m/s. At 0.50 m/s it was 46/64 and
at 0.55 m/s 34/64. No test at 0.60 m/s or above passed on either side.
Inverted 0.30 m/s reached 0.297 m/s, with mean sideways displacement
0.100 m and mean absolute net rotation 5.66° over the command. At
0.05 m/s inverted the recorded 64/64 reflects the 0.055 m/s absolute
error allowance. Measured 0.004 m/s, effectively stationary. Flag the
limitation and leave every pass and failure unchanged.

E55 reduced mean ending error to 0.91° from 5.82° on 128 new routes
without turn requests. The first 16 development arcs passed. Check that
the same policy generalizes across deliberate turns in an independent
100-route sample. The [predeclared protocol](routes-v1.json) uses all
five commands without resets. Compare the fixed Drive10 and Straight
implementations and do not tune either one. No credit transferred to
the final set.

## E57 · Independent steering comparison

The [100 paired five-command routes](ROUTES.md) took 6,708 worker seconds.
Drive10 passed 99/100, Straight 100/100. Every trial turned deliberately.
There were no wall contacts. Straight had slightly worse peak heading
error, 5.23° versus 5.19°, and worse mean absolute final error, 3.39°
versus 1.73°. Reject replacement of the default. Keep Straight as a
separate experiment for comparing long no-turn inputs. Its launch and
corner behavior is not independently certified. The v1 final suite belongs
solely to Drive10.

```sh
python -m mobility.routes --workers 6
.venv/bin/python -m mobility.walking_pilot
```

## E58 · Regression checks and optional controller

[Independent re-simulation](RECHECK.md) used 11,686.5 worker seconds
for the original and 15,148.0 for Drive10. All 2,304 development
trials matched every field of the score exactly, apart from timing
and job metadata. This includes the archived baseline measured before
the logging optimization. Verified the 9,504 archived rows against the
matrix, plus the selection recipe and hashes. The selected sources,
original robot and both official suites remain unchanged.

The [always-on variant](ALWAYS.md) used 13,782.6 worker seconds in live
development runs, 4,153.6 elapsed seconds across the experiment. Gains
on wall jump into drive and arc to straight were outweighed by
regressions in arcs, straight to arc, turn to arc, arc to turn and two
jumping transitions. It also changed which mixed sessions passed.
Reject. The [straight-only experiment](STRAIGHT.md) used 14,089.4 worker
seconds in live development runs, 3,021.3 elapsed seconds overall. It
preserved every development verdict. The changes to walking commands
still alter physical trajectories. On the recorded keyboard timings at
0.30 m/s it reached 0.285 m/s, peak heading error 2.20°, ending +1.84°,
compared with the selected 0.285 m/s, 7.60° and −7.24°. Recorded and
independently simulated the key 2 replay twice. Leave it opt-in because
of the mixed turning tradeoff in E57 and lack of full independent
certification.

The new pilot initially collided with the name of an existing training
script. Restored the training script exactly, gave the pilot a separate
module and reran the tests from a fresh process. All 220 passed in
217.70 s with two Gymnasium warnings for infinite observation bounds.
In offscreen Qt, verified the speed controls and single jump edge for
both pilots. With evaluation jobs idle the default simulated 6.54 s in
6.61 s during an upright keyboard walk that included turning and stopping.
The software OpenGL window drew 90 times during this interval. This
tests one local environment, with no physical gamepad attached.

## E59 · Check for unrequested action at the motor level

The dispatch checks alone cannot show whether an unrequested motor
stroke follows a front contact in flight. Test both pilots on the same
100 new approaches per side, each with and without a deliberate second
press. Use the v1 gates and check every measured motor torque in flight
after a sensed touch and before any second press. Require zero such
torque, no wall action without a second press and no unrequested hold.
Keep physical contact, wall push and successful wall jump separate.
This study is independent of the locked suite.

```sh
python -m mobility.wall_audit --workers 8
```

The [paired motor audit](WALL.md) took 4,194 worker seconds on eight
workers. Zero initial overlaps beyond roundoff. No wall action before
a second press, no unrequested holds, zero measured torque across
5,960 upright Drive10 coasting samples with a single press. With two
presses the upright wall skill engaged 52/100 times for each pilot,
but the physical test passed 11/100 on Drive10 and 12/100 on Straight.
Inverted attempts made wall contact but never entered the wall skill.
Every inverted negative probe also failed the launch and flight sequence.
No inverted coasting samples, so no torque conclusion there. Rerun the
200 inverted Drive10 approaches and log the controller's switch readings
on exit from launch. Do not change the dispatch rules or the scores.

```sh
python -m mobility.inverted_trace
```

The 200 repeated inverted approaches took 131.4 s on eight workers.
All 200 began in launch and went directly back to drive. No sampled
decision during launch had every switch clear. Of 100 deliberate second
presses, 74 came during launch and 26 during drive. None entered the wall
skill. On these matched approaches 53/100 single presses achieved a
controlled physical departure by the launch measurement. A latched foot
can therefore obscure the event the dispatch logic needs. This is a
specific failure of the current controller. It does not establish the
impossibility of an inverted wall jump. Test an encoder and IMU history
estimate of unloading in a future run. Preserve the second-press guard
and reject any version that pushes on the first press alone.

## Handoff

Local-only results. Drive with `./drive-spider` and select 2. Use
`.venv/bin/python -m mobility.walking_pilot` for the separate walking
experiment. The [capability matrix](MATRIX.md) and [driver guide](README.md)
summarize the result. There is no complete pass. All benchmark inputs
and the selected pilot remain pinned. The final seeds must stay out of
future optimization. The [training instructions](TRAINING.md) and
[compute ledger](COMPUTE.md) identify resume points. Do not reuse a
cached experiment name for a different controller.

Recommended next work is predictive support transfer through the fast
gait. Compare it to Drive10 on identical development inputs including
the previously passing low-speed transitions. For inverted wall entries,
measure the timing of unloaded feet and the actual loaded wall impulse
separately. Reserve another independent final population before making
any replacement claim.

### Release check

At 21:59 UTC a clean Git export of cda28c0 with the local virtual
environment resolved both pilots, verified all 171 pinned files and
passed all 19 locomotion tests in 20.02 s. Re-simulated all 15 Drive10
development replays on seven workers. Commands, active skills, positions,
actions and velocities matched, including the failed cases. All official
records, supplemental diagnostic archives and local documentation links
were checked. Only this release note was added after the clean export.
