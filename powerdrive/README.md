# Powered jumps

[Setup](../README.md#ubuntu-setup) · [Results](MATRIX.md) · [Driving checks](DRIVING.md) · [Replays](replays) · [Lab journal](JOURNAL.md) · [Frozen targets](rules.json) · [Stock results](../mobility/MATRIX.md)

```sh
./drive-powered
```

**Try a jump first.** Let the feet settle, tap **H** until the display
says HIGH, then press **J**. Wait for touchdown. Hold **W** to walk,
tap **J** again and release W during the jump. The second jump uses the
moving takeoff. Try **L** for slow motion and **V** to watch the replay.

**For a wall jump**, approach a wall on foot at the default speed.
Press and release **J** just before the front foot touches the wall. Keep the
direction held and tap **J** again in flight, roughly a fifth of a
second after the first press. A single press lets the legs reach out
and the spider fall. The driver has to supply the second edge. A foot
needs real contact to transmit the push. Avoid holding the key down
while waiting for the push.

| Input | Request |
|---|---|
| W A S D, Q E | Move relative to the arrow, turn |
| 1, 2, 3, 4 | 0.12, 0.30, 1.00, 2.00 m/s |
| + or − | Adjust by 0.05 m/s |
| H | Select quick or high for a jump from rest |
| J | Jump, or attempt a wall push during a directed jump |
| B, C, X | Hold to brace, hold to climb, cancel |
| Space, R | Pause or resume, reset |
| F, L, V | Camera, slow motion, replay |

The HUD shows the speed **requested**. A connected gamepad provides
continuous input. To return to the keyboard, disconnect the gamepad.
After a focus pause use a fresh movement key or Space. A manual
pause requires Space.

```sh
./drive-powered --inverted
./drive-powered --scene obstacle
./drive-spider
```

The last command runs the original stock controller.

## How well does it work?

**Walking and standing jumps are the strongest movements.** The powered
pilot reached the 95/100 threshold on 46 of 66 ordinary movement rows,
all three additional high jumps and all five input checks. All seven
deferred corner tests failed. That makes 54 of 81 rows. On 46 rows the
lower bound of the two-sided 95% Wilson interval also reached 95%.
Results such as 96/100 leave substantial uncertainty.

The first two columns below compare Drive10 and under15 on the same
16 validation inputs. The third uses the reserved 100 starts per row.
High mode has its own stricter clearance check. The speed target is
2 m/s in both builds for this comparison.

| Test | Stock /16 | Powered /16 | Final /100 | Final measurement |
|---|---:|---:|---:|---|
| Quick standing | 15 | 16 | 100 | 367 mm mean centre-of-mass rise |
| High standing | — | 16 | 100 | 1.018 m mean first-flight clearance |
| High inverted | — | 16 | 97 | Three short first flights |
| High inverted after a longer settle | — | 16 | 100 | 1.046 m mean first-flight clearance |
| Directional from rest | 16 | 16 | 99 | 633 mm mean rise |
| Landing and driving | 16 | 16 | 99 | One missing takeoff |
| Walking jump | 11 | 16 | 97 | 116 mm mean rise |
| Upright wall | 3 | 16 | 91 | Six short departures |
| Inverted wall | 0 | 16 | 96 | Two short departures |
| Wall then drive | 6 | 16 | 86 | Ten failed trials included a valid push |
| Running jump | 0 | 14 | 70 | 1.989 m/s mean approach |
| Running jump then drive | 0 | 6 | 33 | 30 unsettled landings |
| Short sprint | 0 | 0 | 0 | 1.959 m/s, 41 ms of sustained tracking |
| Full run | 0 | 0 | 0 | 1.609 m/s, 45 ms of sustained tracking |
| Obstacle from rest | 0 | 0 | 0 | Zero clean crossings |
| Running obstacle | 0 | 0 | 0 | 54 approaches below 1.8 m/s |

See [all movements and intervals](MATRIX.md), [failure counts](FAILURES.md),
[numeric summaries](results.csv) and [individual trials](trials.jsonl.gz).
Thirteen of the 8,100 final trials failed a safety gate. Eleven exceeded
the 80 W trial mean during fast driving. One standing obstacle trial
spent too long near joint limits. One running obstacle trial reached
8.2 mm of contact depth against a 6 mm limit. All counted as failures.
The maximum instantaneous draw was 6,775 W. No trial had an unrequested
push, brace or climb under the dispatch checks.

### Why the misses matter

The near-wall tests start with the robot close to the wall. An additional
[drive from the centre](DRIVING.md) gave 53/96 passes over both orientations.
On a longer approach the leading foot can already be loaded against the
wall. Very brief lift-offs followed by another floor contact count as
failed departures even if the next bounce looks good.

A good running launch needs more than speed. Only one of the 30 missed
running jumps had a slow approach. Twenty-six had less than 60 ms of
first flight and three had no supported takeoff. In the short sprint
the speed can look right on the HUD while lateral velocity, rotation
or foot support breaks tracking. The target requires a continuous 500 ms.

**Next investigation** — Use a short history of encoder changes, switch
states and IMU readings to detect a loaded foot before takeoff. Compare
ways to unload it on a deliberate J press while the other feet still
support the body. Measure the first loss of support and any recontact
at 1 kHz on fresh starts. Retain the second-press requirement. The data
do not establish a physical upper bound on the robot.

## What changed

The experimental simulator allows higher voltage and current, with
winding losses charged to a common electrical budget. These settings
are for simulation. The model cannot tell you whether physical motors,
batteries, gearing or legs could survive them. Every maneuver uses
the same masses, geometry, grip, gravity and collisions as the stock
build. The controller sees only the IMU, joint encoders, tip switches
and driver commands.

The original standing-jump check requires controlled takeoff and
landing. In addition, [high mode](vertical.json) requires the lowest
part of the spider to clear a metre on that first flight. Crossing
the obstacle requires the full footprint to stay above the obstacle
for the entire overlap under a 1.22 m roof. A peak height cannot
establish a crossing. Likewise the 2 m/s test requires sustained
tracking with support, low slip and controlled heading. A fast burst
can still fail it.

### What the controller knows

The locked [under15 profile](profiles/under15.json) keeps Drive10 for
slow movement and uses separate faster gaits. At a jump press the
controller reads the requested direction, its current gait and the
sensors. It loads and extends the legs, changes foot reach during
flight and returns to drive on landing. A second press requests an
extension toward the wall. A badly timed press may fire into air.

Inverted moving launches can choose among seven strokes. Five small
networks rate each one from the current sensor readings, with the
legs ordered relative to the direction of the press. A new stroke
has to beat the original by 0.15 in mean predicted score. The
controller has no distance, wall normal, future button input or
world position. The choice cannot initiate a maneuver.

### Power settings

| Limit | Drive10 | Powered maximum |
|---|---:|---:|
| Shared electrical supply | 90 W | 7,500 W |
| Stall torque per joint | 2.5 N·m | 32.5 N·m |
| No-load speed per joint | 6 rad/s | 78 rad/s |
| Reference slew per 20 ms | 0.12 rad | 1.56 rad |
| Winding loss at stall per joint | 6 W | 1,014 W |
| Allowed trial mean | 80 W | 80 W |

The separate experimental profile raises the simulated supply, torque
and speed limits. The torque and speed intercepts scale together up to
13×. Winding loss at a given torque stays the same.
The controller requests less authority during most
movements. The [original configuration](../mobility/v1/robot.json)
and its results are separate. A larger shared supply alone had little
effect in [early testing](JOURNAL.md#supply-versus-motor-power).

## Reproduce the controller

Run from the repository root after [setup](../README.md#ubuntu-setup).
Driving and scoring use the checked-in controller directly. Training
uses the same solver with a compiled batch of twenty 1 ms steps per
decision. Tests compare its simulated states and energy with the
live path. The [original training](../mobility/TRAINING.md) covers PPO.
This series uses CMA-ES to tune gait and jump parameters and supervised
learning on paired physical outcomes to select inverted strokes.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python -m powerdrive.freeze
python -m powerdrive.rebuild plan
python -m powerdrive.rebuild train --workers 6
python -m powerdrive.rebuild verify
```

The rebuild starts from versioned parents. It checks each selected
generation and the complete controller hash, including fitting the
selector from the saved paired trials. Run the training command again
to resume. Local progress lives under `runs/powerdrive`. The
[journal](JOURNAL.md) also lists the rejected experiments and their
compute costs. The rebuilt controller depends on deterministic floating
point behavior. Use the pinned Python packages and the same CPU
environment for exact comparisons.

## Reproduce the measurements

The [manifest](lock.json) fixes the controller, plant, power profiles,
test inputs and scoring code before the first reserved trial. Use a
fresh checkout for an independent rerun. Interrupted evaluations resume
from completed trials in `runs/powerdrive/scores`.

```sh
python -m powerdrive.evaluate stock --workers 6
python -m powerdrive.evaluate under15 --high --workers 6
python -m powerdrive.evaluate under15 --split final --workers 8
python -m powerdrive.report
python -m powerdrive.diagnose
python -m powerdrive.evidence --verify
python -m powerdrive.endurance --out powerdrive/replays
python -m powerdrive.crosscourt --workers 2
python -m docs.approach --workers 3
python -m docs.press_timing --workers 3
python -m docs.runup --workers 3
python -m docs.wall_input --workers 6
python -m docs.jumps
```

The last command draws the side views and uses DejaVu Sans Mono and
Lato Black. The recorded traces compare against a fresh simulation at
each control tick. Regenerating replays can change timing metadata.
Treat the final population as published test data. Reserve new starts
before evaluating any further controller changes.

The [clean rebuild check](JOURNAL.md#independent-rebuild) regenerated
14 of 16 selected searches, including every jump, and refitted the
inverted selector. It reused the saved march and incline checkpoints.
The assembled profile matched the locked hash exactly.
