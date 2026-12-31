# Powered jumps

[Setup](../README.md#ubuntu-setup) · [Lab journal](JOURNAL.md) · [Frozen targets](rules.json) · [Stock results](../mobility/MATRIX.md)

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

I interpreted permission to raise power as permission to raise the
simulated supply, voltage and current limits. The torque and speed
intercepts scale together up to 13×. Winding loss at a given torque
stays the same. The controller requests less authority during most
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
python -m docs.jumps
```

The last command draws the side views and uses DejaVu Sans Mono and
Lato Black. The recorded traces compare against a fresh simulation at
each control tick. Regenerating replays can change timing metadata.
Treat the final population as published test data. Reserve new starts
before evaluating any further controller changes.
