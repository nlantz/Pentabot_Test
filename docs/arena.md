# Wall jumping

From the [project root](../README.md#ubuntu-setup), install the learning
dependencies once. The trained [motions](../examples/arena.json) ship with
the project. No training service or GPU is needed.

```sh
.venv/bin/python -m pip install -r requirements-rl.txt
.venv/bin/python arena.py --demo triple --slow
```

Follow the yellow contact marks. The robot runs in, pushes off blue,
crosses to orange, pushes off blue again, lands and walks out. The bands
on the walls are 20 cm apart. The camera follows the body. Drag to orbit
and scroll to zoom. Press **L** to return to normal speed.

![A yellow marker shows the first leg contact in a three-push sequence.](review/wall-contact.png)

## Controls

Run `.venv/bin/python arena.py` for a live window at the double-wall start.
Click the window and press **J**. The top left shows the next contextual
jump and the current attempt. Wait for **PASS** or **Miss** before pressing
**B**. Replay uses a separate robot, pauses live play and stops driving.

| Key | Action |
| --- | --- |
| 1 | Reset to open floor, run and jump |
| 2 | Reset near one wall and rebound |
| 3 | Reset by the corner, push off one wall then the adjacent one |
| 4 | Reset by the corner and push off both walls together |
| 5 | Reset by the corner and chain three pushes on two walls |
| J | Request a jump from the current state without resetting |
| T | Cycle the next corner request through double, simultaneous and triple |
| W/S, A/D, Q/E | Move along world X, move along world Y, turn |
| X | Cancel and clear movement. Momentum still carries the robot. |
| R / I | Reset at the last practice start, upright or inverted |
| P | Apply the existing test push. A disturbed attempt cannot pass. |
| B | Play the last completed attempt at one-fifth speed |
| Space / L / Esc | Pause, toggle slow motion, close |

**J** uses four ideal, world-aligned proximity rays. Within 90 cm of two
adjacent walls it uses the selected corner move. Near one wall it chooses
a single rebound. On open floor it chooses the cardinal direction closest
to held movement, defaulting to +X. Hold movement through landing to steer
the walking exit. The controller reflects any component aimed into the
participating walls during the exit. Releasing movement gives the trained
default exit for 1.3 seconds. Then ordinary driving resumes.

The robot may back up, turn a nearby leg toward the wall and briefly
settle to line up. Alignment times out after nine simulated seconds.
It then runs for 440 ms directly into takeoff. The run-up and jump use
joint targets only. Practice keys explicitly reset the scene. A live
request never relocates the body or applies an external force.

## What passed

All five practice starts passed with the bundled extreme profile. The
last column is a separate test with seed 32890. Each maneuver used 20
starts offset by up to 70 mm on each axis. The check mirrored starting
positions across the cage and alternated upright and inverted starts in
blocks of four. These are deterministic simulation trials on this machine.
Expect some misses in free driving, especially after changing the cage.

| Move | Peak body center above floor | Time without floor support | Wall timing | Varied starts |
| --- | ---: | ---: | --- | ---: |
| Running | 500 mm | 455 ms | No wall contact, 674 mm forward COM travel | 20/20 |
| Single | 410 mm | 338 ms | 44 ms contact span | 20/20 |
| Double | 408 mm | 484 ms | 56 ms free between walls | 20/20 |
| Corner | 346 mm | 341 ms | 11 ms simultaneous contact | 19/20 |
| Triple | 342 mm | 383 ms | 29 ms then 61 ms free between walls | 19/20 |

Peak is the center of the spherical body. Floor-free time includes time
pushing on walls. In the triple the three lower-leg normal impulses were
2.60, 2.62 and 0.98 N·s. There were 73 ms clear of both walls before
touchdown. The contact spans may include several taps against the same
panel. Wall indices in the measurements are local to the maneuver.

The [powered impulse test](../tests/test_arena_controls.py) copies the
robot at each first contact in the triple, keeps the initial millisecond
of impulse and disables all motors in the comparison for the remaining
contact span. The coasting copies produced 0.51, 0.69 and 0.62 N·s. Each
powered push exceeded its matching coasting result, including the return
to the first wall.

```sh
.venv/bin/python arena.py --verify
.venv/bin/python arena.py --verify --demo triple
.venv/bin/python arena.py --verify --trials 20 --seed 32890
```

These commands need no display. They print JSON and exit nonzero if any
requested attempt misses a gate, including the two misses above.
The last command can take a few minutes. Use the same commands with
`--profile stock` or `--profile agile` to compare motors.

The meter reads solved MuJoCo contacts every millisecond. Success requires

- A run-up above 0.15 m/s without touching a wall, followed by launch and
  touchdown in the same trace. One floor-free interval must last at least
  80 ms and reach 120 mm body height. A running jump also needs 60 mm
  forward travel.
- A wall push needs at least four loaded milliseconds, 0.30 N·s of lower-leg
  normal impulse, 0.05 J net motor work on the loaded legs, and 0.15 m/s
  outward center-of-mass speed after release. Positive work is evidence of
  active motors. It does not isolate how much impulse a passive collision
  would have contributed.
- At least 12 ms clear before the first push and between successive walls,
  or at least 3 ms of simultaneous lower-leg loading in the corner.
  Both corner velocity components must point away from the walls after
  the final release. The robot needs 50 ms free before landing.
  Extra wall contacts outside this flight invalidate the attempt.
- Less than 6 mm peak floor or panel penetration and under 100 ms of body
  contact in the measured launch and exit. The mean velocity error over the
  last half-second of the exit must stay within 0.08 m/s and 0.25 rad/s.

## Mechanical assumptions

The four rigid panels approximate a right-angle corner inspired by the
NHRL 12 lb cage. The 4.88 m square, 1.22 m height and 0.55 panel friction
are configurable assumptions. Official dimensions and surface properties
remain unverified. The floor uses 0.9 friction. There is no roof, kick
plate, obstacle or opponent. The default robot still weighs 2 kg.
Gravity, geometry, inertia and joint stops come from the existing model.
There is no wall adhesion, scripted lift or midair body torque.

| Profile | Torque limit per joint | No-load speed | Single-wall peak |
| --- | ---: | ---: | ---: |
| stock | 2.5 N·m | 6 rad/s | 147 mm |
| agile | 5 N·m | 12 rad/s | 221 mm |
| extreme | 10 N·m | 24 rad/s | 410 mm |

All three profiles have their own learned single-wall motion. For other
moves the lower profiles try the extreme weights at their own torque,
speed and target increment limits. Only extreme passed both chains in
this comparison. This does not establish the minimum motors needed.
These settings are simulation experiments. Power supply, gearing, heat
and hardware survival at impact are unverified.

```sh
.venv/bin/python arena.py --demo single --profile stock
.venv/bin/python arena.py --demo single --profile agile
.venv/bin/python arena.py --width 4.88 --depth 4.88 --height 1.22 --friction 0.55
```

## How the motions were learned

The Stage 5 walking weights remain fixed. Sep-CMA searches two launch
distances and twelve sets of fifteen joint increments, each used for two
20 ms steps. The initial search used the standing jump as a seed.
The wall transfer search supplied starting points for the corner and
three-push searches. Subsequent searches varied gait state and distance.
The bundled library combines selected candidates from multiple runs.

During the live run-up a worker tries learned alternatives on a private
copy of the current MuJoCo state, including the same nearby walls and
actuator limits. It selects the first predicted pass and falls back to
the primary motion if all miss. This assumes exact simulation state and
contact dynamics. Difficult choices can briefly slow the viewer. Only
the actual live trajectory earns a pass. No saved poses drive live play.

To continue a search in an unused directory, run

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python train_wall.py triple \
  --prior examples/arena.json --sigma .02 --variations 3 \
  --generations 32 --out runs/arena-new
.venv/bin/python arena.py --skills runs/arena-new/arena.json --demo triple --slow
```

Omit `--prior` to seed from the original jump. A previous `best.npy` also
works as a prior. Training reuses walking snapshots on flat ground to
screen placements efficiently. It writes generation winners, scores
and the best search candidate. Export requires a fresh live run from
reset with all strides, contacts and recovery. A successful export
replaces the requested move in a copy of the bundled library with that
candidate and saves its measurements in `live.json`. It leaves the original
library untouched.
