# Pentabot

## Drive the locomotion controller

After the Ubuntu and workbench setup below, run `./drive-spider` from the
repository root. Press **2** for a 0.30 m/s walk, use **WASD** to move and
**Q/E** to turn. The default speed request is 1 m/s. Drive10 passed all
800 held-out walks at 0.30 m/s. Running, wall jumps, corner moves and
one-meter jumps missed their targets. See the [movement matrix](mobility/MATRIX.md).
See the [driver guide, experiment journal and movement tests](mobility/README.md).

## Simulation workbench

Design a radial spider, inspect the actual MuJoCo model, train selected
PPO skills, compare measured results and pilot the saved controller.
The human chooses the approach, timing and aim. The robot coordinates
its joints under the configured sensing and electrical limits.

After the [Ubuntu setup](#ubuntu-setup), install the learning packages
and SDL2, then open the [desktop workbench](docs/workbench.md).

```sh
sudo apt install libsdl2-2.0-0
.venv/bin/python -m pip install -r requirements-rl.txt
.venv/bin/python -m workbench desktop examples/workbench/mixed.json
```

![Design and inspect the mixed-tip spider](docs/review/workbench/design.png)

For a reproducible headless check in a fresh directory, run

```sh
timeout 200s .venv/bin/python -m workbench smoke --out runs/check
```

This runs 128 total PPO control steps, including interruption and resume.
It evaluates three configurations, compares a matched wattage pair and
re-simulates five recorded rounds. The exercise checks the software.
The smoke policies missed the requested skill targets. See the
[walkthrough, results, controls and owner training recipes](docs/workbench.md).

The original five-leg, 15-axis model remains available below. Its mechanical
review is approved. Its CAD and legacy demos use their original assumptions.

## Ubuntu setup

Tested on Ubuntu 24.04 with Python 3.12 on x86-64. From the project root run

```sh
sudo apt install python3-venv libgl1 libegl1 libxcb-cursor0 libxkbcommon-x11-0 \
  libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libx11-xcb1
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The pinned environment includes build123d, ocp-vscode, MuJoCo, pytest and mypy.

For headless CPU training, evaluation and interactive policy playback see
[Training and replay](docs/training.md). Install the extra dependencies there
before running the learning tests.

## Legacy wall jumps

For the biggest jumps, run `.venv/bin/python arena.py --profile boost`.
Click the window and press **1** for the 97.5 cm running jump, **4** for
the corner rebound or **5** for the triple. Press **B** after recovery
for slow replay. See [boost results](docs/arena.md#higher-jumps-and-manual-steering)
for motor assumptions and limits.

With `requirements-rl.txt` installed, start a slow three-push chain in the corner.

```sh
.venv/bin/python arena.py --demo triple --slow
```

Watch for the yellow marks on the blue, orange, then blue wall. Press **B**
after landing and recovery to replay. Press **L** for normal speed.
Keys **1–5** reset to a practice position and launch a running jump,
single wall, double wall, simultaneous corner or triple. **J** tries a
jump from live play. See [arena controls and measurements](docs/arena.md).

The arena defaults to experimental 10 N·m, 24 rad/s actuators on the same
2 kg robot. The walking and standing jump commands below retain the
original 2.5 N·m, 6 rad/s settings.

## Legacy walk and jump

After installing `requirements-rl.txt`, run the bundled controller locally

```sh
.venv/bin/python simulate.py --policy examples/walking
```

Click the Pentabot window. Press **J** to jump, then **B** to replay at
one-fifth speed. Press **I** to invert and **J** to jump from the other side.
Add `--demo` for a four-second demonstration with a jump and a push.

| Key | Live action |
| --- | --- |
| W / S, A / D | Hold to move along world X or Y. Release to stop. |
| Q / E | Hold to turn in either direction |
| J | Stop, stabilize, jump once, then resume any movement still held |
| B | Replay the latest jump in slow motion, then return to live control |
| X | Cancel the jump command and clear held movement |
| I / R | Inverted / normal reset |
| P | Push the body for 100 ms |
| Space / L | Toggle pause / slow motion |
| Esc | Close the window |

Drag to orbit and scroll to zoom. The camera follows the robot. Use the
floor pattern to see its motion. The [jump results](docs/jumping.md) and
[walking results](docs/training.md#stage-5-results) describe how to
retrain the controllers and interpret the measurements.

## MuJoCo physics

Run `.venv/bin/python simulate.py` after setup (rerun the pip command
if upgrading the original mechanical environment). Expand **Control** on
the right for 15 position targets in radians, in the same order as CAD.
Use **Space** to pause, **R** for reset, **D** to drop from 18 cm above
the floor, **I** for an inverted start and **P** for a 30 N push along
world +X for 100 ms. The camera follows the body. Try
`.venv/bin/python simulate.py --demo` for a four-second drop, L1 knee
movement and push. The inspector below is still useful for exact static poses.

[physics.py](physics.py) builds a free base and capsule links from the
shared mounting coordinates and link dimensions. MuJoCo infers inertia from solid shape and specified mass.
Metres, kilograms, seconds and radians apply at runtime. +Z is up in the
world. Each 20 ms control interval contains 20 implicitfast steps. Ground
sliding friction is 0.9. Feet are the lower end caps. A contact near a cap
counts as a foot flag. Neighbor collisions are active and explicit shoulder
pairs restore body contact with low pivot friction. The knee joint uses the
CAD clearance angle as a compliant stop (120°), while a target can still
request 150°. This avoids contact forces at the shared pivot.

Provisional `Servo()` defaults are 2.5 N·m torque, 6 rad/s no-load speed,
35 N·m/rad stiffness and 0.65 N·m·s/rad damping. Each substep bounds target
lead so commanded torque brakes beyond the speed limit. External impacts
can back-drive faster. The solver never clips measured joint velocities.
A 0.001 kg·m² armature and 0.025 N·m·s/rad viscous loss per hinge are
estimates. These are experimental settings, not measured hardware ratings.

Run `.venv/bin/python -m pytest -q tests/test_physics.py` for CAD agreement,
contact, loaded servo and disturbance checks. During development a seed-18
stress run sampled random full-range targets every 200 ms for 10 seconds
each from reset and inverted. Peak sampled penetration was 2.8 mm at
50 Hz with no solver warnings. Brief impacts can be deeper. The ground is
rigid with numerical contact compliance.


## Inspect on Ubuntu

After setup, run this one command from the repository root in a graphical session.

```sh
.venv/bin/python viewer.py
```

The Qt window runs locally. Drag to orbit, scroll to zoom, and use the
foot labels to identify legs. The 50 mm grid is a reference plane only.
Use arrow keys on a focused slider for 1° steps, Page Up/Down for 10°,
and Home/End for the nominal extremes.

1. Start with **Symmetric** off. Change L1 yaw from 0° to +1°. Only L1
   should turn. **Reset pose** restores the view and all five (0, −25, +90) triples.
2. On L1 try Home and End on each joint, resetting between trials.
   Expect ±90°, ±120° and ±150° respectively. From reset take the knee
   down nine Page Down steps to straight and six more to −60°.
   Only the lower link swings through straight.
3. Enable **Symmetric** and move that knee up to −50°. All knees
   follow. The checkbox itself preserves the pose. Only the edited
   joint type is synchronized. Uncheck it and move L3 to −49° to
   verify independence. Recheck it and reset. Expect the original
   view, values and independent mode.

### Mechanical approval walkthrough

Use **Reset pose**, leave **Symmetric** off and focus L1 Knee.
Press End then Page Down once for +140°. Both L1 links turn red.
Page Down twice to +120° to clear the warning without resetting.
For the other cases, reset first and follow the table in
[Interference checks](#interference-checks). The viewer permits blocked
angles for inspection. The top-right list shows every intersecting pair.
Scroll there when more than two pairs are present.

| [Clear reset](docs/review/reset.png) | [Knee +140°](docs/review/hit-knee.png) |
| --- | --- |
| ![Clear pose](docs/review/reset.png) | ![L1 upper and lower interfere](docs/review/hit-knee.png) |

These captures are from the Ubuntu 24.04 Qt window. Qt Test supplied keyboard
and pointer events for the walkthrough. Visual checks covered the starting
view, knee motion, the three highlighted pairs, and symmetric interference.
At +150° on all knees the list has five pairs. Reset restored a pixel-identical
starting view. Open the [reset STEP assembly](Pentabot.step) for external review.

## CAD preview

Install the Python and OCP CAD Viewer (bernhard-42) extensions in VS Code.
On the ThinkPad T480, fully quit **all** VS Code windows, then from this
directory use XWayland with `code --ozone-platform=x11 .`. Select
`.venv/bin/python` via **Python → Select Interpreter**. Open [preview.py](preview.py),
start the viewer from the OCP sidebar's Viewer Manager if it hasn't opened
automatically, then run **Python → Run Python File in Terminal**.
Compare with the [OCP canvas capture](docs/review/ocp.png).
Expand Pentabot to inspect the body and ten links. Try `Design(upper_length=180)`
and uncomment the L1 edit in the preview. Rerun to see all five longer
upper links and just one yaw change.

## Model conventions

[pentabot.py](pentabot.py) defines the design. Use `Design().pose()` for
the reference, or supply five `Angles(yaw, pitch, knee)` in L1–L5 order.
Each pose exposes `.legs`, `.parts`, `.mass` and a build123d `.assembly`.
All lengths are **mm**, angles **degrees**, masses **kg**. Reserve conversion
to metres and radians for a future simulator boundary.

- Right-handed body frame, origin at sphere centre, +Z normal to the equator.
  L1 starts on +X. Looking from +Z, successive shoulders are 72° counterclockwise.
  This indexing assigns no front or required upright side.
- At zero, both links extend radially outward along local +X. Local +Y
  points along the equator towards increasing azimuth. Shoulder yaw about
  +Z (±90°) rotates the pitch axis with it. Shoulder pitch about that
  rotated +Y (±120°) tips a horizontal link towards −Z for positive angles.
  Both axes intersect at the upper link start. Knee pitch (±150°) about
  the parallel axis at its end adds to shoulder pitch. Zero knee is straight.
  Limits are inclusive. Invalid angles raise `ValueError`.
- Body radius 50, mass 1. Each cylindrical span is 150 between cap centres
  with radius 7.5. Each complete link weighs 0.1, including its rounded
  ends. The lower end is the rounded foot, with no extra joint or mass.
  The nominal total is 2. Changing dimensions leaves these specified masses fixed.
- `shoulder_offset=7.5` places each pivot one link radius outside the body,
  tangent at reset. A larger offset leaves an abstract mounting gap.
  No bearings, mounting hardware or twist axes are modeled.
- `RESET` sets every leg to (0, −25, +90). `Angles()` gives (0, 0, 0).
  To change a dimension across tools, edit the default on `Design`.

## STEP

[Pentabot.step](Pentabot.step) is the reset assembly. Export an arbitrary pose
and reopen it with OCP CAD Viewer running in the project terminal environment

```sh
.venv/bin/python - <<'PY'
from pentabot import Design, RESET, Angles
angles = list(RESET)
angles[2] = Angles(48, 15, -70)
Design(upper_length=180).pose(angles).export_step("trial.step")
PY
.venv/bin/python -c 'from build123d import import_step; from ocp_vscode import show; show(import_step("trial.step"))'
```

Use `Design().pose().export_step("Pentabot.step")` to regenerate the reference.
Alternatively open the file with FreeCAD. Expect 11 named solids, including
a 100 mm body. Measure cylindrical spans between cap centres. The example
changes L3 and extends every upper span to 180 mm. Check both round trips
with `.venv/bin/python -m pytest -q tests/test_step.py`.

## Interference checks

```python
from pentabot import Angles, Design, RESET

design = Design()
print(design.pose().interferences())  # []
angles = list(RESET)
angles[0] = Angles(90, -25, 90)
print(design.pose(angles).interferences())  # [('L1 lower', 'L2 upper')]
```

Each row starts from reset, with **Symmetric** off. Change just the
indicated L1 slider. All other legs stay at (0, −25, +90).

| Motion | L1 (yaw, pitch, knee) in degrees | Expected pair |
| --- | --- | --- |
| Reset | (0, −25, +90) | Clear |
| [Pitch](docs/review/hit-pitch.png) | (0, +110, +90) | Body and L1 upper |
| Knee | (0, −25, +140) | L1 upper and L1 lower |
| [Yaw](docs/review/hit-yaw.png) | (+90, −25, +90) | L1 lower and L2 upper |

The model checks the current pose, without sweeping the path between
poses. Each sphere or rounded cylinder is exactly the volume within
its radius of its centre point or axis segment. For unrelated links and
the body, Open CASCADE measures the shortest distance between those
points and segments. Tangency is clear (distance tolerance 10⁻⁷ mm).
The shoulder is tangent at reset and has no exempt body volume. An
offset smaller than the link radius can cause even reset to interfere.

The knee is an abstract joint. Allow the connected links to overlap
only inside a sphere of radius **one link diameter** (15 mm here) about
their common pivot. On that sphere each cylindrical span covers a
30° half-angle around its direction from the knee. Overlapping patches
imply penetration outside the sphere. Shorter spans can cover less
because of the rounded cap. In this design knee folds beyond ±120°
interfere despite the ±150° nominal range. The chosen joint region is
a design assumption to review before any hardware or simulation work.
