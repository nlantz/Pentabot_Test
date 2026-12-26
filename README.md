# Pentabot mechanical review

Five identical legs, 15 independent revolute joints. This handoff ends at
mechanical approval. The preview pose is a visual reference only.

## Ubuntu setup

Tested on Ubuntu 24.04 with Python 3.12 on x86-64. From the project root run

```sh
sudo apt install python3-venv libgl1 libxcb-cursor0
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The pinned environment includes build123d, ocp-vscode, pytest and mypy.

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


## CAD preview

Install the Python and OCP CAD Viewer (bernhard-42) extensions in VS Code.
On the ThinkPad T480, fully quit **all** VS Code windows, then from this
directory use XWayland with `code --ozone-platform=x11 .`. Select
`.venv/bin/python` via **Python → Select Interpreter**. Open [preview.py](preview.py),
start the viewer from the OCP sidebar's Viewer Manager if it hasn't opened
automatically, then run **Python → Run Python File in Terminal**.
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
