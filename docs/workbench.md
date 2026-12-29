# Pentabot simulation workbench

Use this workflow to test how a chosen design responds to a driver. The controller
can miss a command. Keep the design, seed, goal, command trace and checkpoint
together when interpreting any result.

## First run on Ubuntu

Use the [Ubuntu environment](../README.md#ubuntu-setup), install
`libsdl2-2.0-0` and run `.venv/bin/python -m pip install -r requirements-rl.txt`.
The desktop uses PySide6 and MuJoCo. Workers need no display. From the project
root, start with one command.

```sh
.venv/bin/python -m workbench desktop examples/workbench/mixed.json
```

1. **Design.** Save a duplicate. Choose a leg and tip material, click Apply to leg,
   change watts and choose a sensor suite. Set the height unit to ft and enter 1
   for a 0.3048 m obstacle. Run speed is in m/s. The JSON pane exposes every
   field, including ordered axes, leg overrides, profiles, materials, goals,
   budgets and seeds. Wait for validation or click Apply edits. Changes lists
   field paths and old/new values. Correct a highlighted invalid field before saving.
2. **Inspect.** Drag to orbit and scroll to zoom. Toggle close and cage views.
   Select a joint, move its slider, invert, reset or drop. Gold arrows mark
   axes, green tips are rubber, red tips are spikes, blue rays show selected
   range directions and red body parts indicate interference. The right menu
   shows preflight, samples, the neutral-command policy vector, motor assumptions,
   friction pairs and target settings. On a small screen use the divider to
   resize panes and scroll inside them. Screenshots below use 1110 × 695 pixels.
3. **Train.** Click Use smoke budget under Design for the short path. Select
   the desired policies in Train. Set **Total steps** and **Per skill** there.
   PPO uses complete batches of the size shown above those fields. Review
   Preflight on the right, check **Train anyway** under the budgets and click
   **Train**. A new timestamped run appears in the path box. To try a resume,
   set the total and per-skill budgets to at least two batches.
   Click Interrupt during a rollout. Wait for the cancellation checkpoint.
   Use Open run to recover the saved design, then Resume into a fresh directory.
   Logs report elapsed time, throughput, validation measurements, target,
   saturation and the stop reason. **Active** counts the control ticks on which
   the training policy could act. **Mean forward** is the signed speed in
   the requested direction, in m/s. The sustained measurements can still be
   zero while this mean improves. A worker error appears in this same log.
4. **Evaluate and compare.** Choose latest or best, then Evaluate. Inspect
   `final/report.json` and Replay failure. Select two directories in Compare.
   Check the settings diff and matched conditions before comparing success rates.
   Export A or B to keep the settings and measured evidence. Open run restores
   a saved snapshot even if the original source file has changed.
5. **Play.** With the saved experiment and checkpoint selected, choose empty,
   obstacle, target, vertical, horizontal or shell. Use Untimed practice or the
   configured round duration (180 s by default). Click Pilot. A below-target
   controller is usable. The HUD lists available policies. Press V to replay
   captured frames, V again to return, or use Open replay on a saved file.

![Design and resolved spider](review/workbench/design.png)
![Interference and changed power budget](review/workbench/warning.png)
![Resumed PPO job at its step budget](review/workbench/train.png)
![Live horizontal spinner round](review/workbench/round.png)

## Controls

| Intent | Keyboard | SDL controller |
| --- | --- | --- |
| Move in the body plane | W/S forward/back, A/D left/right | Left stick |
| Turn | Q/E | Left/right bumper |
| Aim | Arrow keys | Right stick |
| Jump or request one push | J | A / Cross |
| Strike | K | X / Square |
| Hold brace, hold climb | B, C | B / Circle, Y / Triangle |
| Cancel, pause, reset | X, Space, R | Back, Start, right stick click |
| Replay, slow, camera, new seed | V, L, F, N | Window buttons |

The white arrow is local +X. Green and orange show movement and aim. Local
+Y is left on the upright robot. Commands stay in the physical body frame
through inversion, so the apparent direction may reverse. There is no heading
estimate or world-frame correction. A full stick requests the configured speed.
Diagonal sticks keep their bearing. The yaw buttons request ±1 rad/s.

A jump edge starts a timed launch, including at rest. After support loss or
the launch interval the limbs briefly reach along the commanded bearing, then
coast. A fresh edge in the flight interval needs a valid switch or force
sample to request a push. A sensor can report the wrong opportunity. Only
actual loaded wall work and a controlled exit can earn wall credit. No button
is queued for a future wall. Without another input the robot falls. Brace and
climb take precedence while held. Only one locomotion policy owns the action
at a time. A directed strike adds a bounded residual on the best aligned spike
limb by neutral geometry. Aim is fixed on the press. Cancel clears intent.
No command teleports, searches a copied world or changes momentum. Explicit
reset and practice starts are separate operations.

SDL2 maps known devices and falls back to raw axes and buttons. Open Inputs
to see device hints, raw codes and current bindings. Centre both sticks and
calibrate. Adjust axis numbers, centre, span, dead zones, sensitivities,
inverted axis names and button codes. Profiles persist in `runs/gamepads.json`.
Use `.venv/bin/python -m workbench.devices` for a standalone tester. For an
optional physical check, plug in a controller, confirm neutral and partial
diagonals, tap then hold jump, remap strike, unplug while moving and reconnect.
Pause or refocus before resuming. Confirm no stale motion or duplicate press.
Only synthetic inputs were tested during implementation.

## Headless commands

Use fresh output directories. The bounded integrated check starts without any
existing weights. It trains 16 steps on each of two reference configurations
and 96 across six mixed skills. Both reference variants interrupt after eight steps and resume
for eight more. The internal guard is 180 seconds. The outer limit includes
Python startup. Both guards are for this smoke command only.

```sh
.venv/bin/python -m pytest -q
timeout 200s .venv/bin/python -m workbench smoke --out runs/check
.venv/bin/python -m workbench replay runs/check/horizontal.json --run runs/check/mixed
.venv/bin/python -m workbench desktop runs/check/mixed.json
```

Open run → `runs/check/mixed` to pilot that checkpoint. For a manual run,
use the following commands. The recipe command only writes settings.

```sh
py=.venv/bin/python
$py -m workbench validate examples/workbench/mixed.json
$py -m workbench recipe examples/workbench/mixed.json smoke --out runs/test.json
$py -m workbench duplicate runs/test.json runs/copy.json
$py -m workbench diff runs/test.json runs/copy.json
$py -m workbench export runs/test.json runs/snapshot.json
$py -m workbench import runs/snapshot.json runs/restored.json
$py -m workbench train runs/test.json --out runs/test --train-anyway
$py -m workbench evaluate runs/test.json --run runs/test --out runs/test/final --baselines
$py -m workbench compare runs/check/reference runs/check/limited --out runs/pair.json
$py -m workbench candidate runs/test --out runs/candidate.json
$py -m workbench play runs/test.json --run runs/test --scene vertical
$py -m workbench play runs/test.json --run runs/test --scene shell --scripted --seconds .4 --out runs/shell.json
$py -m workbench replay runs/shell.json --window
```

Use `--seconds 0` for untimed interactive practice. The scripted option is
a virtual driver for tests. A round file stores initial pose, actions, commands,
contacts, event times, joint poses, power report and experiment/policy IDs.
Replay uses a separate model and freezes live play. Headless replay checks the
tally against the timeline. Adding `--run` to a round replay re-simulates
from the seed and checks every action and pose to absolute tolerance 1e-6.
Evaluation replays contain poses for viewing. Re-run the same evaluation to
regenerate its measurements. Only load checkpoint archives from trusted sources.

## Experiment format and comparisons

[Reference](../examples/workbench/reference.json) lists the version 1 defaults.
The [quad](../examples/workbench/quad.json) and [mixed](../examples/workbench/mixed.json)
files illustrate smaller patches. Objects merge, lists replace in order.
Per-leg overrides apply after shared defaults. The root robot dimensions use
mm, degrees and kg. The generator converts to SI. Other lengths are metres,
latency is labelled in ms, and angular velocity is rad/s.

- Each radial leg has a stable L number. A leg override can set `mount` XYZ
  and `rotation` intrinsic XYZ or replace `stations`. Axes rotate in the
  given local order. Each station extends along its local +X to the next
  pivot. All player axes have individual actuators. Adjacent links use
  collision proxies trimmed around the common pivot. Extreme short links
  and interfering neutral poses can fail validation. MuJoCo infers inertia
  from full capsules, the sphere and any additional tip/motor masses.
- The reference matches the original 2 kg geometry and 120° physical knee
  stops. The mixed example uses the same five legs with spike material on
  L1 and rubber on L2 through L5. Both materials cover the end of the lower
  link at zero reach. Changing the tip material preserves the leg geometry,
  joint count and mass. The material sets friction and contact scoring.
- A saved manifest contains resolved inputs, model version, source commit,
  source digest and fingerprints. Action IDs, profile assignments, limits,
  ordered sensors, scales and command convention define the interface.
  Incompatible interfaces reject weights even with equal tensor sizes.
  Changed dynamics, materials or targets require fresh training or explicit
  `--resume PATH --transfer` with matching interfaces. Transfer starts a new
  optimizer. Recipe or skill changes restart training. Evaluation-only
  changes permit re-evaluation. Names and camera choices do not change motion.
  A saved checkpoint includes the optimizer, curriculum, policy hashes and
  dependencies. A changed foundation invalidates dependent weights.
- Compare paired trials with the same seeds, command schedule, goals, scoring
  conditions and model version. Inspect every config difference. A wattage-only
  pair tests sensitivity to that one input. A measured peak does not establish
  a minimum rating. Ablate a sensor or reduce a limit and retest before
  suggesting necessity.

### Motors, contacts and sensing

All motor ratings refer to the geared joint output. No extra gear multiplier
applies. If `includes_motors` is false, a small inertial sphere adds each
motor mass at its pivot. Otherwise link masses already include the motors.
`power.overrides` uses full IDs such as `L2.knee`. The stock and agile
profiles are illustrative. Neither the bus nor the motors model heat or depletion.

At each 1 ms step by default, position and speed feedback request torque.
Driving torque falls linearly from stall to zero at no-load speed. Braking
is torque-limited, with no regenerative credit. Impacts can back-drive the
joint. For each joint, estimated input W is

```text
idle + max(torque * speed, 0) / efficiency + stall_watts * (torque / torque_limit)^2
```

A common scale on bounded torque solves the resulting quadratic against the
remaining budget. Below aggregate idle the drives shut off. With zero dynamic
demand they draw idle if available. Actual actuator forces supply the reported
work and electrical statistics. Work uses pre-integration angular speed.
The 1 ms and 0.5 ms extension fixtures drew 3.968 and 4.039 J respectively.
The corresponding positive mechanical work was 2.413 and 2.504 J. These are
numerical checks of a model with estimated losses.

The 4.88 × 4.88 × 1.22 m closed cage is an editable assumption inspired by
NHRL. Toggle `roof` for open tests. Explicit pairs set solver friction.
Ordinary Coulomb friction needs compression. One vertical plane cannot balance
its normal on a free robot. Two perpendicular walls alone require μ₁μ₂ > 1
to cancel each other's normals and retain capacity for weight in static
equilibrium. Even that condition cannot guarantee a usable pose.
The preflight upper bound includes frame contacts. Dynamic impacts, floor
braces and extra support have different conditions. For a ballistic COM rise
h after takeoff, vertical speed must reach √(2gh) and kinetic energy mgh.
Run-up energy, stroke, launch duration and loss matter. Foot clearance and
body altitude are different measurements.

Opponents roll on a planar chassis approximation with bounded drive effort.
The red paddle rotates vertically at the nose, the bar sweeps horizontally
and the rotating outer shell is hazard-only. Physics tests the actual solids
at substeps. There is no swept-volume correction for arbitrarily fast impacts.
Any weapon contact counts, even a stalled hazard or spike clash. A new spike
contact on chassis requires an active strike, directed closing by the spider,
axial alignment and sufficient impulse or sustained pressure. Hit and jam are
each credited at most once until separation with a 12 ms chatter interval.
A hit and receipt within 20 ms register a trade. No health or damage is modeled.

Channels supply scaled measurements plus sample age and validity. Encoders
measure joint angles and rates. Switches latch tip contact across a control
tick without identifying the other object. Force gives tip vectors in the
body frame. Load measures joint torque. The IMU supplies estimated down and
body angular velocity. Rays start at the centre along configured body axes.
Perfect sensing explicitly adds world position, quaternion, linear velocity,
four wall gaps, opponent presence, position, rotation, linear and angular
velocities and rotor rate. Alter channel order, hz, latency_ms, noise, bias
and dropout in Design. Resets clear buffers. Transitions preserve them.
The policy also receives requested movement, yaw, aim, button states, latched
directions, elapsed times, dispatch state, selected strike axes, its prior
action and the previous motor targets relative to neutral. Two shared clocks
at 2 and 3 Hz supply sine and cosine features scaled by the command. There is no
reward, scenario tag, target transform or future rollout in the driver.

### Policy version and practice

Start a fresh **Train** run for `spider-3`. Existing experiment JSON files
still load. Earlier checkpoints use a different drive controller and cannot
resume or transfer. Select **best** under Train before piloting to use the
best validated weights.

One shared network processes each leg's own joint and contact samples,
command history and local direction of travel. It combines these features
with their mean across legs and the selected body sensors. A shared output
layer adjusts each joint by up to 0.24 rad around a bounded reference.
The controller smooths the targets and enforces the configured slew and joint
limits. Valid IMU readings damp unrequested yaw and let the reference reflect
planar bends during inversion. With valid switches or force samples, each
loaded foot opposes the requested motion. A trailing foot approaching its
travel limit unloads and can return when the sensor reports release. On
designs with four or more legs, the controller gives the most extended foot
priority and keeps nearby legs available for support. It uses the neutral
foot positions to identify neighbors. There is no fixed leg order. Without contact
sensing the policy supplies the movement directly. Compare the untrained
baseline to see how much motion comes from this feedback before learning.
Launch, wall, brace and climb use slew-limited changes to motor targets. Strike
adds a residual on the selected limb. During coasting only that limb can be
powered by a strike.

Drive practice starts at 35% of the configured stick range. It advances to
65% and then 100% at 20% and 50% of the available drive budget. Validation
progress can advance a stage earlier. A new speed applies at the next episode.
Only practice scales the commands. Validation keeps the full requested speed.
Practice mixes keyboard directions, continuous stick bearings, braking,
reversals and recovery. Other skills mix short local
opportunities with full approaches. Held-out evaluation keeps the complete
trials and the omitted or mistimed input probes. PPO updates the actor only
for dispatched actions and, for attack, only for the selected limb. The value
function learns from the full sequence, including the consequences of a push,
flight and landing.

## Reading evidence

See the [verification log](review/workbench/checks.md) for the measured smoke results,
fixtures, machine and unmeasured behavior.

- Drive requires continuous floor-supported speed in the requested direction
  with lateral, yaw, tracking and drag limits. Inspect reversal, stop and
  inverted recovery separately. The default is 1 m/s for 0.5 s.
  The Train log shows mean absolute yaw error, roll/pitch angular speed
  (wobble) and load-weighted tip slip. Validation also records how evenly
  the feet share load over time, the penalty for actions above 75% of range,
  and the mean squared second difference of successive policy commands.
  The latter measures abrupt changes in commands in control ticks.
  Forward progress with well-placed, load-bearing feet earns extra credit.
  These diagnostics help rank checkpoints with equal success rates.
- The default obstacle is 0.3048 m high and 0.08 m wide. The substep test
  conservatively requires the whole vertical envelope clear while its
  horizontal bounds overlap, with the entire robot inside the obstacle span.
  It must start on the near side, cross in one supported launch, land beyond
  the far edge and recover. Bypasses, ceiling contacts, tucking without COM
  rise and falls fail. Open standing clearance is a separate diagnostic.
  Other explicit targets are clearance, COM rise and absolute body-centre apex.
- A wall push needs a command, tip loading, impulse, positive work on loaded
  limbs, release, outward velocity and recovery. A passive bounce fails.
  Brace measures simultaneous support on adjacent walls, limited slip and
  floor-free dwell. Climb also needs COM gain while loaded and a controlled exit.
- Strike reports separate hits, jams, misses, receipts, trades, recovery and
  timing by opponent. Bad aim, absent commands, late and omitted presses
  are labelled probes. Eligibility follows inputs. Failure to approach remains
  in the denominator. Missing trials prevent a pass.
- Read `report.json` for per-trial results, measured distributions and Wilson
  95% intervals. Check the variant, scene and face strata. Nearby perturbations
  are correlated, so the intervals are descriptive. Validation seeds begin at
  20000, locked final seeds at 40000 and training starts from 42. Use
  `--split validation` during development. Use final only after selection.
  Compare `--baselines` and `--previous PATH` on the same suite. The legacy
  directional walker, 10 mm standing gate and aligned arena body-height demos
  use different observations and gates. Keep them as historical evidence.

## Owner recipes for serious training

**Unrun.** Generate and inspect a separate file before starting. The example
selects 1,048,576 steps per skill, four CPU workers, 256 steps per worker per
rollout, five epochs, a 48-hour overall cap and validation every 64 rollouts.
Six skills allow 6,291,456 total steps. A plateau after six validation checks
without improvement stops that skill. It does not certify success.
The full evaluation uses 12 seeds, perturbations, three seconds per trial and
an 80% requested fraction. Compact checks screen progress. A candidate that
passes the screen must also pass full validation with the retained policies.

```sh
py=.venv/bin/python
base=examples/workbench/mixed.json
$py -m workbench recipe "$base" serious --out runs/owner.json
$py -m workbench validate runs/owner.json
$py -m workbench benchmark runs/owner.json
```

Add the following selection to the recipe command for a subset. With a compatible
saved set, select only the missing skill and pass the old run to `--resume`.
This freezes unselected policies and checks dependencies. Launch must be
available for a second wall press. Include drive for post-flight control.

| Goal | Selection from scratch |
| --- | --- |
| Drive, steering, stops and recovery | `--skills drive` |
| Launch and landing | `--skills drive launch` |
| Wall push | `--skills drive launch wall` |
| Corner brace | `--skills drive launch brace` |
| Climb | `--skills drive launch brace climb` |
| Ground and airborne attacks | `--skills drive launch attack` |
| Combined design | Omit the skills flag |

Start deliberately, in a fresh directory, after reviewing the warnings.

```sh
OPENBLAS_NUM_THREADS=1 $py -m workbench train runs/owner.json --out runs/owner --train-anyway
```

After Ctrl+C or desktop Interrupt, resume only if budget remains. The runner
finishes a rollout and starts a new one on resume. It restores the policy and
optimizer on a compatible continuation. It does not resume a half-finished
physics trajectory. Inspect `curve.json`, `result.json`, `best.json`,
`best-SKILL.json` and `latest.json`. Select a specific step directory or best.
The trainer ranks complete checks by success rate and uses partial progress
to break ties. Drive rewards supported progress up to the requested speed
and penalizes overshoot, lateral drift, yaw error and dragging. The other
skills measure takeoff and flight, powered wall work, loaded support and rise,
or hits and recovery. These scores never satisfy a pass threshold by themselves.
Later skills use the best validated checkpoint from the preceding skill.
An interruption preserves the latest optimizer state without replacing a
completed best check with missing trials.

```sh
$py -m workbench train runs/owner.json --resume runs/owner --out runs/continued --train-anyway
$py -m workbench evaluate runs/owner.json --run runs/continued --choice best --out runs/continued/final
$py -m workbench play runs/owner.json --run runs/continued --scene horizontal
```

The brief quad benchmark measured about 45, 87 and 109 control steps/s with
one, two and four workers on an i7-8650U. At 109 steps/s, one million steps
alone take roughly 2.55 hours. The six-skill budget would take about 16 hours
at that rate before updates, frozen-controller inference, validation and disk
writes. Benchmark your own design. This is a planning estimate.

## Troubleshooting

- **PPO stalls.** Inspect dispatched steps, progress versus target, failures,
  recovery, clipping, saturation and sensor age. Start with local practice,
  check the selected prerequisites and compare seeds. Record a changed goal
  as a different experiment. A plateau is evidence about the run.
- **Implausible contacts.** Inspect pair values, actual tip geometry and
  self-interference. Compare time steps and check penetration and impulse.
  Never infer adhesion or a motor requirement from a single impact.
- **Slow window or missed press.** Check input delay versus measured inference,
  control period and sensor latency. Try headless evaluation. For a software
  renderer or offscreen test use `MUJOCO_GL=egl QT_QPA_PLATFORM=offscreen`.
  Verify raw SDL events, stick signs, span and dead zones before remapping.
- **Rejected artifact.** Open the original run, inspect Changes and confirm
  the action IDs, sensor layout, scales, dependencies and hashes. Use a new
  output directory. Partial staging directories are never selected. Keep the
  full checkpoint directory when moving to another machine.
