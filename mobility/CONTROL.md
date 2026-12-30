# How the spider moves

The driver sends a body-relative velocity, a turn rate and button edges or
holds every 20 ms. The driver chooses the approach. The controller has no
map, goal, terrain query, simulator pose, world velocity or future input.
It uses the requested motion, earlier controller outputs, joint positions and
rates, the body-frame down vector, gyroscope and five binary tip switches.
The model also exposes a perfect channel in its original configuration.
The new controller ignores it. Scores, contact forces, COM, power and slip
are measured outside the controller.

## Why the original walked crookedly

The baseline test in the [journal](JOURNAL.md) isolates the old reference
motion from the PPO corrections. At a 0.30 m/s forward request the original
moved at 0.093 m/s. Zeroing the residual gave 0.094 m/s. The old stance
sweep applied only part of the velocity request. Increasing that sweep
alone worsened angular oscillation. Simply paying for more forward progress
would still leave a problem with how each leg cycles back into position.

All five legs have identical link geometry. The first tip has less traction
on the floor than the other four. At high speed, the leg most closely aligned
with travel has little leverage from shoulder yaw. It has to generate more
of its stride with the hip and knee, which also set support height. A moving
foot that takes load too early or releases it late can turn the body. The
other legs cannot instantly undo that rotation. The [removal tests](ABLATION.md)
and [motor measurements](SATURATION.md) distinguish this effect from a
whole-robot power shortage. In particular, on full upright runs the speed
envelope reduced shoulder torque on about 32% of shoulder samples even
though the 90 W bus never limited the drive in those trials.

## One controller, several coordination problems

* **Walking.** Each leg gets the common translation plus the local tangential
  velocity for a requested turn. Its reference toe follows a stance sweep and
  a raised return, offset by two fifths of a cycle from its neighbor. A
  two-link inverse maps horizontal span and height to hip and knee angles.
  Shoulder yaw sets the horizontal bearing. Different legs take different
  strokes on a curve.
* **Running.** Two pairs exchange support. The most nearly fore or aft leg
  takes shorter, more frequent strokes. The assignment has hysteresis as
  the driver turns. Cyclic corrections compensate measured phase-dependent
  yaw. Gravity, gyro history, encoders and touch history inform feedback.
  Accumulated yaw feedback follows the requested turn through braking.
  It cannot hold a world heading using an external compass.
* **Learned correction.** A shared PPO network uses radial and tangential
  coordinates for each leg. A second PPO network makes small foot placement
  corrections at intermediate speeds. The inputs include prior sensor values,
  prior corrections, phase and a first-tip material flag. Training uses
  outcomes measured from physics. Only exported weights and local features
  are needed while driving.
* **Inverted.** The gravity projection chooses the knee solution. The robot
  can walk and jump from the elevated, folded configuration. A large speed
  request drives the knees through straight into a lower running stance,
  using the encoders to transfer load. This takes time and remains in that
  branch for the drive. The inverted jump results from a fresh start do
  not guarantee the same jump after running.
* **Launch.** A deliberate press on support initiates a finite extension,
  then unloading. For a released stick after motion, an ensemble selects
  among four braking patterns from the loaded posture. A moving directional
  launch carries part of the sweep into push-off. At speed a small earlier
  loss of support can end the first flight before the larger hop.
* **Wall and corner.** On a directional launch the legs extend toward the
  requested bearing. The first sensed front contact ends powered reaching.
  A second deliberate press in the flight window permits a wall stroke.
  There is no surface identity in a switch reading. An early, late or
  misdirected press can miss. Bracing and climbing require a hold. Releasing
  the button withdraws the feet. The controller never walks to a corner.

The position references are limited to the configured joint ranges and
0.12 rad per control tick. They are interpolated through twenty 1 ms motor
updates. No new sensor information is used inside that interpolation. The
ordinary torque-speed curve, electrical budget and MuJoCo contacts determine
what moves. The long-drive checks verify the slew bound, power and absence
of external applied force arrays.

## Where to start in the code

The [driver](pilot.py) connects live input to [dispatch](maneuver.py),
[walking and running](stride.py), [inverted coordination](high.py) and
[launch](launch.py). The [assembly recipe](recipe.json) names the retained
experiments. Earlier optional branches support reproducing the comparisons.
[Benchmark scoring](benchmark.py) and [input generation](suite.py) remain
separate from control.
