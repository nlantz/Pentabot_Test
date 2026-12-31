# Powered locomotion experiments

Started 2026-12-30 22:21 UTC after the original 24 h investigation.
The original build and replays remain at 7a5d69b. The powered protocol is
12c41bc. The simulator has no thermal or structural failure model. A successful
overdrive setting here would say nothing about safe real hardware operation.

## Protocol

The user authorized higher power limits, a 2 m/s run target and deferral
of corner climbing. The user subsequently confirmed that this includes
higher motor torque, speed and supply power in a separate profile.
Stock tests use the
unmodified 2.5 Nm, 6 rad/s servos. A voltage factor v multiplies both
intercepts of that same torque-speed envelope by v and stall loss by v².
The servo reference can slew at that no-load speed. Requested voltage
is bounded by the profile. PD gains are control variables. Software can
request the original envelope for slow motion. All axes share the same
non-regenerative supply. Mass, inertia, damping, contacts, geometry, solver,
materials, arena and sensors are inherited. The 80 W trial mean and all
original safety gates still apply. The driver only uses encoders, tip
switches and IMU. No distance input or perfect state reaches the policy.

Run commands from the repository root after activating the venv.

```sh
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
python -m powerdrive.evaluate stock supply --priority --workers 5
python -m powerdrive.evaluate stock --workers 5
python -m powerdrive.evaluate pulse --cases standing directional wall inverted_jump inverted_wall running --workers 2
python -m powerdrive.learn rise2 powerdrive/recipes/rise.json --workers 2 --generations 110
python -m powerdrive.learn wall1 powerdrive/recipes/wall.json --workers 2 --generations 96
```

The optimizer uses CMA-ES over bounded parameters, common random inputs
per generation, and fresh train-only screening every five generations.
It compares the incumbent, population winner and mean against each other.
The checkpoint in runs/powerdrive/search/NAME includes optimizer and random
state. Resume the same command after interruption. The history logs generation,
elapsed wall seconds, objective, mean proxy score, proxy passing fraction, COM
rise, clearance, first flight ms, tilt radians, displacement, depth mm, joint
second difference estimate, electrical J, stable fraction, body contact fraction,
wall impulse, work and outgoing speed. Proxies guide learning only. Live scoring
uses the original 1 kHz instrumented Python simulation with additional checks.

## Supply versus motor power

Drive10 at 90 W used 1,341 worker seconds for 416 priority validation trials.
Upright runs averaged 0.926 m/s. Running jumps approached at 0.903 m/s.
Neither passed once. Standing passed 15/16 at 10 mm average COM rise.
Wall jumps passed 3/16 and inverted wall jumps 0/16. Test 900 W with
identical servos to isolate bus clipping before changing motor limits.

## Pulse

A direct IK extension at four times stock voltage was intended to give
more airtime for the second press. Upright standing cleared 224 mm at
its best point on average but failed 16/16. A tiny loss of contact during
loading breaks the first flight. Wall impulse averaged 1.016 Ns yet all
16 failed. Look for a continuous loading stroke, slower airborne reach,
and a separate voltage for the driver's push.

The first four generations of the rise search (36 s with two workers)
were discarded. The C training observer counted self-contact against the
body as a ground strike. Fixed the observer and restarted from generation
zero. The official scoring path never used this observer. Regression tests
compare positions, sensors, energy and geometry against live physics.

Pulse consumed 482.6 worker seconds. None of its 96 validation trials
passed. The loaded stance search (rise2) reached 12/12 training proxy
passes with 34 mm clearance at generation 20, after 220.48 s on two
workers. Stopped this branch when a direct extension from the current
reference produced 278 mm clearance at 14/14 training proxy passes in
its first generation. The new action controls individual hip and knee
increments, allowing a rising reference velocity on the first control
tick, without exceeding the commanded voltage envelope.

```sh
python -m powerdrive.learn burst1 powerdrive/recipes/burst.json --workers 2 --generations 128
python -m powerdrive.evaluate burst0 --cases standing directional --workers 1
python -m powerdrive.learn stride_push powerdrive/recipes/stride_push.json --workers 2 --generations 100
```

burst0 is the burst1/g0000 checkpoint. For wall jumps compare loading
before extension with direct extension while in motion. The estimate
of flight starts at the first physical departure in both training and
validation. Very short gaps during the transition from a stride to
a jump have been the primary failure in early trials.

The 900 W supply-only comparison used 2,500.9 worker seconds. Neither
approach speed nor the principal jump pass counts improved. burst0 used
220.1 worker seconds for 32 live trials. Standing passed 15/16 at 254 mm
mean first-flight rise, compared with 10 mm before. Directional jumps
regressed from 16/16 to 1/16. Reject this as a general controller.
burst15 exports burst1/g0015 as a starting point for separate steering
optimization. Signed forward displacement and lateral error matter for
steering. Match landing velocity to the current command.

## Faster gaits

Use the previous diagonal support planner with a new frequency,
voltage, PD gains, acceleration ramp and gyro feedback. The first
untuned upright sprint reached 2.06 m/s but only 38 ms continuous
tracking. The inverted trial struggled to transition out of the folded
stance. Search on randomized sprints and validate on the original
long runs too. Fast gait logs replace jump metrics after proxy success
with speed, lateral error, yaw error, sustained ms, tracking fraction,
depth mm, smoothness, watts, airborne fraction, wobble, final 100 ms
speed, peak speed and peak watts.

## First combined profile

wall1 reached generation 15 after 741 s on two workers, with zero
proxy successes in 28 fresh trials. Stopped it. A separate audit of
100 train seeds (indices 5000–5099) found 98 loaded pushes with wind10
but zero first flights of 60 ms. With reach10, 81 took off for at least
60 ms, 81 had some loaded contact, 52 generated enough normal impulse,
69 met the work gate, and 17 passed the combined training checks. Only
one of 34 later presses succeeded. These counts overlap. The two profiles
are generation 10 of wall1 and stride_push respectively.

```sh
python -m powerdrive.audit reach10 wind10 --workers 2
python -m powerdrive.learn aim1 powerdrive/recipes/aim.json --workers 2 --generations 105
python -m powerdrive.learn inverse1 powerdrive/recipes/inverse.json --workers 2 --generations 100
python -m powerdrive.evaluate atlas --cases standing directional wall wall_drive inverted_jump landing_drive no_second early late cancel walking_jump turn_jump arc_jump --workers 2
python -m powerdrive.learn altitude powerdrive/recipes/altitude.json --workers 2 --generations 110
```

atlas combines burst1/g0050 for vertical jumps, aim1/g0005 from a stationary
directed press, stride_push/g0015 from motion, and inverse1/g0000 on the
inverted elbow branch. The burst1 search stopped after generation 52 (765 s
on two workers). At generation 50 there were 14/14 training successes.
The live standing check passed 16/16 at 0.631 m mean first-flight COM rise,
0.664 m mean maximum clearance and 2.60 kW mean peak draw. This leaves
a material gap to a clean 1 m obstacle crossing. A naive increase to 11x
voltage lifted the COM 0.865 m on train seed index 13 but consumed 213 J
in the shortened screen and exceeded the smoothness threshold. Test
an independently controlled second thrust tick and a timed free-flight
tuck. Retain the 80 W mean and all other gates.

## Vault

Stopped aim1 at generation 21 (593 s) and compared five checkpoints
on the same 100 train starts for each of directional and landing drive.
The generation 5 checkpoint used in atlas scored 80 and 82. Generation
20 scored 100 and 100. This matched the diagnosis in live simulation.
Three of 16 directed launches in atlas showed upwards motion but no
supported departure by the frozen clearance test. The dedicated launch
search now penalizes these losses of contact and excessive pre-press
wall impulse. Frozen pass criteria are unchanged.

```sh
python -m powerdrive.screen aim1/g0000 aim1/g0005 aim1/g0010 aim1/g0015 aim1/g0020 --cases directional landing_drive
python -m powerdrive.combine vault atlas jump=altitude/g0015 aim=aim1/g0020:jump inverse=inverse1/g0020
python -m powerdrive.evaluate vault --cases standing directional obstacle_standing inverted_jump landing_drive inverted_landing warm_inverted --workers 2
python -m powerdrive.learn clean powerdrive/recipes/clean.json --workers 2 --generations 74
python -m powerdrive.learn clean_inverse powerdrive/recipes/clean_inverse.json --workers 2 --generations 74
python -m powerdrive.learn race1 powerdrive/recipes/race.json --workers 2 --generations 130
```

Altitude stopped after generation 25 (513 s), inverse1 after generation
27 (682 s). All 16 standing trials with vault cleared between 1.003
and 1.009 m at the lowest point of the robot. Mean COM rise was
0.947 m and mean peak draw 5.42 kW. The first thrust uses a factor
of 12, giving 30 Nm stall and 72 rad/s no-load, followed by much
lower power. Directional jumping passed 16/16 at 633 mm COM rise.
These are separate from crossing the obstacle.

atlas improved live wall success to 7/16 and wall followed by driving
to 9/16. The single-press, early and late checks each passed 16/16.
In the nine regular failures, six showed a one-millisecond first flight.
Other misses included one- and two-millisecond tip contact and landing
before releasing the wall. The stride_push search was stopped after
generation 30 (1174 s). The next experiment separates launch optimization
from extension and recovery after the second press.

Vault passed 16/16 each on standing, directional, upright landing drive,
inverted standing and a later inverted jump. It failed 9/16 inverted
landing drives and all 16 obstacle jumps. It used 735.6 worker seconds,
compared with 1542.2 for the longer atlas validation. The 160-start
standing screen gave 160/160 passes for altitude generations 15, 20
and 25. Mean clearance at generations 20 and 25 was 1.018 m.

## Sprint transfer and pushing from a stride

```sh
python -m powerdrive.combine updraft vault jump=altitude/g0020 aim=altitude/g0020:jump race=race1/g0020
python -m powerdrive.evaluate updraft --cases sprint inverted_sprint running run_landing obstacle_running run inverted_run turn_jump --workers 2
python -m powerdrive.learn inverse_aim powerdrive/recipes/inverse_aim.json --workers 2 --generations 55
python -m powerdrive.learn range1 powerdrive/recipes/range.json --workers 2 --generations 85
python -m powerdrive.combine stepoff vault turning=burst0:jump mobile=clean/g0020 inverted_mobile=clean_inverse/g0020 inverted_aim=inverse_aim/g0015 race=race1/g0020
python -m powerdrive.learn contact powerdrive/recipes/contact.json --workers 2 --generations 75
python -m powerdrive.learn contact_inverse powerdrive/recipes/contact_inverse.json --workers 2 --generations 75
```

Updraft averaged 1.991 m/s on short sprints with mean absolute speed
error 0.060 m/s and 0.401 rad/s absolute yaw. Sustained tracking
averaged 34 ms. The long runs averaged 1.666 m/s. The next experiment
moves the fifth foot out of phase with the diagonal supports and
puts more weight on floor contact. Stopped race1 after 31 generations
(820 s). Running takeoff attempts approached at 1.887 m/s but first
flights averaged 2 ms. High jumps while turning contacted the roof in
all 16 live trials. All eight categories failed in updraft (830.5 worker
seconds). Keep that setting out of the default pilot. Test a smaller
extension for launches during a turn and a different curve for each
wall-reaching leg. The upright first-departure curriculum stopped at
generation 20 after 796 s with 34/36 short screen successes.

## Loaded stride and timed tuck

The abbreviated takeoff screen for the inverted branch reached 86%
on 36 trials at generation 20. Stopped at generation 26 (849 s) to
start contact training. The inverted directional optimizer reached
24/24 in several screens, then stopped at generation 22 (564 s).
The lower pulse while turning (stepoff) avoided ceiling contact but
passed only 7/16. The next export keeps the original turn launch.
Walking and arc jumps reached 15/16 and 14/16, respectively. Inverted
landing drive reached 13/16. The running search conditions leg commands
on the current phase using measured angles and angular speeds. The driver
can press during an unsupported running phase. Force still requires a real
landing and the first departure is measured from the actual button edge.

```sh
python -m powerdrive.learn bridge powerdrive/recipes/bridge.json --workers 2 --generations 90
python -m powerdrive.learn running1 powerdrive/recipes/running.json --workers 2 --generations 62
python -m powerdrive.evaluate stepoff --cases turn_jump walking_jump arc_jump inverted_landing inverted_directional wall inverted_wall wall_drive inverted_no_second no_second --workers 2
python -m powerdrive.combine bound stepoff aim=range1/g0020 mobile=contact/g0000 inverted_mobile=contact_inverse/g0005 turning=drive10
```

range1 stopped at generation 21 (633 s). Generation 20 traveled 0.912 m
on average in the 28-trial directional screen with 0.982 m peak low point.
A useful range alone cannot fit the 0.22 m gap above the obstacle. Test
sweeping the limbs to either side during flight, with no sensor input about
the obstacle. The training surrogate projects the body and link extents
onto the stick direction after each 20 ms tick in ordinary empty-arena
jumps. It estimates shortfalls at three distances in the travel direction.
Only an actual obstacle trial with all original collisions and substep
checks can count as crossing.

## First explicit second-press success

The full stock comparison took 9,722 worker seconds for all 78 rows of
16 trials. Stepoff used 1,310 worker seconds on ten rows. Its inverted
wall result was 7/16 versus 0/16 stock. Using the new reach extension
improved spring to 16/16 upright and 15/16 inverted under live
validation, plus 13/16 with a driving resumption. All 80 negative-action
checks passed. The same reach regressed walking and arc jumps to 1/16 and
2/16. Inspection showed a body strike after the front toes were lifted
too far. Try opening the landing stance later in flight, using the same
reach and no extra push. Spring used 1,785 worker seconds. Keep the
upright search at generation 35 (2,192 s), inverted at generation 45
(2,401 s) with earlier checkpoints included in comparisons.

Bound used 344 worker seconds. A longer directed jump passed 16/16
but landing into driving and obstacle crossing both failed 16/16.
Thirteen obstacle attempts violated safety gates. The fold search
reached generation 41 (1,284 s) without closing the 17 cm clearance
margin in its training surrogate. Stopped to check against a real wall.
Bridge at generation 21 (953 s) and a second four-leg gait called orbit
at generation 32 (1,135 s) both remained far below 500 ms tracking.
Orbit reached 1.88 m/s but only about 20 ms on its latest train batch.
Retain the diagonal pairs for now. Elbow tests keeping the inverted
knees on the positive branch during fast motion.

```sh
python -m powerdrive.learn orbit powerdrive/recipes/orbit.json --workers 2 --generations 70
python -m powerdrive.learn fold powerdrive/recipes/fold.json --workers 2 --generations 64
python -m powerdrive.combine spring bound mobile=contact/g0015 inverted_mobile=contact_inverse/g0020 aim=aim1/g0020:jump
python -m powerdrive.evaluate spring --workers 2 --cases wall wall_drive inverted_wall no_second inverted_no_second early late cancel walking_jump arc_jump turn_jump inverted_landing
python -m powerdrive.evaluate bound --workers 2 --cases directional obstacle_standing landing_drive
python -m powerdrive.combine liftoff spring mobile=contact/g0025 inverted_mobile=contact_inverse/g0035 running=running1/g0035
python -m powerdrive.combine narrow liftoff aim=fold/g0035
python -m powerdrive.learn catch1 powerdrive/recipes/catch.json --workers 2 --generations 66
python -m powerdrive.learn elbow powerdrive/recipes/elbow.json --workers 2 --generations 65
python -m powerdrive.experts phase --workers 3 --count 512
```

Running1 stopped at generation 40 after 2,075 s on two workers.
Liftoff passed 4/16 running jumps and 0/16 landing drives from a run.
Compare 24 candidate curves against identical driver sequences, simulated
from the original start for every candidate. Store only pre-action sensor
samples, the press bearing, leg phase and subsequent outcomes for learning.

## Consistent release from stride

Liftoff consumed 963 worker seconds. Wall passed 16/16 and wall drive
15/16 but walking and arc jumps each scored 0/16. Narrow used 272 worker
seconds and scored 0/16 on obstacles, with 9 unsafe. The shortened stance
reduced clearance. End the fold branch. In larger train-only comparisons
liftoff passed 108/120 walls, 103/120 wall drives and 150/200 inverted
walls. Opening the stance before touchdown took walking jumps from
1/120 to 117/120 and arc jumps from 1/120 to 112/120 in paired screens.

A train audit of 450 inverted approaches found 87 brief first departures,
80 of them between 50 and 60 ms. This coincides with changing from
launch to retraction. Upright wall had 38/450 misses including 15 in
the first 5 ms. Test shaping the velocity of the next two references and
blending towards the measured leg configuration as support unloads.

```sh
python -m powerdrive.combine balanced liftoff mobile=catch1/g0010 running=running1/g0040
python -m powerdrive.evaluate balanced --cases walking_jump arc_jump wall wall_drive inverted_wall running run_landing no_second inverted_no_second cancel early late turn_jump --workers 2
python -m powerdrive.failures balanced --count 450 --workers 3
python -m powerdrive.learn release powerdrive/recipes/release.json --workers 2 --generations 82
python -m powerdrive.learn release_inverse powerdrive/recipes/release_inverse.json --workers 2 --generations 82
```

## Drive recovery

Balanced took 1,882 worker seconds. Wall, wall drive and inverted wall
each passed 15/16. All 80 negative dispatch and cancellation tests passed.
Walking jump passed 15, arc 14, running 3, and driving after running
jump 0. In the last category the requested landing speed is 0.60 m/s.
Test the original gait through 0.75 m/s with the same takeoff. Cruise is
balanced with race_above set to 0.75. It reduced trial mean power from
52.9 to 44.7 W but passed 0/16 and only 2/16 analog tests in 256 worker
seconds. This handoff alone is insufficient. For subsequent training
measure the longest stable tracking window, its onset after touchdown
and the return to steady motion, along with the flight and safety costs.
The recovery training log replaces energy with mean watts, stable with
drive, and the wall columns with stable duration ms, onset ms and final
stability. Inverted landing failures were at 462, 484 and 534 ms versus
the 450 ms gate. Test modest changes in voltage and posture.

```sh
python -m powerdrive.evaluate cruise --cases run_landing analog --workers 1
python -m powerdrive.learn springback powerdrive/recipes/springback.json --workers 2 --generations 44
python -m powerdrive.learn roll powerdrive/recipes/roll.json --workers 2 --generations 88
```

Elbow stopped at generation 52 (1,461 s with two workers). Generation
50 averaged 1.76 m/s, but yaw error was 0.95 rad/s and support plus
tracking lasted only 13 ms. Try rolling the foot down gradually with
a time-continuous foot path, four staggered supports and open-loop
damping and inertia compensation on each millisecond of the 50 Hz
commands. No new observations. Limit each reference increment before
integration and test against the live servo.

## Transfer to new running inputs

The 512 pairs of training starts with 24 takeoff curves used about
2,500 seconds on three workers. A four-network classifier (64 and 40
tanh units) predicted a preferred curve from 61 driver and sensor
features. A split within training gave 29/103 for the best fixed
curve, 30/103 for predicted and 74/103 for the best possible hindsight
choice. Fitting took 14 seconds. Live validation took 454 worker seconds
and matched balanced with 3/16 running, 0/16 driving after a run jump,
0/16 running obstacle. Reject the selector. Test continuing the sweeping
movement into the third 20 ms of takeoff to avoid the very short gaps
at 43 ms. Also train a slower jog with sustained floor support.

```sh
python -m powerdrive.fit phase phase1
python -m powerdrive.evaluate phase1 --cases running run_landing obstacle_running --workers 2
python -m powerdrive.learn sweep powerdrive/recipes/sweep.json --workers 2 --generations 76
python -m powerdrive.learn jog powerdrive/recipes/jog.json --workers 2 --generations 104
python -m powerdrive.learn rebound powerdrive/recipes/rebound.json --workers 2 --generations 50
```

Catch1 stopped after generation 39 (2,623 s). Springback stopped
after generation 24 (1,520 s). Generation 10 gave 127/150 inverted
landing recoveries even though the small internal check had 35/36
combined. All 150 inverted directional jumps passed in the same larger
comparison. Rebound starts from lower voltage and samples more landing
drives to reduce the cost of an unreliable handoff.

## Unloading torque

Roll stopped at generation 52 (2,333 s). Even with continuous
trajectories it tracked for only 34 ms on its last batch. The two
release searches stopped at generations 45 and 57 (2,897 and 2,927 s).
A full landing screen showed little transfer. Upright generation 25
passed 108/120 wall, 106/120 wall drive, 112/120 walking and 109/120 arc
jumps. Inverted generations 10 and 20 passed 146/200 wall attempts.
Sweep stopped at generation 21 (1,439 s) with 34/60 clean running
takeoffs at the last comparison.

On inverted training start 70500 the last foot was 10 micrometres
clear at 56 ms but contacted the ground again at 57 ms, followed by
a long flight. On upright start 70604 a similar contact came at 45 ms.
Keep scoring the first flight only. Test separately commanded damping
on the third control tick. On the same 100 starts, the 8x setting at
kp 35 and kd 2.1 improved first departures from 94 to 98 upright, 42
to 64 running, but regressed inverted from 78 to 2. This screen took
about 250 s with four workers. Use that setting in damped for upright
motion only. Try a stronger first extension while inverted to get a
cleaner release before the third control tick.

```sh
python -m powerdrive.braking --count 100 --workers 4
python -m powerdrive.presets
python -m powerdrive.evaluate balanced --workers 3
python -m powerdrive.evaluate damped --workers 2 --cases running wall wall_drive walking_jump arc_jump run_landing no_second
python -m powerdrive.learn highjump powerdrive/recipes/inverse_height.json --workers 2 --generations 85
python -m powerdrive.learn shove powerdrive/recipes/shove.json --workers 2 --generations 75
python -m powerdrive.learn pounce powerdrive/recipes/pounce.json --workers 2 --generations 66
```

## Braking transfer and recovery

Live validation of damped used 1,218 worker seconds and improved running
jumps to 7/16, wall and wall drive to 16/16 each. The 9 running failures
included 4 approaches below 1.8 m/s and 6 broken departures, overlapping.
Walking and arc jumps dropped to 12 and 11. All nine missed landings
had body contact. Continue to improve reach and opening together and
test fast approach consistency on runs. The unmodified, high upright
standing stroke also poses a problem for short intervals between inputs.
The full balanced session passed only 7/16 despite good drive tracking.
A typical flight lasts 0.88 s before settling, incompatible with a stable
return in 0.92 s. Test quicker returns to support with randomly timed
training requests of 0.82 to 1.14 s. Keep both vertical options available.

Jog stopped at generation 67 (2,330 s), rebound at 24 (2,031 s).
Rebound generation 15 helped. Airbrake scored 16/16 each for inverted
landing drive and inverted directional jumps at 0.314 m mean rise.
Jog generation 65 did not restore stable drive at 0.6 m/s following
a jump or sustained tracking at 1 m/s (0/16 each). This validation
used 613 worker seconds. Continue investigating contact continuity.

```sh
python -m powerdrive.combine airbrake damped inverted_aim=rebound/g0015 jog=jog/g0065
python -m powerdrive.evaluate airbrake --cases inverted_landing inverted_directional run_landing meter analog --workers 2
python -m powerdrive.learn launchrun powerdrive/recipes/launchrun.json --workers 2 --generations 60
python -m powerdrive.learn speed powerdrive/recipes/speed.json --workers 2 --generations 96
python -m powerdrive.learn hop powerdrive/recipes/hop.json --workers 2 --generations 48
python -m powerdrive.learn flip powerdrive/recipes/flip.json --workers 2 --generations 48
```

## Comet

Full balanced validation took 13,748 worker seconds. All eight walking
headings, slow transitions, turn and negative-action cases passed every
trial. Inverted session scored zero, upright 7/16. The two starts where
high jumps are useful and the two starts where jumping quickly matters
are tested with exactly the same controller and timing rules throughout.

Highjump finished at generation 84 (3,098 s on two workers). Generation
75 reached 1.046 m peak low point during training. Speed stopped at
generation 54 after 2,935 s, with generation 50 averaging 1.994 m/s but
only 43 ms of sustained tracking. Pounce stopped after generation 32
(3,972 s). Shove stopped at generation 69 (3,663 s) after scoring at most
90/180 on full wall pushes at checkpoints 10, 25, 40 and 45 despite clean
initial departures. Keep the previous inverted technique and test
resisting the change in velocity during release instead.

Comet validation used 2,595 worker seconds. Upright standing passed
16/16 and averaged 1.019 m peak clearance. Inverted standing passed
15/16 and delayed inverted standing 16/16 with peaks near 1.046 m.
Running passed 10/16, walking and arc jumps 16/16 each, wall 16/16
and wall drive 14/16. All 16 attempts to drive after a running jump
failed. The sprint averaged 1.934 m/s but failed the sustained test.
On 300 train-only wall approaches, 284 took off cleanly, 298 loaded
the feet on the wall, 292 met the work threshold, and 269 passed the
combined audit. On inverted approaches the counts were 246, 295, 289
and 228. Improve late push timing and loading before touchdown.
Hop and flip finished at generation 47 in 1,039 and 1,585 s respectively.

```sh
python -m powerdrive.combine comet balanced inverse=highjump/g0075 jump=altitude/g0020 inverted_aim=rebound/g0015 race=speed/g0035 running=launchrun/g0000 mobile=pounce/g0020
python -m powerdrive.evaluate comet --workers 2 --cases inverted_jump warm_inverted standing running wall wall_drive walking_jump arc_jump sprint run_landing inverted_run no_second early late cancel
python -m powerdrive.audit comet --count 300 --workers 2 --key wall
python -m powerdrive.audit comet --count 300 --workers 2 --key inverted_wall
python -m powerdrive.combine quick comet jump=hop/g0045 inverse=flip/g0047
python -m powerdrive.evaluate quick --workers 2 --cases standing inverted_jump warm_inverted session inverted_session cancel
python -m powerdrive.learn soften powerdrive/recipes/soften.json --workers 3 --generations 64
python -m powerdrive.learn finish powerdrive/recipes/finish.json --workers 2 --generations 65
python -m powerdrive.learn jog2 powerdrive/recipes/jog2.json --workers 2 --generations 109
```

## Driver-selected height

Quick validation took 2,434 worker seconds. Upright session rose to
12/16 and inverted session to 7/16. Standing jumps passed 16/16 at
0.422 m mean rise upright, 15/16 at 0.314 m inverted, and the warm
inverted start passed 16/16. Use quick as the default. Add H to select
the high alternative for a stationary vertical jump without firing
it. The height switch is recorded in the dispatch history. Score that
option in three additional rows under vertical.json with the same
gates and a 1 m clearance requirement. Keep all existing tests unchanged.

The running recovery search stopped after generation 36 (4,244 s).
Its initial checkpoint scored 112/150 on running, compared to 110
and 103 after 15 and 25 generations. All three had zero passes on
returning to drive at a jog. There is no evidence for adopting the
later revisions. Switchback tests improvements to the slower jog,
single-press recovery and inverted takeoff. Test a transverse aerial
tuck with the feet kept level using IMU feedback, so the lead and
trailing legs can clear the obstacle within the short apex window.

```sh
python -m powerdrive.combine selectjump quick boost=comet:jump inverted_boost=comet:inverse
python -m powerdrive.combine switchback quick inverted_mobile=soften/g0020 mobile=finish/g0005 race=speed/g0050 jog=jog2/g0015
python -m powerdrive.evaluate switchback --cases inverted_wall inverted_no_second wall wall_drive walking_jump arc_jump sprint running run_landing --workers 2
python -m powerdrive.learn inverted_finish powerdrive/recipes/inverted_finish.json --workers 3 --generations 72
python -m powerdrive.learn plane powerdrive/recipes/plane.json --workers 2 --generations 92
```

## Load at the press

Switchback used 1,352 worker seconds. Inverted wall passed 15/16, wall
16/16 and wall drive 14/16. In the larger inverted wall screen
soften generation 20 reached 223/240 compared with 146/200 on the
previous release. Stopped soften after generation 41 (1,755 s).
Switchback sprint averaged 1.976 m/s, mean absolute error 0.045 m/s,
lateral 0.080 m/s, yaw error 0.340 rad/s, wobble 0.970 rad/s and slip
0.095 m/s. Tracking lasted 37 ms. Running approaches averaged 1.975
m/s with 15/16 above 1.8 m/s. Only ten took off cleanly and nine passed.
No trial passed the return to drive at a jog.

An audit on 600 running approaches found 32 below speed, 172 brief
departures and 151 of those within 25 ms. Help load the feet at the
press using the encoder-derived foot height and vertical velocity,
including rotation estimated by the gyro. Also train rapid vertical
jumps from spins, walks and arcs with randomized lead times for
the mixed sessions. Clear stale inverted foot velocity history on
return to walking in that branch.

```sh
python -m powerdrive.takeoffs switchback --count 600 --workers 3
python -m powerdrive.learn capture powerdrive/recipes/capture.json --workers 3 --generations 70
python -m powerdrive.learn backjump powerdrive/recipes/backjump.json --workers 2 --generations 52
python -m powerdrive.learn stepjump powerdrive/recipes/stepjump.json --workers 2 --generations 52
```

## Wider wall comparisons and transfer

Stopped capture at generation 39 (2,226 s). The new foot velocity
correction peaked at the first checkpoint (55/72 early departures
passed) and failed to improve. Jog2 stopped after 79 generations
(3,976 s), with at most 13/40 meeting the sprint proxy for a 0.6 m/s
jog. Test a travelling wave with all five feet taking equal turns.
This should spread vertical impulses around the cycle and test the
value of the fifth leg. Keep the existing sprint as a separate control.
Finish stopped at generation 35 (3,978 s) and inverted_finish after
48 (2,935 s) for larger comparisons on common starts.

Plane completed 92 generations in 2,945 s on two workers. On live
validation rail passed all 16 directional jumps at mean 1.051 m peak
low point. Obstacle passed 0/16, two unsafe, and driving after landing
only 1/16. Validation used 223 worker seconds. Reject it for driving.
On ordinary directional training start 9220, the leading point had
advanced 0.465 m at 200 ms but the lowest point was just 0.674 m high.
At 560 ms the lowest point was still 1.011 m high but the trailing
point had advanced only 0.500 m. The barrier spans 0.46–0.54 m before
accounting for spawn variation. Try compensating for the yaw generated
by the moving legs during tuck. The launch still has no wall or barrier
position information.

```sh
python -m powerdrive.combine stridejump selectjump inverted_turning=backjump/g0035 mobile=finish/g0030 inverted_mobile=inverted_finish/g0025 jump=hop/g0015 race=speed/g0050 jog=jog2/g0055
python -m powerdrive.combine rail stridejump aim=plane/g0090
python -m powerdrive.evaluate rail --cases directional obstacle_standing landing_drive --workers 3
python -m powerdrive.evaluate stridejump --priority --workers 3
python -m powerdrive.evaluate stridejump --cases inverted_session session --workers 3
python -m powerdrive.learn ripple powerdrive/recipes/ripple.json --workers 2 --generations 118
python -m powerdrive.learn wave powerdrive/recipes/wave.json --workers 2 --generations 108
python -m powerdrive.learn compass powerdrive/recipes/compass.json --workers 2 --generations 90
```

## Wall pushes and streaming inputs

Stridejump used 3,813 worker seconds for 26 priority cases. It passed
16/16 wall, 15/16 wall drive, 15/16 inverted wall and 9/16 running
jumps. All five negative-input and cancel cases and walking, arc and
turn jumps passed every trial. The two long sessions used another
2,325 worker seconds. Upright and inverted sessions passed 15/16 and
10/16 respectively. All six inverted failures missed sustained tracking
on one straight or arc segment apiece. Train the faster end of the
inverted walk while keeping the elbow configuration.

Backjump finished 52 generations (3,170 s) and stepjump stopped at 17
(1,285 s) with repeated 36/36 on the moving vertical jump screen.
The first comparison of H modes on selectjump used 537 and 512 worker
seconds. Both modes scored 16/16 upright and 15/16 inverted, with 16/16
on a later inverted press. High uses the extra first-flight 1 m gate.

The best of four inverted wall curves on common training starts was
inverted_finish generation 25 (331/360) versus 325/360 on switchback.
Upright finish generation 15 passed 215/240 and 210/240 wall and wall
drive, similar to the earlier comet (214 and 212). On a separate
1,000-start audit of stridejump, the upright and inverted proxies
passed 862 and 941. Upright had 35 brief contacts and 32 missed work
thresholds after an otherwise sufficient departure. Work misses averaged
261 ms from the first press to the second versus 211 ms for successes.
Test longer first flight and foot placement responsive to the gyro and
elapsed time of the driver's second press.

Compass stopped after generation 42 (2,140 s) with no improvement
in worst clearance. Ripple stopped after 47 (2,224 s) with 20 ms
sustained and joint second differences above the gate. Train the
stride and running launch together, scoring the quality of the approach
as well as the resulting jump.

```sh
python -m powerdrive.wallstudy stridejump --count 1000 --workers 3
python -m powerdrive.learn airtime powerdrive/recipes/airtime.json --workers 3 --generations 73
python -m powerdrive.learn latepush powerdrive/recipes/latepush.json --workers 2 --generations 65
python -m powerdrive.learn lateinverse powerdrive/recipes/lateinverse.json --workers 2 --generations 45
python -m powerdrive.learn incline powerdrive/recipes/incline.json --workers 3 --generations 66
python -m powerdrive.learn couple powerdrive/recipes/couple.json --workers 3 --generations 86
```

## Timing, tilt and approach stability

Wave stopped at generation 93 (4,383 s), reaching only 287 ms of
continuous tracking at generation 90. Couple stopped at generation
38 (2,086 s). Its best approach and launch fraction remained 41/60,
tied with its first checkpoint. Branch to a first-tick waypoint
controller. Blend the measured joint angles and joint speeds with a
short downward stroke biased towards the lowest legs, respecting the
same one-millisecond velocity bounds throughout. Check the resulting
impulse and the first true departure.

Incline stopped at generation 36 (2,108 s) after repeatedly scoring
48/48 on the short mixed inverted walk test with less than 0.07 rad/s
yaw error on generation 35. Verify that transfer on continuous sessions.
Airtime stopped after generation 36 (2,980 s), with its best joint
approach and landing score at generation 10 (66/68). Latepush and
lateinverse plateaued at generations 25 and 19 (3,091 and 2,013 s).
Compare all on larger randomized inputs.

```sh
python -m powerdrive.combine glider stridejump incline=incline/g0035 turning=stepjump/g0015 mobile=airtime/g0010 inverted_mobile=lateinverse/g0005
python -m powerdrive.wallstudy glider --count 1000 --workers 3
python -m powerdrive.evaluate glider --cases wall wall_drive walking_jump arc_jump inverted_wall inverted inverted_arc inverted_turn inverted_stop inverted_reverse inverted_landing inverted_directional inverted_no_second turn_jump no_second early late session inverted_session --workers 4
python -m powerdrive.learn pressure powerdrive/recipes/pressure.json --workers 3 --generations 80
```

## A new running stroke

Glider took 3,202 worker seconds. Validation upright continuous sessions
reached 16/16, inverted 12/16. Inverted segments all passed. Four
sessions still missed a jump. On shared training inputs, inverted
arc went from 274/300 to 300/300 and straight from 292/300 to 299/300.
Wall and wall drive scored 16/16 each in validation, yet in 1,000 training
starts glider still had only 866 and 921 upright and inverted wall
proxy successes. The higher upright launch reduced late misses but
caused 41 body strikes, mostly after early pushes. A deeper post-push
stance plateaued at 236 and 238 of 270 training wall and wall-drive
attempts. Pad stopped after generation 39 (2,273 s).

Narrowing the upright stance by 22 mm and raising it by 13 mm reduced
brief launches from 11 to 2 out of 180 training starts. Live validation
of compact took 1,824 worker seconds. Landing drive dropped to 5/16,
arc to 8/16, one walk to 14/16 and high standing to 0/16. Reject this
option. Compact_walk also regressed arc jumping in screening.

Pressure completed 80 generations in 2,734 s. On 240 common training
starts generation 45 improved running recovery from 170 to 191, but
scored just 5/240 on continuing into a jog. Compare whole stride periods
of 10, 11, 12 and 14 control ticks. In 120 combined starts a 10-tick gait
with phase offset 1/30 met the approach and first flight goals 96 times.
With those settings live running jumps improved from 9/16 (tempo)
to 13/16 (rhythm) at 1.978 m/s on approach, but still no sustained
sprints, obstacle or driving landings. The tests took 923 and 781 worker
seconds. Search near those phases and resume work on the five-leg
walking gait at 0.6, 0.8 and 1 m/s. The powered experiment does not
grant extra credit for a full-speed launch if the return to walking fails.

```sh
python -m powerdrive.learn pad powerdrive/recipes/pad.json --workers 3 --generations 61
python -m powerdrive.stance stridejump --count 180 --workers 3
python -m powerdrive.clocked stridejump pressure/g0045 --count 120 --workers 3
python -m powerdrive.combine tempo glider running=pressure/g0045 inverted_mobile=stridejump
python -m powerdrive.presets
python -m powerdrive.evaluate tempo rhythm --workers 3 --cases running run_landing sprint run inverted_sprint obstacle_running inverted_wall inverted_no_second
python -m powerdrive.learn march powerdrive/recipes/march.json --workers 3 --generations 106
python -m powerdrive.combine sprinter rhythm jog=march/g0020
python -m powerdrive.learn brisk powerdrive/recipes/brisk.json --workers 2 --generations 81
python -m powerdrive.learn pace powerdrive/recipes/pace.json --workers 2 --generations 87
python -m powerdrive.learn onbeat powerdrive/recipes/onbeat.json --workers 3 --generations 66
```

## Narrow the speed interval

Sprinter passed 4/16 returns to a jog after a running jump and 3/16
analog commands in 510 worker seconds. It missed the metre-per-second
requests, averaging just 0.675 and 0.600 m/s upright and inverted.
Test separate settings as speed increases, retaining the sprint
settings above the new range. Match the push to early presses using
a blend over time after the initial jump. For training only, draw half
of each wall batch from the short-delay portion of the training inputs.
This gives body strikes on earlier pushes more influence. The driver
must always supply the second edge before any push setting is applied.

```sh
python -m powerdrive.learn ascent powerdrive/recipes/ascent.json --workers 3 --generations 68
python -m powerdrive.combine prance rhythm jog=march/g0040
python -m powerdrive.evaluate prance --cases run_landing --workers 2
python -m powerdrive.screen prance sprinter --metric recovery --cases run_landing --count 300 --workers 2 --start 68200
```

## Running landings and early wall pushes

The larger recovery screen gave 78/300 for prance vs 80 for sprinter in
111 and 112 s. March finished 106 generations in 3,255 s. At generation
105, 35/36 training jogs tracked 0.6 m/s, with 0.843 s average continuous
tracking. Brisk at generation 50 managed 26/36 at 0.8 m/s. Pace, starting
from the slower jog, still gave 0/36 at 1 m/s after 53 generations
(2,621 s). Restart from brisk. Blend the two walking parameter sets
between 0.6 and 0.8 m/s. Handoff varies the touchdown position with
trunk tilt and turns the driver's current command into an initial
stride at landing. It cannot steer after input release.

Onbeat reached 81.25% in the approach and takeoff screen, plateauing at
generation 40 (2,617 s). Ascent peaked at 60/64 on generation 20 and was
stopped after generation 31 (2,515 s). Compare both against an independent
set of training inputs. Start a full validation of the combined controller.
Check whether delaying stationary extension by 20–60 ms avoids an early
1 ms flight observed on both inverted jumps. Count latency from the press.

```sh
python -m powerdrive.learn handoff powerdrive/recipes/handoff.json --workers 3 --generations 76
python -m powerdrive.combine cadence prance jog=march/g0105 brisk=brisk/g0050:jog running=handoff/g0010 race=onbeat/g0030 mobile=ascent/g0020
python -m powerdrive.learn pace2 powerdrive/recipes/pace2.json --workers 2 --generations 87
python -m powerdrive.evaluate cadence --high --workers 4
python -m powerdrive.screen rhythm onbeat/g0005 onbeat/g0010 onbeat/g0020 onbeat/g0030 onbeat/g0040 cadence --cases running run_landing --metric recovery --count 210 --workers 3 --start 82300
python -m powerdrive.screen glider ascent/g0000 ascent/g0015 ascent/g0020 ascent/g0030 --cases wall wall_drive --count 250 --workers 3 --start 22800
python -m powerdrive.hold cadence --count 240 --workers 2
```

## Separate floor departure from the push

Brisk ended at generation 80 (3,694 s). At 1 m/s pace2 improved mean
speed to 0.87 m/s but still had no passes and only 140 ms of continuous
tracking in generation 25 (1,280 s). Handoff plateaued after generation
10, stopped at generation 30 (2,000 s). On 210 common training starts the
onbeat g30 running recovery screen passed 162, rhythm 147 and cadence
158. Jog returns passed 3, 3 and 69. In live validation cadence regressed
from 13 to 7 controlled running jumps in 16, including eight brief first
flights. In 680 training starts, 156 launches were interrupted, 120 in
the first ten milliseconds, and 38 approaches were slow. Revert to the
rhythm gait in bound2 and try loading each foot according to the IMU,
encoder velocity and switch. Test the pressure change on walking jumps too.

In 240 starts, one 20 ms hold before inverted extension improved the
screen from 233 to 237 launches at either height, matching two intervals
and beating three. Upright remained 240 throughout. Use one inverted
interval in pause. Live validation passed 16/16 throughout the three
stationary cases at both heights in 888 worker seconds.

The unchanged 4.88 m arena matters. In 240 training attempts each,
191 long runs contacted a wall with a foot vs no short sprints. Even
in short sprints, the mean longest speed interval was just 273 ms, 73 ms
with lateral and yaw constraints, 35 ms including floor support. In 136
running obstacle approaches the forward extent already reached the
barrier plane before the jump press. In 149 it had done so by takeoff.
Mean approach speed was 1.07 m/s there and 1.95 on open floor. The
directional takeoff from rest had 243 mm of gap at the press and a mean
434 mm footprint at peak in the obstacle scene. No flights exceeded
1 m clearance. This measures current performance only.

In 250 train attempts glider passed 217 wall and 213 wall drive, ascent
g0 passed 221 each, ascent g20 passed 219 and 220. In 1,080 paired
diagnostic starts per orientation cadence passed the push and flight
screen 967 times upright, 993 inverted. Upright showed just 4 body strikes
but 60 interrupted flights and 25 short contacts. Inverted had 41
interrupted, 22 misses and 19 short contacts. Try an entry angle and
impedance specific to the first 20 ms of the deliberate second press.
Train on 37% prior failed contacts and 63% unrestricted training draws.

```sh
python -m powerdrive.presets
python -m powerdrive.evaluate pause --cases inverted_jump warm_inverted standing --high --workers 2
python -m powerdrive.takeoffs pause --workers 2 --count 680
python -m powerdrive.wallstudy cadence --count 1080 --workers 3
python -m powerdrive.limits cadence --count 240 --workers 3
python -m powerdrive.combine bound2 pause race=rhythm
python -m powerdrive.learn weighting powerdrive/recipes/weighting.json --workers 3 --generations 64
python -m powerdrive.learn anchor powerdrive/recipes/anchor.json --workers 3 --generations 54
python -m powerdrive.revisit push bound2 inverted_wall wall wall_drive --workers 3 --count 1900
```

## Flight, push and landing have different failure modes

Cadence validation took 12,284 worker seconds plus 482 for high.
Both wall orientations, the wall return to drive and all walking jumps
passed 16/16. The sprint averaged 1.960 m/s upright, 0.876 inverted.
Neither passed any attempts. Running jump returns passed 5/16,
inverted driving sessions 12/16. Only 3/16 analog drives passed.

The first revisit collection encountered an unsupported first press.
Make the diagnostic calculate command azimuth directly even if the driver
rejects a request. Repeat from the start. In 1,900 unrestricted examples
each there were 157 inverted wall, 194 wall and 203 wall drive misses
in this diagnostic. In the three sets 64, 76 and 103 were very early
unloads. Entry control trains on the missed contacts after the push.

Weighting was stopped after generation 42 (1,653 s). At generation 25,
200 of 270 running jumps passed the recovery proxy vs 196 for bound2.
Jog returns improved from 86 to 99. Anchor plateaued at generation 26
(1,644 s). On 360 wall and 360 wall drive starts the controls gave
318 and 305. Anchor generation 15 had 318 and 301, generation 25
314 and 305. Reject anchor.

On 180 inverted training sessions with two undirected jumps each,
28 jumps from motion had a very brief first flight. Of 112 stationary
requests, five landed too late and one had a very short flight. Try
faster recovery from a randomized mixture of spinning and walking
approaches. For the high directional experiment start the sideways
motion as soon as the feet leave the ground. Change the timing per leg
and independently compensate rotation about vertical and transverse axes.

```sh
python -m powerdrive.learn inreach powerdrive/recipes/inreach.json --workers 3 --generations 57
python -m powerdrive.learn engage powerdrive/recipes/engage.json --workers 3 --generations 56
python -m powerdrive.screen bound2 weighting/g0025 weighting/g0035 weighting/g0040 --cases running run_landing --metric recovery --count 270 --start 67300 --workers 3
python -m powerdrive.screen bound2 anchor/g0000 anchor/g0015 anchor/g0025 --cases wall wall_drive --count 360 --start 38420 --workers 3
python -m powerdrive.transitions bound2 --workers 2 --count 180
python -m powerdrive.learn twist powerdrive/recipes/twist.json --workers 3 --generations 58
python -m powerdrive.learn scissor powerdrive/recipes/scissor.json --workers 3 --generations 96
```

## Retain the original walking stance

Engage (2,879 s) and inreach (2,540 s) were tested on 560 new
training starts for each movement. Upright control scored 494 wall
and 483 wall drive. Engage generations 15 and 40 achieved 482/473 and
484/476. Inverted control scored 496, generations 25, 30 and 56 scored
491, 491 and 502. Little evidence of a general gain. Try focusing on
when the commanded direction is nearly aligned with a leg. Only apply
the changed stroke on the driver's second press.

In 1,990 worker seconds turnover scored 14/16 running jumps at 1.978 m/s,
7/16 jog returns and 14/16 inverted sessions. It reached a sprint mean
of 1.986 m/s but still failed every sustained run. Six long runs were
unsafe, five on the second difference gate and one on power. Search
for a smoother gait while maintaining readiness to launch. Also test
an inverted sprint without straightening the knee first.

Twist finished in 3,531 s. Over 480 randomized moving jump starts the
inverted turnover stroke managed 453, generations 40 and 50 managed
461 and 464. Scissor stopped at generation 80 after 1,864 s, still
missing the smallest overlap margin by around 0.1 m. Try generation
55 in live trials, including normal landings.

Shortening the front and rear walking stance by 12 mm looked promising
on 380 training starts (93.68% vs 91.58% in a wall diagnostic). This
shrunk to 975 vs 967 out of 1,080 on a second sample. Over 3,943 live
worker seconds it lost two walk directions completely, landing drive
dropped to 2/16, session to 10/16 and wall drive to 13/16. Reject.
Audit wall impacts after running launches without excluding any trials.

```sh
python -m powerdrive.screen bound2 engage/g0015 engage/g0040 --cases wall wall_drive --workers 3 --count 560 --start 89413
python -m powerdrive.screen bound2 inreach/g0025 inreach/g0030 inreach/g0056 --cases inverted_wall --workers 3 --count 560 --start 89413
python -m powerdrive.combine turnover bound2 running=weighting/g0025 inverted_turning=twist/g0030
python -m powerdrive.evaluate turnover --workers 3 --cases running run_landing sprint run obstacle_running inverted_session
python -m powerdrive.stance turnover --shorten --count 380 --workers 2
python -m powerdrive.presets
python -m powerdrive.wallstudy narrowwalk --workers 3 --count 1080
python -m powerdrive.evaluate narrowwalk --cases walk0 walk45 walk90 walk135 walk180 walk225 walk270 walk315 arc turn walking_jump arc_jump turn_jump landing_drive wall wall_drive no_second session stop reverse change --workers 4
python -m powerdrive.screen turnover twist/g0040 twist/g0050 --cases inverted_jump --metric moving --start 77760 --count 480 --workers 3
python -m powerdrive.learn ready powerdrive/recipes/ready.json --workers 3 --generations 82
python -m powerdrive.learn axial powerdrive/recipes/axial.json --workers 3 --generations 60
python -m powerdrive.combine arched turnover high_race=elbow/g0035
python -m powerdrive.learn upside powerdrive/recipes/upside.json --workers 3 --generations 68
python -m powerdrive.combine rollover turnover inverted_turning=twist/g0050 inverted_mobile=inreach/g0056
python -m powerdrive.combine fanout turnover aim=scissor/g0055
python -m powerdrive.evaluate fanout --workers 3 --cases directional landing_drive obstacle_standing
python -m powerdrive.evaluate rollover --workers 3 --cases inverted_session inverted_wall inverted_no_second
python -m powerdrive.landing turnover --count 600 --workers 2
```

## How much is the approach costing?

The full live scoring path on 280 fresh training starts each for
turnover gave 247 wall, 245 wall drive and 251 inverted wall passes in
7,682 worker seconds. Of the 33 upright wall failures 17 had insufficient
first flight and 16 failed the push. Of the 29 inverted failures, 14
had insufficient flight. In 600 running jump returns, 309 touched a
wall. After a clean takeoff the recovery proxy passed 212 of 235 without
a wall hit and 6 of 238 with one. Do not steer, brake for the driver,
or drop the failures.

Fanout (339 worker seconds) passed 16/16 directional jumps but 2/16
landing drives, 0/16 obstacles, seven unsafe. Reject. Rollover used
1,159 worker seconds and improved inverted session to 15/16 but
inverted wall regressed to 15/16. Retain twist generation 50 and the
prior inverted wall stroke. Axial stopped after generation 35 (2,420 s).
On 440 fresh attempts the control passed 381 wall, 367 wall drive.
Axial generation 20 managed 380 and 375. In live tests the upright
wall return dropped to 15/16. Reject. Train a controller that adjusts
walking gains by relative foot height, touch and angular velocity.
Separately tune inverted takeoff and push together with 19% of the
batch revisiting previously missed pushes or split launches.

The inverted knee experiment upside took 1,914 seconds. Quickflip
achieved 1.791 m/s on short sprints but scored 0/16 in all four faster
inverted movements in 401 worker seconds. 12/16 long runs were unsafe.
Do not select this faster approach.

Ready stopped at generation 60 (2,931 s). Smooth stopped at generation
30 (1,393 s). Smoothing commanded velocity between ticks and correcting
diagonal support each helped running recovery but reduced approach speed.
On 270 training inputs, the turnover, smooth generation 15, and ready
generation 50 recovery proxy passed 192, 211 and 210 running jumps
and 88, 110 and 113 jog returns. On a different 420, adding the
approach speed check to takeoff gave 304, 291 and 300. Live validation
of glide and slide (940 and 697 worker seconds plus 1,685 for the wall
and driving checks) gave 10 and 11 running jumps vs 14 in turnover.
None passed sprints. Longer runs improved from six to zero unsafe.
At 4% extra stroke, 198 and 199 of 260 training approaches and launches
met the speed and takeoff gates. Rush, dash and runner scored 8, 10 and
11 of 16 running jumps and 5, 4 and 9 driving returns in 908, 810 and
807 worker seconds. Check small changes to turnover directly, preserving
its motion pattern. Expanded tests pass against live Qt keyboard input
and compare both physics paths during high-speed launches.

```sh
python -m powerdrive.learn smooth powerdrive/recipes/smooth.json --workers 3 --generations 72
python -m powerdrive.evaluate turnover --split train --cases wall wall_drive inverted_wall --workers 3 --count 280
python -m powerdrive.screen turnover axial/g0015 axial/g0020 axial/g0025 axial/g0030 --cases wall wall_drive --start 67580 --count 440 --workers 3
python -m powerdrive.screen turnover smooth/g0015 smooth/g0025 ready/g0050 --cases running run_landing --metric couple --start 51801 --count 420 --workers 3
python -m powerdrive.screen turnover smooth/g0015 smooth/g0025 ready/g0050 --cases running run_landing --metric recovery --start 51801 --count 270 --workers 3
python -m powerdrive.learn ground powerdrive/recipes/ground.json --workers 3 --generations 68
python -m powerdrive.combine glide turnover race=smooth/g0015 inverted_turning=twist/g0050 mobile=axial/g0020
python -m powerdrive.combine slide glide race=ready/g0050
python -m powerdrive.evaluate glide slide --workers 3 --cases running run_landing run sprint fast_arc run_stop obstacle_running
python -m powerdrive.evaluate glide --workers 2 --cases wall wall_drive inverted_session no_second early late
python -m powerdrive.combine quickflip turnover high_race=upside/g0065
python -m powerdrive.evaluate quickflip --cases inverted_run inverted_sprint inverted_fast_arc inverted_meter --workers 2
python -m powerdrive.scaling glide slide --count 260 --workers 2
python -m powerdrive.presets
python -m powerdrive.evaluate rush dash runner --workers 4 --cases running run_landing sprint run run_stop fast_arc obstacle_running
python -m powerdrive.learn swivel powerdrive/recipes/swivel.json --workers 3 --generations 63
python -m powerdrive.screen turnover ground/g0005 ground/g0010 ground/g0015 ground/g0025 --cases wall wall_drive --count 360 --workers 3 --start 32600
python -m powerdrive.combine traction turnover ground=ground/g0040 inverted_turning=twist/g0050
python -m powerdrive.evaluate traction --workers 3 --cases wall wall_drive arc walk0 walk45 walk90 walk135 walk180 walk225 walk270 walk315 walking_jump turn_jump arc_jump landing_drive session stop directional standing --high
python -m powerdrive.screen traction ground/g0035 --cases wall wall_drive --count 360 --workers 3 --start 32600
python -m powerdrive.screen turnover runner slide --cases running run_landing --count 480 --metric couple --start 73480 --workers 3
python -m powerdrive.scaling turnover --steps 0 -1 -2 -3 -4 -5 --count 480 --workers 2
```

## Support and stride amplitude

Ground stopped after generation 53 (2,631 seconds). In two groups of
360 paired training draws generation 40 gave 322 wall and 316 wall
returns vs 334 and 317 without added feedback. Live validation of
traction kept eight walks but regressed wall return to 15/16. It took
3,803 worker seconds. Keep existing walking impedance.

Swivel finished 63 generations in 3,432 s. Generation 20 improved the
inverted wall screen from 508/550 to 518/550. Another 820 only improved
743 to 746 and later generations fell below baseline. Live spin achieved
15/16 inverted walls, 16/16 single presses and 15/16 inverted sessions
in 1,397 worker seconds. Keep the earlier inverted wall control with
the updated undirected launch.

The 1 m/s sprint diagnostic on 18 starts found that pace2 generation 25
could keep speed within 0.2 m/s for 522 ms on average, but supported
intervals averaged just 221 ms. Fix the stepping period to 15 control
ticks and try a phase correction during transfer between legs. Stopped
meter at generation 55 (1,440 s). Neither variant passed sustained runs
or throttle. Live tests on canter and amble (673 and 672 worker seconds)
gave 0.866 and 0.864 m/s vs cadence at 0.722. Analog stayed at 3/16.
Use pace2 and interpolate its parameters from 0.8 to 1.0 m/s.

On 480 mixed training approaches a fixed 2–4% shorter stride improved
the joint approach and launch count from 349 to between 361 and 365.
Live validation took 924, 916 and 940 worker seconds, with just 10,
11 and 12 running jumps and 7, 7 and 8 driving returns out of 16.
A dozen initial gait phases gave at most 260/340 successful approaches
and launches vs 256 for the original phase. Keep that phase.

On 92 new training cases per movement through the full live scorer,
drive96, runner, drive100 and drive97 passed 68, 64, 75 and 63 running
jumps. Driving returns passed 32, 32, 32 and 29. All failed both
sprint lengths. Unsafe long runs numbered 1, 0, 33 and 4. This took
2,720, 2,552, 2,184 and 2,233 worker seconds. Hypothesis: preserve
the quick approach and reduce repetitive joint acceleration on
longer runs by smoothing the encoder second difference and reducing
stroke length proportionally. Fix a field name collision with the
jump loading pose in the first implementation and repeat the comparison.
Relief, relief2 and relief3 achieved 13, 10 and 14 running jumps, 5, 6
and 6 driving returns. All avoided unsafe straight runs, but 6, 6 and
3 unsafe direction changes remained (1,018, 886 and 593 worker seconds).
In 360 training starts relief3 gave 274 running approaches and jumps
at 1.992 m/s vs 278 at 1.993 without a limiter. Tune the transition
between support pairs on large commanded heading changes.

I also tested rapid inputs and found that X plus a held sprint key
cleared only the slow motion channel. Clear both on that tick and let
the held request take effect on the following tick. A Qt test verifies
all four movement keys and a held jump. The rebuild command assembles
the controller from the learned modules and checks the resulting digest.

```sh
python -m powerdrive.presets
python -m powerdrive.evaluate drive98 drive97 drive96 --cases running run_landing sprint run run_stop fast_arc obstacle_running --workers 4
python -m powerdrive.screen turnover swivel/g0000 swivel/g0010 swivel/g0020 --cases inverted_wall --count 550 --workers 2 --start 25551
python -m powerdrive.combine canter drive100 meter=pace2/g0025:brisk
python -m powerdrive.learn meter powerdrive/recipes/meter.json --workers 3 --generations 90
python -m powerdrive.combine amble canter meter=meter/g0025
python -m powerdrive.evaluate canter amble --workers 2 --cases meter analog throttle inverted_meter
python -m powerdrive.combine spin drive96 inverted_mobile=swivel/g0020
python -m powerdrive.evaluate spin --cases inverted_wall inverted_no_second inverted_session --workers 2
python -m powerdrive.screen turnover swivel/g0020 swivel/g0035 swivel/g0045 swivel/g0050 --cases inverted_wall --count 820 --start 22404 --workers 3
python -m powerdrive.evaluate drive96 runner drive100 drive97 --split train --cases running run_landing sprint run --count 92 --workers 5
python -m powerdrive.offset drive97 --workers 2 --count 340
python -m powerdrive.presets
python -m powerdrive.evaluate relief relief2 relief3 --workers 4 --cases running run_landing sprint run fast_arc run_stop run_reverse run_change obstacle_running
python -m powerdrive.screen drive100 drive96 relief relief2 relief3 --cases run sprint --workers 3 --count 360 --start 40621
python -m powerdrive.screen drive100 drive96 relief relief2 relief3 --cases running run_landing --metric couple --workers 3 --count 360 --start 40621
python -m powerdrive.evaluate veer veer2 veer3 --workers 4 --cases run_change run_reverse throttle fast_arc running run_landing run
python -m powerdrive.evaluate relief3 --split train --cases running run_landing sprint run --count 92 --workers 4
```

## Turns at speed and continuous driving

The encoder limiter in relief3 cut unsafe straight runs to 2/92 training
starts from 33/92 in drive100. The price was a fall from 75 to 69
successful running jumps at 1.990 m/s. There were 32 successful driven
returns. This comparison cost 1,451 worker seconds for relief3.
On sharp heading changes I tried shortening the stride and reducing
stiffness during the change. In validation veer, veer2 and veer3 cost
623, 621 and 429 worker seconds. All three retained 14/16 running jumps
and 6/16 driven returns. None passed a full run or fast reversal.
Veer2 took unsafe high-speed direction changes from 3/16 to 0/16.
Veer3 still had two. Keep veer2 for the full comparison.

Veer2 used 9,007 worker seconds over all 1,296 validation trials including
both standing settings. No unsafe or unauthorized actions. The 1 m/s
test improved to 0.866 m/s on average, still below sustained tracking.
Running jumps approached at 1.975 m/s. The high jump cleared 1.019 m
upright and 1.045 m inverted on average. All three wall push tests
passed 16/16, though the longer comparisons suggest lower reliability.
Continuous keyboard sessions of 77.62 and 78.48 simulated seconds each
included 33 jump presses, 24 launches, nine secondary requests, 18
cancels and six braces. Both ended in drive. These additional sequences
check dispatch and include bad timings. They earn no benchmark credit.

## Can a learned selector rescue missed wall pushes?

I trained five small neural networks on paired outcomes. Every variant
runs from the original floor start. Inputs are current encoders,
switches, IMU, elapsed time and requested bearing. Order the five legs
around the nearest one and reflect left and right. The driver still
determines whether and when to request the second push.

Seven extensions at the second press gave 2,151 successes in 2,399
eligible training starts with the base extension and 2,198 if we could
choose with hindsight. One start never reached the second decision.
Collection took 1,350 seconds and fitting 20.65 seconds. On 480
training starts held back from the first fit, touch achieved 429
with a 0.025 margin in favor of the base and 431 at zero margin.
The base scored 431. There were two body strikes versus one. Reject.

Choosing the launch earlier leaves more control over the flight.
Eight first-press variants on 3,200 mixed wall, walking and arc jumps
cost 1,301 seconds to collect and 27.78 to fit. Base scored 2,876
and hindsight scored 3,075. On the 640 training starts kept out of
the first fit, base scored 574, poised scored 583 and free with
zero margin scored 587. Hindsight scored 615. Refit on all training
examples and check new starts for regression. Repeat with inverted
strokes using a separate training population.

```sh
python -m powerdrive.evaluate veer2 --workers 6 --high
python -m powerdrive.endurance --profile veer2 --cycles 18
python -m powerdrive.pairing --count 2400 --workers 5
python -m powerdrive.pushfit touch --count 2400
python -m powerdrive.pairing --first --count 3200 --workers 6
python -m powerdrive.pushfit poised --first --count 3200
python -m powerdrive.pushfit free --first --count 3200 --margin 0
python -m powerdrive.evaluate poised --high --workers 5
python -m powerdrive.screen veer2 poised free --workers 4 --start 30640 --count 650 --cases wall wall_drive arc_jump walking_jump
python -m powerdrive.pairing --inverted --count 2200 --workers 3
```

## Does the takeoff selector generalize?

The four proxy screens below use 650 training starts apiece, shared
across all five candidates. Elapsed time was 1,118 s for the first
three and 786 s for the last two.

| Pilot | Wall | Wall to drive | Arc jump | Walking jump |
|---|---:|---:|---:|---:|
| veer2 | 575 | 579 | 620 | 642 |
| poised | 582 | 584 | 630 | 644 |
| free | 581 | 587 | 626 | 643 |
| careful (0.08 margin) | 574 | 577 | 630 | 647 |
| sure (0.15 margin) | 575 | 581 | 629 | 645 |

The live training comparison for 280 upright wall and 280 wall-to-drive
inputs took 4,156 worker seconds for poised and 4,632 for free. Poised
scored 252 and 250 with one body strike total. Free scored 251 and 251
with one. The previous wall policy scored 247 and 245 with three.
Against the previous approach, poised won 15 trials and lost five.
Free won 17 and lost seven. Both lost one of the previous 16 validation
wall-to-drive passes. Poised still delivered the required push, but the
first departure lasted just 1 ms before another foot touched. The
validation cost for poised was 10,488 worker seconds. Keep the previous
upright policy to preserve the successful return. Neither network
reached 95% over the longer comparison.

Inverted wall launches used 2,200 paired training starts with seven
strokes, costing 2,220 s for collection and 28 s to fit. Base scored
1,965 and hindsight scored 2,106. On the initial 440 reserved training
starts the default margin gained seven passes but three additional
strikes. With 0.15 margin it gained five passes without additional
strikes. New training starts gave the following results.

| Pilot | Screen /1400 | Screen strikes | Live /280 | Live strikes |
|---|---:|---:|---:|---:|
| veer2 wall policy | 1254 | 23 | 251 | 8 |
| under | 1272 | 32 | 257 | 8 |
| under15 | 1266 | 24 | 254 | 8 |

Screen times were 94, 102 and 416 s. Live under and under15 training
comparisons used 2,200 and 2,256 worker seconds. Under won eight
starts and lost two. Under15 won four and lost one. These are small
differences with considerable uncertainty. Under kept 16/16 inverted
wall and single-press cases and 15/16 inverted sessions in 1,325
worker seconds, but the strike rate on the larger sample is a concern.
Test the more conservative selector across the entire suite before
making the decision.

```sh
python -m powerdrive.evaluate poised --split train --cases wall wall_drive --count 280 --workers 4
python -m powerdrive.pushfit careful --first --count 3200 --margin 0.08
python -m powerdrive.pushfit sure --first --count 3200 --margin 0.15
python -m powerdrive.screen careful sure --workers 4 --start 30640 --count 650 --cases wall wall_drive arc_jump walking_jump
python -m powerdrive.evaluate free --high --workers 4
python -m powerdrive.evaluate free --split train --cases wall wall_drive --count 280 --workers 5
python -m powerdrive.pushfit under --inverted --count 2200
python -m powerdrive.pushfit under15 --inverted --count 2200 --margin 0.15
python -m powerdrive.screen veer2 under under15 --workers 7 --start 32300 --count 1400 --cases inverted_wall
python -m powerdrive.evaluate under under15 --split train --cases inverted_wall --count 280 --workers 4
python -m powerdrive.evaluate under --cases inverted_wall inverted_session inverted_no_second --workers 4
python -m powerdrive.evaluate under15 --high --workers 7
```

## Selection before opening the final population

Free used 10,491 worker seconds and under15 used 9,134 in complete
validation. The latter matched veer2 on every pass count, with zero
safety or dispatch violations across 1,296 trials. Select under15 for
the small inverted improvement on both longer comparisons, retaining
the upright stroke. Its larger screen had one additional body strike
in 1,400 trials. This is a tradeoff and the estimated gain is uncertain.
Rebuilding the candidate from the training outputs, including refitting
the five networks, produced the same profile hash
`db8773f4860f5c77a980bc1bba8030e34f95d89d2b4e1d3edacef67a6b0b7ac4`.
Lock every source and profile before the final trials. No more selection
or tuning on this population. Also check two continuous keyboard drives
and 96 additional straight drives from the centre with fixed key duration
and two presses, without feedback to the input generator. These additional
drives do not affect the benchmark.

## After lock 4db3087

The full software suite passed 238 tests in 241 s. Gymnasium warned
about infinite bounds on both ends of the existing observation space.
The locked upright and inverted endurance sessions lasted 77.62 and
78.48 simulated seconds. Each returned to drive with all assertions
intact. There were 24 launches and nine requested wall extensions in
each. These assertions concern command dispatch only.

A driver who holds one key from the middle of the arena can arrive
at the wall in a different phase and already be pushing into it when
they first jump. I added 96 two-press drives starting at the centre.
All four cardinal keys get equal representation, with 6.9 to 8.08 s
at 0.30 m/s before the first press and a 140, 180, 220 or 280 ms delay
before the second. Neither press depends on state. Both commands came
through in all 96 attempts. The measured wall-jump result was 23/48
upright and 30/48 inverted. No safety or dispatch violations. Only
85/96 established a loaded foot contact during the push.

I replayed all 96 drives with an additional offline contact observer
in 847 s and checked equality with the earlier results. There were
35 successes and one short first flight in 45 drives without prior
tip-wall contact. Of 51 with prior contact, only 18 passed and 24
had insufficient flight. This is observational. Shift both button
presses together by 200 ms in each direction, keeping the same seeds
and second-press delay, and count every attempt. These paired
diagnostics have no role in selection or the benchmark.

```sh
python -m powerdrive.freeze
python -m powerdrive.evaluate under15 --split final --workers 8
python -m powerdrive.endurance --out powerdrive/replays
python -m powerdrive.crosscourt --workers 2
python -m docs.approach --workers 3
python -m docs.press_timing --workers 3
```

## Press timing and running landings

The extra 192 paired drives used 1,662 s. Moving both presses 200 ms
earlier yielded 49/96 passes with 23 gains and 27 losses. Moving them
200 ms later gave 39/96 with 14 gains and 28 losses. Earlier approaches
had more missed wall loads (24 vs 11), later approaches had more short
first flights (39 vs 25). One later drive failed the safety check.
Across all 288 attempts, the pilot never issued an unauthorized
maneuver. In 154 attempts a foot touched the wall before the first
press. Of those 81 had a short departure, compared with 3/134
without prior contact. A fixed shift trades one kind of failure for
another. Investigate the path of the already loaded tip at launch.

For a separate post-selection check, pair running jumps from the centre
in all eight keyboard directions. For each direction test every approach
from 460 to 760 ms in 20 ms increments. Hold the full request until
320 ms after J, then release the key, select walk or continue the run.
Each of the 128 starting seeds sees all three requests. Use the running
jump gate for release and landing-drive gate for continued motion.
Report the latter both with and without the extra 1.8 m/s approach
threshold. Do not replace or combine these with the held-out trials.

```sh
python -m docs.runup --workers 3
```

All 384 drivers' presses initiated launches. The approach speed averaged
1.955 m/s across the 128 matched trios. 115 were at least 1.8 m/s.
Release achieved 81/128, walk 84/128 or 75 with the speed check, and
full sprint 0/128. Continuing at 2 m/s hit a wall in 124 cases. 126
exceeded the mean power gate and 101 the joint second-difference gate.
Release and walk had no safety failures. Repeating with the additional
observers matched all 384 results. First pass 920 s and replay 923 s.
See [driving analysis](DRIVING.md). To separate open-floor support
limitations from arena contact, repeat the pre-existing 240-start
diagnostic on the selected profile. This is a training-set measurement
and earns no credit.

```sh
python -m powerdrive.limits under15 --workers 3 --count 240
```

## Final measurements

The 8,100 final trials completed on 2026-12-31 at 14:48 UTC. They took
58,039 worker seconds, about 124 minutes on eight workers. The manifest
passed before and after scoring. I checked all 10,644 raw records against
their seed, profile hash and summary counts. There were no simulation
errors, 13 failed safety checks and zero unrequested actions. Every
miss remains in the published [matrix](MATRIX.md). The powered build
met 46/66 ordinary movement targets and 3/3 extra high jump targets.
Five input checks passed. Seven deferred corner rows did not.

The first-flight metre gate passed 100/100 upright, 97/100 inverted
and 100/100 after a longer inverted settle. It did not translate into
any clean obstacle crossings. The wall jump passed 91/100 upright,
96/100 inverted and 86/100 on the return to drive. Running jumps reached
70/100 and running returns 33/100. Of the 30 running jump misses,
26 had short first flights and three had no supported departure.
See the [failure breakdown](FAILURES.md).

The post-selection training-set diagnostic took 288 s. Over 240 starts
apiece every long and short sprint exceeded 2 m/s at least once. 180
long runs hit a wall with a tip and zero short runs did. In short runs
the longest continuous interval within the speed band averaged 210 ms,
78 ms with lateral and yaw checks and 41 ms when requiring support too.
The goal is 500 ms. In 137/240 running obstacle approaches, the forward
edge reached the obstacle before J. 152/240 reached it by takeoff.
No obstacle trial had a millisecond of first flight above 1 m. These
measurements explain why more peak power alone is unlikely to address
the deficits. They do not prove that a crossing is physically impossible.

One final input check tested whether the speed change in the near-wall
benchmark explained the difference from long keyboard approaches.
Change only the command magnitude at J and keep all starts and button
times unchanged. Across 384 attempts (about 1,727 s including other
simultaneous jobs), results varied from 48 to 54 passes per 96. The
unchanged input reproduced all earlier measurements. No safety or
dispatch failures. The most useful next investigation is how to unload
a foot under pre-existing wall pressure while other feet support the
body, using encoder history, switch timing and body rates. A future
controller needs a new reserved population.

Recreated 34 representative successes and misses and verified them
against a second physics run. Tested first, middle and last frames
in the offscreen Qt replay player for those and both extended drives.
The two README side views use simulation replay with position checks.

```sh
python -m docs.wall_input --workers 6
python -m powerdrive.report
python -m powerdrive.diagnose
python -m powerdrive.evidence --verify
python -m docs.jumps
```

## Independent rebuild

I exported committed files with `git archive` outside the working tree and
ran the pinned environment against that export. Both manifests passed.
The 17 powered tests passed without local score or training caches.
The high upright jump, upright wall miss, inverted wall success and
running jump replay matched in the clean export.

For a second check I generated the training plan and reran selected
searches from their published parents in the export. The jump modules
matched. The directional checkpoint initially failed a byte comparison.
Its only difference was a retired top-level tracking_screen flag. The
selected joint parameters matched exactly. The inverted selector also
matched after regenerating all 2,200 paired starts with seven alternatives
each (712 s) and refitting (19.5 s). The sprint controller matched after
the documented cadence and stride adjustment. These checks reproduce
the selected modules from their parents. The wider exploratory
search history is recorded above.

| Search | Generation | Elapsed seconds in clean export |
|---|---:|---:|
| hop | 15 | 120 |
| altitude | 20 | 191 |
| ascent | 20 | 717 |
| inverted_finish | 25 | 743 |
| weighting | 25 | 232 |
| aim1 | 20 | 91 |
| flip | 47 | 184 |
| highjump | 75 | 405 |
| stepjump | 15 | 164 |
| rebound | 15 | 193 |
| twist | 50 | 691 |
| speed | 50 | 344 |
| pace2 | 25 | 186 |
| brisk | 50 | 319 |

The first four rows used five local workers. The selector collection,
weighting and aim1 used seven. The remaining searches used eight.
In total 14 of 16 component searches were retrained in the export,
including every jump and the sprint gait. For march and incline I used
the previously saved optimizer checkpoints. I did not rerun those two
searches from scratch. The final rebuild check used those two saved
results with the fourteen regenerated ones and the refitted selector.
At 16:18 UTC on December 31 the assembled hash matched the published
under15 profile exactly. Evaluation, all additional checks and training
ran locally. No measurements from the final set entered optimization.
