# Drive the spider

From the project root, after [installing the workbench](../README.md#simulation-workbench), run

```sh
./drive-spider
```

**Press 2 first**, then use WASD. The white axis on the body points forward.
This selects the tested 0.30 m/s walk. The default remains the configured
1 m/s request, where the robot runs unevenly. Release movement keys to stop.
Switching windows pauses the pilot. Click back into the driving window
and press a fresh WASD key to resume. If you paused with Space, press
Space again first. The live display shows the requested speed as you hold
a key. A saved replay only plays back recorded inputs.
The display reports the request and gyro reading. A connected gamepad
retains its analog profile and full range.

Use `./drive-spider --inverted` for an upside-down start or
`./drive-spider --scene obstacle` for the one-meter obstacle. Both options
can be combined. Drive10 is the default in this launcher. The separate
workbench still opens its own saved training checkpoints.

| Input | Request |
|---|---|
| W, A, S, D | Forward, left, backward, right relative to the body |
| 1, 2, 3 | Set keyboard speed to 0.12, 0.30 or 1.00 m/s |
| + and − | Change keyboard speed by 0.05 m/s |
| Q, E | Turn, optionally while translating |
| J | Jump from support, with the movement stick setting the direction |
| Release J and press it again in flight | Attempt a wall push on the reaching side |
| Hold B or C | Brace or climb toward the stick direction |
| X | Cancel |
| Space, L, F | Pause, slow time, change camera |
| R, N | Begin a new drive with the same seed or a new one |
| V | Watch the current recording or return to live control |
| Esc | Close and save the current drive under runs/ |

The driver chooses the approach and timing. A directional jump reaches
toward the requested bearing. Without a second press the controller
doesn't request a wall push. The feet can still rebound from contact.
Tip switches cannot identify a surface. An early, late or misdirected
press can fail. A brace or climb requires an explicit hold. The robot
doesn't seek a wall, move itself to a corner or jump to avoid a collision.

## What to expect

[All 72 movement and command tests](MATRIX.md) have 100 held-out trials
each, including failures. The two development columns compare the same
16 inputs per case. The original saved checkpoint had a drive policy
only. Its missing maneuvers count as failures. The final set was used
once for Drive10 after [locking the selection](selection-heldout.sha256.json).
43 rows reached 95% observed success. Only 33 had a pointwise 95% Wilson
lower bound above 95%. Four rows test command handling alone.

| Request or sequence | Held-out successes per 100 |
|---|---:|
| Idle, crawl, each of eight 0.30 m/s walking bearings | 100 each |
| In-place turn, simultaneous walking and turning | 100, 98 |
| Stop, reverse, direction change at walking speeds | 100 each |
| All ordered changes among idle, straight, turn and arc | 99–100 each |
| Tilted settling start, inverted walk, inverted turn | 100 each |
| Variable analog speed, 1 m/s upright, 1 m/s inverted | 37, 0, 0 |
| Standing hop, directional hop, landing into drive | 98, 100, 99 |
| Walking, turning, curving and running jumps | 83, 97, 73, 0 |
| Inverted hop from fresh start, delayed hop, directional hop | 98, 90, 91 |
| Wall jump, wall jump into drive | 25, 26 |
| One-meter clearance, brace, climb and corner combinations | 0 each |
| Mixed continuous sessions upright, inverted | 82, 52 |
| No second press, early press, late press, cancel | 100 each |

### How the walk changed

Each column averages the eight bearings with the same 0.30 m/s request.
The load range gives the smallest and largest individual foot shares
of floor impulse across these trials. It includes settling. Response
measures the first time forward speed reached 30% of the request.

| Measurement | Original, 128 development | Drive10, same 128 | Drive10, 800 held out |
|---|---:|---:|---:|
| Forward speed (m/s) | 0.098 | 0.300 | 0.300 |
| Mean absolute lateral speed (m/s) | 0.035 | 0.017 | 0.017 |
| Mean absolute yaw rate (rad/s) | 0.077 | 0.043 | 0.043 |
| Slip (m/s) | 0.022 | 0.012 | 0.012 |
| Longest uninterrupted tracking (s) | 0.199 | 1.481 | 1.462 |
| Initial response (ms) | 44.6 | 67.8 | 67.7 |
| Load range | 9.5–30.3% | 17.4–23.0% | 17.4–23.0% |

### Where it falls short

A standing hop averaged **10.62 mm of center-of-mass rise**.
The separate one-meter clearance objective remains unmet. A 1 m/s
upright request averaged 0.928 m/s, yet the longest interval with
continuous floor contact and all tracking bounds averaged 130 ms.
The requirement is 500 ms. Mean speed conceals brief losses of contact
and yaw spikes. The inverted gait changes knee configuration above a
0.535 m/s request and stays in that branch until reset. Fresh inverted
jump results do not describe the behavior after running.

In [longer drives at 13 speeds](SPEED.md), all 64 upright trials passed
at each of 0.12, 0.20, 0.30 and 0.40 m/s. Inverted, 0.30 m/s passed
64/64, with 10 cm mean sideways displacement over five seconds. At
0.40 m/s inverted, only 44/64 passed. Avoid the minimum 0.05 m/s setting
inverted. The spider averaged just 0.004 m/s. The absolute error tolerance
allows that result to pass despite almost no movement.

See [the route plot](ROUTE.md) for the effect of keyboard speed on the same
six moves. With key 2 the new controller reached 0.285 m/s including
starts and reversals. It missed the original heading by 7.24° at the
end, compared with 2.71° for the much slower original.

On [the same 1,039 human inputs](HUMAN.md), speed rose from 0.256 to
0.814 m/s and net rotation changed from −15.6° to +0.2°. Absolute yaw
error **increased** from 14.9 to 20.7°/s and wall contact rose from zero
to 39 control ticks. The improved ending heading hides visible oscillation.
On development, wall jump into drive also fell from 5/16 with the earlier
gyro1 controller to 2/16 with Drive10. Neither met the reliability target.

A [separate matched wall study](WALL.md) found 11/100 successful
upright wall jumps with Drive10 and 0/100 inverted. Neither pilot
requested a wall push before the second press. The inverted trials
also failed the required single-press reach sequence. A foot touching
the wall does not mean a wall jump is available.

## Optional experiment for straight walking

Run `.venv/bin/python -m mobility.walking_pilot` and press **2** to
try the separate Straight controller. It applies heading correction when
translating and clears the correction on a deliberate low-speed turn.
On 128 ten-movement routes without turns, mean ending heading error fell
from 5.82° to 0.91°. On [100 routes with deliberate turns](ROUTES.md)
it rose from 1.73° to 3.39°, even though all 100 routes met the driving
gates. [Straight](STRAIGHT.md) preserved every development pass and
failure. The [always-on version](ALWAYS.md) lost several turns.
On the recorded key 2 drive, Straight brought the peak error down to
2.20° and ended at +1.84°. This experiment has no full held-out evaluation. Use
`./drive-spider` for the evaluated controller.

## Inspect successes and failures

```sh
./drive-spider --replay mobility/replays/drive10-session-1-pass.json.gz
./drive-spider --replay mobility/replays/drive10-session-0-fail.json.gz
./drive-spider --replay mobility/replays/drive10-wall_drive-6-pass.json.gz
./drive-spider --replay mobility/replays/drive10-wall_drive-0-fail.json.gz
./drive-spider --replay mobility/replays/drive10-human-key2.json.gz
./drive-spider --replay mobility/replays/straight-human-key2.json.gz
```

The [replay directory](replays) includes sideways walking, turning while
moving, inverted driving, several jumps, failed running, obstacle and
climbing attempts, and the same human inputs on both controllers. Saved
states are for viewing. Live control and scoring always step physics.
The [verification tool](evidence.py) re-simulates development inputs to
compare commands, skills, joint actions, positions and velocities.

## Evidence and reproducibility

* [Training, assembly and evaluation commands](TRAINING.md), [experiment journal](JOURNAL.md)
  and [compute ledger](COMPUTE.md).
* [Mechanics and controller design](CONTROL.md), [component removals](ABLATION.md),
  [actuator saturation](SATURATION.md) and [failure analysis](FAILURES.md).
* [Original robot, checkpoint and gates](v1), [input generator](suite.py),
  [scoring code](benchmark.py) and [additional transition definitions](extra-v1.json).
* [Development comparison](RESULTS.md), [primary final results](FINAL.md),
  [additional results](EXTRA.md), [physical measurements](PHYSICAL.md)
  and [all 9,504 per-trial records](trials.jsonl.gz).
  [Re-simulation](RECHECK.md) reproduced every measurement for all
  2,304 development trials. The [6,104 additional diagnostic records](studies.jsonl.gz)
  remain separate.
* [Wall impact and recovery](IMPACT.md), [keyboard jump checks](KEYS.md), [continuous stress drives](ENDURANCE.md),
  [ordered input changes](CIRCUITS.md) and [separate additional routes](ADDITIONAL.md).
  [Initial geometry checks](SPAWNS.md) found one invalid supplemental
  route, seed 8900003, starting 89 mm inside the obstacle. All 156 failed
  changes remain recorded. No official start overlapped.
* [Sensor prediction experiment](FORECAST.md) and [single-step joint correction experiment](RESPONSE.md).
* [Mechanical estimates](LIMITS.md) and [Drive10 approach measurements](CONSTRAINTS.md).
  The ideal 240 ms launch work budget falls short for the measured
  obstacle starts. Two perpendicular walls cannot support a static hold
  at the configured friction without another support. The measured dynamic
  entries also fell short. These bounds leave other entries unresolved.

At least one tip reported contact after every upright interval with a gap in the
separate [sensor study](FORECAST.md). A lit switch means a foot touched
during the previous 20 ms. It cannot confirm support right now. Four
consecutive sensor samples predicted upcoming gaps well in straight runs.
Briefly lowering all five legs reduced gaps over the first 20 ms, with
no lasting improvement over 200 ms.

The next experiment should coordinate the incoming and outgoing feet
across a full step, using that history to predict both support and yaw
while preserving joint speed for steering. Check the first loss of
contact on every running jump. Keep the current benchmark as a regression
suite and reserve new unseen trials before testing any replacement.
