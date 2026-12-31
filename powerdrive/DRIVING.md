# What happens when you drive across the room?

These checks use the [locked controller](lock.json) and ordinary commands
from the centre of the 4.88 m arena. The command stream is chosen before
the simulation starts. It has no access to the robot or the walls. Each
attempt starts once and runs through the landing. All three experiments
were conducted after selection. They have no effect on the [benchmark](MATRIX.md).

## Walk toward a wall and press J twice

**Aim to jump just before the front feet touch.** Keep the direction held.
Release and tap J a second time during the flight. A foot that is already
loaded against the wall when you start can spoil the takeoff. Jumping too
early can put the push out of reach.

The [first 96 drives](crosscourt.csv) used the four WASD directions,
both orientations and 0.30 m/s for 6.90–8.08 seconds. The delay from
J to J was 140, 180, 220 or 280 ms. The controller activated a push on
every request, with 85 loaded contacts. The result was **23/48 upright**
and **30/48 inverted**. A successful push needs force, work, release
and recovery. The first departure also has to last at least 60 ms.

### What happens if the driver presses earlier or later?

The [paired drives](press_timing.csv) move both presses by the same
amount. A change to the time of the first press also changes which
feet are supporting the robot. The two columns on the right count
different ways to fail. A drive can fail both.

| First press | Passed /96 | Gained | Lost | No loaded push | First flight under 60 ms or missing |
|---|---:|---:|---:|---:|---:|
| 200 ms earlier | 49 | 23 | 27 | 24 | 20 |
| Original | 53 | — | — | 11 | 25 |
| 200 ms later | 39 | 14 | 28 | 9 | 39 |

The [contact trace](approach.csv) records the first foot contact relative
to the initial press. Positive values mean contact came first. Across
the 288 attempts, 81/154 with prior contact had short or missing first
flights, compared with 3/134 without prior contact. Of the 113 where
the first contact occurred at or after the press, 96 passed. Another
21 never reached the wall and all failed. This is an association. The
same 96 starts are reused, and the pilot has no wall-distance sensor.
The later group had one safety failure. There were zero unrequested
actions.

### Would a different speed request help?

The approach always uses 0.30 m/s. In a [paired check](wall_input.csv)
the driver changes the requested speed at J and holds it through the
push. Each setting uses all 96 original starts and press intervals.
The unchanged request reproduces the original measurements.

| Requested at J | Upright /48 | Inverted /48 | Total /96 |
|---|---:|---:|---:|
| 0.25 m/s | 24 | 28 | 52 |
| 0.30 m/s | 23 | 30 | 53 |
| 0.35 m/s | 21 | 27 | 48 |
| 0.50 m/s | 26 | 28 | 54 |

No setting reliably solved the contact problem. The near-wall benchmark
uses 0.35 m/s on the press. Repeating that request after a longer walk
still missed half the attempts. [Reproduce the comparison](../docs/wall_input.py).

## Run and jump

**Release the direction key in flight, or select 2 to walk on landing.**
Holding 4 and continuing straight through touchdown is unreliable.

The [running comparison](runup.csv) uses W, WA, A, AS, S, SD, D and DW.
Each direction gets sixteen approach durations from 460 to 760 ms.
The driver requests 2 m/s, presses J and waits another 320 ms before
changing the speed. Each of 128 starts is repeated with three different
landing inputs. All have identical pre-jump speeds within each trio.
The mean approach was 1.955 m/s and 115 of 128 reached at least 1.8 m/s.

| Choice after J | Passed /128 | Passed with ≥1.8 m/s approach | Foot touched a wall | Failed safety gates |
|---|---:|---:|---:|---:|
| Release | 81 | 81 | 0 | 0 |
| Walk at 0.30 m/s | 84 | 75 | 4 | 0 |
| Continue at 2 m/s | 0 | 0 | 124 | 126 |

Release uses the running-jump test including minimum approach speed.
Continued motion uses the landing-and-drive test, which checks the
command after landing and requires recovery within 450 ms. The second
count adds minimum approach speed to that test. There were 384 accepted
jump requests and zero unrequested maneuvers.

Continuing to sprint drew 88.11 W on average across these drives.
126 exceeded the 80 W trial mean and 101 exceeded the joint
second-difference limit of 0.085 rad. None hit the roof or exceeded
the depth, torque-clipping or joint-limit gates. On runs where a foot
hit a wall, that first contact came 1.20 s after J on average. Release
and walk drew 39.49 W and 41.72 W respectively.

For the inputs, observers and checks see [centre drive](crosscourt.py),
[contact timing](../docs/approach.py), [paired presses](../docs/press_timing.py)
and [running comparison](../docs/runup.py).
