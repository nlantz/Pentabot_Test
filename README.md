![Pentabot in MuJoCo. A real-time sprint, a standing jump above one metre and a wall jump with 0.677 m of clearance. A close-up shows the five knees reversing after the upside-down landing.](docs/showcase.gif)

<p align="center">
  <a href="#first-drive"><b>Drive it</b></a> &nbsp; · &nbsp;
  <a href="#ubuntu-setup">Install</a> &nbsp; · &nbsp;
  <a href="powerdrive/MATRIX.md">Results</a> &nbsp; · &nbsp;
  <a href="powerdrive/replays/README.md">Replays</a> &nbsp; · &nbsp;
  <a href="powerdrive/README.md#reproduce-the-controller">Train</a> &nbsp; · &nbsp;
  <a href="Pentabot.step">STEP model</a>
</p>

# Pentabot

**Five legs. Fifteen joints. One driver.** You steer the spider, choose
when to jump and decide whether to push off a wall. The controller
coordinates the legs. MuJoCo simulates every footfall at 1,000 Hz.

The **sprint plays at full speed** and repeats six times while the
two jumps play at **⅓ speed**. The gold dot marks the top of the chassis.
After the upside-down landing, watch the knees straighten and bend the
other way as the driver presses **3** and **W**. The close-up shows the
mean knee angle changing from **+84°** to **−98°**.
The [renderer](docs/showcase.py) checks every pose against its recorded trial.

| Watch | What happened in the clip | Held-out result |
|---|---|---:|
| [Sprint](powerdrive/replays/sprint-fail.json.gz) | Averaged **1.99 m/s** but tracked the command continuously for only 37 of the required 500 ms. | 0/100 |
| [High jump](powerdrive/replays/high-standing-pass.json.gz) | The lowest point of the spider reached **1.018 m** above the floor before a controlled landing. | 100/100 |
| [Wall jump](docs/wall-recovery.json.gz) | The spider cleared **0.677 m** and regained control upside down **356 ms** after touchdown. | 91/100 for a wall push |

In this [selected wall jump](docs/wall_recovery.py), the whole spider stayed
above the **0.50 m** line throughout the push. Minimum clearance during contact
was **0.639 m** and the chassis centre peaked at **0.812 m**.
The [wall benchmark](powerdrive/MATRIX.md) doesn't require that height or a flip.

## First drive

After [setup](#ubuntu-setup), launch the powered pilot from the repository root.

```sh
./drive-powered
```

**WASD** moves relative to the white arrow. **Q/E** turns. Start with
room to move and try these three inputs.

| Move | Controls |
|---|---|
| Sprint | Press **4** and hold **W**. Release **W** to stop or press **2** to return to walking speed. |
| High jump | From rest, tap **H** until the HUD says HIGH, then press **J**. |
| Wall jump | Press **2** to walk toward a wall. Tap **J** just before the front feet touch. Keep moving toward the wall, release **J** and tap it again in flight. Without the second press the feet reach out and the spider falls. |

Use **L** for slow motion, **Space** to pause and **V** for replay.
The [driving checks](powerdrive/DRIVING.md) show why the timing of
the first jump matters on a long approach.

<details>
<summary><b>Replay the three clips locally</b></summary>

```sh
./drive-powered --replay powerdrive/replays/sprint-fail.json.gz
./drive-powered --replay powerdrive/replays/high-standing-pass.json.gz
./drive-powered --replay docs/wall-recovery.json.gz
```

The wall replay includes the full approach from the centre of the arena.
For this jump the spider stopped with its centre 0.415 m from the wall.
To try it, let the feet settle, press **2** and tap **+** four times to
select 0.50 m/s. Press **W** and **J** together from rest, release **J**,
then tap **J** again about 320 ms later while holding **W**.
Release **W** in flight. Once the spider settles upside down, select
**3** and hold **W** for about half a second to reverse the knees.

To reproduce the recording and both animations, run these commands in
the project environment with Lato Black and DejaVu Sans Mono installed.

```sh
python -m docs.wall_recovery
python -m docs.showcase
python -m docs.jumps
```

![Side views of the standing jump and wall jump with a shared clock and separate height guides.](docs/jumps.gif)

</details>

## Powered results

| Powered pilot | Passed | What to expect |
|---|---:|---|
| Walk at 0.30 m/s | 800/800 | Eight bearings with WASD |
| Jump in a direction | 99/100 | Press a direction and J together from rest |
| Walk and jump | 97/100 | Lower takeoff while already moving |
| Jump off a wall | 91/100 | Inverted wall jumps reached 96/100 |
| Push off a wall and drive away | 86/100 | Timing and contact matter |
| Jump from a run | 70/100 | 1.989 m/s mean approach |
| Sustain 2 m/s | 0/100 | 4 requests a sprint, tracking breaks within a stride |
| Clear the 1 m obstacle | 0/200 | Both standing and running approaches failed |

**Simulation only.** The powered experiment raises the shared supply to
7.5 kW and the simulated torque and speed limits up to 13×. The highest
measured peak was 6.775 kW. The original stock build is still available.
See the [driving guide](powerdrive/README.md), [all 81 results](powerdrive/MATRIX.md)
and [what happens on a long approach](powerdrive/DRIVING.md).

## Stock pilot

For the original 90 W configuration, run

```sh
./drive-spider
```

**Press 2, hold W, then add Q.** The white arrow marks the robot's
forward axis. Release Q to straighten out, try strafing with A and D,
then release everything to stop. Press F for a closer view.

| Movement | Keyboard |
|---|---|
| Drive relative to the body | **W A S D** |
| Turn while standing or moving | **Q E** |
| Crawl · walk · run | **1** 0.12 m/s · **2** 0.30 m/s · **3** 1 m/s |
| Adjust the request | **+ / −** in 0.05 m/s steps |
| Jump and reach | **J** with an optional direction |
| Attempt a wall push | Release **J** and press it again during flight |
| Brace · climb · cancel | Hold **B** · hold **C** · tap **X** |
| Pause · slow motion · replay | **Space** · **L** · **V** |

The stock pilot starts with the 1 m/s request. Walking is its strongest
mode. Switching windows pauses the simulation. Return and press a fresh
movement key to drive again. A manual pause requires Space.

```sh
./drive-spider --inverted
./drive-spider --scene obstacle
```

<details>
<summary><b>Watch the original 90 W walking controller</b></summary>

![Pentabot walking in MuJoCo](docs/pentabot.gif)

The [walking animation](docs/banner.py) follows a recorded keyboard drive.

</details>

### Can it actually walk?

**800 of 800** held-out walks passed at 0.30 m/s across eight bearings.
In the same development trials, the original controller reached 0.098 m/s
and Drive10 reached 0.300 m/s. Mean absolute lateral speed fell from
0.035 to 0.017 m/s. The first foot still has less grip than the other
four. All five have the same reach and geometry.

| Stock Drive10 test | Held-out result | What happened |
|---|---:|---|
| Walk upside down | 100/100 | Mean forward speed of 0.295 m/s |
| Walk and turn together | 98/100 | A curved path on a live turn request |
| Land and resume driving | 99/100 | Drive input takes effect after touchdown |
| Standing hop | 98/100 | Mean center-of-mass rise of 10.62 mm |
| Wall jump | 25/100 | A second press can miss the loaded contact |
| Run at 1 m/s | 0/100 | Mean speed of 0.928 m/s, only 130 ms of continuous tracking |
| Clear a one-meter obstacle | 0/100 | The stock launch falls short |

The 90 W configuration met the 95% observed threshold in **43 of 72**
cases. [Every movement and confidence interval](mobility/MATRIX.md) is
published alongside the [raw trials](mobility/trials.jsonl.gz).
The [powered study](powerdrive/JOURNAL.md) records how the platform
responds to higher power and different takeoff strokes.

### Watch a wall jump work, then miss

```sh
./drive-spider --replay mobility/replays/drive10-wall_drive-6-pass.json.gz
./drive-spider --replay mobility/replays/drive10-wall_drive-0-fail.json.gz
```

<details>
<summary><b>Compare the original and Drive10 on the same six keyboard moves</b></summary>

![World paths and measured heading for both controllers at two keyboard speeds](mobility/route.png)

At full speed Drive10 finished within a quarter degree of its original
heading, yet reached 17° of error mid-drive. [Read the trajectory analysis](mobility/ROUTE.md)
or try the [optional straight-walking controller](mobility/README.md#optional-experiment-for-straight-walking).

</details>

## Ubuntu setup

Tested on Ubuntu 24.04 x86-64 with Python 3.12. Use a graphical session
for driving. Training and benchmarks run locally on CPU.

```sh
sudo apt install python3-venv gcc libsdl2-2.0-0 libgl1 libegl1 libxcb-cursor0 \
  libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libx11-xcb1
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
.venv/bin/python -m mobility.selection
.venv/bin/python -m powerdrive.freeze
./drive-powered
```

## Simulation workbench

Inspect the joint geometry and contact materials, train PPO policies,
compare power configurations and pilot a saved controller.

```sh
.venv/bin/python -m workbench desktop examples/workbench/mixed.json
```

![MuJoCo model and editable five-leg design in the workbench](docs/review/workbench/design.png)

| Explore | Start here |
|---|---|
| How the controller coordinates the legs | [Gait, inverse kinematics and learned corrections](mobility/CONTROL.md) |
| What limits a jump | [Motor work and reach](mobility/LIMITS.md) · [Measured approaches](mobility/CONSTRAINTS.md) |
| Reproduce the experiments | [Training commands](mobility/TRAINING.md) · [Journal](mobility/JOURNAL.md) · [Compute](mobility/COMPUTE.md) |
| Change the robot | [Workbench guide](docs/workbench.md) · [Original robot](mobility/v1/robot.json) |
| Inspect the mechanics | [CAD and interference checks](docs/reference.md#inspect-on-ubuntu) · [Export STEP](docs/reference.md#step) |
| Explore earlier experiments | [Legacy simulators](docs/reference.md) · [Arena](docs/arena.md) · [Training](docs/training.md) |

Run the full software suite with `.venv/bin/python -m pytest -q`.
For a short training and resume check, run
`.venv/bin/python -m workbench smoke --out runs/check` with a fresh output
directory. Use the movement benchmark to judge driving quality.
