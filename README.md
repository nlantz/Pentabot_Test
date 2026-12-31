![Pentabot walking in MuJoCo. Five legs, fifteen joints, one driver.](docs/pentabot.gif)

<p align="center">
  <a href="#first-drive"><b>First drive</b></a> &nbsp; · &nbsp;
  <a href="powerdrive/README.md">Powered jumps</a> &nbsp; · &nbsp;
  <a href="#ubuntu-setup">Install</a> &nbsp; · &nbsp;
  <a href="mobility/MATRIX.md">Results</a> &nbsp; · &nbsp;
  <a href="mobility/replays">Replays</a> &nbsp; · &nbsp;
  <a href="mobility/TRAINING.md">Train</a> &nbsp; · &nbsp;
  <a href="Pentabot.step">STEP model</a>
</p>

# Pentabot

**How far can you get on five identical legs?** Pentabot is a human-driven
robot in MuJoCo. You choose the direction, speed and moment to jump. A
hybrid controller turns that input into fifteen joint commands. The feet
have to find traction, the motors share a power budget, and a missed wall
jump ends in a fall.

The [banner](docs/banner.py) follows a recorded keyboard drive. Each pose
comes from a fresh physics simulation checked against the recording.

## First drive

**Try the powered pilot** with `./drive-powered`. It starts at walking
speed. H selects a quick or high standing jump and 4 requests 2 m/s.
See the [powered experiment](powerdrive/README.md) for its limits.

### Stock pilot

After [setup](#ubuntu-setup), run this from the repository root.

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

## Can it actually walk?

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
published alongside the [raw trials](mobility/trials.jsonl.gz). The
next experiments target higher jumps, reliable wall pushes and **2 m/s**
running with separately identified power settings.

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
./drive-spider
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
