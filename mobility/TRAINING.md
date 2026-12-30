# Reproduce the controller and experiments

From the project root, use the [Ubuntu setup](../README.md#ubuntu-setup) and
install the workbench dependencies in the same virtual environment. The training
accelerator also needs GCC. No internet, GPU or training is needed to drive in an
already configured checkout. These examples use Bash on Linux.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m mobility.selection
python -m pytest -q tests/test_mobility.py
```

Run `python -m mobility.reproduce` separately to see the original failure.
It intentionally exits with an assertion after the two straight-line tests
because the preserved checkpoint misses 1 m/s.

The first command after setup reconstructs the selected weights from the
[recipe](recipe.json) and the checked-in intermediate exports. It checks equality
with the named controller and the default. It also checks SHA-256 hashes of the
frozen source, default, robot and baseline. Results were obtained with the
[recorded versions](versions.txt). The [held-out manifest](selection-heldout.sha256.json)
preserves the original hashes from commit `94b8f84`. The [current manifest](selection.sha256.json)
updates only the keyboard and window files for the subsequent WASD fix.
The original and candidate share the live
timestep, motor model, power budget, masses and contacts. The candidate
interpolates reference increments between decisions. The training accelerator
repeats the frozen servo equations in C with the same MuJoCo library.
The test suite compares live and accelerated states and energy. The official
score always runs the Python workbench simulation.

To build a new copy of Drive10 from the retained exports and drive it, run

```sh
python -m mobility.package fresh_build --positive --curve bend2 --post post1 --tangent loft4 --elevated --roll shift1 --heading direct1 --bearing-gain 1 --inverted-gain .90
./drive-spider fresh_build
```

## Training from saved starting points

Each block below is independent. These commands use new run names and the
versioned base checkpoints, so the accepted models are preserved.
The [journal](JOURNAL.md) gives the experiments and search seeds in order.
The [compute ledger](COMPUTE.md) lists steps, generations and elapsed seconds.

```sh
python -m mobility.train_shared supported legs_repeat
python -m mobility.train_shared gyro1 feet_repeat --mode feet --rounds 160 --patience 18
```

These are the shared per-leg joint and foot-placement PPO policies.
Training uses CPU, 1,024-step rollouts, five epochs, batch size 128, learning
rate 0.00045, 8,192 steps per evaluation round and initial seed 1101254.
The foot policy trains over increasing requested speeds. The best measured
weights are exported in each run's best.json. Checkpoints include the policy
and optimizer. Rerunning a command resumes at a round boundary with a fresh
environment. A resumed run can differ from an uninterrupted run.

```sh
python -m mobility.braking unify2 choose_a --workers 3 --batches 96
python -m mobility.braking drive1 choose_b --workers 3 --batches 192
cp runs/mobility/choices/choose_b/best.json mobility/controllers/choose_b.json
python -m mobility.posture sense_repeat choose_b choose_a
```

This collects matched physical approaches under four braking strategies,
then fits an ensemble to choose a strategy at the jump press. Each model
sees only features computed from the current request, controller memory and
configured sensors. The labels use measured outcomes. The first 512 drivers
from each training source are reserved for model development with duplicate
drivers excluded. The resulting controller is in controllers/sense_repeat.json.

```sh
python -m mobility.ripple pair_repeat --kind pair/crossing --workers 3 --trials 136 --generations 12 --patience 3 --seed 1782584
python -m mobility.momentum fast_repeat --workers 3 --population 36 --trials 18 --generations 40 --patience 9 --seed 1142156
python -m mobility.high_arc curve_repeat --workers 3 --population 31 --trials 17 --generations 32 --seed 1209957 --patience 8
python -m mobility.extension launch_repeat --workers 4 --population 32 --trials 33 --generations 31 --seed 1222347 --patience 8
```

The phase response fit exports a complete controller. The three other
experiments search individual parameter groups by the cross-entropy method.
Results go to runs/mobility/search/RUN/best.json. A generation checkpoint
saves the search distribution and random state. Use the same flags and run
name to resume an interrupted experiment. Use a fresh name if changing inputs
or continuing research. Trial caches are keyed by controller name and seed.

## Assemble and evaluate a new experiment

For example, install the new inverted arc parameters and compare with the
integrated Drive6 checkpoint using all 1,152 development trials per controller.

```sh
cp runs/mobility/search/curve_repeat/best.json mobility/controllers/curve_repeat.json
python -m mobility.package repeat --positive --curve curve_repeat --post post1 --tangent loft4 --elevated
for name in drive6 repeat
do
  python -m mobility.benchmark "$name" --workers 4
  python -m mobility.extra "$name" --workers 4
done
python -m mobility.report drive6 repeat
python -m mobility.quality drive6 repeat
python -m mobility.human repeat
python -m mobility.driving repeat --count 48 --workers 3
./drive-spider repeat
```

## Audit the published results

These commands reproduce the actual single-selection analysis. The final
seeds are now spent. Use a new predeclared holdout for future research.
Rerunning a benchmark skips completed trial files, so use a fresh checkout for
an independent reproduction. One trial begins with one randomized initial
state. No stage receives a second spawn.

```sh
name=$(cat mobility/selection.txt)
for model in original "$name"
do
  python -m mobility.benchmark "$model" --workers 6
  python -m mobility.extra "$model" --workers 6
done
python -m mobility.audit "$name" --workers 3
python -m mobility.benchmark "$name" --workers 7 --split final
python -m mobility.extra "$name" --workers 7 --split final
python -m mobility.matrix
python -m mobility.quality "$name" --split final
python -m mobility.endurance "$name" --count 8 --segments 128 --workers 3
python -m mobility.range_test "$name" --impact --workers 6
python -m mobility.range_test "$name" --workers 6
python -m mobility.forecast --workers 2
python -m mobility.response --workers 1
python -m mobility.route
python -m mobility.route --straight
python -m mobility.slow_heading --workers 4
python -m mobility.slow_heading --straight --workers 6
python -m mobility.routes --workers 6
python -m mobility.studies
python -m mobility.wall_audit --workers 8
python -m mobility.inverted_trace
```

The [matrix](MATRIX.md) compares each case with the original. Its generator
checks the controller, scenario and exact expected seed for every row. It
writes a gzip archive of JSON Lines that includes failures and physical metrics.
Timing depends on CPU load. Repeated runs may have small numerical differences
on other simulator builds or machines.

To independently check the two development columns directly against the
published archive, run `python -m mobility.recheck --workers 4`. This
re-simulates 2,304 trials even if all local result caches are present.
Run it before regenerating the matrix if you want to compare with the
original checked-in records. The forecast command is an offline diagnostic.
It never supplies inputs to the controller or changes a movement score.

The route plot uses Matplotlib. Repeating either route command checks the
existing walking replay against a fresh live simulation. The additional
[diagnostic archive](studies.jsonl.gz) combines the fixed speeds, timed
impacts, paired steering, motor response and walking feedback experiments
under different study names. It excludes the official trials. Generate
it after completing those diagnostics. The sensor forecast and the two
heading comparisons are research tools and do not change the default.
