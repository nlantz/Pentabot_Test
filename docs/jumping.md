# Jumping in MuJoCo

After the [Ubuntu setup](../README.md#ubuntu-setup) and installation of
`requirements-rl.txt`, start the bundled walking and jumping controller.

```sh
.venv/bin/python simulate.py --policy examples/walking
```

The live window starts at rest. Hold **W** and press **J** once. The robot
brakes, waits for stable support and jumps. Keep holding **W** to walk
again after landing. Release it during the jump to stay still. Press **B**
after landing to watch the last attempt at one-fifth speed. This stops
driving and freezes the live simulation while replaying a separate copy.
Press **I** to reset upside down, wait for recovery and try **J** again.

**X** clears movement and cancels any pending or active jump sequence.
The walking controller takes over at zero command. Momentum and gravity
still apply. **R** and **I** clear the current replay and keep the session
best. **L** toggles slow motion. The unqualified `simulate.py` command
opens the manual joint inspector. A saved trace is playback only.

## Measurements and gates

- Clearance measures the gap from the floor to the lowest part of the
  entire robot. Peak is the greatest gap during one flight. Best tracks
  successful attempts during this session.
- COM rise measures how far the whole robot's center of mass rises from
  takeoff during that flight. Pulling the legs up can increase clearance
  without moving the center of mass equally far.
- Air is continuous time without floor contact or geometric penetration,
  sampled every 1 ms after support. Reset drops are excluded. A jump must
  reach 10 mm clearance and 50 ms airtime in the same flight with positive
  COM rise. The recorded poses for **B** are 4 ms apart.
- Landing offset is the horizontal body displacement from the stopped
  launch position to first touchdown of the measured flight. It and
  displacement after settling must both stay below 50 mm.
- A complete attempt has one qualifying flight. Body contact must stay
  below 0.4 s continuously. Within one second of landing the walking policy
  must have restored quiet support for six consecutive control cycles.
  This requires at least three foot contacts, body speed below 0.03 m/s,
  angular speed below 0.12 rad/s and joint speeds below 0.20 rad/s.
  The same quiet check gates launch. A two-second wait times out.

## Training

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python train_jump.py --out runs/new-jump
.venv/bin/python monitor.py runs/new-jump
```

Run the monitor in another terminal. Choose an unused output path.
Training loads the Stage 5 walking checkpoint and starts jump weights
at zero. The original walking weights stay fixed. CPU CMA-ES searches
for sequences of pitch and knee target increments shared by all five
legs. Symmetry limits the search to vertical motion. Gravity in body
coordinates selects the sign for either side. There is no prescribed
crouch, launch or landing schedule. MuJoCo supplies the ground forces.
The same geometry, mass, joint stops, 0.11 rad command increment,
2.5 N·m torque and 6 rad/s driven-speed limits apply.

Each generation tests 12 candidates. Selection uses separate trials
from the stage checks. Fitness rewards both clearance and center-of-mass
rise. After takeoff training it prioritizes successful landings and
penalizes extra flights, body contact, penetration, drift and slow recovery.
Height training splits each 80 ms interval in two, initially repeating
the same action so that the new search starts with the learned motion.
The controller returns to zero-command walking after 640 ms of actions.
The final stage varies travel direction, speed, yaw and request timing.
It also checks tracking in the last half-second of a second of resumed
motion and requires no body contact during that second.

The runner logs scores and selected clearance in `progress.csv`, writes
each stage's weights and scores, and checks at least 18 successes in
20 trials per tested orientation before advancing. The first stage scores
takeoff only. The `stage_passed` field records the stage criterion and
`passed` records the complete jump. The final walking evaluation uses
the original gates. On success, run the new checkpoint with
`.venv/bin/python simulate.py --policy runs/new-jump`.

## Results

The bundled [jump weights](../examples/walking/jump.json) came from a
full run with seed 41. The table reports mean peak clearance for each
stage across evaluation seeds 8000–8019. Each tested side passed 20/20
at every stage under its own criterion.

| Stage | Generations | Normal | Inverted |
| --- | ---: | ---: | ---: |
| Takeoff | 15 | 54.5 mm | — |
| Landing | 25 | 64.5 mm | — |
| Inversion | 15 | 69.3 mm | 63.4 mm |
| Height | 100 | 80.2 mm | 76.2 mm |
| Walking integration | 15 | 71.8 mm | 72.4 mm |

The final 40 trials included braking and resuming movement. Continuous
airtime ranged from 151 to 176 ms. Mean center-of-mass rise after takeoff
was 20.6 mm. The largest landing offset was 9.4 mm. All attempts settled
within 0.63 s. Brief body contact lasted up to 3 ms. The original walking
suite passed 25/25. Additional checks passed all 60 trials with fresh seeds
91200–91229 in both orientations and 120 jumps across 40 three-jump sequences.

These results apply to a flat simulated floor with ideal observations.
The contact solver allowed up to 2 mm of transient penetration in the
integration trials. The tests establish repeatability under these conditions.
The highest observed clearance is not a proven physical maximum.
