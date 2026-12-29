# Mechanical checks against the frozen robot

Run `.venv/bin/python -m mobility.limits puppet3`. This measures a detached copy
of each simulated state at the instant the jump is requested. Both approaches
start at the randomized initial spawn. No momentum is assigned to the robot.
The table uses the first validation seed in each obstacle category.

| Energy or height | Standing | Running |
|---|---:|---:|
| COM height at press (m) | 0.0907 | 0.0984 |
| Initial kinetic energy (J) | <0.0001 | 1.393 |
| Ideal upper limit on 240 ms positive motor work (J) | 13.50 | 13.50 |
| Observed positive motor work over that interval (J) | 1.915 | 2.129 |
| Ideal COM height upper bound (m) | 0.779 | 0.857 |
| Energy shortfall to COM at 1 m (J) | 4.341 | 2.797 |

## What this establishes

The torque-speed law for positive work is τ ≤ 2.5(1 − ω/6).
Power peaks at 3 rad/s and 1.25 Nm, or 3.75 W per axis. Fifteen axes
could ideally supply 56.25 W of mechanical output together. Even so, the
maximum positive work is 13.5 J in the configured 0.24 s launch. The
electrical bus limit of 90 W cannot override torque and speed limits.

Take initial gravitational and kinetic energy plus that work and divide
by 2 kg × 9.81 m/s². This grants perfect conversion, including any running
energy, with no losses or residual horizontal motion. The configured
obstacle gate requires the entire robot above 1 m, so its COM must reach
at least 1 m. Once airborne with no external contact, internal motion
cannot raise the ballistic COM trajectory. The ideal bounds already fall
short for these two initial states. Contact compliance, integration error
and residual elastic energy are omitted, so these are physical estimates
for a passive level floor. They are not proofs about arbitrary incoming
states, longer powered approaches or numerical artifacts.

## Corner bracing

A stationary hold above the floor between two perpendicular interior walls
requires balancing both outward normal forces. If normal loads are A and B,
horizontal equilibrium alone needs A ≤ μB and B ≤ μA, impossible at positive
load for μ < 1. Here the most favorable wall friction is 0.55. The vertical
support requirement further reduces available horizontal friction.

For each wall, write normal force N, opposing horizontal tangential force T
and upward force Z. A Coulomb cone gives T² + Z² ≤ μ²N². Minimizing
(N − T)/(√2 Z) yields √(1 − μ²)/(√2 μ). Thus a level 0.24 s hold supported
exclusively on the two walls requires at least 2.53 m/s change in outward
bisector velocity. This argues against static bracing. It does not rule out
a short dynamic contact using incoming momentum, or a climb that begins
with upward velocity. Both remain in the benchmark.
