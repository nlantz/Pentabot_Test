# Re-driving the keyboard input

All four simulations start at the original recording's initial state.
Key 3 reproduces the actual commands and is checked against both saved
trajectories. Key 2 is a new experiment with the same key timings and
directions at 30% speed. No turns were requested. No resets or corrections
between the six moves. The mean speeds use all moving inputs including
acceleration. Contact counts 20 ms ticks with any wall contact.

| Controller | Request m/s | Forward m/s | Absolute lateral m/s | Peak heading error ° | Ending heading ° | Wall ticks |
|---|---:|---:|---:|---:|---:|---:|
| original | 0.30 | 0.092 | 0.028 | 10.53 | +2.71 | 0 |
| drive10 | 0.30 | 0.285 | 0.020 | 7.60 | -7.24 | 0 |
| original | 1.00 | 0.256 | 0.055 | 18.91 | -15.55 | 0 |
| drive10 | 1.00 | 0.814 | 0.049 | 17.24 | +0.24 | 39 |

![Paths in the arena and heading over time](route.png)

The top panels use different scales. The dot marks the common start
and squares mark end positions. Dashes integrate the desired motion
with a fixed heading and no wall constraint. The 1 m/s input leaves
the arena on paper. This is a driver comparison with a physical wall,
not a test of autonomous path following. Heading comes from the projected
body axis, sampled at 50 Hz. The [recorded input table](HUMAN.md)
also measures angular speed directly from the gyro.

View the slower run with
`./drive-spider --replay mobility/replays/drive10-human-key2.json.gz`.
Regenerate with `python -m mobility.route` using Matplotlib.
Elapsed time was 278.8 seconds.
