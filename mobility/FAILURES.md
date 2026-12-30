# drive10 · physical failure analysis

Live reruns of 16 development trials per row. Counts overlap and give no additional passes. For each velocity, yaw and contact column, count trials with the required 500 ms interval. Separate intervals can occur at different times. Velocity includes lateral error. Contact gaps and milliseconds are means per command. The last two columns group unsupported milliseconds by maximum clearance during each gap.


| Case | velocity | yaw | contact | velocity and yaw | all three | gaps | unsupported ms | under 0.1 mm | over 1 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| walk0 | 16 | 16 | 16 | 16 | 16 | 0.2 | 0.2 | 0.2 | 0.0 |
| walk90 | 16 | 16 | 16 | 16 | 16 | 0.0 | 0.0 | 0.0 | 0.0 |
| arc | 16 | 16 | 16 | 16 | 16 | 4.0 | 4.0 | 4.0 | 0.0 |
| analog | 16 | 11 | 9 | 11 | 9 | 34.7 | 73.7 | 50.0 | 0.0 |
| run | 15 | 0 | 0 | 0 | 0 | 82.9 | 183.6 | 98.0 | 5.0 |
| inverted | 16 | 16 | 16 | 16 | 16 | 6.5 | 7.2 | 7.2 | 0.0 |
| inverted_run | 13 | 0 | 0 | 0 | 0 | 131.9 | 348.4 | 141.0 | 38.8 |

For running, the last column counts trials averaging at least 0.8 m/s during the final 100 ms before the press.

| Case | no launch request | short or absent first flight | at least 10 mm rise | controlled | landed | fast enough at press |
|---|---:|---:|---:|---:|---:|---:|
| standing | 0 | 0 | 16 | 16 | 16 | — |
| directional | 0 | 0 | 16 | 16 | 16 | — |
| running | 0 | 16 | 0 | 0 | 16 | 16 |
| inverted_jump | 0 | 0 | 16 | 16 | 16 | — |
| landing_drive | 0 | 0 | 16 | 16 | 16 | — |

Contact and release refer to the measured wall attempt. Landing on release requires leaving the wall in the air and subsequently settling.

| Case | commanded loaded contact | impulse reached | work reached | outgoing reached | landed on release | first flight duration met |
|---|---:|---:|---:|---:|---:|---:|
| wall | 12 | 5 | 5 | 10 | 7 | 9 |
| wall_drive | 5 | 5 | 3 | 5 | 5 | 12 |

Each session contains two jump requests. The first column counts complete sets of driving segments. The other columns count jumps.

| Case | all commands met drive gates | controlled jumps | short or absent first flight | at least 10 mm rise |
|---|---:|---:|---:|---:|
| session | 16 | 26 | 6 | 26 |
