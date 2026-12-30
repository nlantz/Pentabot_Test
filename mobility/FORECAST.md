# Can the controller see a loss of support coming?

Offline prediction only. The driver holds a random body-relative 1 m/s
request. Each outcome covers a full 20 ms interval, starting now, 20 ms
or 40 ms later. A single millisecond without floor contact or with yaw
error above 0.35 rad/s counts for the respective outcome. We keep the
original robot and sample times. The tip switches latch any loaded tip
during the preceding control interval. They cannot report duration.

Use independent simulation seeds 9400000–9400511 and 9410000–9410511.
The first 384 drives of each orientation train a separate fixed network
for each input set. Test on the last 128 complete drives. Discard the
first half second of motion and the last two decisions from prediction.
All models use the same two hidden widths of 96 and 64, SiLU, AdamW at
0.002, batch size 256, 20 epochs and seed 28481. Normalize from training
only. Four samples include the current decision and the preceding three.

AUC measures event ranking, with random ranking at 0.5. Skill is percent
reduction in mean squared probability error over using the training event
frequency. Negative skill means the constant prediction was better.
Samples within a drive are correlated. A useful forecast does not show
whether there is enough actuator authority to correct the event.

## drive10 · upright

Across 6,830 test decisions, 1,542 preceding intervals
had at least one unsupported millisecond. A tip was still latched for
1,542 of those. At 109 decision boundaries
the last millisecond lacked support, including 109
with a latched tip. Of 2,212 preceding intervals with a yaw
violation, 1,295 ended with a gyro reading inside the bound.

| Inputs | Gap AUC now / +20 / +40 ms | Gap skill % | Yaw AUC now / +20 / +40 ms | Yaw skill % |
|---|---|---|---|---|
| request and phase | 0.925 / 0.930 / 0.928 | 59.1 / 59.3 / 59.1 | 0.777 / 0.783 / 0.780 | 24.3 / 24.5 / 23.5 |
| plus tip switches | 0.953 / 0.952 / 0.953 | 65.5 / 64.8 / 64.9 | 0.816 / 0.822 / 0.831 | 29.1 / 30.4 / 31.6 |
| plus IMU | 0.958 / 0.957 / 0.954 | 66.8 / 66.1 / 65.8 | 0.925 / 0.868 / 0.862 | 54.6 / 40.1 / 37.2 |
| plus encoders | 0.963 / 0.965 / 0.964 | 68.8 / 67.9 / 68.3 | 0.948 / 0.909 / 0.906 | 62.6 / 49.7 / 48.5 |
| all four samples | 0.968 / 0.966 / 0.967 | 69.7 / 69.1 / 69.5 | 0.952 / 0.927 / 0.927 | 63.4 / 54.1 / 54.0 |

## drive10 · inverted

Across 6,831 test decisions, 3,353 preceding intervals
had at least one unsupported millisecond. A tip was still latched for
3,352 of those. At 1,051 decision boundaries
the last millisecond lacked support, including 1,050
with a latched tip. Of 3,678 preceding intervals with a yaw
violation, 1,490 ended with a gyro reading inside the bound.

| Inputs | Gap AUC now / +20 / +40 ms | Gap skill % | Yaw AUC now / +20 / +40 ms | Yaw skill % |
|---|---|---|---|---|
| request and phase | 0.735 / 0.733 / 0.734 | 20.6 / 21.4 / 21.6 | 0.681 / 0.681 / 0.678 | 10.3 / 10.5 / 10.8 |
| plus tip switches | 0.877 / 0.876 / 0.890 | 44.4 / 44.3 / 47.6 | 0.802 / 0.809 / 0.821 | 27.1 / 28.5 / 30.8 |
| plus IMU | 0.950 / 0.947 / 0.952 | 65.0 / 63.9 / 67.2 | 0.935 / 0.875 / 0.877 | 58.8 / 42.7 / 43.3 |
| plus encoders | 0.970 / 0.971 / 0.968 | 74.5 / 74.3 / 73.1 | 0.955 / 0.918 / 0.921 | 65.8 / 54.3 / 54.8 |
| all four samples | 0.978 / 0.977 / 0.974 | 78.1 / 77.4 / 75.7 | 0.962 / 0.943 / 0.941 | 68.4 / 61.6 / 61.3 |

Live simulations consumed 7651 worker seconds. Fitting and scoring took 90.1 seconds.
