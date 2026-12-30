## Continuous command recording

The same 1,039 commands were applied from the initial state of the user's local recording. Each tick here uses the ending velocity. Mean speed, lateral and yaw error cover nonzero translation requests. Rotation includes braking intervals and wall touches. The reference recording has no commanded turns. Wall ticks count 20 ms intervals with any wall contact. This is a development comparison.

| Controller | Speed m/s | Lateral m/s | Yaw error °/s | Peak tilt ° | Power W | Net rotation ° | Wall ticks |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 0.256 | 0.055 | 14.884 | 5.783 | 12.799 | -15.6 | 0 |
| gyro1 | 0.858 | 0.056 | 18.573 | 6.612 | 18.346 | 5.9 | 23 |
| drive6 | 0.813 | 0.052 | 22.541 | 4.713 | 19.126 | 1.5 | 41 |
| drive7 | 0.814 | 0.049 | 20.695 | 5.468 | 19.049 | 0.2 | 39 |
| drive10 | 0.814 | 0.049 | 20.695 | 5.468 | 19.049 | 0.2 | 39 |
