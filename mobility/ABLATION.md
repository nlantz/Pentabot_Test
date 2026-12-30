## Matched removals from drive7

Each row uses 144 training runs and 144 analog requests, plus 48 continuous routes and the user's recording. Run air time is total unsupported time per command. Tracking time is the longest uninterrupted interval. The analog count uses the 500 ms joint velocity, yaw and contact check. These are diagnostic probes. They confer no benchmark credit.

| Omitted | Run m/s | Run yaw rad/s | Lateral m/s | Air ms | Tracking ms | Analog count | Analog yaw rad/s | Route drift ° | Recorded speed m/s | Net ° | Wall ticks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 0.926 | 0.196 | 0.032 | 186.5 | 124.7 | 68 | 0.123 | 6.08 | 0.814 | 0.24 | 39 |
| shared | 0.919 | 0.211 | 0.036 | 198.0 | 105.1 | 67 | 0.121 | 6.07 | 0.799 | 1.33 | 44 |
| feet | 0.926 | 0.196 | 0.032 | 186.5 | 124.7 | 64 | 0.127 | 6.30 | 0.814 | 0.24 | 39 |
| shared feet | 0.919 | 0.211 | 0.036 | 198.0 | 105.1 | 64 | 0.126 | 5.94 | 0.799 | 1.33 | 44 |
| heading | 0.935 | 0.163 | 0.030 | 180.4 | 128.8 | 67 | 0.111 | 26.82 | 0.800 | 1.46 | 51 |
| paired_ripple | 0.928 | 0.211 | 0.031 | 183.1 | 121.3 | 67 | 0.122 | 5.99 | 0.809 | -0.44 | 45 |
| bridge_swing | 0.921 | 0.218 | 0.037 | 238.5 | 106.2 | 67 | 0.128 | 6.37 | 0.788 | 0.37 | 58 |

Elapsed time 945.4 s using 3 pool workers.
