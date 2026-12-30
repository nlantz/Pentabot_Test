# Speed control over longer drives

Matched random starts per speed, up to 5 seconds per request, with the original
analog gates. All trials count. Speed and lateral and angular error are steady
means in the body frame. Hold is the longest tracking interval in seconds.
Offset measures the final sideways displacement relative to the initial world
bearing. Rotation is the absolute integral of body gyro Z over the command.
Intervals are 95% Wilson intervals. See the [rules](range-v1.json).

| Model | Start | Request m/s | Met | Speed m/s | Side m/s | Yaw rad/s | Hold s | Offset m | Rotation ° | Tip on wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | upright | 0.30 | 0/64 (0.0%–5.7%) | 0.104 | 0.034 | 0.064 | 0.272 | 0.020 | 2.169 | 0 |
| original | upright | 1.00 | 0/64 (0.0%–5.7%) | 0.275 | 0.062 | 0.292 | 0.000 | 0.033 | 4.084 | 0 |
| original | inverted | 0.30 | 0/64 (0.0%–5.7%) | 0.104 | 0.034 | 0.064 | 0.273 | 0.016 | 2.804 | 0 |
| original | inverted | 1.00 | 0/64 (0.0%–5.7%) | 0.279 | 0.061 | 0.285 | 0.000 | 0.022 | 3.577 | 0 |
| drive10 | upright | 0.05 | 64/64 (94.3%–100.0%) | 0.042 | 0.010 | 0.033 | 5.000 | 0.017 | 1.260 | 0 |
| drive10 | upright | 0.12 | 64/64 (94.3%–100.0%) | 0.120 | 0.015 | 0.025 | 5.000 | 0.021 | 0.247 | 0 |
| drive10 | upright | 0.20 | 64/64 (94.3%–100.0%) | 0.201 | 0.017 | 0.032 | 4.953 | 0.022 | 0.377 | 0 |
| drive10 | upright | 0.30 | 64/64 (94.3%–100.0%) | 0.301 | 0.017 | 0.043 | 4.886 | 0.024 | 0.780 | 0 |
| drive10 | upright | 0.40 | 64/64 (94.3%–100.0%) | 0.395 | 0.019 | 0.059 | 3.215 | 0.025 | 0.282 | 0 |
| drive10 | upright | 0.50 | 46/64 (59.9%–81.4%) | 0.478 | 0.025 | 0.082 | 1.304 | 0.034 | 0.625 | 0 |
| drive10 | upright | 0.55 | 34/64 (41.1%–64.8%) | 0.518 | 0.027 | 0.099 | 0.761 | 0.042 | 0.599 | 0 |
| drive10 | upright | 0.60 | 0/64 (0.0%–5.7%) | 0.568 | 0.022 | 0.134 | 0.141 | 0.046 | 1.337 | 0 |
| drive10 | upright | 0.65 | 0/64 (0.0%–5.7%) | 0.614 | 0.021 | 0.136 | 0.168 | 0.049 | 0.993 | 0 |
| drive10 | upright | 0.70 | 0/64 (0.0%–5.7%) | 0.662 | 0.021 | 0.178 | 0.124 | 0.056 | 1.001 | 0 |
| drive10 | upright | 0.80 | 0/64 (0.0%–5.7%) | 0.768 | 0.022 | 0.209 | 0.106 | 0.056 | 0.869 | 0 |
| drive10 | upright | 0.90 | 0/64 (0.0%–5.7%) | 0.863 | 0.026 | 0.199 | 0.115 | 0.061 | 1.111 | 0 |
| drive10 | upright | 1.00 | 0/64 (0.0%–5.7%) | 0.928 | 0.032 | 0.180 | 0.127 | 0.072 | 2.090 | 0 |
| drive10 | inverted | 0.05 | 64/64 (94.3%–100.0%) | 0.004 | 0.013 | 0.024 | 5.000 | 0.005 | 0.457 | 0 |
| drive10 | inverted | 0.12 | 64/64 (94.3%–100.0%) | 0.120 | 0.039 | 0.046 | 5.000 | 0.050 | 3.499 | 0 |
| drive10 | inverted | 0.20 | 64/64 (94.3%–100.0%) | 0.199 | 0.038 | 0.055 | 4.929 | 0.069 | 4.596 | 0 |
| drive10 | inverted | 0.30 | 64/64 (94.3%–100.0%) | 0.297 | 0.035 | 0.069 | 4.452 | 0.100 | 5.664 | 0 |
| drive10 | inverted | 0.40 | 44/64 (56.6%–78.8%) | 0.388 | 0.035 | 0.095 | 1.208 | 0.099 | 5.032 | 0 |
| drive10 | inverted | 0.50 | 2/64 (0.9%–10.7%) | 0.445 | 0.042 | 0.155 | 0.273 | 0.126 | 7.046 | 0 |
| drive10 | inverted | 0.55 | 27/64 (30.9%–54.4%) | 0.472 | 0.035 | 0.135 | 0.648 | 0.037 | 1.070 | 0 |
| drive10 | inverted | 0.60 | 0/64 (0.0%–5.7%) | 0.516 | 0.030 | 0.217 | 0.148 | 0.035 | 1.066 | 0 |
| drive10 | inverted | 0.65 | 0/64 (0.0%–5.7%) | 0.556 | 0.029 | 0.221 | 0.162 | 0.034 | 1.047 | 0 |
| drive10 | inverted | 0.70 | 0/64 (0.0%–5.7%) | 0.591 | 0.030 | 0.267 | 0.123 | 0.038 | 1.425 | 0 |
| drive10 | inverted | 0.80 | 0/64 (0.0%–5.7%) | 0.659 | 0.033 | 0.290 | 0.111 | 0.068 | 2.507 | 0 |
| drive10 | inverted | 0.90 | 0/64 (0.0%–5.7%) | 0.713 | 0.039 | 0.304 | 0.112 | 0.070 | 2.673 | 0 |
| drive10 | inverted | 1.00 | 0/64 (0.0%–5.7%) | 0.731 | 0.047 | 0.319 | 0.116 | 0.076 | 3.358 | 0 |

Measured 25397 worker seconds.

**Caution on the 0.05 m/s inverted request.** The 0.055 m/s tolerance
at low speed can admit almost no forward motion. Despite the reported
64/64, the ground speed of 0.004 m/s makes this setting ineffective.
These are diagnostics only. No acceptance gate was changed.
