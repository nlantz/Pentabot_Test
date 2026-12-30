# Support and yaw response to a single reference change

Training diagnostic for drive10. Each row uses 512 fresh random directions
and starting states at 1 m/s. Seeds 9500000–9500511 and 9510000–9510511.
The same approach is simulated from the beginning for every alternative.
Between 0.50 and 1.20 s after starting motion, one 50 Hz gait output
changes by up to 0.008 rad, then normal feedback continues. The chosen
instant is independent of contact and movement. All servo, power and
physics limits remain active. No state is copied back into the simulator.

Lower and raise refer to a hip pitch reference toward or away from the
floor using the IMU down direction. The two subsets use the previous
interval's tip latches. Steer moves the shoulders in the direction of the
measured yaw rate, aiming to oppose that rotation through ground contact.
Gap counts milliseconds without floor contact. Yaw outside counts time
above 0.35 rad/s in magnitude. Both include every 1 ms sample. Energy,
speed and yaw cover the following 200 ms. Depth covers the whole trial.
This uses the accelerated training plant and earns no benchmark credit.

## Upright

| Change | Gap first 20 ms | Gap full 200 ms | Yaw outside ms | Mean absolute yaw rad/s | Forward m/s | Energy J | Worst depth mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| unchanged | 0.639 | 7.371 | 24.297 | 0.189 | 0.926 | 4.793 | 1.243 |
| lower | 0.566 | 7.553 | 24.662 | 0.189 | 0.926 | 4.796 | 1.243 |
| latched lower | 0.582 | 7.846 | 24.291 | 0.189 | 0.927 | 4.800 | 1.243 |
| unlatched lower | 0.625 | 7.305 | 24.871 | 0.190 | 0.925 | 4.791 | 1.243 |
| raise | 0.711 | 7.350 | 24.732 | 0.189 | 0.926 | 4.802 | 1.243 |
| steer | 0.631 | 7.443 | 25.021 | 0.188 | 0.926 | 4.791 | 1.243 |

Paired mean changes relative to the unmodified controller. Intervals are
approximate pointwise 95% intervals across independent starts.

| Change | Gap first 20 ms | Gap full 200 ms | Yaw outside ms |
|---|---:|---:|---:|
| lower | -0.07 [-0.11, -0.04] | +0.18 [-0.00, +0.36] | +0.37 [-0.27, +1.00] |
| latched lower | -0.06 [-0.09, -0.02] | +0.47 [+0.29, +0.65] | -0.01 [-0.60, +0.59] |
| unlatched lower | -0.01 [-0.04, +0.01] | -0.07 [-0.22, +0.09] | +0.57 [+0.05, +1.10] |
| raise | +0.07 [+0.03, +0.11] | -0.02 [-0.20, +0.15] | +0.44 [-0.17, +1.04] |
| steer | -0.01 [-0.03, +0.02] | +0.07 [-0.10, +0.24] | +0.72 [-0.01, +1.46] |

## Inverted

| Change | Gap first 20 ms | Gap full 200 ms | Yaw outside ms | Mean absolute yaw rad/s | Forward m/s | Energy J | Worst depth mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| unchanged | 4.289 | 34.012 | 68.748 | 0.344 | 0.716 | 5.514 | 1.126 |
| lower | 3.947 | 34.066 | 68.625 | 0.343 | 0.715 | 5.512 | 1.126 |
| latched lower | 3.971 | 34.039 | 68.254 | 0.341 | 0.716 | 5.517 | 1.126 |
| unlatched lower | 4.205 | 34.010 | 69.180 | 0.345 | 0.714 | 5.513 | 1.126 |
| raise | 4.549 | 34.289 | 68.592 | 0.344 | 0.716 | 5.517 | 1.211 |
| steer | 4.258 | 34.082 | 68.168 | 0.341 | 0.715 | 5.514 | 1.126 |

Paired mean changes relative to the unmodified controller. Intervals are
approximate pointwise 95% intervals across independent starts.

| Change | Gap first 20 ms | Gap full 200 ms | Yaw outside ms |
|---|---:|---:|---:|
| lower | -0.34 [-0.42, -0.26] | +0.05 [-0.29, +0.39] | -0.12 [-0.95, +0.71] |
| latched lower | -0.32 [-0.39, -0.24] | +0.03 [-0.32, +0.38] | -0.49 [-1.33, +0.34] |
| unlatched lower | -0.08 [-0.13, -0.04] | -0.00 [-0.28, +0.28] | +0.43 [-0.26, +1.13] |
| raise | +0.26 [+0.18, +0.34] | +0.28 [-0.05, +0.61] | -0.16 [-0.91, +0.59] |
| steer | -0.03 [-0.07, +0.01] | +0.07 [-0.22, +0.36] | -0.58 [-1.41, +0.25] |

Elapsed 3063.0 seconds with 1 worker.
