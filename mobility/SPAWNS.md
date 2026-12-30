# Initial geometry audit

Each entry rebuilds the exact robot, scene and exogenous start, including
the joint noise, before the first motor decision. The maximum is the
deepest simultaneous contact in MuJoCo, including adjacent body surfaces.
The count uses a 0.000001 mm tolerance for floating-point roundoff at
tangent surfaces. This diagnostic has no effect on the scores.

| Set | Starts | Overlap | Max depth mm | Affected seeds |
|---|---:|---:|---:|---|
| validation main | 864 | 0 | 0.00000000 | — |
| validation additional | 288 | 0 | 0.00000000 | — |
| final main | 5400 | 0 | 0.00000000 | — |
| final additional | 1800 | 0 | 0.00000000 | — |
| endurance | 8 | 0 | 0.00000000 | — |
| circuit v1 | 8 | 1 | 89.00501733 | 8900003 |
| additional circuits | 8 | 0 | 0.00000000 | — |
