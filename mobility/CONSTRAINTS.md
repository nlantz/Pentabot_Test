## drive10 · all 16 development starts per case

Triples give minimum, median and maximum. All bounds use the assumptions in [the mechanical analysis](LIMITS.md). Actual work covers the full 240 ms motor window, including any work after departure.

| Case | Kinetic energy at press J | Positive work J | Ideal maximum COM height m | Deficit at 1 m J |
|---|---|---|---|---|
| obstacle_standing | 0.000 / 0.000 / 0.000 | 1.779 / 1.892 / 1.936 | 0.778 / 0.778 / 0.779 | 4.341 / 4.351 / 4.354 |
| obstacle_running | 0.912 / 1.093 / 1.443 | 3.043 / 3.344 / 3.604 | 0.828 / 0.837 / 0.856 | 2.817 / 3.195 / 3.381 |

The reach calculation grants a brace permission to drop its COM all the way to floor height. A climb still requires 180 mm of rise. Positive shortfall means the two walls alone would carry the COM too far out of the corner even under these generous assumptions. A nonpositive shortfall is inconclusive. Each trial contributes the smallest shortfall across all of its qualifying onsets. Missing contact contributes no bound and remains a failed trial.

| Input | Hold | Both faces | Positive shortfall | Required extra reach m | Longest continuous hold ms |
|---|---|---:|---:|---|---:|
| brace | brace | 16/16 | 9 | -0.069 / 0.010 / 0.109 | 23 |
| jump_brace | brace | 16/16 | 6 | -0.058 / -0.003 / 0.033 | 30 |
| brace_climb | brace | 14/16 | 9 | -0.030 / 0.013 / 0.094 | 24 |
| climb_brace | brace | 13/16 | 13 | 0.033 / 0.080 / 0.120 | 23 |
| release | brace | 15/16 | 8 | -0.074 / 0.005 / 0.035 | 25 |
| climb | climb | 14/16 | 14 | 0.208 / 0.261 / 0.429 | 54 |
| jump_climb | climb | 16/16 | 16 | 0.219 / 0.275 / 0.367 | 46 |
| brace_climb | climb | 12/16 | 12 | 0.324 / 0.349 / 0.453 | 17 |
| climb_brace | climb | 15/16 | 15 | 0.224 / 0.307 / 0.435 | 50 |
