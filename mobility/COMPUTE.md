# Compute ledger

Each search uses the frozen local plant. Seconds are elapsed inside each generation,
including concurrent load, excluding startup. Each search generation measures a fresh
random batch per candidate and ranks two additional versions on twice as many fixed
training probes. Losses are comparable only within the same objective. The state file
includes the next population mean, dispersion, best parameters and random state.
Run the original command in the journal to continue an interrupted search.

| Search | Seed | Workers | Generations | Population | Batch | Episodes | Seconds | First loss | Best loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| approach1 | 1100899 | 2 | 15 | 20 | 9 | 3240 | 435.4 | 1.91732 | 1.17742 |
| corner1 | 1100899 | 2 | 9 | 14 | 8 | 1296 | 198.3 | -0.25876 | -0.29867 |
| cross1 | 1100899 | 2 | 5 | 32 | 9 | 1620 | 370.3 | 8.22215 | 5.67000 |
| curve1 | 1100899 | 2 | 14 | 16 | 10 | 2800 | 447.8 | 0.98721 | 0.83756 |
| fast1 | 1100899 | 4 | 15 | 20 | 4 | 1440 | 77.0 | 5.59316 | 3.57120 |
| flip1 | 1100899 | 2 | 12 | 18 | 8 | 2112 | 247.6 | 2.14600 | 1.80063 |
| flip2 | 1100899 | 2 | 9 | 28 | 10 | 2880 | 362.4 | 1.77890 | 1.77890 |
| hop1 | 1100899 | 2 | 15 | 20 | 4 | 1440 | 97.1 | -0.26515 | -0.27516 |
| hop2 | 1100899 | 2 | 12 | 20 | 5 | 1440 | 132.7 | 1.10107 | 0.70692 |
| hop3 | 1100899 | 2 | 12 | 20 | 4 | 1152 | 101.0 | 1.21900 | -0.05996 |
| hop4 | 1100899 | 2 | 15 | 24 | 4 | 1680 | 155.5 | 0.93112 | -0.11857 |
| hop5 | 1100899 | 2 | 14 | 24 | 6 | 2352 | 259.8 | 1.46471 | -0.25258 |
| hop6 | 1100899 | 2 | 18 | 20 | 12 | 5184 | 545.2 | -0.07713 | -0.14749 |
| run1 | 1100899 | 3 | 22 | 32 | 6 | 4752 | 615.3 | 4.02161 | 3.06871 |
| run2 | 1100899 | 2 | 22 | 24 | 5 | 3080 | 620.6 | 8.42096 | 4.95970 |
| steer1 | 1100899 | 2 | 12 | 14 | 6 | 1296 | 315.2 | 1.73404 | 1.67689 |
| support1 | 1100899 | 2 | 15 | 26 | 6 | 2700 | 542.4 | 5.87356 | 4.61050 |
| toe1 | 1100899 | 3 | 22 | 20 | 4 | 2112 | 205.7 | 0.99014 | 0.70757 |
| trot1 | 1100899 | 3 | 25 | 28 | 6 | 4800 | 608.8 | 7.65253 | 5.18573 |
| walk1 | 1100899 | 4 | 15 | 20 | 4 | 1440 | 53.4 | 1.01922 | 0.73675 |
| walk2 | 1100899 | 2 | 2 | 26 | 14 | 840 | 179.3 | 0.28450 | 0.28450 |
| wall1 | 1100899 | 2 | 9 | 14 | 8 | 1296 | 244.6 | -0.28848 | -0.30633 |
| wave1 | 1100899 | 4 | 22 | 24 | 6 | 3696 | 251.4 | 2.35903 | 1.11534 |

## PPO

Policy zip files preserve the optimizer. The best candidate is also exported as
plain weights. Score here is a fixed training probe and carries no benchmark credit.

| Run | Stage | Steps | Seconds | Initial score | Best score | Best round | Last score |
|---|---:|---:|---:|---:|---:|---:|---:|
| residual1 | 0 | 28672 | 229.8 | 0.79461 | 0.79503 | 1 | 0.79092 |
| residual2 | 3 | 57344 | 550.7 | -0.11236 | -0.09887 | 6 | -0.12073 |
