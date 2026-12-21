# PC collider rules

causal-finder 0.2.0, alpha 0.01. SHD and arrowhead precision/recall against the true CPDAG, means over seeds. Produced by `python benchmarks/pc_collider_rules.py`; see its docstring for the grid.

## Paired differences in SHD

Each row compares two methods on the same data sets. Mean difference below zero: the second method is closer to the truth. 95% interval from the paired standard error. Better / same / worse count cases.

| setting | comparison | cases | mean SHD difference | 95% interval | better | same | worse |
|---|---|---|---|---|---|---|---|
| all | PC majority vs PC standard | 600 | -0.80 | (-0.97, -0.63) | 208 | 318 | 74 |
| all | PC conservative vs PC standard | 600 | -0.63 | (-0.81, -0.45) | 198 | 300 | 102 |
| all | PC majority vs PC conservative | 600 | -0.17 | (-0.26, -0.09) | 65 | 507 | 28 |
| all | PC majority vs causal-learn uc_rule=0 | 360 | -0.46 | (-0.65, -0.27) | 59 | 270 | 31 |
| all | PC majority vs causal-learn uc_rule=1 | 360 | +0.04 | (-0.06, +0.14) | 31 | 288 | 41 |
| all | PC standard vs causal-learn uc_rule=0 | 360 | +0.51 | (+0.33, +0.69) | 28 | 249 | 83 |
| continuous, gaussian noise | PC majority vs PC standard | 180 | -0.93 | (-1.24, -0.63) | 47 | 128 | 5 |
| continuous, gaussian noise | PC conservative vs PC standard | 180 | -0.88 | (-1.18, -0.57) | 49 | 124 | 7 |
| continuous, gaussian noise | PC majority vs PC conservative | 180 | -0.06 | (-0.17, +0.06) | 10 | 161 | 9 |
| continuous, gaussian noise | PC majority vs causal-learn uc_rule=0 | 180 | -0.43 | (-0.69, -0.17) | 29 | 136 | 15 |
| continuous, gaussian noise | PC majority vs causal-learn uc_rule=1 | 180 | +0.09 | (-0.04, +0.23) | 15 | 144 | 21 |
| continuous, gaussian noise | PC standard vs causal-learn uc_rule=0 | 180 | +0.51 | (+0.27, +0.74) | 12 | 131 | 37 |
| continuous, uniform noise | PC majority vs PC standard | 180 | -1.02 | (-1.34, -0.70) | 59 | 115 | 6 |
| continuous, uniform noise | PC conservative vs PC standard | 180 | -1.02 | (-1.33, -0.70) | 62 | 111 | 7 |
| continuous, uniform noise | PC majority vs PC conservative | 180 | +0.00 | (-0.10, +0.10) | 9 | 162 | 9 |
| continuous, uniform noise | PC majority vs causal-learn uc_rule=0 | 180 | -0.50 | (-0.78, -0.22) | 30 | 134 | 16 |
| continuous, uniform noise | PC majority vs causal-learn uc_rule=1 | 180 | -0.02 | (-0.17, +0.14) | 16 | 144 | 20 |
| continuous, uniform noise | PC standard vs causal-learn uc_rule=0 | 180 | +0.52 | (+0.25, +0.78) | 16 | 118 | 46 |
| mixed | PC majority vs PC standard | 120 | -0.68 | (-1.04, -0.33) | 50 | 48 | 22 |
| mixed | PC conservative vs PC standard | 120 | -0.16 | (-0.53, +0.21) | 40 | 42 | 38 |
| mixed | PC majority vs PC conservative | 120 | -0.53 | (-0.75, -0.30) | 28 | 89 | 3 |
| categorical | PC majority vs PC standard | 120 | -0.41 | (-0.82, +0.00) | 52 | 27 | 41 |
| categorical | PC conservative vs PC standard | 120 | -0.15 | (-0.58, +0.28) | 47 | 23 | 50 |
| categorical | PC majority vs PC conservative | 120 | -0.26 | (-0.51, -0.01) | 18 | 95 | 7 |

## By setting

### continuous, gaussian noise

| d | n | method | SHD | arrow P | arrow R | seconds |
|---|---|---|---|---|---|---|
| 5 | 500 | PC conservative | 2.05 | 0.70 | 0.74 | 0.006 |
| 5 | 500 | PC majority | 2.00 | 0.71 | 0.77 | 0.005 |
| 5 | 500 | PC standard | 2.10 | 0.73 | 0.77 | 0.006 |
| 5 | 500 | causal-learn uc_rule=0 | 2.00 | 0.76 | 0.76 | 0.106 |
| 5 | 500 | causal-learn uc_rule=1 | 1.95 | 0.74 | 0.76 | 0.005 |
| 5 | 2,000 | PC conservative | 1.15 | 0.86 | 0.83 | 0.006 |
| 5 | 2,000 | PC majority | 1.25 | 0.84 | 0.82 | 0.006 |
| 5 | 2,000 | PC standard | 1.75 | 0.74 | 0.80 | 0.005 |
| 5 | 2,000 | causal-learn uc_rule=0 | 1.50 | 0.81 | 0.79 | 0.005 |
| 5 | 2,000 | causal-learn uc_rule=1 | 1.10 | 0.88 | 0.83 | 0.005 |
| 5 | 10,000 | PC conservative | 0.50 | 0.92 | 0.92 | 0.010 |
| 5 | 10,000 | PC majority | 0.50 | 0.92 | 0.92 | 0.010 |
| 5 | 10,000 | PC standard | 0.50 | 0.92 | 0.92 | 0.009 |
| 5 | 10,000 | causal-learn uc_rule=0 | 0.40 | 0.94 | 0.93 | 0.005 |
| 5 | 10,000 | causal-learn uc_rule=1 | 0.40 | 0.94 | 0.93 | 0.005 |
| 10 | 500 | PC conservative | 1.70 | 0.94 | 0.80 | 0.016 |
| 10 | 500 | PC majority | 1.70 | 0.92 | 0.81 | 0.016 |
| 10 | 500 | PC standard | 2.35 | 0.85 | 0.79 | 0.012 |
| 10 | 500 | causal-learn uc_rule=0 | 2.25 | 0.87 | 0.78 | 0.015 |
| 10 | 500 | causal-learn uc_rule=1 | 1.75 | 0.94 | 0.78 | 0.018 |
| 10 | 2,000 | PC conservative | 1.30 | 0.93 | 0.93 | 0.018 |
| 10 | 2,000 | PC majority | 1.25 | 0.93 | 0.93 | 0.019 |
| 10 | 2,000 | PC standard | 1.65 | 0.87 | 0.88 | 0.014 |
| 10 | 2,000 | causal-learn uc_rule=0 | 1.60 | 0.89 | 0.89 | 0.017 |
| 10 | 2,000 | causal-learn uc_rule=1 | 1.40 | 0.92 | 0.90 | 0.020 |
| 10 | 10,000 | PC conservative | 0.65 | 0.97 | 0.96 | 0.026 |
| 10 | 10,000 | PC majority | 0.35 | 0.98 | 0.97 | 0.027 |
| 10 | 10,000 | PC standard | 1.10 | 0.86 | 0.94 | 0.021 |
| 10 | 10,000 | causal-learn uc_rule=0 | 0.70 | 0.90 | 0.94 | 0.019 |
| 10 | 10,000 | causal-learn uc_rule=1 | 0.55 | 0.92 | 0.95 | 0.022 |
| 20 | 500 | PC conservative | 4.60 | 0.88 | 0.78 | 0.053 |
| 20 | 500 | PC majority | 3.95 | 0.93 | 0.81 | 0.052 |
| 20 | 500 | PC standard | 6.30 | 0.74 | 0.69 | 0.042 |
| 20 | 500 | causal-learn uc_rule=0 | 5.15 | 0.86 | 0.75 | 0.066 |
| 20 | 500 | causal-learn uc_rule=1 | 3.75 | 0.94 | 0.82 | 0.078 |
| 20 | 2,000 | PC conservative | 2.85 | 0.95 | 0.88 | 0.071 |
| 20 | 2,000 | PC majority | 3.15 | 0.93 | 0.87 | 0.071 |
| 20 | 2,000 | PC standard | 5.30 | 0.80 | 0.79 | 0.054 |
| 20 | 2,000 | causal-learn uc_rule=0 | 4.20 | 0.87 | 0.82 | 0.087 |
| 20 | 2,000 | causal-learn uc_rule=1 | 2.90 | 0.95 | 0.88 | 0.094 |
| 20 | 10,000 | PC conservative | 2.20 | 0.95 | 0.92 | 0.099 |
| 20 | 10,000 | PC majority | 2.35 | 0.94 | 0.92 | 0.101 |
| 20 | 10,000 | PC standard | 3.85 | 0.84 | 0.87 | 0.072 |
| 20 | 10,000 | causal-learn uc_rule=0 | 2.55 | 0.92 | 0.91 | 0.097 |
| 20 | 10,000 | causal-learn uc_rule=1 | 1.85 | 0.96 | 0.94 | 0.118 |

### continuous, uniform noise

| d | n | method | SHD | arrow P | arrow R | seconds |
|---|---|---|---|---|---|---|
| 5 | 500 | PC conservative | 2.25 | 0.72 | 0.75 | 0.005 |
| 5 | 500 | PC majority | 2.35 | 0.70 | 0.74 | 0.005 |
| 5 | 500 | PC standard | 2.65 | 0.67 | 0.74 | 0.005 |
| 5 | 500 | causal-learn uc_rule=0 | 2.55 | 0.71 | 0.69 | 0.005 |
| 5 | 500 | causal-learn uc_rule=1 | 2.40 | 0.71 | 0.69 | 0.005 |
| 5 | 2,000 | PC conservative | 1.20 | 0.86 | 0.83 | 0.006 |
| 5 | 2,000 | PC majority | 1.30 | 0.84 | 0.82 | 0.006 |
| 5 | 2,000 | PC standard | 1.35 | 0.84 | 0.80 | 0.006 |
| 5 | 2,000 | causal-learn uc_rule=0 | 1.30 | 0.86 | 0.79 | 0.005 |
| 5 | 2,000 | causal-learn uc_rule=1 | 1.10 | 0.89 | 0.83 | 0.005 |
| 5 | 10,000 | PC conservative | 0.85 | 0.92 | 0.85 | 0.011 |
| 5 | 10,000 | PC majority | 0.85 | 0.92 | 0.85 | 0.011 |
| 5 | 10,000 | PC standard | 0.85 | 0.92 | 0.85 | 0.011 |
| 5 | 10,000 | causal-learn uc_rule=0 | 0.75 | 0.94 | 0.86 | 0.005 |
| 5 | 10,000 | causal-learn uc_rule=1 | 0.75 | 0.94 | 0.86 | 0.006 |
| 10 | 500 | PC conservative | 1.85 | 0.93 | 0.80 | 0.018 |
| 10 | 500 | PC majority | 1.75 | 0.94 | 0.82 | 0.019 |
| 10 | 500 | PC standard | 2.55 | 0.82 | 0.77 | 0.014 |
| 10 | 500 | causal-learn uc_rule=0 | 2.60 | 0.82 | 0.75 | 0.017 |
| 10 | 500 | causal-learn uc_rule=1 | 2.10 | 0.91 | 0.79 | 0.021 |
| 10 | 2,000 | PC conservative | 1.20 | 0.95 | 0.89 | 0.022 |
| 10 | 2,000 | PC majority | 1.20 | 0.95 | 0.90 | 0.022 |
| 10 | 2,000 | PC standard | 1.60 | 0.90 | 0.86 | 0.016 |
| 10 | 2,000 | causal-learn uc_rule=0 | 1.75 | 0.88 | 0.85 | 0.019 |
| 10 | 2,000 | causal-learn uc_rule=1 | 1.40 | 0.93 | 0.88 | 0.024 |
| 10 | 10,000 | PC conservative | 0.85 | 0.95 | 0.94 | 0.027 |
| 10 | 10,000 | PC majority | 0.60 | 0.97 | 0.95 | 0.027 |
| 10 | 10,000 | PC standard | 1.30 | 0.89 | 0.91 | 0.023 |
| 10 | 10,000 | causal-learn uc_rule=0 | 0.95 | 0.93 | 0.92 | 0.021 |
| 10 | 10,000 | causal-learn uc_rule=1 | 0.80 | 0.94 | 0.93 | 0.027 |
| 20 | 500 | PC conservative | 4.85 | 0.91 | 0.77 | 0.068 |
| 20 | 500 | PC majority | 4.65 | 0.92 | 0.78 | 0.066 |
| 20 | 500 | PC standard | 7.10 | 0.73 | 0.69 | 0.048 |
| 20 | 500 | causal-learn uc_rule=0 | 5.60 | 0.86 | 0.75 | 0.075 |
| 20 | 500 | causal-learn uc_rule=1 | 4.40 | 0.92 | 0.80 | 0.092 |
| 20 | 2,000 | PC conservative | 3.05 | 0.94 | 0.88 | 0.083 |
| 20 | 2,000 | PC majority | 3.30 | 0.93 | 0.87 | 0.084 |
| 20 | 2,000 | PC standard | 5.50 | 0.77 | 0.78 | 0.058 |
| 20 | 2,000 | causal-learn uc_rule=0 | 4.10 | 0.88 | 0.82 | 0.092 |
| 20 | 2,000 | causal-learn uc_rule=1 | 3.20 | 0.94 | 0.86 | 0.104 |
| 20 | 10,000 | PC conservative | 2.00 | 0.96 | 0.92 | 0.166 |
| 20 | 10,000 | PC majority | 2.10 | 0.95 | 0.92 | 0.165 |
| 20 | 10,000 | PC standard | 4.35 | 0.82 | 0.84 | 0.115 |
| 20 | 10,000 | causal-learn uc_rule=0 | 3.00 | 0.89 | 0.89 | 0.179 |
| 20 | 10,000 | causal-learn uc_rule=1 | 2.10 | 0.95 | 0.92 | 0.215 |

### mixed

| d | n | method | SHD | arrow P | arrow R | seconds |
|---|---|---|---|---|---|---|
| 5 | 500 | PC conservative | 2.60 | 0.88 | 0.42 | 0.652 |
| 5 | 500 | PC majority | 2.30 | 0.82 | 0.54 | 0.747 |
| 5 | 500 | PC standard | 2.85 | 0.60 | 0.66 | 0.289 |
| 5 | 2,000 | PC conservative | 1.30 | 0.85 | 0.79 | 1.262 |
| 5 | 2,000 | PC majority | 1.30 | 0.85 | 0.79 | 1.231 |
| 5 | 2,000 | PC standard | 1.55 | 0.65 | 0.95 | 0.725 |
| 5 | 10,000 | PC conservative | 0.20 | 0.98 | 0.94 | 1.583 |
| 5 | 10,000 | PC majority | 0.10 | 0.98 | 0.99 | 1.530 |
| 5 | 10,000 | PC standard | 0.60 | 0.85 | 0.96 | 0.986 |
| 10 | 500 | PC conservative | 5.20 | 0.86 | 0.29 | 3.675 |
| 10 | 500 | PC majority | 4.00 | 0.88 | 0.46 | 3.689 |
| 10 | 500 | PC standard | 5.00 | 0.49 | 0.56 | 1.461 |
| 10 | 2,000 | PC conservative | 3.25 | 0.87 | 0.52 | 7.187 |
| 10 | 2,000 | PC majority | 2.50 | 0.86 | 0.67 | 7.406 |
| 10 | 2,000 | PC standard | 3.60 | 0.61 | 0.73 | 3.255 |
| 10 | 10,000 | PC conservative | 1.85 | 0.90 | 0.78 | 8.290 |
| 10 | 10,000 | PC majority | 1.05 | 0.93 | 0.89 | 7.958 |
| 10 | 10,000 | PC standard | 1.75 | 0.80 | 0.90 | 4.386 |

### categorical

| d | n | method | SHD | arrow P | arrow R | seconds |
|---|---|---|---|---|---|---|
| 5 | 500 | PC conservative | 3.30 | 0.95 | 0.25 | 0.029 |
| 5 | 500 | PC majority | 3.35 | 0.90 | 0.25 | 0.027 |
| 5 | 500 | PC standard | 4.10 | 0.44 | 0.42 | 0.025 |
| 5 | 2,000 | PC conservative | 2.30 | 1.00 | 0.35 | 0.088 |
| 5 | 2,000 | PC majority | 2.20 | 1.00 | 0.40 | 0.088 |
| 5 | 2,000 | PC standard | 2.70 | 0.51 | 0.82 | 0.060 |
| 5 | 10,000 | PC conservative | 1.75 | 0.99 | 0.47 | 0.404 |
| 5 | 10,000 | PC majority | 1.25 | 0.96 | 0.64 | 0.400 |
| 5 | 10,000 | PC standard | 1.95 | 0.60 | 0.86 | 0.278 |
| 10 | 500 | PC conservative | 6.40 | 1.00 | 0.05 | 0.052 |
| 10 | 500 | PC majority | 6.80 | 0.91 | 0.06 | 0.052 |
| 10 | 500 | PC standard | 7.60 | 0.26 | 0.18 | 0.040 |
| 10 | 2,000 | PC conservative | 6.20 | 0.92 | 0.07 | 0.316 |
| 10 | 2,000 | PC majority | 5.90 | 0.80 | 0.17 | 0.340 |
| 10 | 2,000 | PC standard | 6.10 | 0.35 | 0.52 | 0.150 |
| 10 | 10,000 | PC conservative | 5.35 | 0.91 | 0.19 | 2.103 |
| 10 | 10,000 | PC majority | 4.25 | 0.75 | 0.47 | 1.829 |
| 10 | 10,000 | PC standard | 3.75 | 0.59 | 0.73 | 0.873 |
