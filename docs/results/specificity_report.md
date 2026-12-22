# Cross-drug specificity and what the ceiling is made of

Exploratory follow-ups, **not** covered by `docs/PREREGISTRATION.md`. Parcellation `schaefer100`, 100 regions; 1000 spin rotations available, 200 used for the rotated atlas.

## Test 1: does a drug's own profile predict its own map best?

Each row of the matrix is one observed map, each column one drug's affinity profile. The p-values come from permuting the profile-to-map assignment; with 8 or fewer drugs every assignment is enumerated, so they are exact. `mean rank` is 0.5 at chance and 1.0 if every drug's own profile is its best match. `identified` counts drugs picked correctly out of the line-up; 1 is expected by chance whatever the number of drugs.

| model | subset | drugs | mean diag r | mean off-diag r | p (diag) | mean rank | p (rank) | identified | exact | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| A plain projection (measured affinity) | all drugs | 6 | -0.033 | +0.025 | 0.7417 | 0.400 | 0.8056 | 0/6 | yes | NOT SPECIFIC |
| A plain projection (measured affinity) | one drug per class | 4 | +0.012 | +0.111 | 0.8333 | 0.333 | 0.875 | 0/4 | yes | NOT SPECIFIC |
| B plain projection (zero-shot) | all drugs | 8 | -0.012 | -0.009 | 0.5156 | 0.482 | 0.5891 | 2/8 | yes | NOT SPECIFIC |
| B plain projection (zero-shot) | one drug per class | 6 | +0.020 | -0.041 | 0.2597 | 0.600 | 0.3042 | 2/6 | yes | NOT SPECIFIC |
| A occupancy x learned gains (measured) | all drugs | 6 | +0.029 | +0.016 | 0.4806 | 0.467 | 0.6569 | 1/6 | yes | NOT SPECIFIC |
| A occupancy x learned gains (measured) | one drug per class | 4 | -0.056 | -0.049 | 0.6667 | 0.500 | 0.5417 | 2/4 | yes | NOT SPECIFIC |
| B occupancy x learned gains (zero-shot) | all drugs | 8 | +0.111 | -0.020 | 0.08854 | 0.536 | 0.4072 | 0/8 | yes | NOT SPECIFIC |
| B occupancy x learned gains (zero-shot) | one drug per class | 6 | +0.094 | -0.054 | 0.1306 | 0.500 | 0.5528 | 0/6 | yes | NOT SPECIFIC |

Smallest p across all 8 rows: 0.08854 (floor for 8 drugs is 2.5e-05, for 6 drugs 0.00139). No multiplicity correction is applied; with several models tested, read the smallest p accordingly.

## Test 2: is the ceiling about receptors, one gradient, or smoothness?

`r full` is the published ceiling (all 19 density maps, ridge, scored on held-out regions). `r PC1` uses only the atlas's first principal component. `r residual` removes PC1 from both the atlas and the map. `r spun` rotates the whole atlas on the sphere, which keeps every map's smoothness and all between-receptor correlations and breaks only the anatomy; `p spun` is the share of rotations that do at least as well.

| drug | r full | r PC1 | PC1 share | r PC1-3 | r residual | r spun (mean) | r spun (95th) | p spun |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LSD | +0.810 | +0.101 | 0.12 | +0.417 | +0.803 | +0.481 | +0.620 | 0.005 |
| escitalopram | +0.589 | +0.203 | 0.35 | +0.178 | +0.550 | +0.371 | +0.525 | 0.010 |
| haloperidol | +0.742 | +0.374 | 0.50 | +0.383 | +0.662 | +0.557 | +0.713 | 0.040 |
| ketamine | +0.468 | -0.049 | -0.11 | -0.059 | +0.452 | +0.236 | +0.456 | 0.040 |
| methylphenidate | +0.456 | -0.184 | -0.40 | -0.118 | +0.478 | +0.431 | +0.558 | 0.428 |
| midazolam | +0.663 | +0.650 | 0.98 | +0.654 | +0.219 | +0.470 | +0.619 | 0.010 |
| olanzapine | +0.674 | +0.390 | 0.58 | +0.674 | +0.589 | +0.440 | +0.582 | 0.005 |
| risperidone | +0.685 | -0.047 | -0.07 | +0.270 | +0.671 | +0.216 | +0.443 | 0.005 |

Medians: full +0.668, PC1 only +0.152, residual +0.569, rotated atlas +0.436. 7 of 8 drugs beat the rotated atlas at p < 0.05.

## Zero-shot held-out diagnostics

- LSD: 53310 training molecules, removed 3 same molecule and 29 same scaffold; nearest remaining Tanimoto 0.71
- escitalopram: 53324 training molecules, removed 6 same molecule and 12 same scaffold; nearest remaining Tanimoto 0.85
- haloperidol: 53293 training molecules, removed 2 same molecule and 47 same scaffold; nearest remaining Tanimoto 0.93
- ketamine: 53338 training molecules, removed 2 same molecule and 2 same scaffold; nearest remaining Tanimoto 0.33
- methylphenidate: 53285 training molecules, removed 5 same molecule and 52 same scaffold; nearest remaining Tanimoto 0.57
- midazolam: 53335 training molecules, removed 1 same molecule and 6 same scaffold; nearest remaining Tanimoto 0.53
- olanzapine: 53339 training molecules, removed 1 same molecule and 2 same scaffold; nearest remaining Tanimoto 0.73
- risperidone: 53334 training molecules, removed 2 same molecule and 6 same scaffold; nearest remaining Tanimoto 0.79

