# Does including the subcortex change the result?

Parcellation Cammoun-2012 scale 033 (83 regions: 68 cortical, 15 subcortical). Every test is run twice in this same parcellation, on all regions and on the cortical ones only, so any difference is attributable to the subcortex rather than to a change of atlas.

**No spatial null is used anywhere in this report.** Spin tests rotate parcels on the cortical sphere and are undefined for subcortical parcels. The cross-drug and receptor-permutation tests do not need one (they permute drug-to-map assignment and receptor-to-affinity assignment respectively), so their p-values stand. The ceiling and the single-receptor correlations are reported **without p-values**.

## 1. Cross-drug specificity (exact permutation, no spatial null needed)

| view | model | subset | drugs | mean diag | mean off-diag | p | mean rank | identified | verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| all 83 regions (cortex + subcortex) | A plain projection (measured) | all drugs | 6 | -0.036 | -0.049 | 0.4361 | 0.500 | 1/6 | NOT SPECIFIC |
| all 83 regions (cortex + subcortex) | A plain projection (measured) | one per class | 4 | +0.169 | +0.094 | 0.2083 | 0.333 | 0/4 | NOT SPECIFIC |
| all 83 regions (cortex + subcortex) | B plain projection (zero-shot) | all drugs | 8 | -0.175 | -0.196 | 0.444 | 0.393 | 1/8 | NOT SPECIFIC |
| all 83 regions (cortex + subcortex) | B plain projection (zero-shot) | one per class | 6 | -0.036 | -0.173 | 0.1375 | 0.567 | 1/6 | NOT SPECIFIC |
| all 83 regions (cortex + subcortex) | A occupancy x gains (measured) | all drugs | 6 | +0.434 | +0.404 | 0.1431 | 0.600 | 1/6 | NOT SPECIFIC |
| all 83 regions (cortex + subcortex) | A occupancy x gains (measured) | one per class | 4 | +0.325 | +0.322 | 0.4167 | 0.417 | 1/4 | NOT SPECIFIC |
| all 83 regions (cortex + subcortex) | B occupancy x gains (zero-shot) | all drugs | 8 | +0.311 | +0.306 | 0.3374 | 0.554 | 1/8 | NOT SPECIFIC |
| all 83 regions (cortex + subcortex) | B occupancy x gains (zero-shot) | one per class | 6 | +0.211 | +0.214 | 0.5778 | 0.467 | 1/6 | NOT SPECIFIC |
| 68 cortical regions only | A plain projection (measured) | all drugs | 6 | -0.190 | +0.006 | 0.8944 | 0.400 | 1/6 | NOT SPECIFIC |
| 68 cortical regions only | A plain projection (measured) | one per class | 4 | -0.073 | +0.165 | 0.9167 | 0.417 | 1/4 | NOT SPECIFIC |
| 68 cortical regions only | B plain projection (zero-shot) | all drugs | 8 | -0.075 | -0.043 | 0.6162 | 0.446 | 0/8 | NOT SPECIFIC |
| 68 cortical regions only | B plain projection (zero-shot) | one per class | 6 | -0.017 | -0.096 | 0.2722 | 0.633 | 0/6 | NOT SPECIFIC |
| 68 cortical regions only | A occupancy x gains (measured) | all drugs | 6 | +0.066 | +0.082 | 0.5514 | 0.300 | 0/6 | NOT SPECIFIC |
| 68 cortical regions only | A occupancy x gains (measured) | one per class | 4 | +0.015 | +0.061 | 0.6667 | 0.250 | 0/4 | NOT SPECIFIC |
| 68 cortical regions only | B occupancy x gains (zero-shot) | all drugs | 8 | -0.003 | +0.042 | 0.7003 | 0.393 | 1/8 | NOT SPECIFIC |
| 68 cortical regions only | B occupancy x gains (zero-shot) | one per class | 6 | +0.047 | +0.005 | 0.2847 | 0.467 | 1/6 | NOT SPECIFIC |

Smallest p over all 16 rows: 0.1375. No multiplicity correction.

## 2. Receptor-permutation null (no spatial null needed)

| drug | view | receptors | true r | mean abs r of shuffles | p |
|---|---|---:|---:|---:|---:|
| LSD | all 83 regions (cortex + subcortex) | 4 | -0.102 | 0.297 | 0.797 |
| haloperidol | all 83 regions (cortex + subcortex) | 16 | +0.080 | 0.421 | 0.912 |
| ketamine | all 83 regions (cortex + subcortex) | 14 | +0.426 | 0.235 | 0.071 |
| methylphenidate | all 83 regions (cortex + subcortex) | 12 | +0.270 | 0.158 | 0.150 |
| olanzapine | all 83 regions (cortex + subcortex) | 8 | -0.187 | 0.283 | 0.671 |
| risperidone | all 83 regions (cortex + subcortex) | 15 | -0.701 | 0.429 | 0.142 |
| LSD | 68 cortical regions only | 4 | -0.513 | 0.428 | 0.468 |
| haloperidol | 68 cortical regions only | 16 | -0.145 | 0.298 | 0.764 |
| ketamine | 68 cortical regions only | 14 | +0.294 | 0.200 | 0.282 |
| methylphenidate | 68 cortical regions only | 12 | +0.071 | 0.165 | 0.755 |
| olanzapine | 68 cortical regions only | 8 | -0.435 | 0.402 | 0.500 |
| risperidone | 68 cortical regions only | 15 | -0.414 | 0.300 | 0.293 |

0 of 12 drug-by-view tests beat the null at p < 0.05.

## 3. Ceiling (cross-validated r, no p-value available here)

| drug | all 83 | cortex only | difference |
|---|---:|---:|---:|
| LSD | +0.761 | +0.902 | -0.141 |
| escitalopram | +0.352 | +0.563 | -0.212 |
| haloperidol | +0.876 | +0.777 | +0.099 |
| ketamine | +0.555 | +0.493 | +0.062 |
| methylphenidate | +0.079 | +0.287 | -0.209 |
| midazolam | +0.388 | +0.344 | +0.044 |
| olanzapine | +0.844 | +0.789 | +0.055 |
| risperidone | +0.895 | +0.712 | +0.183 |

Median ceiling: all 83 +0.658, cortex only +0.638.

## 4. Dukart's own findings, as descriptive correlations

Their headline was dopamine antagonists against DAT density, in regions including the striatum, and baseline CBF against every drug map. Correlations only: no null.

| drug | view | r with DAT | r with D2 | r with baseline CBF |
|---|---|---:|---:|---:|
| LSD | all 83 regions (cortex + subcortex) | -0.049 | -0.051 | +0.181 |
| escitalopram | all 83 regions (cortex + subcortex) | -0.076 | -0.145 | -0.075 |
| haloperidol | all 83 regions (cortex + subcortex) | +0.822 | +0.758 | -0.346 |
| ketamine | all 83 regions (cortex + subcortex) | +0.276 | +0.267 | +0.020 |
| methylphenidate | all 83 regions (cortex + subcortex) | +0.206 | +0.179 | -0.318 |
| midazolam | all 83 regions (cortex + subcortex) | +0.088 | +0.049 | -0.362 |
| olanzapine | all 83 regions (cortex + subcortex) | +0.529 | +0.535 | -0.407 |
| risperidone | all 83 regions (cortex + subcortex) | +0.816 | +0.779 | -0.345 |
| LSD | 68 cortical regions only | -0.069 | -0.332 | +0.106 |
| escitalopram | 68 cortical regions only | +0.135 | -0.001 | -0.121 |
| haloperidol | 68 cortical regions only | +0.421 | +0.296 | +0.039 |
| ketamine | 68 cortical regions only | +0.419 | +0.068 | +0.282 |
| methylphenidate | 68 cortical regions only | +0.172 | +0.169 | -0.228 |
| midazolam | 68 cortical regions only | -0.201 | -0.203 | -0.270 |
| olanzapine | 68 cortical regions only | +0.065 | +0.467 | -0.400 |
| risperidone | 68 cortical regions only | +0.355 | +0.320 | -0.055 |

Dopaminergic drugs (haloperidol, methylphenidate, olanzapine, risperidone), all 83 regions (cortex + subcortex): median r with DAT +0.673, median r with baseline CBF -0.345.

Dopaminergic drugs (haloperidol, methylphenidate, olanzapine, risperidone), 68 cortical regions only: median r with DAT +0.264, median r with baseline CBF -0.141.
