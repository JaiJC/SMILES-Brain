# Does baseline CBF explain the drug maps, or the ceiling?

Covariate: `/home/user/rawdata/dukart/x/Supplement_forPublication/Mean_CBF_forActivity.nii` (0 of 100 regions without data), parcellation `schaefer100`. 200 rotations used, drawn from 1000 spins.

`r cov` is the plain correlation of the covariate with each drug map. `r basis` is the ceiling (19 density maps, cross-validated across regions). `r basis+cov` adds the covariate as a 20th regressor. `r basis partialled` removes the covariate from both the atlas and the map, and `p spun` repeats the rotated-atlas test on that partialled problem. `basis gain` is `r basis+cov` minus `r cov (CV)`; where the covariate's own cross-validated fit is negative, that difference overstates the gain, so read the two columns it comes from rather than the gain alone.

| drug | r cov | p cov | r cov (CV) | r basis | r basis+cov | basis gain | r basis partialled | ceiling lost | r spun partialled | p spun |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSD | -0.048 | 0.863 | -0.148 | +0.810 | +0.792 | +0.940 | +0.802 | +0.007 | +0.502 | 0.005 |
| escitalopram | -0.238 | 0.247 | +0.165 | +0.589 | +0.586 | +0.421 | +0.577 | +0.012 | +0.319 | 0.005 |
| haloperidol | +0.062 | 0.855 | -0.108 | +0.742 | +0.740 | +0.849 | +0.764 | -0.022 | +0.565 | 0.015 |
| ketamine | -0.057 | 0.793 | -0.361 | +0.468 | +0.474 | +0.835 | +0.484 | -0.016 | +0.265 | 0.055 |
| methylphenidate | -0.251 | 0.353 | +0.173 | +0.456 | +0.452 | +0.279 | +0.417 | +0.040 | +0.374 | 0.378 |
| midazolam | -0.205 | 0.406 | +0.116 | +0.663 | +0.664 | +0.548 | +0.660 | +0.003 | +0.494 | 0.020 |
| olanzapine | -0.321 | 0.184 | +0.302 | +0.674 | +0.757 | +0.454 | +0.725 | -0.052 | +0.482 | 0.005 |
| risperidone | -0.107 | 0.550 | -0.100 | +0.685 | +0.670 | +0.770 | +0.678 | +0.008 | +0.279 | 0.005 |

**0 of 8 drugs** are predicted by baseline CBF alone at p < 0.05 (spin-tested); median |r| 0.156.
Median ceiling +0.668, median after partialling +0.669 (median lost +0.005). **6 of 8 drugs** still beat a rotated atlas after baseline CBF is partialled out.
