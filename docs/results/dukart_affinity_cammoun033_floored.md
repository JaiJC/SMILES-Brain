# Dukart et al.'s affinity analysis, reproduced on this project's data

Parcellation `cammoun033` (83 regions), 10000 receptor permutations, unmeasured receptors floored at pKi 5 as in the original.

Their statistic: correlate each drug's profile of |Fisher-z| density-to-map correlations against how tightly it binds each receptor. **A positive r is the predicted direction** (pKi rises with tighter binding, where their log Ki falls). Their reported result was pooled p < 0.001 across risperidone, olanzapine and haloperidol, significant separately for haloperidol and risperidone.

| drug | receptors | r | p (receptor permutation) | predicted direction? |
|---|---:|---:|---:|---|
| LSD | 19 | +0.204 | 0.207 | no |
| escitalopram | 19 | -0.390 | 0.9915 | no |
| haloperidol | 19 | +0.250 | 0.1551 | no |
| ketamine | 19 | +0.391 | 0.1051 | no |
| methylphenidate | 19 | -0.140 | 0.7099 | no |
| midazolam | 19 | +0.322 | 0.1595 | no |
| olanzapine | 19 | -0.169 | 0.7635 | no |
| risperidone | 19 | +0.248 | 0.1612 | no |
| pooled (all drugs) | 152 | +0.238 | 0.1152 | no |
| pooled (Dukart's three) | 57 | +0.136 | 0.142 | no |

**0 of 8 drugs** show the predicted positive relationship at p < 0.05.

Strongest-correlating receptor per drug, and how tightly that drug actually binds it — the same question in plain terms:

| drug | strongest receptor | its measured pKi |
|---|---|---:|
| LSD | MU | not measured |
| escitalopram | MU | not measured |
| haloperidol | DAT | 5.62 |
| ketamine | A4B2 | not measured |
| methylphenidate | mGluR5 | not measured |
| midazolam | mGluR5 | not measured |
| olanzapine | NAT | not measured |
| risperidone | DAT | 5.50 |
