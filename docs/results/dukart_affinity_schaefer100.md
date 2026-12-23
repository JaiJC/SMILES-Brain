# Dukart et al.'s affinity analysis, reproduced on this project's data

Parcellation `schaefer100` (100 regions), 10000 receptor permutations, receptors with no measured affinity dropped.

Their statistic: correlate each drug's profile of |Fisher-z| density-to-map correlations against how tightly it binds each receptor. **A positive r is the predicted direction** (pKi rises with tighter binding, where their log Ki falls). Their reported result was pooled p < 0.001 across risperidone, olanzapine and haloperidol, significant separately for haloperidol and risperidone.

| drug | receptors | r | p (receptor permutation) | predicted direction? |
|---|---:|---:|---:|---|
| LSD | 4 | +0.070 | 0.5828 | no |
| haloperidol | 16 | -0.082 | 0.6026 | no |
| ketamine | 14 | +0.015 | 0.4288 | no |
| methylphenidate | 12 | +0.078 | 0.3281 | no |
| olanzapine | 8 | -0.216 | 0.7189 | no |
| risperidone | 15 | +0.250 | 0.1853 | no |
| pooled (all drugs) | 69 | +0.120 | 0.5169 | no |
| pooled (Dukart's three) | 39 | +0.026 | 0.5802 | no |

**0 of 6 drugs** show the predicted positive relationship at p < 0.05.

Strongest-correlating receptor per drug, and how tightly that drug actually binds it — the same question in plain terms:

| drug | strongest receptor | its measured pKi |
|---|---|---:|
| LSD | MU | not measured |
| haloperidol | H3 | 4.50 |
| ketamine | GABAa | 5.00 |
| methylphenidate | A4B2 | 5.00 |
| olanzapine | 5HT1a | 5.62 |
| risperidone | VAChT | not measured |
