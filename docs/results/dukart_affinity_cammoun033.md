# Dukart et al.'s affinity analysis, reproduced on this project's data

Parcellation `cammoun033` (83 regions), 10000 receptor permutations, receptors with no measured affinity dropped.

Their statistic: correlate each drug's profile of |Fisher-z| density-to-map correlations against how tightly it binds each receptor. **A positive r is the predicted direction** (pKi rises with tighter binding, where their log Ki falls). Their reported result was pooled p < 0.001 across risperidone, olanzapine and haloperidol, significant separately for haloperidol and risperidone.

| drug | receptors | r | p (receptor permutation) | predicted direction? |
|---|---:|---:|---:|---|
| LSD | 4 | +0.784 | 0.1231 | no |
| haloperidol | 16 | +0.226 | 0.2108 | no |
| ketamine | 14 | +0.512 | 0.07329 | no |
| methylphenidate | 12 | -0.155 | 0.6861 | no |
| olanzapine | 8 | +0.212 | 0.2946 | no |
| risperidone | 15 | +0.261 | 0.173 | no |
| pooled (all drugs) | 69 | +0.237 | 0.05979 | no |
| pooled (Dukart's three) | 39 | +0.103 | 0.08119 | no |

**0 of 6 drugs** show the predicted positive relationship at p < 0.05.

Strongest-correlating receptor per drug, and how tightly that drug actually binds it — the same question in plain terms:

| drug | strongest receptor | its measured pKi |
|---|---|---:|
| LSD | MU | not measured |
| haloperidol | DAT | 5.62 |
| ketamine | A4B2 | not measured |
| methylphenidate | mGluR5 | not measured |
| olanzapine | NAT | not measured |
| risperidone | DAT | 5.50 |
