# What the prior work actually did

Checked 2026-12-22 by reading the three papers' Methods in full (via PubMed Central).
This file exists because the repository previously described its Tier A projection as
"the published method". **That was wrong**, and the correction matters for every claim
this project makes.

## The question

This project's core projection builds a predicted brain map as a weighted sum over receptors,
with the weights taken from the drug's binding affinity:

    map(region) = sum_r  weight(affinity_r) * density(region, r)

Did Dukart et al. 2018, Hansen et al. 2022, or Luppi et al. 2023 ever do that?

## The answer: no. None of them.

| paper | how receptor maps were combined | affinity used as a numeric weight? |
|---|---|---|
| Dukart et al. 2018, *Sci Rep* ([DOI](https://doi.org/10.1038/s41598-018-22444-0)) | pairwise Pearson correlation of each receptor map with the CBF map, and a multiple linear regression with all 13 receptor maps as regressors — **weights fitted to the data** | **No.** Affinity enters only a separate second-order analysis (below) |
| Hansen et al. 2022, *Nat Neurosci* ([DOI](https://doi.org/10.1038/s41593-022-01186-3)) | dominance analysis and PLS — **weights fitted to the data** | **No.** The word "affinity" does not appear in the paper; neither does Ki or pKi |
| Luppi et al. 2023, *Sci Adv* ([DOI](https://doi.org/10.1126/sciadv.adf8332)) | PLS and dominance analysis — **weights fitted to the data** | **No.** Affinity appears only in narrative discussion; no Ki or pKi values anywhere |

Source: full texts retrieved from PubMed Central (PMC5840131, PMC9630096, PMC10266734).

## What Dukart et al. actually did with affinity

They did not weight anything by affinity. They asked a different question: *do the receptors a
drug binds more tightly show stronger density-to-CBF correlations?* From their Methods:

> "To test this assumption we used the absolute Fisher's z transformed Pearson correlation
> coefficients obtained in analysis (1) for each of the 3 drugs and each receptor density map
> (13 values). These association strength profiles between receptor densities and ∆CBF were
> then correlated with the respective receptor affinities for each drug (pooled and separately
> for each compound)."

So affinity is correlated against a *profile of correlation strengths*, for **three drugs only**
(risperidone, olanzapine, haloperidol), with Ki taken from Bymaster et al. and log-transformed,
and Ki > 10000 nM floored at 10000. The headline was a pooled p < 0.001, significant separately
for haloperidol and risperidone.

## Other differences that matter more than we assumed

Reading the Methods also showed the project is not working in the same space as the source of
seven of its eight maps:

| | Dukart et al. 2018 | this project |
|---|---|---|
| parcellation | **41 Brodmann areas and subcortical nuclei** (putamen, caudate, fusiform) | Schaefer-100, **cortex only** |
| receptor data | Palomero-Gallagher ex vivo review, **13 receptor types on a 3-point ordinal scale** (1 low / 2 intermediate / 3 high) | Hansen 19-receptor continuous PET atlas |
| extra predictor | **baseline CBF** ("underlying activity"), from a separate non-drug cohort | not modelled at all |

Two consequences:

1. **The subcortex is not a side note — and this has now been tested.** Dukart's strongest
   single result is the correlation of dopamine-antagonist CBF maps with DAT density, and their
   regions include the striatum. Redoing the analysis in Cammoun-033 (REPORT section 3.11)
   **reproduces that finding** (haloperidol +0.82, risperidone +0.82, olanzapine +0.53, and the
   methylphenidate exception they also report) where cortex alone does not. The project's own
   claim is unchanged by it.
2. **Baseline CBF was a significant predictor for nearly every drug**, and stayed significant
   after controlling for receptor density (midazolam p = 0.003, methylphenidate p = 0.033,
   haloperidol p < 0.001, olanzapine p < 0.001, risperidone p = 0.050 and p < 0.001). This
   project has never included it, as a predictor or as a confound of the ceiling.

## What this changes

- **Remove the claim that Tier A reproduces a published method.** It does not. Tier A failing
  was never evidence of a bug in our pipeline, and the phrase "if it fails, suspect atlas /
  alignment" was built on a false premise.
- **The negative result is not a refutation of prior work.** Nobody published the
  affinity-weighted sum, so it cannot be refuted. The honest framing is that affinity-as-weight
  is an assumption the field's framing invites and that nobody had tested — and it does not
  hold on these data.
- **Prior work's own claims are untouched by our result.** Dukart's fitted regressions and
  Hansen's and Luppi's dominance/PLS analyses fit weights to the data. Our own ceiling analysis
  is the closest thing to their method, and it *works* (cross-validated r median 0.67), which is
  consistent with them rather than against them.
- **Two concrete experiments this suggests.** The baseline-CBF one has now been run
  (`docs/results/covariate_baseline_cbf.md`, REPORT section 3.10): in Schaefer-100 cortex it
  predicts none of the eight maps once spin-tested, and partialling it out leaves the ceiling
  unchanged, so it is not a confound here — but that is also a failed replication of their
  activity effect, most likely because of the missing subcortex, the stricter null, or both.
  Still to do: reproduce Dukart's actual affinity test (per-receptor |r| profile against
  log Ki).
