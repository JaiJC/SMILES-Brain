# SMILES-Brain: final report

**Bottom line.** Receptor density maps carry real, anatomically specific information about
drug-induced CBF maps — they beat a rotated-atlas control for 7 of 8 drugs and survive removing
their dominant gradient. But **no transform of binding affinity tested here can find the
weights that exploit it.** A well-powered cross-drug test, able to reach p = 2.5e-5, finds no
drug whose own affinity profile predicts its own map better than other drugs' profiles do.
Every number below is traced to a file under `docs/results/` or reproduced by the command shown.

## Summary of findings

| # | Finding | Status |
|---|---|---|
| 1 | Structure -> 19-receptor profile, scaffold held out: within-molecule rho +0.52 vs +0.15 for a receptor-mean baseline (difference +0.36, CI [+0.23, +0.49]), **but +0.49 for a nearest-analogue (kNN) baseline (difference +0.03, CI [-0.02, +0.08])** | Supported against a molecule-blind baseline only; **no advantage over kNN** (exploratory) |
| 2 | A weighted sum of the 19 receptor density maps reproduces the 8 drug CBF maps (cross-validated r median 0.67, 7/8 spin-significant) | Supported |
| 2b | That ceiling is **not** an artefact of one spatial gradient or of smoothness: PC1 alone gives median r 0.15, the ceiling survives removing PC1 (median 0.57), and 7/8 drugs beat a rotated atlas | **Supported** (new, section 3.3) |
| 3 | Binding affinity is not the weight: 0 of 6 drugs beat a receptor-shuffle null | Established (negative) |
| 3b | Nor does any drug's profile predict its own map better than other drugs' profiles, in an exact test with a p-floor of 2.5e-5: smallest p = 0.089 across 8 model/subset combinations | **Established (negative, well powered)** (new, section 3.4) |
| 4 | Occupancy + learned shared receptor gains does not rescue it: 0 of 6 beat the null; pre-registered criterion not met | Established (negative); rules out strong effects only |
| 5 | Zero-shot brain-map correlation: 1 of 8 drugs survives multiple-testing correction (risperidone) | **Not supported** |
| 5b | No prior paper (Dukart 2018, Hansen 2022, Luppi 2023) builds a map as an affinity-weighted sum; all fit receptor weights to the data | **Established** (new, section 3.9) — the failed method is ours, not theirs |
| 5c | Baseline CBF (Dukart's "underlying activity") predicts none of the 8 maps in cortex (0/8 spin-tested) and does not confound the ceiling (median +0.668 to +0.669) | **Established** (new, section 3.10) |
| 5d | Including the subcortex recovers Dukart's DAT finding (haloperidol +0.82, risperidone +0.82) but does not rescue the project's claim (cross-drug smallest p 0.138, receptor-permutation 0/6) | **Established** (new, section 3.11) |
| 5e | Dukart's own affinity test does not replicate here (pooled p 0.060 with subcortex), but our affinity profiles are far sparser than theirs, so absence cannot be separated from weak inputs | **Qualified negative** (new, section 3.12) |
| 6 | More validation maps are not readily available on NeuroVault (psilocybin 0, MDMA 0, benzodiazepines 0 matching collections) | Established for NeuroVault text search only |

**What can be claimed:** "a reproducible, pre-registered harness showing that receptor density
explains drug CBF maps while affinity does not", and "a scaffold-validated receptor-profile
predictor that matches a nearest-analogue lookup, with uncertainty and applicability-domain
flags". **What cannot:** that the model adds information beyond close analogues in ChEMBL, or
that predicted brain maps for new molecules match real drug effects.

## 1. Question and pipeline

SMILES -> 19-receptor affinity vector (Stage 1) -> receptor density atlas projection (Stage 2)
-> region map, validated against observed drug maps with spin nulls (Stage 3). Prior work does
this with lab-measured affinity; the proposed novelty was replacing it with a structure-based
prediction (zero-shot molecules) and running it backwards (inverse design).

## 2. Data

| item | source | n |
|---|---|---|
| receptor density atlas | Hansen et al. 2022, rebuilt with the paper's tracer selection; `fetch_atlas --verify` matches the paper's own table at r = 1.0000 for all 19 columns | 19 receptors, 100 parcels |
| observed drug maps | CBF, drug minus placebo. Seven from Dukart et al. 2018 (*Sci Rep*): methylphenidate (n=18), ketamine (26), risperidone 2 mg (21), haloperidol (21), escitalopram (18), olanzapine (21), midazolam (26). LSD from Carhart-Harris et al. 2016 (*PNAS*), NeuroVault 1083 (n=15) | 8 drugs |
| affinity labels | ChEMBL + PDSP Ki, pChEMBL (values outside 0-14 rejected) | 53,342 molecules x 19 receptors, 7.2% observed |

Provenance, hashes and how the maps were rebuilt offline: `docs/VALIDATION.md`.

## 3. Results

### 3.1 Stage 1: the receptor profile is predictable, mostly via close analogues (`docs/results/profile_eval.md`)
Ridge on Morgan fingerprints, scaffold split (42,674 train / 10,668 test, no scaffold shared,
asserted; the saved artifact is verified to have been trained on exactly this fold). Mean
held-out R^2 0.379 over non-sparse receptors (0.408 over the 16 receptors with n_test >= 200).

For the 1,206 test molecules with at least three measured receptors (78 scaffolds), comparing
predicted with measured profile across those receptors (95% CI by resampling whole scaffolds).
Two baselines: the receptor-mean (molecule-blind) and kNN, the similarity-weighted mean of the
25 nearest training molecules measured at each receptor.

| | model | receptor-mean | model - receptor-mean | kNN (k=25) | model - kNN |
|---|---|---|---|---|---|
| within-molecule rho | +0.518 [+0.448, +0.592] | +0.153 [-0.006, +0.334] | **+0.364 [+0.231, +0.494]** | +0.490 [+0.405, +0.581] | **+0.027 [-0.019, +0.075]** |
| top receptor correct | 0.609 | 0.417 | | 0.594 | |

(chance for top receptor: 0.310.) **The model clearly beats a molecule-blind baseline and is
statistically indistinguishable from nearest-analogue lookup.** By nearest-training Tanimoto:
>= 0.5 (918 molecules, 73 scaffolds) model +0.557, receptor-mean +0.116, kNN +0.537; 0.3-0.5
(266, 36) model +0.418, kNN +0.353 (difference +0.065 [-0.012, +0.147]); below 0.3 only 22
molecules from 6 scaffolds, so no conclusion is possible (model +0.078, kNN +0.193). A scaffold
split still leaves close analogues, so this measures generalisation to near-neighbour
chemotypes; whether the model beats kNN on genuinely novel chemistry is untested.

Catalog drugs, chemotype removed from training, predicted vs measured profile (6 drugs with
three or more measured receptors): the measured top receptor is the predicted top receptor for
4 of 6 (LSD, haloperidol, olanzapine, risperidone) and not for ketamine (NMDA; nearest training
molecule Tanimoto 0.33) or methylphenidate (DAT; 0.57). rho above 0.5 for the same four. This
was compared with the receptor-mean only, not kNN.

Caveats: designed once and run once (the kNN baseline was added after seeing the first run,
because it was listed as missing), **not pre-registered**. Molecules profiled on three or more
receptors are not a random sample of ChEMBL (assay panels are chosen by chemists), which can
make within-molecule ranking easier or harder than for an arbitrary compound.

### 3.2 The receptor-density basis is expressive enough
Fitting the 19 density maps to each observed map (ridge, scored on held-out regions) gives a
cross-validated r of 0.46 to 0.81 (median 0.67), spin-significant for 7 of 8 drugs
(methylphenidate is the exception, p = 0.106).

### 3.3 That ceiling is about receptor anatomy, not one gradient or smoothness (`docs/results/specificity_report.md`)
The ceiling is the project's main positive finding, so it needs defending against two mundane
explanations: that the atlas's dominant gradient does all the work, and that any 19 smooth
regressors would fit a smooth 100-region target. Three checks, all cross-validated across
regions:

| | median r over 8 drugs |
|---|---:|
| all 19 density maps (the ceiling) | **+0.668** |
| first principal component alone | +0.152 |
| all 19, with PC1 removed from both atlas and map | +0.569 |
| same atlas rotated on the sphere (200 rotations) | +0.436 |

The rotated atlas keeps every map's spatial autocorrelation and all between-receptor
correlations and breaks only the alignment with the brain, so it isolates anatomy. **7 of 8
drugs beat it at p < 0.05**, and the ceiling barely moves when the dominant gradient is removed.
So the basis is carrying receptor-specific anatomical information, not smoothness.

Two honest exceptions. **Midazolam** is the gradient: PC1 alone gives r = 0.650 of its 0.663
ceiling, and removing PC1 drops it to 0.219. **Methylphenidate** does not beat rotation
(p = 0.428) — the same drug that was the lone failure of the original ceiling spin test, so the
two analyses agree. Caveat: cross-validating across spatially autocorrelated regions inflates
all these r values, but it inflates the real and rotated atlas alike, so the comparison holds.

### 3.4 Affinity is not the weight — now with a test that could have shown otherwise
The receptor-shuffle null (below) is conservative: the density maps are collinear, so a
shuffled assignment still builds a map from nearly the same basis, and it tests one drug at a
time. The cross-drug test replaces it with a sharper question — does each drug's own profile
predict its own map better than the other drugs' profiles? — resolved by permuting the
profile-to-map assignment. With 8 drugs all 40,320 assignments are enumerated, so the p-value
is exact and its floor is 2.5e-5. One test uses all drugs at once.

| model | drugs | mean diagonal r | mean off-diagonal r | p (exact) | mean rank | identified |
|---|---:|---:|---:|---:|---:|---:|
| plain projection, measured affinity | 6 | -0.033 | +0.025 | 0.74 | 0.40 | 0/6 |
| plain projection, zero-shot | 8 | -0.012 | -0.009 | 0.52 | 0.48 | 2/8 |
| occupancy x learned gains, measured | 6 | +0.029 | +0.016 | 0.48 | 0.47 | 1/6 |
| occupancy x learned gains, zero-shot | 8 | **+0.111** | -0.020 | **0.089** | 0.54 | 0/8 |

Mean rank is 0.5 at chance and 1.0 if every drug's own profile is its best match; `identified`
counts drugs picked correctly from the line-up, where 1 is expected by chance. Nothing reaches
significance, and the rank statistic sits at chance throughout. Restricting to one drug per
pharmacological class (so the three antipsychotics cannot mask each other) does not change it.

The one direction worth naming: occupancy with learned gains on zero-shot profiles has a
diagonal 0.13 above its off-diagonal at p = 0.089. That is the only non-null signal in the
whole project, it is not significant, it comes from the model with the most fitted parameters,
and it is one of eight combinations tested with no multiplicity correction. **It is a lead for
a larger dataset, not a result.**

**What this null can and cannot rule out (`docs/results/crossdrug_power.csv`).** A p-value
above 0.05 only says "not detected", so the test was calibrated against the real maps. Model
predictions were simulated as `alpha * (the drug's own map) + (1 - alpha) * (the mean of all
maps) + noise`, keeping the real similarity structure of the eight drugs: `alpha` is literally
how much of a prediction is drug-specific, and `alpha = 0` is a model that knows nothing about
which drug it was given. Over 300 simulated studies per level:

| alpha (drug-specific share) | power at p<0.05 | mean rank |
|---:|---:|---:|
| 0.00 | 0.04 | 0.493 |
| 0.05 | 0.40 | 0.652 |
| **0.10** | **0.83** | 0.750 |
| 0.15 | 0.98 | 0.848 |
| 0.20 | 1.00 | 0.906 |

**Eight drugs are enough to detect a model that is only 10% drug-specific, with 83% power.**
The observed mean rank is 0.483, sitting on the `alpha = 0` row (0.493) rather than between
rows. So this is not an underpowered null: it excludes drug-specific content above roughly
10%, and what remains possible is a signal smaller than that. That is a bounded claim, and it
is the form the n = 8 limitation should be read in throughout this report.

As a correctness check, this analysis's diagonal reproduces the committed Tier A correlations
exactly (`docs/results/validation_tiers.csv`), so it is measuring the same thing by a
different route.

### 3.5 Affinity is not the weight: the receptor-shuffle null
Keeping each drug's measured affinity values and the real atlas, then shuffling which receptor
holds which value: **0 of 6 testable drugs** beat their shuffles (true r vs shuffled mean |r|:
methylphenidate +0.019 vs 0.200, ketamine +0.064 vs 0.149, risperidone -0.346 vs 0.248,
haloperidol -0.051 vs 0.216, LSD +0.013 vs 0.332, olanzapine +0.101 vs 0.258; all p > 0.27).
This uses lab affinity, so a better structure-to-affinity model cannot fix it. The observed
maps also mostly do not resemble the drug's own target (midazolam's GABA-A ranks 16th of 19,
LSD's 5-HT2A 18th), which points at CBF as an indirect readout.

### 3.6 Second experiment: learned receptor gains (pre-registered, run, not supported)
Hypothesis: affinity fails because binding saturates (potency is not occupancy) and receptors
differ in how they move blood flow. `docs/PREREGISTRATION.md` (committed 2026-10-31 15:28 IST,
before any map was downloaded or any model run; SHA-256 `c49d8461...`) fixed the test: one
shared gain per receptor applied to occupancy, fitted leave-one-drug-out, against a
receptor-shuffle null, a mean-map baseline, and a hierarchical Tier A -> Tier B rule. Run as
registered (5000 shuffles, 1000 spin rotations, 100 nM): `docs/results/learned_gains_report.md`.

**CRITERION NOT MET.** Tier A: 0 of 6 drugs beat the shuffle null (4 needed), median held-out r
+0.086, median gain over the mean-map baseline -0.010; Tier B is not interpreted by rule; all
sensitivity analyses (10 and 1000 nM, leave-class-out) are also not met (at most 1 drug beat
the null). Power at the size available (6 evaluable drugs, 5 training drugs each), measured
post hoc by `scripts/lodo_power.py --n-drugs 6`: 75% at a true held-out r of about 0.67, 45% at
0.51, 12% at 0.38, 0% false positives on null data. This **rules out a strong gain-model signal
but not a weak one.** Not tested: per-drug dose and pharmacokinetics, non-linear transforms,
subcortex, non-CBF readouts, richer profiles for escitalopram and midazolam (1-2 measured
receptors).

### 3.7 Two-tier brain-map correlations (corrected atlas, 8 drugs, 1000 spin rotations)
From `docs/results/validation_tiers.csv` (`validation_report.md`):

| tier | n drugs | median r | p<0.05 | BH p<0.05 | expected sign correct |
|---|---:|---:|---:|---:|---:|
| A: measured affinity | 6 | +0.016 | 1/6 | 0/6 | 4/6 |
| B: zero-shot | 8 | +0.045 | 1/8 | 1/8 | 3/8 |
| A-dir: pre-registered directions | 8 | -0.219 | 0/8 | 0/8 | 4/8 |
| B-dir: pre-registered directions | 8 | -0.212 | 0/8 | 0/8 | 4/8 |

The one finding that survives correction (risperidone, Tier B r = -0.489, BH p = 0.032) is one
result among 24 drug-tier tests and is not corroborated by the shuffle diagnostic. An earlier
five-drug table predates the atlas fix (which removed a spurious LSD result) and is superseded.

### 3.8 Is more validation data available? (`docs/results/neurovault_scouting.md`)
All 18,062 NeuroVault collections were downloaded and matched on name and description text.
Matching collections: psilocybin 0, MDMA 0, olanzapine 0, benzodiazepines 0, LSD 1 (the one
used), ketamine 4, haloperidol 2, methylphenidate 1; the few hits are mostly task-fMRI or
meta-analyses, not resting drug-vs-placebo maps. This is a keyword search of collection text
(image-level metadata was not searched, and some names such as `LSD_gradients` are missed), so
it bounds what is *easily* findable, not what exists. Maps for more drugs would more likely
come from asking authors (Luppi 2023 and others) than from NeuroVault.

### 3.9 What the prior work actually did (`docs/PRIOR_WORK.md`)
Checked 2026-12-22 by reading all three Methods sections in full. **No prior paper builds a
brain map as an affinity-weighted sum of receptor density maps.** Dukart et al. 2018 use
pairwise correlations and a multiple linear regression whose weights are fitted to the data;
Hansen et al. 2022 use dominance analysis and PLS, and the word "affinity" does not appear in
the paper; Luppi et al. 2023 use PLS and dominance analysis, with affinity mentioned only in
discussion. Dukart's one affinity analysis is different in kind: they correlate each drug's
*profile of density-to-CBF correlation strengths* against log Ki, for three drugs.

Three corrections follow, and they are not cosmetic:

1. **This repository previously called Tier A "the published method". It is not**, and that
   claim has been removed from the code and docs. Tier A failing was never by itself evidence
   of a pipeline bug.
2. **The negative result does not refute prior work.** Nobody published the thing that failed.
   The honest claim is that affinity-as-weight is an assumption the framing invites, that
   nobody had tested, and that does not hold on these data.
3. **Our ceiling analysis is the closest thing to their method, and it works** (3.2, 3.3). So
   this project is consistent with the prior literature, not in conflict with it.

Two differences also turned up that matter more than assumed. Dukart worked in **41 Brodmann
areas including subcortical nuclei** on a 13-receptor **3-point ordinal** scale, where this
project uses cortex-only Schaefer-100 and a 19-receptor continuous PET atlas — and their
strongest result is dopamine-antagonist CBF against striatal DAT, in regions this project
excludes. And they included **baseline CBF** as a predictor, significant for nearly every drug
even after controlling for receptor density; this project has never modelled it.

### 3.10 Baseline CBF: it neither predicts the drug maps nor confounds the ceiling (`docs/results/covariate_baseline_cbf.md`)
Reading the prior work (3.9) turned up an unmodelled predictor: Dukart et al. included baseline
("underlying activity") CBF alongside receptor density, and found it significant for nearly
every drug even after controlling for density. Their mean-CBF map ships in the same supplement
as the drug maps, so this was testable directly. Parcellated to Schaefer-100, 0 regions missing.

**It does not replicate here, and it does not confound anything.**

| | result |
|---|---|
| drugs predicted by baseline CBF alone (spin-tested, p < 0.05) | **0 of 8**; median abs r 0.156, range 0.05-0.32 |
| ceiling before partialling it out (median) | +0.668 |
| ceiling after partialling it out (median) | **+0.669** (median change +0.005) |
| drugs still beating a rotated atlas after partialling | **6 of 8** (was 7 of 8) |

So section 3.3 survives a test it had not faced: the receptor ceiling is not mediated by
baseline perfusion. Ketamine slips to p = 0.055 and methylphenidate still fails (p = 0.378),
the same drug that fails every version of this check.

Why the replication fails is worth stating rather than glossing. Dukart reported r = -0.48 to
-0.62 at p < 0.001 for this predictor. Two differences could account for it, and this run
cannot separate them: their 41 regions **included subcortex** while this is cortex-only, and
their p-values came from parametric tests with Bonferroni correction rather than a
spatial-autocorrelation-preserving null, so a correlation of that size over 41 large regions
would not necessarily survive a spin test. Neither point is a criticism of their analysis;
both mean the cortex-only, spin-tested version of their claim is a different and harder test.

### 3.11 Subcortex: the prior findings come back, the project's claim still does not (`docs/results/subcortex_report.md`)
The most serious remaining threat to the negative result was that it might be an artefact of
looking only at cortex. Everything was therefore redone in Cammoun-2012 scale 033 (83 regions:
68 cortical, 15 subcortical including caudate, putamen, pallidum and accumbens), run twice in
that same parcellation — all 83 regions and the 68 cortical ones — so any difference is the
subcortex and not a change of atlas. The region ordering was validated first by painting the
verified Schaefer-100 densities into volume and reparcellating: r = 0.85 to 0.96 across five
receptors against Hansen's own Cammoun vectors, against about 0 for a rolled-order control.

**Dukart's headline finding replicates, and only with subcortex.** Their result was strong
DAT correlations for the dopamine antagonists but not for the reuptake inhibitor
methylphenidate. Correlation of each drug map with DAT density:

| drug | all 83 regions | cortex only | difference |
|---|---:|---:|---:|
| haloperidol | **+0.822** | +0.421 | +0.401 |
| risperidone | **+0.816** | +0.355 | +0.461 |
| olanzapine | **+0.529** | +0.065 | +0.464 |
| methylphenidate (reuptake inhibitor) | +0.206 | +0.172 | +0.034 |

That is their pattern, including the methylphenidate exception. Their baseline-CBF effect
partly recovers too: median absolute r rises from 0.174 in cortex to 0.331 with subcortex,
against the 0.48 to 0.62 they report. So **3.10's failed replication was a cortex artefact**,
and the pipeline reproduces published findings when it is pointed at the right regions. (These
are correlations without a null, which is like-for-like with their analysis; see below.)

**The project's own claim does not improve.** With subcortex included:

| test | all 83 regions | cortex only |
|---|---|---|
| cross-drug specificity, smallest p over 8 model/subset rows | 0.138 | 0.272 |
| cross-drug mean rank (0.5 = chance) | 0.483 | 0.408 |
| receptor-permutation null, drugs beating it | 0/6 | 0/6 |
| ceiling, median cross-validated r | +0.658 | +0.638 |

Nothing reaches significance, the rank statistic sits at chance, and the ceiling barely moves.

**This is the most useful thing in the project.** The obvious objection to the negative result
— "you excluded the regions where these drugs act" — is now tested and answered. In the very
regions that carry the published effects, and in an analysis that demonstrably recovers those
effects, affinity still carries no drug-specific information about the maps.

**Is the DAT correlation just a cortex-versus-subcortex step?** It is the obvious objection,
and it is partly fair: DAT density is itself 80% explained by the tissue split (point-biserial
r = +0.800, cortex mean -0.38 against subcortex +1.70). But the correlation is not only that
step. Partialling out a binary cortex/subcortex indicator leaves haloperidol at +0.612,
risperidone at +0.622 and olanzapine at +0.352, and *within the 15 subcortical regions alone*
the correlations are +0.856, +0.897 and +0.606. Methylphenidate collapses to +0.086, as it
should. So there is a real gradient inside the subcortex, not merely a two-group difference —
though the within-subcortex estimates rest on 15 regions and should be read as such.

Null caveat, stated plainly: **no spatial null is used anywhere in 3.11.** Spin tests are
undefined for subcortical parcels. The cross-drug and receptor-permutation tests do not need
one, so their p-values stand; the ceiling and the single-receptor correlations above are
descriptive and carry no p-value. Designing a defensible spatial null for a mixed
cortical-subcortical parcellation is open work.

### 3.12 Dukart's own affinity test, reproduced: a qualified failure (`docs/results/dukart_affinity_cammoun033.md`)
Falsifying a method nobody published (3.9) refutes nothing, so the right target is the claim
they actually made: that a drug binds more tightly to the receptors whose density maps
correlate most strongly with its CBF map. Their statistic is the correlation between a drug's
profile of |Fisher-z| density-to-map correlations and its affinity profile. No map is predicted
and no weight is applied, so it avoids the collinearity that makes fitted weights unstable.
They reported pooled p < 0.001 over risperidone, olanzapine and haloperidol.

Run here with a receptor-permutation null (a spin test is the wrong tool: the correlation is
across receptors, not space), and with the sign flipped because pKi rises where their log Ki
falls, so **positive is the predicted direction**:

| region set | pooled, all drugs | pooled, Dukart's three | drugs in predicted direction at p<0.05 |
|---|---|---|---|
| Schaefer-100, cortex | r +0.120, p 0.52 | r +0.026, p 0.58 | 0 of 6 |
| Cammoun-033, with subcortex | r +0.237, **p 0.060** | r +0.103, p 0.081 | 0 of 6 |
| Cammoun-033, unmeasured floored at pKi 5 (as they did) | r +0.238, p 0.115 | r +0.136, p 0.142 | 0 of 8 |

**It does not replicate, but the failure is qualified and the qualification matters.** With
subcortex the direction turns positive for five of six drugs and the pooled test reaches
p = 0.060, so the data lean their way without getting there. Three differences from their
setup could each account for that, and this run cannot separate them:

1. **Our affinity data is far thinner than theirs.** They used one complete 13-receptor panel
   measured by a single methodology (Bymaster et al.). Ours are ChEMBL/PDSP medians with large
   gaps: escitalopram has 2 of 19 receptors measured, midazolam 1, LSD 4. For four of the six
   drugs the *strongest-correlating* receptor has no measured affinity at all. This is the most
   likely explanation and it is a limitation of our inputs, not evidence against their result.
2. **Different receptor data**: their 13-receptor ex vivo maps on a 3-point ordinal scale
   against our 19-receptor continuous PET atlas.
3. **Different null**: a receptor permutation here against a parametric p-value there. This is
   not the main driver — at our pooled r of 0.103 over 39 points a parametric test would not
   reach significance either.

So the honest statement is: **we cannot reproduce their affinity effect, and we cannot
distinguish a real absence from our own weaker affinity inputs.** That bounds what this
project may say about prior work. It does not license the claim that their result is wrong,
and the report does not make it.

What this does settle is narrower and still useful: **on affinity data of the kind a
structure-prediction pipeline would actually produce — sparse, multi-source, ChEMBL-derived —
the affinity-to-map relationship is not recoverable**, by their method or by ours.

## 4. Inverse design and generation

- A defect was fixed here: the original design score compared raw pChEMBL values (4-10) with
  unitless least-squares weights, so on random molecules it correlated -0.995 with mean
  affinity and 0.02 with pattern match, i.e. it ranked the weakest binders first. It is now the
  scale-invariant correlation between affinity vector and solved weights.
- On a synthetic model the mutation search beats a random-mutation baseline at equal budget
  (a check that it optimises its objective, not biology). Not run on the real artifact.
- Given 3.4-3.7, a design score that targets a **regional brain effect** is not validated.
  Designing toward a **receptor profile** is the use that 3.1 supports. All generated
  structures are labelled `UNVALIDATED HYPOTHESIS`; the plausibility filter removes only
  peroxides and sulfur without S=O/S=N.

## 5. Definition of done (from `docs/BUILD_PLAYBOOK.md`)

| Item | Status | Evidence |
|---|---|---|
| `pytest -q` green without rdkit/torch/network | **Met** | CI green on Python 3.10 and 3.12 (restored workflow, run `41225372793`); 114 tests in the full environment, 85 in a bare one |
| GPU smoke test green | **Not done** | needs a CUDA node; `slurm/train_dmpnn.sbatch` has the preflight but was never run |
| Real atlas and labels fetched and audited, density per receptor reported | **Met** | atlas matches the paper at r = 1.0000; `docs/results/label_audit.md` (53,342 molecules, 7.2% density, every receptor at least 226 labels) |
| D-MPNN beats baselines on a scaffold split, with uncertainty | **Not met** | uncertainty (ensemble + Tanimoto applicability domain) is built and tested; the only D-MPNN run (CPU, 30 epochs) scored 0.247 vs ridge 0.379 and GBDT 0.387; the production GPU run was not done |
| Validation report: zero-shot, real maps, spin-tested, sign agreement, n and null stated | **Met** (result negative) | `docs/results/validation_report.md`, `learned_gains_report.md`, `validation_tiers.csv` |
| Inverse-design screen ranks a library toward a target profile, reproducibly | **Met** (objective unvalidated) | `docs/results/design_screen_demo.md`; synthetic and real-artifact runs reproduce under a fixed seed |
| A demo anyone can run, and a report stating limitations as plainly as results | **Met** | `streamlit run app/app.py` (DEMO banner when the model is absent); this report |

Five of seven items are met. The two that are not need a GPU, and the D-MPNN one would also
need to show a gain over a nearest-analogue baseline (3.1), which is not guaranteed. The
scientific goal, a validated structure-to-brain-map predictor, is not achieved; 3.3-3.5 explain
why, and 7 says what would be needed.

## 6. Limitations

- **Licensing.** The receptor atlas is CC BY-NC-SA 4.0 (non-commercial), so the projection stage and
  everything validated against it carry that restriction; the label tables are ChEMBL/PDSP-derived
  (CC BY-SA 3.0 for ChEMBL). See `DATA_LICENSES.md`; this is not legal advice.
- **Our measured affinity profiles are sparse, and this cuts across every affinity-based
  result here.** Per drug, receptors with a measured pKi: haloperidol 16/19, risperidone 15,
  ketamine 14, methylphenidate 12, olanzapine 8, LSD 4, escitalopram 2, midazolam 1. Tier A
  (3.7), the receptor-shuffle null (3.5), the learned-gains test (3.6), the cross-drug test
  (3.4) and the replication attempt (3.12) all run on these. So the project's negatives are
  properly read as **"affinity as this project can measure it"**, not "affinity in principle".
  A complete single-methodology panel would remove this caveat from all of them at once —
  but it **cannot be assembled from the sources reachable here**, which was measured rather
  than assumed (`docs/results/affinity_coverage.md`): of the 152 drug-by-receptor cells,
  ChEMBL has an exact pKi for 26% and no record at all for 55%, the merged ChEMBL + PDSP data
  already in this repository covers 47%, and recovering the censored `>` records that
  `fetch_affinity` discards would add exactly **one** cell. Closing the gap needs a source
  that screened every drug against every receptor and reported non-binding explicitly; the
  PDSP server does not respond from this environment.
- **n = 8 drugs, seven from one paper** (one lab, one ASL protocol), all CBF; only 6 evaluable
  for measured-affinity tests. This is the binding limitation. It is now quantified rather
  than asserted: the primary null excludes drug-specific signal above about 10% (3.4), and the
  learned-gains null excludes held-out r above about 0.6 (3.6). Smaller effects than those
  remain possible and would need more drugs.
- Cortex only (100 parcels); several of these drugs act subcortically.
- **The ceiling is not uniform.** Midazolam's ceiling is essentially one gradient (PC1 share
  0.98) and methylphenidate's does not beat a rotated atlas (p = 0.428), so 3.3's conclusion
  holds for most drugs but not all.
- **Cortex only has now been tested (3.11) and is not the explanation**, but the subcortical
  analysis has **no spatial null**, so its ceiling and single-receptor numbers are descriptive.
  A null for mixed cortical-subcortical parcellations is open work.
- **Baseline CBF is not a confound (3.10)**; its failed replication there is now largely
  explained by the missing subcortex (3.11), though the stricter null may also contribute.
- **The cross-drug test (3.4) is exploratory**, designed after the pre-registered work and run
  once. Eight model/subset combinations are reported without multiplicity correction, so its
  smallest p (0.089) should be read as weaker than it looks, not stronger.
- Cross-validating the ceiling across spatially autocorrelated regions inflates every r in 3.2
  and 3.3; the real-versus-rotated comparison is unaffected, the absolute values are not.
- Density is not exposure; affinity is not function; direction is supplied, never predicted.
- Haloperidol's nearest remaining training analogue has Tanimoto 0.93 after scaffold removal.
- The Dukart supplement ships `Zscore_` and `sZscore_` maps; the unprefixed ones were used.
- The D-MPNN production run needs a GPU and was not run (a CPU D-MPNN recorded in an earlier
  commit message scored below ridge and GBDT: 0.247 vs 0.367 and 0.387). 3.4-3.6 show affinity
  quality is not the bottleneck for brain maps; for the profile task (3.1) it could matter.
- Everything runs offline on synthetic data for testing; real-data numbers above were produced
  once on this repository's code and are reproducible with the commands below.

## 7. Recommended next steps

1. **Ship the supported claim, stated precisely.** A scaffold-validated receptor-profile
   predictor with uncertainty and out-of-domain flags that matches a nearest-analogue lookup;
   present the brain map as exploratory. Do not claim it adds information beyond analogues.
2. **More maps is now the best-motivated ask, not a fishing trip.** 3.3 shows the receptor
   basis genuinely carries anatomical information about these maps, so the open question is
   narrow and well posed: what function of a molecule recovers the weights? Authors of
   deposited drug-imaging datasets (Luppi 2023 and the Dukart group) can be approached with
   that specific question rather than a vague request. Pre-register as in
   `docs/PREREGISTRATION.md` and size it with `scripts/lodo_power.py`.
3. **Chase the one non-null lead properly.** Occupancy with learned gains on zero-shot profiles
   gave a diagonal 0.13 above its off-diagonal at p = 0.089 (3.4). At n = 8 that is noise-shaped;
   at n = 20 it would be decisive either way. Register it as the primary hypothesis before
   looking at any new map.
4. **Build a spatial null for mixed cortical-subcortical parcellations.** This is the main
   methodological gap left by 3.11: its conclusions rest on tests that need no spatial null,
   and the ceiling there has no p-value. Candidates are spinning cortical parcels while
   permuting subcortical ones within tissue class, or a generative autocorrelation-matched
   null.
5. **Get a single-methodology affinity panel — but not from ChEMBL.** 3.12 is limited by
   sparse affinity data, and an audit (`docs/results/affinity_coverage.md`) shows ChEMBL
   cannot supply the missing 53%: it has no record at all for 55% of cells. The routes left
   are the PDSP Ki database itself (its server is unreachable from here), the published panel
   Dukart used (Bymaster et al., which covers only the three antipsychotics), or commissioning
   the assays. Until one of those exists, 3.12 stays qualified and no amount of re-querying
   changes it.
6. **Test whether a learned model can beat kNN at all:** run the D-MPNN on GPU against the kNN
   baseline, and pre-register a confirmatory test on a time split or newly deposited ChEMBL
   data, restricted to molecules with nearest-training Tanimoto below 0.5 where the two differ.

## 8. Reproduce

```bash
pip install -e ".[all]"
python -m smilesbrain.data.fetch_atlas --verify
python -m smilesbrain.data.assemble --from-merged data/affinity_merged   # or fetch_affinity + assemble
python scripts/train_affinity.py --config configs/affinity_baseline.yaml
python scripts/eval_profiles.py                                          # section 3.1
# maps + nulls: docs/VALIDATION.md ("Reproducing the data without ChEMBL/OSF")
python scripts/evaluate.py --report --spins data/atlas/spins_scale100.npy   # 3.2, 3.3, 3.5
python scripts/learned_gains.py --spins data/atlas/spins_scale100.npy       # 3.4
python scripts/lodo_power.py --n-drugs 6
python scripts/covariate_test.py --covariate <Mean_CBF_forActivity.nii> --name "baseline CBF" \
    --zero-as-missing --spins data/atlas/spins_scale100.npy                  # 3.10
python -m smilesbrain.data.fetch_atlas --parcellation cammoun033              # 3.11
python scripts/subcortex_test.py --info <Cammoun info CSV>                    # 3.11
python scripts/dukart_affinity_test.py --parcellation cammoun033 \
    --atlas data/atlas/density_scale033.csv --maps-dir data/validation_cammoun033  # 3.12
python scripts/specificity_tests.py --spins data/atlas/spins_scale100.npy   # 3.3, 3.4
python scripts/scout_neurovault.py --out docs/results/neurovault_scouting.md  # 3.6
python scripts/audit_labels.py --labels data/labels.parquet --out docs/results/label_audit.md
python scripts/design_screen.py --smiles-file docs/results/design_library.txt --high-regions <ids> --low-regions <ids>
python scripts/make_figures.py
streamlit run app/app.py
```

Every script accepts `--seed` and writes a `*_manifest.json` (config, git commit, seed, input
hashes) beside its output.
