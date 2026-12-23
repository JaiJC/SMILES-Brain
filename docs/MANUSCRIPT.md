# Receptor density maps explain drug-induced cerebral blood flow, but binding affinity does not recover the weighting

**Draft preprint.** Author list, affiliations and funding are deliberately left blank; fill
them in before posting. Every number below is produced by code in this repository and written
to `docs/results/`; the command that regenerates each one is in `docs/REPORT.md` section 8.

---

## Abstract

Maps of neurotransmitter receptor density are increasingly used to interpret drug-induced
changes in brain imaging. A natural extension is to predict a drug's effect map directly from
its binding affinities, which would allow effect maps to be estimated for compounds that have
never been tested. We asked whether that step is supported by the available open data.

Using eight drugs with open group-level cerebral blood flow (CBF) maps and the Hansen 19-receptor
PET atlas, we confirm that *some* weighting of the receptor maps reproduces each drug map well
(cross-validated r, median 0.668). We show this is not an artefact of a single spatial gradient
or of smoothness: the atlas's first principal component alone achieves only 0.152, the result
survives removing that component (0.569), and seven of eight drugs beat an atlas rotated on the
cortical sphere. We also reproduce the published finding that dopamine-antagonist CBF maps track
dopamine transporter density (haloperidol r = +0.822, risperidone +0.816), which is recoverable
only when subcortical regions are included.

Against this validated background, binding affinity fails to recover the weighting. No drug's
own affinity profile predicts its own map better than other drugs' profiles do, in an exact
permutation test over the profile-to-map assignment (smallest p = 0.089 in cortex, 0.138 with
subcortex). This is a bounded result rather than an absence of evidence: calibrated against the
real maps, the test detects a model that is only 10% drug-specific with 83% power, and the
observed statistic sits on the zero-signal value. A pre-registered alternative in which
occupancy is combined with learned, receptor-specific gains also fails its criterion.

Two caveats bound the claim. First, the affinity profiles available from public multi-source
databases are sparse: across 152 drug-by-receptor cells, 47% have a measured value, and for
four of six testable drugs the receptor whose density correlates most strongly with the drug map
has no measured affinity at all. Second, we could not reproduce the published affinity analysis
of Dukart et al. (pooled p = 0.060 with subcortex, direction as predicted), and we cannot
distinguish a genuine absence from our weaker affinity inputs. The conclusion we draw is
correspondingly narrow and, we think, useful: **on affinity data of the kind a
structure-prediction pipeline would actually produce, the affinity-to-map relationship is not
recoverable**, and the limiting factor is the affinity measurements rather than the imaging or
the atlas.

---

## 1. Introduction

Positron emission tomography atlases of neurotransmitter receptor density have become a standard
reference for interpreting spatial patterns in human neuroimaging. Dukart et al. (2018) related
drug-induced CBF changes to receptor densities for seven compounds; Hansen et al. (2022) mapped
19 receptor and transporter systems onto cortical organisation; Luppi et al. (2023) related
pharmacologically induced functional reorganisation to the same receptor landscape. In each case
the receptor weights are estimated from the imaging data, by multiple regression, dominance
analysis or partial least squares.

A tempting next step is to supply the weights from pharmacology instead of fitting them. If a
drug's effect map were the sum of receptor density maps weighted by how tightly the drug binds
each receptor, then an effect map could be predicted for any molecule with known or predicted
affinities, including molecules never synthesised. This is the premise behind structure-to-brain-map
pipelines.

To our knowledge this weighting has not been published as a method, and we verified this by
reading the methods of the three papers above (Section 5.7). That makes the question open rather
than settled: the assumption is invited by the framing of the field but has not been tested. We
test it here, and we report what is needed to test it properly.

---

## 2. Data

**Drug maps.** Eight drugs with open, group-level CBF maps. Seven are from the supplementary
material of Dukart et al. (2018): methylphenidate (n = 18), ketamine (26), risperidone 2 mg (21),
haloperidol (21), escitalopram (18), olanzapine (21), midazolam (26). The eighth is LSD from
Carhart-Harris et al. (2016), NeuroVault collection 1083, image 14479 (n = 15, unthresholded T
map). Maps were parcellated with `nilearn`; no region lacked data in any map. SHA-256 hashes of
both source downloads are recorded in `docs/VALIDATION.md`.

**Receptor atlas.** The 19-receptor PET atlas of Hansen et al. (2022), rebuilt from the authors'
parcellated vectors using their own tracer selection and sample-size weighting. The rebuild
reproduces their published matrix at r = 1.0000 for all 19 receptors, which is checked by
`fetch_atlas --verify`.

**Affinity.** pChEMBL values from ChEMBL merged with the PDSP Ki database: 53,342 molecules by 19
receptors, 7.2% of cells observed. Per-drug coverage of the eight catalog drugs ranges from 16 of
19 receptors (haloperidol) to 1 (midazolam).

**Parcellations.** Primary analyses use Schaefer-2018, 100 parcels, 7 networks (cortex only).
Subcortical analyses use Cammoun-2012 scale 033 (83 regions: 68 cortical, 15 subcortical). Before
use, the Cammoun region ordering was validated by painting the verified Schaefer densities into
volume and reparcellating, giving r = 0.85 to 0.96 against the authors' own Cammoun vectors
against approximately zero for a rolled-order control.

---

## 3. Results

### 3.1 A weighting of the receptor maps reproduces the drug maps

Fitting the 19 density maps to each observed map by ridge regression, scored on held-out regions,
gives a cross-validated r of 0.46 to 0.81 (median 0.668), spin-significant for seven of eight
drugs (1000 rotations; methylphenidate is the exception, p = 0.106).

### 3.2 That result is about receptor anatomy, not one gradient or smoothness

Two mundane explanations would produce the same number. We tested both.

| basis | median cross-validated r |
|---|---:|
| all 19 density maps | **+0.668** |
| first principal component alone | +0.152 |
| all 19, with PC1 removed from atlas and map | +0.569 |
| the same atlas rotated on the cortical sphere | +0.436 |

The rotated atlas preserves every map's spatial autocorrelation and all between-receptor
correlations and breaks only the alignment with the brain. Seven of eight drugs beat it at
p < 0.05. Midazolam is an exception in the opposite direction (PC1 alone gives 0.650 of its 0.663
ceiling); methylphenidate does not beat rotation (p = 0.428).

Baseline CBF, which Dukart et al. included as a second predictor, does not explain the result
either: in Schaefer-100 it predicts none of the eight maps once spin-tested (median |r| = 0.156),
and partialling it out moves the median ceiling from +0.668 to +0.669.

### 3.3 Binding affinity does not recover the weighting

For each pair of drugs we computed the correlation between one drug's observed map and the map
predicted from another drug's affinity profile, and tested whether the diagonal stands out by
permuting the profile-to-map assignment. With eight drugs all 40,320 assignments are enumerated,
so the p-value is exact.

| model | drugs | mean diagonal r | mean off-diagonal r | p | mean rank |
|---|---:|---:|---:|---:|---:|
| affinity-weighted projection, measured affinity | 6 | -0.033 | +0.025 | 0.74 | 0.40 |
| affinity-weighted projection, structure-predicted | 8 | -0.012 | -0.009 | 0.52 | 0.48 |
| occupancy with learned gains, measured affinity | 6 | +0.029 | +0.016 | 0.48 | 0.47 |
| occupancy with learned gains, structure-predicted | 8 | +0.111 | -0.020 | 0.089 | 0.54 |

Mean rank is 0.5 at chance and 1.0 if every drug's own profile is its best match. Nothing reaches
significance. Restricting to one drug per pharmacological class does not change it. A
pre-registered test of the occupancy-with-gains model, with its criterion fixed in advance
(`docs/PREREGISTRATION.md`, SHA-256 recorded before any map was downloaded), also failed: 0 of 6
drugs beat a receptor-shuffle null, against 4 required.

**What this null excludes.** We calibrated the test against the real maps by simulating model
predictions as `alpha x (the drug's own map) + (1 - alpha) x (the mean of all maps) + noise`,
where alpha is the drug-specific share of a prediction.

| drug-specific share | power at p < 0.05 | mean rank |
|---:|---:|---:|
| 0.00 | 0.04 | 0.493 |
| 0.05 | 0.40 | 0.652 |
| **0.10** | **0.83** | 0.750 |
| 0.15 | 0.98 | 0.848 |

Eight drugs suffice to detect a model that is only 10% drug-specific, with 83% power, and the
false-positive rate is correctly calibrated at 0.04. The observed mean rank of 0.483 sits on the
zero-signal row. The null therefore excludes drug-specific content above roughly 10%; smaller
effects remain possible.

### 3.4 The result is not an artefact of excluding the subcortex

Several of these drugs act most strongly on subcortical structures, and Dukart et al. worked in
41 regions including the striatum. We repeated every test in Cammoun-033, twice in the same
parcellation — all 83 regions and the 68 cortical ones — so that any difference is attributable
to the subcortex rather than to a change of atlas.

Including the subcortex **recovers the published dopamine-transporter finding**, which is absent
in cortex alone:

| drug | r with DAT, all 83 regions | cortex only | tissue indicator partialled out | within subcortex only |
|---|---:|---:|---:|---:|
| haloperidol | **+0.822** | +0.421 | +0.612 | +0.856 |
| risperidone | **+0.816** | +0.355 | +0.622 | +0.897 |
| olanzapine | **+0.529** | +0.065 | +0.352 | +0.606 |
| methylphenidate (reuptake inhibitor) | +0.206 | +0.172 | +0.086 | +0.049 |

This reproduces the reported pattern, including the methylphenidate exception. DAT density is
itself 80% explained by the cortex/subcortex split, so we checked that the correlation is not
merely that step: it survives partialling a binary tissue indicator and is strong within the 15
subcortical regions alone, although those estimates rest on 15 regions.

The project's own claim does not improve. With subcortex included, the cross-drug test reaches a
smallest p of 0.138 with a mean rank of 0.483; no drug beats the receptor-shuffle null; and the
median ceiling moves from +0.638 to +0.658. So in the very regions that carry the published
effects, and in an analysis that recovers those effects, affinity still carries no drug-specific
information about the maps.

### 3.5 A structure-to-affinity model works, but does not beat nearest-neighbour lookup

On a scaffold split of the affinity table (42,674 training and 10,668 held-out molecules, no
shared scaffold), a ridge model on Morgan fingerprints reaches a mean held-out R² of 0.379 over
non-sparse receptors. For the 1,206 held-out molecules with at least three measured receptors it
ranks a molecule's receptors well above a molecule-blind baseline, but not above copying the
profile of its nearest training analogues:

| | model | receptor-mean baseline | nearest-analogue (k = 25) |
|---|---|---|---|
| within-molecule Spearman rho | +0.518 [+0.448, +0.592] | +0.153 | +0.490 |
| top receptor correct | 0.609 | 0.417 | 0.594 |

The model minus nearest-analogue difference is +0.027 [-0.019, +0.075], with confidence intervals
from resampling whole scaffolds. Chance for the top receptor is 0.310.

### 3.6 Affinity coverage is the limiting factor

Across the 152 drug-by-receptor cells, ChEMBL holds an exact pKi for 26% and no Ki, Kd or IC50
record at all for 55%; merging with PDSP, as this project does, reaches 47%. Recovering the
censored records that ChEMBL stores without a pChEMBL value adds one cell. Coverage is worst for
multi-subunit targets (8%), where assays are filed against protein complexes rather than the
single accessions used here.

### 3.7 The published affinity analysis does not replicate here, with a caveat

Because the affinity-weighted projection is not a published method, we also tested the claim that
was published. Dukart et al. correlated each drug's profile of absolute Fisher-z density-to-map
correlation strengths against its receptor affinities, reporting pooled p < 0.001 across
risperidone, olanzapine and haloperidol. Repeating that statistic with a receptor-permutation
null, and with the sign convention adjusted (pKi rises where their log Ki falls, so positive is
the predicted direction):

| region set | pooled, all drugs | pooled, their three drugs |
|---|---|---|
| Schaefer-100, cortex | r +0.120, p 0.517 | r +0.026, p 0.580 |
| Cammoun-033, with subcortex | r +0.237, p 0.060 | r +0.103, p 0.081 |
| Cammoun-033, non-binders floored at pKi 5 | r +0.238, p 0.115 | r +0.136, p 0.142 |

No drug reaches significance individually. With subcortex the direction turns positive for five
of six drugs and the pooled test approaches the threshold. **We do not claim their result is
wrong.** Our affinity profiles are far sparser than the single-methodology panel they used, and
we cannot separate a genuine absence from weak inputs.

---

## 4. Discussion

Receptor density maps carry real, anatomically specific information about drug-induced CBF maps.
That is established here against two controls that the original claim did not face: the result is
not reducible to the atlas's dominant gradient, and it beats an atlas with identical smoothness
and internal correlation structure but the wrong anatomy. The published dopamine-transporter
finding reproduces when subcortical regions are included.

What does not follow is the step the field's framing invites. Supplying the receptor weights from
binding affinity, rather than fitting them, does not produce maps that are specific to the drug
they were computed from. This holds for measured affinity and for structure-predicted affinity,
in cortex and with subcortex, with magnitude weights and with occupancy combined with learned
per-receptor gains, and under a test with the power to detect a model only 10% drug-specific.

We think the most likely explanation is visible in the data rather than in the model. Drug-induced
CBF is an indirect readout, and the affinity measurements available from public databases are
sparse and heterogeneous: for four of six testable drugs, the receptor whose density correlates
most strongly with the drug map has no measured affinity at all. The failure we document is
therefore better described as a failure of affinity-as-measurable than of affinity-in-principle.
Resolving the difference requires a panel in which every drug has been screened against every
receptor with non-binding reported explicitly, which is precisely what the original analysis had
and what public aggregated databases do not provide.

For practitioners the implication is concrete. A pipeline that predicts affinities from structure
and projects them onto a receptor atlas should not be expected to produce drug-specific effect
maps on this kind of input, and should be validated against a cross-drug test rather than against
a single-drug correlation, which cannot distinguish drug-specific signal from a shared spatial
pattern.

---

## 5. Limitations

1. **Eight drugs, seven from one study**, one laboratory, one ASL protocol, one modality. Only six
   have enough measured receptors for affinity-based tests. This is the binding constraint. It is
   quantified rather than asserted: the primary null excludes drug-specific content above about
   10%, and the pre-registered test excludes held-out r above about 0.6.
2. **Sparse affinity profiles** (16 of 19 receptors down to 1) underlie every affinity-based
   result reported here.
3. **CBF is an indirect readout.** Nothing here speaks to receptor occupancy measured directly.
4. **No spatial null exists for the subcortical analyses.** Spin tests are undefined for
   subcortical parcels, so the tests reported there are those that need no spatial null; the
   ceiling and single-receptor correlations in that section are descriptive.
5. **The cross-drug test is exploratory**, designed after the pre-registered work. Eight
   model-by-subset combinations are reported without multiplicity correction.
6. **Cross-validating across spatially autocorrelated regions** inflates the absolute ceiling
   values; the real-versus-rotated comparison is unaffected.
7. **The replication attempt in 3.7 is underpowered by its inputs** and should not be read as
   evidence against the original result.

---

## 6. Data and code availability

All analysis code, the pre-registration, and every result table are at
`https://github.com/JaiJC/SMILES-Brain`. Receptor density maps and parcellated drug maps are not
redistributed: the Hansen atlas is CC BY-NC-SA 4.0 and the drug maps belong to their original
publications. `DATA_LICENSES.md` records the terms of every source and `docs/REPORT.md`
section 8 lists the commands that regenerate each number.

---

## 7. Methods

See `docs/REPORT.md` for the full description and `docs/VALIDATION.md` for map provenance,
including the SHA-256 of each source download and the choices made during parcellation. The
pre-registration for the occupancy-with-gains test, with its criterion and power analysis fixed
before any map was downloaded, is `docs/PREREGISTRATION.md`.

---

## 8. References

Incomplete: verify and complete before posting.

1. Dukart J, et al. Cerebral blood flow predicts differential neurotransmitter activity.
   *Scientific Reports* 2018. doi:10.1038/s41598-018-22444-0
2. Hansen JY, et al. Mapping neurotransmitter systems to the structural and functional
   organization of the human neocortex. *Nature Neuroscience* 2022. doi:10.1038/s41593-022-01186-3
3. Luppi AI, et al. In vivo mapping of pharmacologically induced functional reorganization onto
   the human brain's neurotransmitter landscape. *Science Advances* 2023. doi:10.1126/sciadv.adf8332
4. Carhart-Harris RL, et al. Neural correlates of the LSD experience revealed by multimodal
   neuroimaging. *PNAS* 2016. doi:10.1073/pnas.1518377113
5. Schaefer A, et al. Local-global parcellation of the human cerebral cortex from intrinsic
   functional connectivity MRI. *Cerebral Cortex* 2018. [DOI to add]
6. Cammoun L, et al. Mapping the human connectome at multiple scales with diffusion spectrum MRI.
   *Journal of Neuroscience Methods* 2012. [DOI to add]
7. Alexander-Bloch AF, et al. On testing for spatial correspondence between maps of human brain
   structure and function. *NeuroImage* 2018. [DOI to add]
8. Zdrazil B, et al. The ChEMBL Database in 2023. *Nucleic Acids Research* 2024. [DOI to add]
9. Besnard J, et al. / PDSP Ki database, Roth BL et al. [citation to add]
10. Bymaster FP, et al. Radioreceptor binding profile of the atypical antipsychotic olanzapine.
    *Neuropsychopharmacology* 1996. [DOI to add] — the affinity source used by reference 1.
