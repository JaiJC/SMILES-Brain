# Roadmap — 2-week sprint

Goal: a working, honest end-to-end pipeline + a shareable demo, with scaffold-split
generalisation numbers you can defend in an interview.

## Done (scaffold shipped)
- Receptor config (single source of truth, canonical ordering).
- SMILES → Morgan fingerprint featurisation (RDKit, optional-dep guarded).
- Sparse-label-aware multi-task baseline (Ridge) + masked multi-task MLP (PyTorch/GPU).
- Projection: affinity vector × Hansen atlas → region effect map.
- Validation: map correlation + spin-test scaffold (with a loud warning when spins absent).
- Data fetchers: ChEMBL affinities, Hansen atlas; wide-table assembly.
- Scaffold/random splits; synthetic generators so everything runs offline.
- Tests (no heavy deps) + SLURM scripts.

## Week 1
- [ ] Run `fetch_data` on HPC login node; sanity-check label density per receptor.
- [ ] Confirm atlas filename→receptor mapping with `fetch_atlas --list`; fix `KEY_ALIASES`.
- [ ] Train baseline; record per-receptor scaffold-split R². Flag `sparse`/`complex` receptors.
- [ ] Train D-MPNN (chemprop) and compare to baseline on the same split.
- [ ] Reproduce the *measured-affinity* projection for 3–4 known drugs vs. published maps.

## Week 2
- [ ] Assemble a validation set of open drug-response maps (OpenNeuro / parcellated).
  **This is the critical-path risk — do it first, in parallel with Week 1.**
- [ ] Proper spin test via `neuromaps` spherical permutations.
- [ ] Zero-shot eval: hold out whole drug classes; predict → project → correlate with real maps.
- [x] Inverse design mode: library screen + mutation-based generator (unvalidated; see REPORT).
- [x] Web demo (type SMILES → 3D brain) + write-up (`docs/REPORT.md`). 2-min video: not done.
- [ ] Outreach: psychedelic/CNS drug-discovery teams; Hansen & Luppi labs.

## Known risks (state these openly)
- Density ≠ drug exposure ≠ agonist/antagonist direction. Correlational validation only.
- Some receptors (VAChT, GABA-A subunit, NMDA) have sparse or proxy ligand data.
- Spin test must use real spherical nulls before any p-value is reported.

## Outcome and next steps
- [x] Learned-gains test pre-registered and run: criterion NOT met (0/6 beat the null).
- [x] Receptor-profile evaluation on held-out scaffolds: supported (`docs/results/profile_eval.md`).
- [x] Data-availability probe of NeuroVault: few candidates (`docs/results/neurovault_scouting.md`).
- [ ] Pre-register and strengthen the profile claim (time split, nearest-neighbour baseline, GPU D-MPNN).
- [ ] More/better observed maps (more drugs, second lab, PET occupancy) before any new brain-map claim.
- [x] Label audit and design-screen demo committed (`docs/results/label_audit.md`, `design_screen_demo.md`).
- [ ] GPU smoke test and production D-MPNN (needs a CUDA node; compare against the kNN baseline).
- [x] Cross-drug specificity test (exact permutation, p-floor 2.5e-5): not specific, smallest p 0.089.
- [x] Ceiling confound checks (PC1, residual, rotated atlas): the ceiling is receptor-specific for 7/8 drugs.
- [x] Read the prior work's Methods: none uses affinity as a map weight (docs/PRIOR_WORK.md).
- [x] Baseline CBF as predictor and ceiling confound: neither (docs/results/covariate_baseline_cbf.md).
- [ ] Redo in a parcellation with subcortex; this is now the highest-value open experiment.
- [x] Subcortex rerun in Cammoun-033: Dukart's DAT finding replicates, the project's claim does not.
- [ ] A spatial null valid for mixed cortical-subcortical parcellations (the remaining gap).

