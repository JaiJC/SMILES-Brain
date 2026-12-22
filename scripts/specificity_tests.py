#!/usr/bin/env python
"""Two follow-up tests on the real data: cross-drug specificity, and what the ceiling is made of.

    python scripts/specificity_tests.py --spins data/atlas/spins_scale100.npy

Test 1 (cross-drug). The receptor-permutation null in `diagnostics` is conservative because the
density maps are collinear, and it tests one drug at a time. This instead asks whether each
drug's own affinity profile predicts its own map better than the other drugs' profiles do, in a
single exact permutation test over the profile-to-map assignment.

Test 2 (ceiling confounds). The "a weighted sum of densities reproduces the maps" result is the
project's main positive finding. This checks whether it is really about receptors, by comparing
the full 19-map ceiling against one principal component alone, against the ceiling with that
component removed, and against the same atlas rotated on the sphere.

Needs the real atlas, label table, trained artifact and observed maps; refuses DEMO MODE.
Writes artifacts/specificity_crossdrug.csv, artifacts/specificity_ceiling.csv and
artifacts/specificity_report.md. Exploratory: not covered by docs/PREREGISTRATION.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from smilesbrain.config import load_receptors
from smilesbrain.projection import project_affinity
from smilesbrain.projection.gains import design_matrix, fit_gains, occupancy, select_ridge
from smilesbrain.utils import set_global_seed, write_run_manifest
from smilesbrain.validation import load_catalog, load_observed_map
from smilesbrain.validation.ceiling_confound import ceiling_confounds, rows_to_frame
from smilesbrain.validation.crossdrug import collapse_groups, cross_drug_matrix, matching_test
from smilesbrain.validation.lodo import PREREG
from smilesbrain.validation.nulls import load_spins
from smilesbrain.validation.profiles import measured_profiles, zero_shot_profiles
from smilesbrain.validation.report import ridge_refit

CLASS_GROUPS = {"haloperidol": "antipsychotic", "risperidone": "antipsychotic",
                "olanzapine": "antipsychotic"}
MIN_RECEPTORS = PREREG["min_receptors"]
CONC_NM = PREREG["primary_conc_nM"]


def _usable(profiles: dict[str, dict[str, float]], keys: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for drug, profile in profiles.items():
        clean = {k: v for k, v in profile.items() if k in keys and np.isfinite(v)}
        if len(clean) >= MIN_RECEPTORS:
            out[drug] = clean
    return out


def plain_predictor(profiles, atlas, weight_mode: str):
    """The original projection: z-scored affinity weights times density. Ignores the target."""
    cache: dict[str, np.ndarray] = {}

    def predict(_target: str, source: str):
        if source not in cache:
            if source not in profiles:
                return None
            cache[source] = project_affinity(
                profiles[source], atlas, weight_mode=weight_mode).region_scores
        return cache[source]

    return predict


def gains_predictor(profiles, train_profiles, observed, atlas, keys):
    """Occupancy times receptor gains, with the gains fitted on every drug but the target."""
    gains_cache: dict[str, np.ndarray | None] = {}

    def gains_for(target: str):
        if target not in gains_cache:
            train = [d for d in sorted(train_profiles)
                     if d != target and d in observed and len(train_profiles[d]) >= MIN_RECEPTORS]
            if len(train) < PREREG["min_train_drugs"]:
                gains_cache[target] = None
            else:
                designs = [design_matrix(occupancy(train_profiles[d], keys, CONC_NM), atlas)
                           for d in train]
                targets = [observed[d] for d in train]
                gains_cache[target] = fit_gains(designs, targets, select_ridge(designs, targets))
        return gains_cache[target]

    def predict(target: str, source: str):
        gains = gains_for(target)
        if gains is None or source not in profiles:
            return None
        return design_matrix(occupancy(profiles[source], keys, CONC_NM), atlas) @ gains

    return predict


def _matrix_frame(matrix, drugs, label) -> pd.DataFrame:
    frame = pd.DataFrame(matrix, index=list(drugs), columns=list(drugs))
    return frame.reset_index(names="observed_drug").assign(model=label)


def _result_row(res, label, subset) -> dict:
    return {"model": label, "subset": subset, "n_drugs": res.n_drugs,
            "drugs": ";".join(res.drugs), "mean_diagonal": res.mean_diagonal,
            "mean_offdiagonal": res.mean_offdiagonal, "p_mean_diagonal": res.p_mean_diagonal,
            "mean_rank": res.mean_rank, "p_mean_rank": res.p_mean_rank,
            "identified": res.identified, "identified_expected": res.identified_expected,
            "n_perm": res.n_perm, "exact": res.exact, "verdict": res.verdict}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="artifacts/affinity_baseline.joblib", type=Path)
    ap.add_argument("--atlas", default=None, type=Path)
    ap.add_argument("--labels", default="data/labels.parquet", type=Path)
    ap.add_argument("--spins", default=None, type=Path)
    ap.add_argument("--parcellation", default=None)
    ap.add_argument("--n-spins", default=200, type=int)
    ap.add_argument("--weight-mode", default="zscore", choices=["raw", "zscore", "softmax"])
    ap.add_argument("--out", default="artifacts/specificity_report.md", type=Path)
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()
    set_global_seed(args.seed)

    rc = load_receptors(parcellation=args.parcellation)
    atlas_path = args.atlas or Path(rc.parcellation.atlas_file)
    for needed in (args.artifact, atlas_path, args.labels):
        if not needed.exists():
            raise SystemExit(f"{needed} not found; refusing DEMO MODE for a scientific test.")
    atlas = pd.read_csv(atlas_path, index_col=0)
    if list(atlas.columns) != rc.atlas_keys or len(atlas) != rc.n_regions:
        raise SystemExit("atlas does not match the configured parcellation and receptor order")
    keys = rc.atlas_keys

    catalog = [e for e in load_catalog() if Path(e.file).exists()]
    observed = {e.drug: load_observed_map(e.file, rc.n_regions) for e in catalog}
    if not observed:
        raise SystemExit("no observed drug maps found (see docs/VALIDATION.md)")
    perms = load_spins(args.spins, rc.n_regions) if args.spins and args.spins.exists() else None

    labels = (pd.read_parquet(args.labels) if args.labels.suffix == ".parquet"
              else pd.read_csv(args.labels, index_col=0))
    bundle = joblib.load(args.artifact)
    alpha = getattr(bundle["model"], "alpha", 1.0)

    measured_raw, _ = measured_profiles(catalog, labels, keys)
    measured = _usable(measured_raw, keys)
    zero_raw, zs_diag = zero_shot_profiles(catalog, labels, bundle["fp"], keys,
                                           ridge_refit(alpha, keys))
    zero = _usable(zero_raw, keys)

    models = {
        "A plain projection (measured affinity)":
            (measured, plain_predictor(measured, atlas, args.weight_mode)),
        "B plain projection (zero-shot)":
            (zero, plain_predictor(zero, atlas, args.weight_mode)),
        "A occupancy x learned gains (measured)":
            (measured, gains_predictor(measured, measured, observed, atlas, keys)),
        "B occupancy x learned gains (zero-shot)":
            (zero, gains_predictor(zero, measured, observed, atlas, keys)),
    }

    results, matrices = [], []
    for label, (profiles, predict) in models.items():
        drugs = [d for d in sorted(profiles) if d in observed]
        if len(drugs) < 3:
            continue
        matrix = cross_drug_matrix(drugs, observed, predict)
        matrices.append(_matrix_frame(matrix, drugs, label))
        results.append(_result_row(matching_test(matrix, drugs, seed=args.seed), label,
                                   "all drugs"))
        reduced = collapse_groups(drugs, CLASS_GROUPS)
        if 3 <= len(reduced) < len(drugs):
            idx = [drugs.index(d) for d in reduced]
            results.append(_result_row(
                matching_test(matrix[np.ix_(idx, idx)], reduced, seed=args.seed),
                label, "one drug per class"))

    cross = pd.DataFrame(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cross.to_csv(args.out.with_name("specificity_crossdrug.csv"), index=False)
    pd.concat(matrices, ignore_index=True).to_csv(
        args.out.with_name("specificity_crossdrug_matrices.csv"), index=False)

    ceiling = rows_to_frame(ceiling_confounds(observed, atlas, perm_indices=perms,
                                              n_spins=args.n_spins, seed=args.seed))
    ceiling.to_csv(args.out.with_name("specificity_ceiling.csv"), index=False)

    def fmt(x, nd=3):
        return "n/a" if x != x else f"{x:+.{nd}f}"

    md = ["# Cross-drug specificity and what the ceiling is made of", "",
          "Exploratory follow-ups, **not** covered by `docs/PREREGISTRATION.md`. "
          f"Parcellation `{rc.parcellation.key}`, {rc.n_regions} regions; "
          + (f"{perms.shape[1]} spin rotations available, {args.n_spins} used for the rotated "
             "atlas." if perms is not None
             else "**no spin permutations supplied, so the rotated-atlas test is not reported.**"),
          "", "## Test 1: does a drug's own profile predict its own map best?", "",
          "Each row of the matrix is one observed map, each column one drug's affinity profile. "
          "The p-values come from permuting the profile-to-map assignment; with 8 or fewer drugs "
          "every assignment is enumerated, so they are exact. `mean rank` is 0.5 at chance and "
          "1.0 if every drug's own profile is its best match. `identified` counts drugs picked "
          "correctly out of the line-up; 1 is expected by chance whatever the number of drugs.",
          "", "| model | subset | drugs | mean diag r | mean off-diag r | p (diag) | mean rank | "
          "p (rank) | identified | exact | verdict |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in results:
        md.append(f"| {r['model']} | {r['subset']} | {r['n_drugs']} | {fmt(r['mean_diagonal'])} | "
                  f"{fmt(r['mean_offdiagonal'])} | {r['p_mean_diagonal']:.4g} | "
                  f"{r['mean_rank']:.3f} | {r['p_mean_rank']:.4g} | "
                  f"{r['identified']}/{r['n_drugs']} | {'yes' if r['exact'] else 'no'} | "
                  f"{r['verdict']} |")
    best = min((r["p_mean_diagonal"] for r in results if r["p_mean_diagonal"] == r["p_mean_diagonal"]),
               default=float("nan"))
    md += ["", f"Smallest p across all {len(results)} rows: {best:.4g} "
           f"(floor for 8 drugs is {1/40320:.2g}, for 6 drugs {1/720:.3g}). No multiplicity "
           "correction is applied; with several models tested, read the smallest p accordingly.",
           "", "## Test 2: is the ceiling about receptors, one gradient, or smoothness?", "",
           "`r full` is the published ceiling (all 19 density maps, ridge, scored on held-out "
           "regions). `r PC1` uses only the atlas's first principal component. `r residual` "
           "removes PC1 from both the atlas and the map. `r spun` rotates the whole atlas on the "
           "sphere, which keeps every map's smoothness and all between-receptor correlations and "
           "breaks only the anatomy; `p spun` is the share of rotations that do at least as well.",
           "", "| drug | r full | r PC1 | PC1 share | r PC1-3 | r residual | r spun (mean) | "
           "r spun (95th) | p spun |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, row in ceiling.iterrows():
        md.append(f"| {row['drug']} | {fmt(row['r_full'])} | {fmt(row['r_pc1'])} | "
                  f"{row['pc1_share']:.2f} | {fmt(row['r_pc3'])} | {fmt(row['r_residual'])} | "
                  f"{fmt(row['r_spun_mean'])} | {fmt(row['r_spun_p95'])} | "
                  + (f"{row['p_spun']:.3f} |" if row['p_spun'] == row['p_spun'] else "n/a |"))
    n_spun_sig = int((ceiling["p_spun"] < 0.05).sum())
    md += ["", f"Medians: full {ceiling['r_full'].median():+.3f}, PC1 only "
           f"{ceiling['r_pc1'].median():+.3f}, residual {ceiling['r_residual'].median():+.3f}, "
           f"rotated atlas {ceiling['r_spun_mean'].median():+.3f}. "
           f"{n_spun_sig} of {len(ceiling)} drugs beat the rotated atlas at p < 0.05.", "",
           "## Zero-shot held-out diagnostics", "",
           *[f"- {d}: {v['n_train']} training molecules, removed {v['n_removed_molecule']} same "
             f"molecule and {v['n_removed_scaffold']} same scaffold; nearest remaining Tanimoto "
             f"{v['max_tanimoto']:.2f}" for d, v in sorted(zs_diag.items()) if d in zero], ""]

    report = "\n".join(md) + "\n"
    args.out.write_text(report)
    print(report)
    manifest = write_run_manifest(
        args.out,
        config={"weight_mode": args.weight_mode, "conc_nM": CONC_NM, "n_spins": args.n_spins,
                "alpha": alpha, "spins": None if perms is None else str(args.spins)},
        seed=args.seed,
        input_paths=[args.artifact, atlas_path, args.labels] + [e.file for e in catalog])
    print(f"report -> {args.out}\nmanifest -> {manifest}")


if __name__ == "__main__":
    main()
