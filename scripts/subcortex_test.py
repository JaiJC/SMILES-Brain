#!/usr/bin/env python
"""Redo the key tests in a parcellation that includes subcortex, and isolate what it adds.

    python scripts/subcortex_test.py --atlas data/atlas/density_scale033.csv \
        --maps-dir data/validation_cammoun033

Why. Dukart et al. 2018 ([DOI](https://doi.org/10.1038/s41598-018-22444-0)), the source of
seven of the eight drug maps, worked in 41 regions **including the striatum**, and their
strongest finding (dopamine antagonists against DAT density) lives there. Everything else in
this project is Schaefer-100 cortex, and `scripts/covariate_test.py` showed their baseline-CBF
effect vanishes in cortex alone. So the open question is whether the project's negative result
is an artefact of looking in the wrong regions.

Design. Every test is run twice **in the same parcellation** (Cammoun-2012 scale 033: 68
cortical + 15 subcortical regions), once on all 83 regions and once on the 68 cortical ones.
The difference is attributable to subcortex and not to a change of atlas.

Nulls. Spin tests rotate parcels on the cortical sphere and have no meaning for subcortical
parcels, so **no spatial null is used anywhere here**. Two of the tests do not need one: the
cross-drug matching test permutes the profile-to-map assignment, and the receptor-permutation
null permutes which receptor holds which affinity value. Their p-values are valid as they
stand. The ceiling is reported as a cross-validated correlation with **no p-value**, and the
single-receptor correlations are descriptive. The report says so in each case.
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
from smilesbrain.validation import load_catalog
from smilesbrain.validation.ceiling_confound import cv_fit_r
from smilesbrain.validation.crossdrug import collapse_groups, cross_drug_matrix, matching_test
from smilesbrain.validation.diagnostics import receptor_permutation_null
from smilesbrain.validation.lodo import PREREG
from smilesbrain.validation.profiles import measured_profiles, zero_shot_profiles
from smilesbrain.validation.report import ridge_refit
from smilesbrain.validation.spin import map_correlation

CLASS_GROUPS = {"haloperidol": "antipsychotic", "risperidone": "antipsychotic",
                "olanzapine": "antipsychotic"}
DOPAMINERGIC = ("haloperidol", "olanzapine", "risperidone", "methylphenidate")
MIN_RECEPTORS = PREREG["min_receptors"]
CONC_NM = PREREG["primary_conc_nM"]


def cortical_index(info_csv: Path, scale: str = "scale033") -> np.ndarray:
    rows = pd.read_csv(info_csv)
    rows = rows[rows["scale"] == scale].reset_index(drop=True)
    return np.flatnonzero((rows["structure"] == "cortex").to_numpy())


def usable(profiles: dict, keys: list[str]) -> dict:
    out = {}
    for drug, profile in profiles.items():
        clean = {k: v for k, v in profile.items() if k in keys and np.isfinite(v)}
        if len(clean) >= MIN_RECEPTORS:
            out[drug] = clean
    return out


def plain_predictor(profiles, atlas, weight_mode):
    cache = {}

    def predict(_target, source):
        if source not in profiles:
            return None
        if source not in cache:
            cache[source] = project_affinity(profiles[source], atlas,
                                             weight_mode=weight_mode).region_scores
        return cache[source]
    return predict


def gains_predictor(profiles, train_profiles, observed, atlas, keys):
    cache = {}

    def gains_for(target):
        if target not in cache:
            train = [d for d in sorted(train_profiles)
                     if d != target and d in observed
                     and len(train_profiles[d]) >= MIN_RECEPTORS]
            if len(train) < PREREG["min_train_drugs"]:
                cache[target] = None
            else:
                designs = [design_matrix(occupancy(train_profiles[d], keys, CONC_NM), atlas)
                           for d in train]
                targets = [observed[d] for d in train]
                cache[target] = fit_gains(designs, targets, select_ridge(designs, targets))
        return cache[target]

    def predict(target, source):
        g = gains_for(target)
        if g is None or source not in profiles:
            return None
        return design_matrix(occupancy(profiles[source], keys, CONC_NM), atlas) @ g
    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="data/atlas/density_scale033.csv", type=Path)
    ap.add_argument("--maps-dir", default="data/validation_cammoun033", type=Path)
    ap.add_argument("--info", required=True, type=Path, help="Cammoun info CSV (region order)")
    ap.add_argument("--artifact", default="artifacts/affinity_baseline.joblib", type=Path)
    ap.add_argument("--labels", default="data/labels.parquet", type=Path)
    ap.add_argument("--baseline-cbf", default="data/atlas/baseline_cbf_cammoun033.csv", type=Path)
    ap.add_argument("--parcellation", default="cammoun033")
    ap.add_argument("--weight-mode", default="zscore")
    ap.add_argument("--n-perm", default=5000, type=int)
    ap.add_argument("--out", default="artifacts/subcortex_report.md", type=Path)
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()
    set_global_seed(args.seed)

    rc = load_receptors(parcellation=args.parcellation)
    for needed in (args.atlas, args.labels, args.artifact, args.info):
        if not needed.exists():
            raise SystemExit(f"{needed} not found; refusing DEMO MODE for a scientific test.")
    atlas_full = pd.read_csv(args.atlas, index_col=0)
    if list(atlas_full.columns) != rc.atlas_keys or len(atlas_full) != rc.n_regions:
        raise SystemExit("atlas does not match the configured parcellation and receptor order")
    cortex = cortical_index(args.info)
    keys = rc.atlas_keys

    catalog = [e for e in load_catalog()
               if (args.maps_dir / f"{e.drug.lower()}.csv").exists()]
    observed_full = {
        e.drug: pd.read_csv(args.maps_dir / f"{e.drug.lower()}.csv", header=None)
        .to_numpy().ravel().astype(float) for e in catalog}
    if not observed_full:
        raise SystemExit(f"no maps found in {args.maps_dir}")
    for d, v in observed_full.items():
        if v.shape != (rc.n_regions,):
            raise SystemExit(f"{d}: map has {v.shape} values, expected {rc.n_regions}")

    labels_tab = (pd.read_parquet(args.labels) if args.labels.suffix == ".parquet"
                  else pd.read_csv(args.labels, index_col=0))
    bundle = joblib.load(args.artifact)
    alpha = getattr(bundle["model"], "alpha", 1.0)
    measured = usable(measured_profiles(catalog, labels_tab, keys)[0], keys)
    zero = usable(zero_shot_profiles(catalog, labels_tab, bundle["fp"], keys,
                                     ridge_refit(alpha, keys))[0], keys)

    views = {"all 83 regions (cortex + subcortex)": np.arange(rc.n_regions),
             "68 cortical regions only": cortex}

    ceiling_rows, cross_rows, perm_rows, single_rows = [], [], [], []
    cbf = (pd.read_csv(args.baseline_cbf, header=None).to_numpy().ravel().astype(float)
           if args.baseline_cbf.exists() else None)

    for view, idx in views.items():
        atlas = atlas_full.iloc[idx].reset_index(drop=True)
        observed = {d: v[idx] for d, v in observed_full.items()}

        for drug in sorted(observed):
            ceiling_rows.append({"view": view, "drug": drug,
                                 "r_ceiling_cv": cv_fit_r(atlas.to_numpy(), observed[drug],
                                                          seed=args.seed)})
            if drug in measured:
                res = receptor_permutation_null(drug, measured[drug], observed[drug], atlas,
                                                n_perm=args.n_perm,
                                                weight_mode=args.weight_mode, seed=args.seed)
                if res is not None:
                    perm_rows.append({"view": view, "drug": drug, "r": res.r,
                                      "null_mean_abs_r": res.null_mean_abs_r, "p": res.p,
                                      "n_receptors": res.n_receptors})
            single_rows.append({
                "view": view, "drug": drug,
                "r_DAT": map_correlation(atlas["DAT"].to_numpy(), observed[drug]),
                "r_D2": map_correlation(atlas["D2"].to_numpy(), observed[drug]),
                "r_baseline_cbf": (map_correlation(cbf[idx], observed[drug])
                                   if cbf is not None else float("nan"))})

        models = {
            "A plain projection (measured)": (measured, plain_predictor(measured, atlas,
                                                                        args.weight_mode)),
            "B plain projection (zero-shot)": (zero, plain_predictor(zero, atlas,
                                                                     args.weight_mode)),
            "A occupancy x gains (measured)": (measured, gains_predictor(measured, measured,
                                                                         observed, atlas, keys)),
            "B occupancy x gains (zero-shot)": (zero, gains_predictor(zero, measured, observed,
                                                                      atlas, keys)),
        }
        for label, (profiles, predict) in models.items():
            drugs = [d for d in sorted(profiles) if d in observed]
            if len(drugs) < 3:
                continue
            matrix = cross_drug_matrix(drugs, observed, predict)
            for subset, names in (("all drugs", drugs),
                                  ("one per class", collapse_groups(drugs, CLASS_GROUPS))):
                if len(names) < 3 or (subset == "one per class" and len(names) == len(drugs)):
                    continue
                sel = [drugs.index(d) for d in names]
                r = matching_test(matrix[np.ix_(sel, sel)], names, seed=args.seed)
                cross_rows.append({"view": view, "model": label, "subset": subset,
                                   "n_drugs": r.n_drugs, "mean_diagonal": r.mean_diagonal,
                                   "mean_offdiagonal": r.mean_offdiagonal,
                                   "p_mean_diagonal": r.p_mean_diagonal,
                                   "mean_rank": r.mean_rank, "identified": r.identified,
                                   "exact": r.exact, "verdict": r.verdict})

    ceiling = pd.DataFrame(ceiling_rows)
    cross = pd.DataFrame(cross_rows)
    perm = pd.DataFrame(perm_rows)
    single = pd.DataFrame(single_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, frame in (("ceiling", ceiling), ("crossdrug", cross), ("receptor_perm", perm),
                        ("single_receptor", single)):
        frame.to_csv(args.out.with_name(f"subcortex_{name}.csv"), index=False)

    def piv(frame, value):
        return frame.pivot(index="drug", columns="view", values=value)

    def f(x, nd=3):
        return "n/a" if x != x else f"{x:+.{nd}f}"

    A, C = "all 83 regions (cortex + subcortex)", "68 cortical regions only"
    md = ["# Does including the subcortex change the result?", "",
          f"Parcellation Cammoun-2012 scale 033 ({rc.n_regions} regions: {len(cortex)} cortical, "
          f"{rc.n_regions - len(cortex)} subcortical). Every test is run twice in this same "
          "parcellation, on all regions and on the cortical ones only, so any difference is "
          "attributable to the subcortex rather than to a change of atlas.", "",
          "**No spatial null is used anywhere in this report.** Spin tests rotate parcels on the "
          "cortical sphere and are undefined for subcortical parcels. The cross-drug and "
          "receptor-permutation tests do not need one (they permute drug-to-map assignment and "
          "receptor-to-affinity assignment respectively), so their p-values stand. The ceiling "
          "and the single-receptor correlations are reported **without p-values**.", "",
          "## 1. Cross-drug specificity (exact permutation, no spatial null needed)", "",
          "| view | model | subset | drugs | mean diag | mean off-diag | p | mean rank | "
          "identified | verdict |", "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in cross_rows:
        md.append(f"| {r['view']} | {r['model']} | {r['subset']} | {r['n_drugs']} | "
                  f"{f(r['mean_diagonal'])} | {f(r['mean_offdiagonal'])} | "
                  f"{r['p_mean_diagonal']:.4g} | {r['mean_rank']:.3f} | "
                  f"{r['identified']}/{r['n_drugs']} | {r['verdict']} |")
    best = cross["p_mean_diagonal"].min() if len(cross) else float("nan")
    md += ["", f"Smallest p over all {len(cross)} rows: {best:.4g}. No multiplicity correction.",
           "", "## 2. Receptor-permutation null (no spatial null needed)", "",
           "| drug | view | receptors | true r | mean abs r of shuffles | p |",
           "|---|---|---:|---:|---:|---:|"]
    for r in perm_rows:
        md.append(f"| {r['drug']} | {r['view']} | {r['n_receptors']} | {f(r['r'])} | "
                  f"{r['null_mean_abs_r']:.3f} | {r['p']:.3f} |")
    if len(perm):
        beat = int((perm["p"] < 0.05).sum())
        md.append(f"\n{beat} of {len(perm)} drug-by-view tests beat the null at p < 0.05.")
    md += ["", "## 3. Ceiling (cross-validated r, no p-value available here)", "",
           "| drug | all 83 | cortex only | difference |", "|---|---:|---:|---:|"]
    cp = piv(ceiling, "r_ceiling_cv")
    for drug in cp.index:
        md.append(f"| {drug} | {f(cp.loc[drug, A])} | {f(cp.loc[drug, C])} | "
                  f"{f(cp.loc[drug, A] - cp.loc[drug, C])} |")
    md.append(f"\nMedian ceiling: all 83 {cp[A].median():+.3f}, cortex only {cp[C].median():+.3f}.")
    md += ["", "## 4. Dukart's own findings, as descriptive correlations", "",
           "Their headline was dopamine antagonists against DAT density, in regions including "
           "the striatum, and baseline CBF against every drug map. Correlations only: no null.",
           "", "| drug | view | r with DAT | r with D2 | r with baseline CBF |",
           "|---|---|---:|---:|---:|"]
    for r in single_rows:
        md.append(f"| {r['drug']} | {r['view']} | {f(r['r_DAT'])} | {f(r['r_D2'])} | "
                  f"{f(r['r_baseline_cbf'])} |")
    dop = single[single["drug"].isin(DOPAMINERGIC)]
    for view in (A, C):
        sel = dop[dop["view"] == view]
        if len(sel):
            md.append(f"\nDopaminergic drugs ({', '.join(sorted(sel['drug']))}), {view}: "
                      f"median r with DAT {sel['r_DAT'].median():+.3f}, "
                      f"median r with baseline CBF {sel['r_baseline_cbf'].median():+.3f}.")
    report = "\n".join(md) + "\n"
    args.out.write_text(report)
    print(report)
    manifest = write_run_manifest(
        args.out, config={"parcellation": args.parcellation, "n_perm": args.n_perm,
                          "weight_mode": args.weight_mode, "n_cortical": int(len(cortex)),
                          "spatial_null": None},
        seed=args.seed, input_paths=[args.atlas, args.labels, args.artifact, args.info])
    print(f"report -> {args.out}\nmanifest -> {manifest}")


if __name__ == "__main__":
    main()
