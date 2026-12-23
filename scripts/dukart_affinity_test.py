#!/usr/bin/env python
"""Run Dukart et al.'s own affinity analysis on this project's data.

    python scripts/dukart_affinity_test.py --parcellation cammoun033 \
        --atlas data/atlas/density_scale033.csv --maps-dir data/validation_cammoun033

This matters because this project's Tier A projection is not a published method
(`docs/PRIOR_WORK.md`), so falsifying it refutes nothing. Dukart et al. 2018
([DOI](https://doi.org/10.1038/s41598-018-22444-0)) tested a different, second-order claim:
that a drug binds more tightly to the receptors whose density maps correlate most strongly
with its CBF map. That is the claim worth trying to reproduce, and it is what this runs.

Their result: pooled across risperidone, olanzapine and haloperidol, p < 0.001, and
significant separately for haloperidol and risperidone. Here the statistic is the same but the
null is a receptor permutation rather than a parametric p-value, and the sign convention is
flipped because pKi rises with tighter binding where their log Ki falls.

Writes artifacts/dukart_affinity.csv and artifacts/dukart_affinity.md. Refuses DEMO MODE.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from smilesbrain.config import load_receptors
from smilesbrain.utils import set_global_seed, write_run_manifest
from smilesbrain.validation import load_catalog, load_observed_map
from smilesbrain.validation.affinity_strength import (
    affinity_strength_test,
    association_strength_profile,
    pooled_strength_test,
    results_to_frame,
)
from smilesbrain.validation.profiles import measured_profiles

# The three compounds Dukart used, whose affinities came from one source (Bymaster et al.).
DUKART_THREE = ("risperidone", "olanzapine", "haloperidol")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default=None, type=Path)
    ap.add_argument("--maps-dir", default=None, type=Path,
                    help="directory of <drug>.csv maps; default: the catalog's own paths")
    ap.add_argument("--labels", default="data/labels.parquet", type=Path)
    ap.add_argument("--parcellation", default=None)
    ap.add_argument("--n-perm", default=10000, type=int)
    ap.add_argument("--floor-unmeasured", action="store_true",
                    help="set receptors with no measured affinity to pKi 5, as Dukart did")
    ap.add_argument("--out", default="artifacts/dukart_affinity.md", type=Path)
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()
    set_global_seed(args.seed)

    rc = load_receptors(parcellation=args.parcellation)
    atlas_path = args.atlas or Path(rc.parcellation.atlas_file)
    for needed in (atlas_path, args.labels):
        if not needed.exists():
            raise SystemExit(f"{needed} not found; refusing DEMO MODE for a scientific test.")
    atlas = pd.read_csv(atlas_path, index_col=0)
    if list(atlas.columns) != rc.atlas_keys or len(atlas) != rc.n_regions:
        raise SystemExit("atlas does not match the configured parcellation and receptor order")

    def map_path(drug: str, entry_file: str) -> Path:
        return (args.maps_dir / f"{drug.lower()}.csv") if args.maps_dir else Path(entry_file)

    catalog = [e for e in load_catalog() if map_path(e.drug, e.file).exists()]
    observed = {e.drug: load_observed_map(map_path(e.drug, e.file), rc.n_regions)
                for e in catalog}
    if not observed:
        raise SystemExit("no observed drug maps found (see docs/VALIDATION.md)")
    labels = (pd.read_parquet(args.labels) if args.labels.suffix == ".parquet"
              else pd.read_csv(args.labels, index_col=0))
    measured, _ = measured_profiles(catalog, labels, rc.atlas_keys)

    results, rows = [], []
    for drug in sorted(observed):
        if drug not in measured:
            continue
        res = affinity_strength_test(drug, observed[drug], atlas, measured[drug],
                                     floor_unmeasured=args.floor_unmeasured,
                                     n_perm=args.n_perm, seed=args.seed)
        if res is None:
            continue
        results.append(res)
        prof = association_strength_profile(observed[drug], atlas)
        best = prof.idxmax()
        rows.append({"drug": drug, "strongest_receptor": best,
                     "its_pki": measured[drug].get(best, float("nan"))})

    per_drug_inputs = {d: (observed[d], measured[d]) for d in observed if d in measured}
    pooled_all = pooled_strength_test(per_drug_inputs, atlas,
                                      floor_unmeasured=args.floor_unmeasured,
                                      n_perm=args.n_perm, seed=args.seed)
    three = {d: v for d, v in per_drug_inputs.items() if d in DUKART_THREE}
    pooled_three = pooled_strength_test(three, atlas, floor_unmeasured=args.floor_unmeasured,
                                        n_perm=args.n_perm, seed=args.seed) if three else None

    frame = results_to_frame(results + [r for r in (pooled_all, pooled_three) if r])
    if pooled_three is not None:
        frame.loc[frame.index[-1], "drug"] = "pooled (Dukart's three)"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out.with_name("dukart_affinity.csv"), index=False)

    supported = [r.drug for r in results if r.supports_prediction]
    md = ["# Dukart et al.'s affinity analysis, reproduced on this project's data", "",
          f"Parcellation `{rc.parcellation.key}` ({rc.n_regions} regions), "
          f"{args.n_perm} receptor permutations, "
          + ("unmeasured receptors floored at pKi 5 as in the original."
             if args.floor_unmeasured else "receptors with no measured affinity dropped."),
          "", "Their statistic: correlate each drug's profile of |Fisher-z| density-to-map "
          "correlations against how tightly it binds each receptor. **A positive r is the "
          "predicted direction** (pKi rises with tighter binding, where their log Ki falls). "
          "Their reported result was pooled p < 0.001 across risperidone, olanzapine and "
          "haloperidol, significant separately for haloperidol and risperidone.", "",
          "| drug | receptors | r | p (receptor permutation) | predicted direction? |",
          "|---|---:|---:|---:|---|"]
    for r in results + [x for x in (pooled_all, pooled_three) if x]:
        name = r.drug if r.drug != "pooled" else "pooled (all drugs)"
        if r is pooled_three:
            name = "pooled (Dukart's three)"
        md.append(f"| {name} | {r.n_receptors} | {r.r:+.3f} | {r.p:.4g} | "
                  f"{'yes' if r.supports_prediction else 'no'} |")
    md += ["", f"**{len(supported)} of {len(results)} drugs** show the predicted positive "
           f"relationship at p < 0.05"
           + (f" ({', '.join(supported)})." if supported else "."), "",
           "Strongest-correlating receptor per drug, and how tightly that drug actually binds "
           "it — the same question in plain terms:", "",
           "| drug | strongest receptor | its measured pKi |", "|---|---|---:|"]
    for row in rows:
        pki = row["its_pki"]
        md.append(f"| {row['drug']} | {row['strongest_receptor']} | "
                  + (f"{pki:.2f} |" if pki == pki else "not measured |"))
    report = "\n".join(md) + "\n"
    args.out.write_text(report)
    print(report)
    manifest = write_run_manifest(
        args.out, config={"parcellation": rc.parcellation.key, "n_perm": args.n_perm,
                          "floor_unmeasured": args.floor_unmeasured,
                          "atlas": str(atlas_path)},
        seed=args.seed, input_paths=[atlas_path, args.labels])
    print(f"table -> {args.out.with_name('dukart_affinity.csv')}\nmanifest -> {manifest}")


if __name__ == "__main__":
    main()
