#!/usr/bin/env python
"""Test whether a region-wise covariate explains the drug maps and confounds the ceiling.

    python scripts/covariate_test.py \
        --covariate <Mean_CBF_forActivity.nii> --name "baseline CBF" \
        --spins data/atlas/spins_scale100.npy

Motivated by Dukart et al. 2018 ([DOI](https://doi.org/10.1038/s41598-018-22444-0)), who
modelled drug-induced CBF with receptor density *and* baseline ("underlying activity") CBF, and
found the latter significant for nearly every drug after controlling for receptor density. This
project never modelled it. The script asks (1) does the covariate predict these drug maps in
Schaefer-100 cortex, and (2) does the receptor ceiling survive partialling it out, including
the rotated-atlas anatomy check.

`--covariate` takes a NIfTI (parcellated here, cached beside the atlas) or a one-value-per-
region CSV. Needs the real atlas and observed maps; refuses DEMO MODE. Writes
artifacts/covariate_<slug>.csv and artifacts/covariate_<slug>.md.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from smilesbrain.config import load_receptors
from smilesbrain.utils import set_global_seed, write_run_manifest
from smilesbrain.validation import load_catalog, load_observed_map
from smilesbrain.validation.covariate import covariate_analysis, rows_to_frame
from smilesbrain.validation.nulls import load_spins


def load_covariate(path: Path, n_regions: int, cache: Path | None, data_dir: str | None,
                   zero_as_missing: bool) -> np.ndarray:
    """A one-value-per-region vector from a CSV, or by parcellating a NIfTI."""
    if path.suffix.lower() == ".csv":
        return load_observed_map(path, n_regions)
    from smilesbrain.data.parcellate import fetch_schaefer_labels_img, parcellate_nifti

    labels = fetch_schaefer_labels_img(n_regions, data_dir=data_dir)
    values = parcellate_nifti(path, labels, n_regions, zero_as_missing=zero_as_missing)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.Series(values).to_csv(cache, index=False, header=False)
        print(f"parcellated covariate -> {cache}")
    return values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--covariate", required=True, type=Path, help="NIfTI or per-region CSV")
    ap.add_argument("--name", default="covariate", help="label used in the report")
    ap.add_argument("--atlas", default=None, type=Path)
    ap.add_argument("--spins", default=None, type=Path)
    ap.add_argument("--parcellation", default=None)
    ap.add_argument("--n-spins", default=200, type=int)
    ap.add_argument("--zero-as-missing", action="store_true",
                    help="treat exact-0 voxels as outside the analysis mask")
    ap.add_argument("--data-dir", default=None, help="nilearn cache dir")
    ap.add_argument("--out-dir", default=Path("artifacts"), type=Path)
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()
    set_global_seed(args.seed)

    rc = load_receptors(parcellation=args.parcellation)
    atlas_path = args.atlas or Path(rc.parcellation.atlas_file)
    if not atlas_path.exists():
        raise SystemExit(f"{atlas_path} not found; refusing DEMO MODE for a scientific test.")
    if not args.covariate.exists():
        raise SystemExit(f"{args.covariate} not found")
    atlas = pd.read_csv(atlas_path, index_col=0)
    if list(atlas.columns) != rc.atlas_keys or len(atlas) != rc.n_regions:
        raise SystemExit("atlas does not match the configured parcellation and receptor order")

    catalog = [e for e in load_catalog() if Path(e.file).exists()]
    observed = {e.drug: load_observed_map(e.file, rc.n_regions) for e in catalog}
    if not observed:
        raise SystemExit("no observed drug maps found (see docs/VALIDATION.md)")
    perms = load_spins(args.spins, rc.n_regions) if args.spins and args.spins.exists() else None

    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_") or "covariate"
    cache = atlas_path.with_name(f"{slug}_{rc.parcellation.key}.csv")
    values = load_covariate(args.covariate, rc.n_regions, cache, args.data_dir,
                            args.zero_as_missing)
    missing = int(np.isnan(values).sum())
    rows = covariate_analysis(observed, atlas, values, perm_indices=perms,
                              n_spins=args.n_spins, seed=args.seed)
    frame = rows_to_frame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / f"covariate_{slug}.csv", index=False)

    def f(x, nd=3):
        return "n/a" if x != x else f"{x:+.{nd}f}"

    n_sig = int((frame["p_covariate"] < 0.05).sum())
    n_spun_sig = int((frame["p_spun_partialled"] < 0.05).sum())
    md = [f"# Does {args.name} explain the drug maps, or the ceiling?", "",
          f"Covariate: `{args.covariate}` ({missing} of {rc.n_regions} regions without data), "
          f"parcellation `{rc.parcellation.key}`. "
          + (f"{args.n_spins} rotations used, drawn from {perms.shape[1]} spins."
             if perms is not None
             else "**No spin permutations supplied: p-values are naive and are not spin tests.**"),
          "", "`r cov` is the plain correlation of the covariate with each drug map. `r basis` "
          "is the ceiling (19 density maps, cross-validated across regions). `r basis+cov` adds "
          "the covariate as a 20th regressor. `r basis partialled` removes the covariate from "
          "both the atlas and the map, and `p spun` repeats the rotated-atlas test on that "
          "partialled problem. `basis gain` is `r basis+cov` minus `r cov (CV)`; where the "
          "covariate's own cross-validated fit is negative, that difference overstates the "
          "gain, so read the two columns it comes from rather than the gain alone.", "",
          "| drug | r cov | p cov | r cov (CV) | r basis | r basis+cov | basis gain | "
          "r basis partialled | ceiling lost | r spun partialled | p spun |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in frame.iterrows():
        md.append(
            f"| {r['drug']} | {f(r['r_covariate'])} | {r['p_covariate']:.3f} | "
            f"{f(r['r_covariate_cv'])} | {f(r['r_basis'])} | {f(r['r_basis_plus_covariate'])} | "
            f"{f(r['basis_gain_over_covariate'])} | {f(r['r_basis_partialled'])} | "
            f"{f(r['ceiling_lost_to_covariate'])} | {f(r['r_spun_partialled'])} | "
            + (f"{r['p_spun_partialled']:.3f} |" if r['p_spun_partialled'] == r['p_spun_partialled']
               else "n/a |"))
    md += ["", f"**{n_sig} of {len(frame)} drugs** are predicted by {args.name} alone at "
           f"p < 0.05 ({'spin-tested' if perms is not None else 'naive null'}); median "
           f"|r| {frame['r_covariate'].abs().median():.3f}.",
           f"Median ceiling {frame['r_basis'].median():+.3f}, median after partialling "
           f"{frame['r_basis_partialled'].median():+.3f} "
           f"(median lost {frame['ceiling_lost_to_covariate'].median():+.3f}). "
           f"**{n_spun_sig} of {len(frame)} drugs** still beat a rotated atlas after "
           f"{args.name} is partialled out.", ""]
    report = "\n".join(md) + "\n"
    (args.out_dir / f"covariate_{slug}.md").write_text(report)
    print(report)
    manifest = write_run_manifest(
        args.out_dir / f"covariate_{slug}.md",
        config={"covariate": str(args.covariate), "name": args.name, "n_spins": args.n_spins,
                "zero_as_missing": args.zero_as_missing,
                "spins": None if perms is None else str(args.spins)},
        seed=args.seed, input_paths=[args.covariate, atlas_path] + [e.file for e in catalog])
    print(f"table -> {args.out_dir / f'covariate_{slug}.csv'}\nmanifest -> {manifest}")


if __name__ == "__main__":
    main()
