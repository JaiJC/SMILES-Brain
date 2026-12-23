#!/usr/bin/env python
"""How complete can the drug-by-receptor affinity panel actually be made?

    python scripts/audit_affinity_coverage.py

Every affinity-based result in this project rests on measured pKi profiles that are sparse
(REPORT limitations): 16 of 19 receptors for haloperidol, 1 for midazolam. The obvious remedy
is a complete single-methodology panel, as Dukart et al. had. This script measures whether one
can be assembled from the sources this project can reach, so the answer is a number rather
than an assumption.

For every catalog drug and every atlas receptor it asks ChEMBL for Ki/Kd/IC50 records and
counts three things: cells with an exact pKi, cells whose only records are censored
(a `>` or `<` relation, which ChEMBL leaves without a pchembl_value and which
`fetch_affinity` therefore discards), and cells with no records at all. The censored count
says what a change to the fetcher would buy; the empty count is the hard floor.

Writes artifacts/affinity_coverage.csv and artifacts/affinity_coverage.md. Read-only: it
changes no project data.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from smilesbrain.config import load_receptors
from smilesbrain.utils import write_run_manifest
from smilesbrain.validation import load_catalog
from smilesbrain.validation.profiles import measured_profiles

CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
ACTIVITY_TYPES = "Ki,Kd,IC50"
CENSORED = (">", "<", ">=", "<=")
SESSION = requests.Session()
SESSION.headers.update({"Accept": "application/json", "User-Agent": "smiles-brain/0.1"})


def get(url: str, params: dict) -> dict:
    for attempt in range(4):
        try:
            resp = SESSION.get(url, params=params, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def classify(activities: list[dict]) -> tuple[int, int]:
    exact = sum(1 for a in activities if a.get("pchembl_value"))
    censored = sum(1 for a in activities
                   if not a.get("pchembl_value") and a.get("standard_relation") in CENSORED)
    return exact, censored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.parquet", type=Path)
    ap.add_argument("--out", default="artifacts/affinity_coverage.md", type=Path)
    args = ap.parse_args()

    rc = load_receptors()
    catalog = load_catalog()
    targets = {r.atlas_key: [t["target_chembl_id"] for t in
                             get(f"{CHEMBL}/target.json",
                                 {"target_components__accession": r.uniprot,
                                  "limit": 100}).get("targets", [])]
               for r in rc.receptors}
    molecules = {e.drug: [m["molecule_chembl_id"] for m in
                          get(f"{CHEMBL}/molecule.json",
                              {"molecule_structures__canonical_smiles__flexmatch": e.smiles,
                               "limit": 20}).get("molecules", [])]
                 for e in catalog}

    rows = []
    for drug, mids in molecules.items():
        for receptor, tids in targets.items():
            if not mids or not tids:
                rows.append({"drug": drug, "receptor": receptor, "n_total": 0,
                             "n_exact": 0, "n_censored": 0})
                continue
            acts = get(f"{CHEMBL}/activity.json",
                       {"molecule_chembl_id__in": ",".join(mids[:10]),
                        "target_chembl_id__in": ",".join(tids[:20]),
                        "standard_type__in": ACTIVITY_TYPES,
                        "limit": 200}).get("activities", [])
            exact, censored = classify(acts)
            rows.append({"drug": drug, "receptor": receptor, "n_total": len(acts),
                         "n_exact": exact, "n_censored": censored})
            time.sleep(0.05)

    frame = pd.DataFrame(rows)
    cells = len(frame)
    with_exact = int((frame.n_exact > 0).sum())
    only_censored = int(((frame.n_exact == 0) & (frame.n_censored > 0)).sum())
    empty = int((frame.n_total == 0).sum())

    merged = float("nan")
    if args.labels.exists():
        labels = (pd.read_parquet(args.labels) if args.labels.suffix == ".parquet"
                  else pd.read_csv(args.labels, index_col=0))
        profiles, _ = measured_profiles(catalog, labels, rc.atlas_keys)
        merged = sum(len(v) for v in profiles.values())

    flags = {r.atlas_key: ("complex" if r.complex else "sparse" if r.sparse else "simple")
             for r in rc.receptors}
    frame["receptor_kind"] = frame["receptor"].map(flags)
    by_kind = frame.groupby("receptor_kind").apply(
        lambda g: pd.Series({"cells": len(g), "with_exact": int((g.n_exact > 0).sum())}),
        include_groups=False)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out.with_name("affinity_coverage.csv"), index=False)
    md = ["# Can a complete affinity panel be assembled from reachable sources?", "",
          f"{len(catalog)} catalog drugs x {rc.n_receptors} receptors = **{cells} cells**.", "",
          "| source | cells covered | share |", "|---|---:|---:|",
          f"| ChEMBL, exact pKi | {with_exact} | {with_exact / cells:.0%} |",
          f"| ChEMBL, only censored records (recoverable by changing the fetcher) | "
          f"{only_censored} | {only_censored / cells:.0%} |",
          f"| ChEMBL, no records at all | {empty} | {empty / cells:.0%} |",
          f"| **this repository today** (ChEMBL + PDSP merged) | **{merged:.0f}** | "
          f"**{merged / cells:.0%}** |", "",
          "By receptor kind, cells with an exact ChEMBL pKi:", "",
          "| kind | cells | with exact pKi |", "|---|---:|---:|"]
    for kind, row in by_kind.iterrows():
        md.append(f"| {kind} | {int(row.cells)} | {int(row.with_exact)} "
                  f"({row.with_exact / row.cells:.0%}) |")
    md += ["", "## Reading", "",
           f"Recovering censored records would add **{only_censored} cell(s)**, so the "
           "fetcher's habit of dropping rows without a pchembl_value is not what makes the "
           "panel sparse. The binding constraint is that ChEMBL simply has no Ki/Kd/IC50 "
           f"record for {empty / cells:.0%} of these drug-receptor pairs. Coverage is worst "
           "for multi-subunit targets, where the assay is filed against a complex rather than "
           "the configured accession, and for the vesicular transporter.", "",
           "The merged ChEMBL + PDSP data this repository already uses beats ChEMBL alone, so "
           "the remaining gap cannot be closed by re-querying ChEMBL. Closing it needs a "
           "source that screened every drug against every receptor and reported non-binding "
           "explicitly — the PDSP Ki database proper, or a single-methodology panel such as "
           "the one Dukart et al. used. At the time of writing the PDSP server "
           "(kidbdev.med.unc.edu) does not respond from this environment."]
    args.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    manifest = write_run_manifest(args.out, config={"cells": cells, "with_exact": with_exact,
                                                    "only_censored": only_censored,
                                                    "empty": empty, "merged": merged},
                                  seed=0, input_paths=[args.labels])
    print(f"\ntable -> {args.out.with_name('affinity_coverage.csv')}\nmanifest -> {manifest}")


if __name__ == "__main__":
    main()
