"""Dukart et al.'s own affinity analysis, reproduced exactly rather than reinvented.

This project's Tier A built a predicted map as an affinity-weighted sum of density maps. No
prior paper does that (`docs/PRIOR_WORK.md`), so falsifying it refutes nothing published. What
Dukart et al. 2018 ([DOI](https://doi.org/10.1038/s41598-018-22444-0)) actually tested is a
second-order claim, in their words:

> "we used the absolute Fisher's z transformed Pearson correlation coefficients obtained in
> analysis (1) for each of the 3 drugs and each receptor density map (13 values). These
> association strength profiles between receptor densities and dCBF were then correlated with
> the respective receptor affinities for each drug (pooled and separately for each compound)."

So: for one drug, correlate each receptor's density map with the drug's CBF map, take the
absolute Fisher z of those correlations (the "association strength profile"), and ask whether
that profile tracks how tightly the drug binds each receptor. No map is ever predicted and no
weight is ever applied, which is why it sidesteps the collinearity that makes fitted weights
unstable: every number is a marginal correlation.

Sign convention. Dukart used log Ki in nM, which *falls* as binding gets tighter, so they
expected a negative correlation. This module uses pKi/pChEMBL, which *rises* as binding gets
tighter (pKi = 9 - log10 Ki[nM]), so **the expected correlation here is positive**.

Null. The statistic is a correlation across receptors, not across space, so a spin test is the
wrong tool. The null permutes which receptor holds which affinity value, leaving the strength
profile untouched — the same logic as `diagnostics.receptor_permutation_null`, and it needs no
spatial model, so it is valid in any parcellation including one with subcortex.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from smilesbrain.validation.spin import map_correlation

KI_FLOOR_NM = 10000.0            # Dukart: "For receptors with no detectable drug binding
PKI_FLOOR = 9.0 - np.log10(KI_FLOOR_NM)   # (Ki > 10000 nM) the value 10000 was used" -> pKi 5


def association_strength_profile(observed: np.ndarray, atlas: pd.DataFrame) -> pd.Series:
    """Absolute Fisher-z of each receptor density map's correlation with the drug map.

    One value per atlas column, in atlas order. NaN where the correlation is undefined.
    """
    observed = np.asarray(observed, dtype=float)
    out = {}
    for receptor in atlas.columns:
        r = map_correlation(atlas[receptor].to_numpy(dtype=float), observed)
        out[receptor] = (np.nan if not np.isfinite(r)
                         else abs(np.arctanh(np.clip(r, -0.999999, 0.999999))))
    return pd.Series(out, dtype=float)


@dataclass(frozen=True)
class StrengthResult:
    drug: str
    r: float                 # correlation of |Fisher z| profile with pKi; positive = as predicted
    p: float                 # one-sided: P(permuted r >= observed r)
    n_receptors: int
    n_perm: int
    floored: int             # receptors given the pKi floor because no affinity was measured

    @property
    def supports_prediction(self) -> bool:
        return bool(np.isfinite(self.p) and self.p < 0.05 and self.r > 0)


def affinity_strength_test(
    drug: str,
    observed: np.ndarray,
    atlas: pd.DataFrame,
    affinity: dict[str, float],
    *,
    floor_unmeasured: bool = False,
    n_perm: int = 10000,
    seed: int = 0,
) -> StrengthResult | None:
    """Correlate a drug's association-strength profile with its affinity profile.

    `floor_unmeasured` mirrors Dukart's treatment of non-binders: receptors with no measured
    affinity are set to the pKi floor (5.0) instead of being dropped. Off by default, because
    our label table's gaps mean "nobody assayed it", not "the drug does not bind it".

    Returns None when fewer than three receptors are usable or either profile is constant.
    """
    strengths = association_strength_profile(observed, atlas)
    keys = list(atlas.columns)
    values = np.array([affinity.get(k, np.nan) for k in keys], dtype=float)
    floored = 0
    if floor_unmeasured:
        missing = ~np.isfinite(values)
        floored = int(missing.sum())
        values[missing] = PKI_FLOOR
    usable = np.isfinite(values) & np.isfinite(strengths.to_numpy())
    if usable.sum() < 3:
        return None
    x, y = strengths.to_numpy()[usable], values[usable]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    observed_r = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)])
    null = null[np.isfinite(null)]
    p = float((np.sum(null >= observed_r) + 1) / (null.size + 1)) if null.size else float("nan")
    return StrengthResult(drug, observed_r, p, int(usable.sum()), int(null.size), floored)


def pooled_strength_test(
    per_drug: dict[str, tuple[np.ndarray, dict[str, float]]],
    atlas: pd.DataFrame,
    *,
    floor_unmeasured: bool = False,
    n_perm: int = 10000,
    seed: int = 0,
) -> StrengthResult | None:
    """Dukart's pooled version: stack every (strength, affinity) pair across drugs.

    Permutation shuffles affinities within each drug, so the null keeps each drug's own
    strength profile and only breaks which receptor each affinity belongs to.
    """
    blocks = []
    floored = 0
    for drug, (observed, affinity) in sorted(per_drug.items()):
        strengths = association_strength_profile(observed, atlas).to_numpy()
        values = np.array([affinity.get(k, np.nan) for k in atlas.columns], dtype=float)
        if floor_unmeasured:
            missing = ~np.isfinite(values)
            floored += int(missing.sum())
            values[missing] = PKI_FLOOR
        usable = np.isfinite(values) & np.isfinite(strengths)
        if usable.sum() >= 3:
            blocks.append((strengths[usable], values[usable]))
    if not blocks:
        return None
    x = np.concatenate([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    observed_r = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        shuffled = np.concatenate([rng.permutation(b[1]) for b in blocks])
        null.append(np.corrcoef(x, shuffled)[0, 1])
    null = np.array(null)
    null = null[np.isfinite(null)]
    p = float((np.sum(null >= observed_r) + 1) / (null.size + 1)) if null.size else float("nan")
    return StrengthResult("pooled", observed_r, p, int(len(x)), int(null.size), floored)


def results_to_frame(results: list[StrengthResult]) -> pd.DataFrame:
    return pd.DataFrame([{**vars(r), "supports_prediction": r.supports_prediction}
                         for r in results])
