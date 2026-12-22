"""Is the receptor-density "ceiling" about receptors, or about one smooth spatial gradient?

`diagnostics.architecture_ceiling` shows that some weighting of the 19 density maps reproduces
each drug's CBF map well (cross-validated r ~ 0.67). That is the result the whole project leans
on: it says the basis is expressive enough and only the weights are wrong. But two mundane
explanations would produce the same number without any receptor-specific information:

1. **One dominant gradient.** The density maps are collinear, and their first principal
   component alone may carry most of the fit. Brain maps of almost anything load on a single
   sensorimotor-association-like axis, so "19 receptor maps explain a drug map" could be "one
   smooth gradient explains a drug map", which is not a statement about receptors.
2. **Smoothness and flexibility.** Nineteen spatially smooth regressors can fit many smooth
   100-region targets regardless of what they measure. The test for this is a basis with the
   same smoothness and the same between-column correlations but the wrong anatomy: rotate the
   whole atlas on the sphere with a spin permutation. Every column moves together, so the
   basis keeps its internal structure and loses only its alignment with the brain.

`component_variance`, `pc_only_ceiling`, `residual_ceiling` and `spun_ceiling` address these.
Read them together: if the PC1-only ceiling is close to the full ceiling, or the spun ceiling is
close to the real one, the ceiling is not evidence that receptor anatomy matters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ALPHAS = np.logspace(-2, 3, 30)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 1e-12 else float("nan")


def cv_fit_r(basis: np.ndarray, target: np.ndarray, *, n_folds: int = 5, seed: int = 0) -> float:
    """Cross-validated correlation from ridge-fitting `basis` to `target` across regions.

    The same recipe as `diagnostics.architecture_ceiling`: ridge with the penalty chosen by
    inner cross-validation on the training regions, scored on held-out regions.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    basis = np.asarray(basis, dtype=float)
    if basis.ndim == 1:
        basis = basis[:, None]
    target = np.asarray(target, dtype=float)
    ok = np.isfinite(target) & np.isfinite(basis).all(axis=1)
    if ok.sum() < n_folds + 2:
        return float("nan")
    x, y = basis[ok], target[ok]
    pred = np.full(y.shape, np.nan)
    for train, test in KFold(n_folds, shuffle=True, random_state=seed).split(x):
        pred[test] = RidgeCV(alphas=ALPHAS).fit(x[train], y[train]).predict(x[test])
    return _corr(pred, y)


def principal_components(atlas: pd.DataFrame, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """First `k` principal components of the column-standardised atlas, and the variance each
    one explains. Components are (n_regions, k)."""
    x = atlas.to_numpy(dtype=float)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    variance = s**2 / (s**2).sum()
    k = min(k, u.shape[1])
    return u[:, :k] * s[:k], variance[:k]


def residualize(values: np.ndarray, component: np.ndarray) -> np.ndarray:
    """Remove the least-squares projection of `component` from each column of `values`."""
    values = np.asarray(values, dtype=float)
    one_d = values.ndim == 1
    v = values[:, None] if one_d else values
    c = np.asarray(component, dtype=float)
    c = c[:, None] if c.ndim == 1 else c
    design = np.column_stack([np.ones(len(c)), c])
    coef, *_ = np.linalg.lstsq(design, np.nan_to_num(v), rcond=None)
    out = v - design @ coef
    out[~np.isfinite(v)] = np.nan
    return out[:, 0] if one_d else out


def spin_atlas(atlas: pd.DataFrame, perm: np.ndarray) -> np.ndarray:
    """Rotate the whole atlas by one spin permutation: every column moves together.

    Keeps each map's spatial autocorrelation and all between-receptor correlations, and breaks
    only the correspondence between the basis and the brain.
    """
    return atlas.to_numpy(dtype=float)[np.asarray(perm, dtype=int)]


@dataclass(frozen=True)
class ConfoundRow:
    drug: str
    r_full: float            # all 19 density maps (the published ceiling)
    r_pc1: float             # first principal component alone
    r_pc3: float             # first three principal components
    r_residual: float        # all 19, with PC1 removed from basis and target
    r_spun_mean: float       # all 19, atlas rotated on the sphere; mean over rotations
    r_spun_p95: float        # 95th percentile of the rotated-atlas ceilings
    p_spun: float            # P(rotated ceiling >= real ceiling)
    n_spins: int

    @property
    def pc1_share(self) -> float:
        """How much of the full ceiling one gradient already delivers."""
        return float(self.r_pc1 / self.r_full) if self.r_full else float("nan")


def ceiling_confounds(
    observed: dict[str, np.ndarray],
    atlas: pd.DataFrame,
    *,
    perm_indices: np.ndarray | None = None,
    n_spins: int = 200,
    n_folds: int = 5,
    seed: int = 0,
) -> list[ConfoundRow]:
    """Run every confound check for each observed map. Needs spin permutations for the spun
    ceiling; without them `r_spun_*` and `p_spun` are NaN and must not be reported as a test."""
    components, _ = principal_components(atlas, k=3)
    pc1 = components[:, 0]
    atlas_residual = residualize(atlas.to_numpy(dtype=float), pc1)

    spins: list[np.ndarray] = []
    if perm_indices is not None:
        take = min(n_spins, perm_indices.shape[1])
        spins = [spin_atlas(atlas, perm_indices[:, i]) for i in range(take)]

    rows = []
    for drug in sorted(observed):
        target = np.asarray(observed[drug], dtype=float)
        r_full = cv_fit_r(atlas.to_numpy(dtype=float), target, n_folds=n_folds, seed=seed)
        r_pc1 = cv_fit_r(pc1, target, n_folds=n_folds, seed=seed)
        r_pc3 = cv_fit_r(components, target, n_folds=n_folds, seed=seed)
        r_res = cv_fit_r(atlas_residual, residualize(target, pc1), n_folds=n_folds, seed=seed)
        if spins:
            null = np.array([cv_fit_r(b, target, n_folds=n_folds, seed=seed) for b in spins])
            null = null[np.isfinite(null)]
            p = float((np.sum(null >= r_full) + 1) / (null.size + 1)) if null.size else float("nan")
            spun_mean = float(null.mean()) if null.size else float("nan")
            spun_p95 = float(np.percentile(null, 95)) if null.size else float("nan")
        else:
            null, p, spun_mean, spun_p95 = np.array([]), float("nan"), float("nan"), float("nan")
        rows.append(ConfoundRow(drug, r_full, r_pc1, r_pc3, r_res, spun_mean, spun_p95, p,
                                int(null.size)))
    return rows


def rows_to_frame(rows: list[ConfoundRow]) -> pd.DataFrame:
    return pd.DataFrame([{**vars(r), "pc1_share": r.pc1_share} for r in rows])
