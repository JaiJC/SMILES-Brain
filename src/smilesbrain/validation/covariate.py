"""Is the receptor ceiling explained by baseline cerebral blood flow?

Dukart et al. 2018 ([DOI](https://doi.org/10.1038/s41598-018-22444-0)) modelled drug-induced
CBF change with two predictors, not one: receptor density *and* "underlying activity", the mean
resting CBF map from a separate non-drug cohort. Baseline CBF stayed a significant predictor of
nearly every drug map after controlling for receptor density. This project never modelled it,
which leaves two open questions:

1. **Partial replication.** Does baseline CBF predict these drug maps in *this* space
   (Schaefer-100 cortex, not their 41 Brodmann-and-subcortical regions)?
2. **Confound.** The ceiling result says some weighting of the 19 density maps reproduces each
   drug map. If baseline CBF drives both the drug maps and parts of the atlas, that ceiling
   could be mediated rather than receptor-specific.

`covariate_analysis` answers both by nesting the fits: the covariate alone, the receptor basis
alone, the two together, and the basis after the covariate is partialled out of both the basis
and the target. It also repeats section 3.3's rotated-atlas test on the partialled problem, so
the anatomy check is redone with the confound removed rather than assumed away.

Nothing here is specific to CBF: `covariate` is any region-wise map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from smilesbrain.validation.ceiling_confound import cv_fit_r, residualize, spin_atlas
from smilesbrain.validation.spin import map_correlation, spin_test


@dataclass(frozen=True)
class CovariateRow:
    drug: str
    r_covariate: float          # plain correlation of the covariate with the map
    p_covariate: float          # spin-tested when permutations are supplied
    spin: bool
    r_covariate_cv: float       # cross-validated fit, covariate alone
    r_basis: float              # cross-validated fit, the 19 density maps (the ceiling)
    r_basis_plus_covariate: float
    r_basis_partialled: float   # basis fit to the target, covariate removed from both
    r_spun_partialled: float    # same, with the atlas rotated; mean over rotations
    p_spun_partialled: float
    n_spins: int

    @property
    def basis_gain_over_covariate(self) -> float:
        """How much the receptor basis adds on top of the covariate alone."""
        return self.r_basis_plus_covariate - self.r_covariate_cv

    @property
    def ceiling_lost_to_covariate(self) -> float:
        """How much of the ceiling disappears when the covariate is partialled out."""
        return self.r_basis - self.r_basis_partialled


def covariate_analysis(
    observed: dict[str, np.ndarray],
    atlas: pd.DataFrame,
    covariate: np.ndarray,
    *,
    perm_indices: np.ndarray | None = None,
    n_spins: int = 200,
    n_folds: int = 5,
    seed: int = 0,
) -> list[CovariateRow]:
    """Nested fits of covariate and receptor basis against each observed map."""
    covariate = np.asarray(covariate, dtype=float)
    if covariate.shape != (len(atlas),):
        raise ValueError(f"covariate must have shape ({len(atlas)},), got {covariate.shape}")
    x = atlas.to_numpy(dtype=float)
    x_partialled = residualize(x, covariate)

    spins: list[np.ndarray] = []
    if perm_indices is not None:
        take = min(n_spins, perm_indices.shape[1])
        spins = [spin_atlas(atlas, perm_indices[:, i]) for i in range(take)]

    rows = []
    for drug in sorted(observed):
        target = np.asarray(observed[drug], dtype=float)
        stat = spin_test(covariate, target, perm_indices=perm_indices)
        target_partialled = residualize(target, covariate)
        r_partialled = cv_fit_r(x_partialled, target_partialled, n_folds=n_folds, seed=seed)

        if spins:
            null = np.array([
                cv_fit_r(residualize(b, covariate), target_partialled, n_folds=n_folds, seed=seed)
                for b in spins
            ])
            null = null[np.isfinite(null)]
            p_spun = (float((np.sum(null >= r_partialled) + 1) / (null.size + 1))
                      if null.size and np.isfinite(r_partialled) else float("nan"))
            spun_mean = float(null.mean()) if null.size else float("nan")
        else:
            null, p_spun, spun_mean = np.array([]), float("nan"), float("nan")

        rows.append(CovariateRow(
            drug=drug,
            r_covariate=float(map_correlation(covariate, target)),
            p_covariate=float(stat["p"]),
            spin=bool(stat["spin"]),
            r_covariate_cv=cv_fit_r(covariate, target, n_folds=n_folds, seed=seed),
            r_basis=cv_fit_r(x, target, n_folds=n_folds, seed=seed),
            r_basis_plus_covariate=cv_fit_r(np.column_stack([x, covariate]), target,
                                            n_folds=n_folds, seed=seed),
            r_basis_partialled=r_partialled,
            r_spun_partialled=spun_mean,
            p_spun_partialled=p_spun,
            n_spins=int(null.size),
        ))
    return rows


def rows_to_frame(rows: list[CovariateRow]) -> pd.DataFrame:
    return pd.DataFrame([
        {**vars(r), "basis_gain_over_covariate": r.basis_gain_over_covariate,
         "ceiling_lost_to_covariate": r.ceiling_lost_to_covariate}
        for r in rows
    ])
