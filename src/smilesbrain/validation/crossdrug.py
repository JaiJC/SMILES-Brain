"""Cross-drug specificity: does a drug's own affinity profile predict its own map best?

The receptor-permutation null in `diagnostics` asks whether the true receptor-to-affinity
assignment beats its own shuffles. It is conservative by construction: the 19 density maps are
collinear (mean |r| ~ 0.34), so a shuffled assignment still produces a map built from nearly the
same basis, and the null sits close to the observed value. It also tests one drug at a time, so
with six drugs there is almost no power.

This module asks a sharper and better-powered question. Build the full matrix

    M[i, j] = corr(observed map of drug i, map predicted from drug j's affinity profile)

and ask whether the diagonal stands out. Under the null "an affinity profile carries no
drug-specific information about a CBF map", every assignment of profiles to maps is equally
likely, so the p-value comes from permuting that assignment. With n drugs there are n!
assignments; for n <= 8 they are enumerated exactly, so the p-value is exact rather than
sampled. One test uses all n drugs at once instead of n separate underpowered tests.

Two statistics are reported, both under the same permutation null:

* `mean_diagonal` -- the mean of the diagonal correlations. Simple and the primary statistic,
  but a drug whose map is easy to fit anywhere contributes more than one that is not.
* `mean_rank` -- each diagonal entry's position within its own row, scaled to [0, 1]
  (1 = the drug's own profile is its row's best). Scale-free, so no single row dominates.

`identified` counts rows whose best match is the true drug, which is the plain-language version
of the same thing ("would we pick the right drug out of a line-up?").

Caveat kept in view: drugs that share pharmacology (three antipsychotics here) have similar
profiles *and* similar maps, so they inflate the off-diagonal and make the test conservative.
`collapse_groups` drops all but one member of each group so the sensitivity analysis can be run.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations

import numpy as np

EXACT_LIMIT = 8  # n! enumerated exactly up to this many drugs (8! = 40320)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 1e-12 else float("nan")


def cross_drug_matrix(
    drugs: Sequence[str],
    observed: dict[str, np.ndarray],
    predict: Callable[[str, str], "np.ndarray | None"],
) -> np.ndarray:
    """M[i, j] = corr(observed[drugs[i]], predict(target=drugs[i], source=drugs[j])).

    `predict` takes the drug whose *map* is being predicted and the drug whose *profile* is
    used, so a model fitted leave-one-drug-out can exclude the target from its own training.
    It returns None when that pairing cannot be scored, which becomes NaN.
    """
    n = len(drugs)
    matrix = np.full((n, n), np.nan)
    for i, target in enumerate(drugs):
        obs = observed.get(target)
        if obs is None:
            continue
        for j, source in enumerate(drugs):
            predicted = predict(target, source)
            if predicted is not None:
                matrix[i, j] = _corr(obs, predicted)
    return matrix


def rank_matrix(matrix: np.ndarray) -> np.ndarray:
    """R[i, j] = scaled position of M[i, j] within row i: 1.0 = best in that row.

    Ties share the midpoint, so an uninformative row averages 0.5. Entries in rows with fewer
    than two finite values, and non-finite entries, are NaN.
    """
    matrix = np.asarray(matrix, dtype=float)
    n = len(matrix)
    out = np.full(matrix.shape, np.nan)
    for i in range(n):
        values = matrix[i][np.isfinite(matrix[i])]
        if values.size < 2:
            continue
        for j in range(n):
            value = matrix[i, j]
            if not np.isfinite(value):
                continue
            below = float((values < value).sum())
            equal = float((values == value).sum())  # includes this entry itself
            out[i, j] = (below + 0.5 * (equal - 1)) / (values.size - 1)
    return out


def row_ranks(matrix: np.ndarray) -> np.ndarray:
    """Scaled position of each diagonal entry within its own row: 1.0 = best in row."""
    return np.diag(rank_matrix(matrix)).copy()


@dataclass(frozen=True)
class MatchingResult:
    n_drugs: int
    drugs: tuple[str, ...]
    mean_diagonal: float
    mean_offdiagonal: float
    p_mean_diagonal: float
    mean_rank: float            # 0.5 = chance
    p_mean_rank: float
    identified: int             # rows whose argmax is the true drug
    identified_expected: float  # = 1.0 under chance, whatever n is
    n_perm: int
    exact: bool

    @property
    def verdict(self) -> str:
        if not np.isfinite(self.p_mean_diagonal):
            return "NOT TESTABLE"
        return "SPECIFIC" if min(self.p_mean_diagonal, self.p_mean_rank) < 0.05 else "NOT SPECIFIC"


def matching_test(
    matrix: np.ndarray,
    drugs: Sequence[str],
    *,
    n_perm: int = 20000,
    seed: int = 0,
) -> MatchingResult:
    """Permutation test on the profile-to-map assignment. Exact for n <= 8 drugs.

    Rows and columns whose diagonal entry is not finite are dropped first, so the test runs on
    the drugs that can actually be scored.
    """
    matrix = np.asarray(matrix, dtype=float)
    keep = np.flatnonzero(np.isfinite(np.diag(matrix)))
    matrix = matrix[np.ix_(keep, keep)]
    drugs = tuple(drugs[i] for i in keep)
    n = len(drugs)
    if n < 3:
        return MatchingResult(n, drugs, float("nan"), float("nan"), float("nan"),
                              float("nan"), float("nan"), 0, 1.0, 0, False)

    off = matrix[~np.eye(n, dtype=bool)]
    ranks = rank_matrix(matrix)
    identified = int(sum(np.isfinite(matrix[i]).any() and int(np.nanargmax(matrix[i])) == i
                         for i in range(n)))

    # An assignment only changes which entry of each row is "claimed"; the rest of the row is
    # untouched. So each statistic is a mean over one precomputed matrix, indexed by assignment.
    exact = n <= EXACT_LIMIT
    if exact:
        assignments = np.array(list(permutations(range(n))))   # includes the identity
    else:
        rng = np.random.default_rng(seed)
        assignments = np.array([rng.permutation(n) for _ in range(n_perm)])
    rows_index = np.arange(n)[None, :]
    with np.errstate(invalid="ignore"):
        null_diag = np.nanmean(matrix[rows_index, assignments], axis=1)
        null_rank = np.nanmean(ranks[rows_index, assignments], axis=1)
    observed_diag = float(np.nanmean(np.diag(matrix)))
    observed_rank = float(np.nanmean(np.diag(ranks)))

    def p_value(null: np.ndarray, observed: float) -> float:
        """Exact enumeration already contains the observed assignment; sampling adds it."""
        null = null[np.isfinite(null)]
        if not np.isfinite(observed) or null.size == 0:
            return float("nan")
        hits = int(np.sum(null >= observed - 1e-12))
        return float(hits / null.size) if exact else float((hits + 1) / (null.size + 1))

    return MatchingResult(
        n_drugs=n, drugs=drugs,
        mean_diagonal=observed_diag, mean_offdiagonal=float(np.nanmean(off)),
        p_mean_diagonal=p_value(null_diag, observed_diag),
        mean_rank=observed_rank, p_mean_rank=p_value(null_rank, observed_rank),
        identified=identified, identified_expected=1.0,
        n_perm=len(assignments), exact=exact,
    )


def collapse_groups(drugs: Sequence[str], groups: dict[str, str]) -> list[str]:
    """One representative per pharmacological group, keeping the order given.

    Drugs absent from `groups` are their own group and are all kept.
    """
    seen: set[str] = set()
    out = []
    for drug in drugs:
        key = groups.get(drug, drug)
        if key in seen:
            continue
        seen.add(key)
        out.append(drug)
    return out


def detectable_specificity(
    observed: dict[str, np.ndarray],
    *,
    levels: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0),
    n_studies: int = 200,
    noise: float = 1.0,
    seed: int = 0,
) -> list[dict]:
    """How much drug-specific signal would this many drugs let the matching test detect?

    A p-value above 0.05 only means "not detected". To make a null informative you have to say
    what you *could* have detected. This builds synthetic model predictions from the real
    observed maps, so the drugs' real similarity structure (three antipsychotics, a shared
    spatial pattern) is preserved, and sweeps how drug-specific those predictions are:

        prediction for drug i  =  alpha * (its own map)  +  (1 - alpha) * (mean of all maps)
                                  + noise

    alpha = 0 is a model that knows nothing about the drug; alpha = 1 is a perfect one. For
    each level it reports the share of simulated studies in which the matching test reaches
    p < 0.05, and the mean rank it produces, so an observed mean rank can be read against them.
    """
    drugs = sorted(observed)
    maps = np.array([np.asarray(observed[d], dtype=float) for d in drugs])
    maps = (maps - maps.mean(axis=1, keepdims=True)) / (maps.std(axis=1, keepdims=True) + 1e-12)
    shared = maps.mean(axis=0)
    rng = np.random.default_rng(seed)

    out = []
    for alpha in levels:
        powers, ranks = [], []
        for _ in range(n_studies):
            preds = {
                d: alpha * maps[i] + (1 - alpha) * shared + noise * rng.standard_normal(maps.shape[1])
                for i, d in enumerate(drugs)
            }
            matrix = cross_drug_matrix(drugs, observed, lambda _t, s, p=preds: p[s])
            res = matching_test(matrix, drugs, seed=int(rng.integers(1 << 30)))
            powers.append(np.isfinite(res.p_mean_diagonal) and res.p_mean_diagonal < 0.05)
            ranks.append(res.mean_rank)
        out.append({"alpha": alpha, "n_drugs": len(drugs), "n_studies": n_studies,
                    "power": float(np.mean(powers)),
                    "mean_rank": float(np.nanmean(ranks))})
    return out
