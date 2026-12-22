"""Covariate (baseline-CBF) confound analysis: detects mediation, spares real signal."""

import numpy as np
import pandas as pd
import pytest

from smilesbrain.validation.ceiling_confound import principal_components, residualize
from smilesbrain.validation.covariate import covariate_analysis, rows_to_frame

N = 100


def _atlas(seed=0, n_receptors=19):
    rng = np.random.default_rng(seed)
    gradient = np.linspace(-1, 1, N)[:, None]
    mat = gradient * rng.normal(0, 1, (1, n_receptors)) + rng.normal(0, 1, (N, n_receptors))
    mat = (mat - mat.mean(0)) / (mat.std(0) + 1e-12)
    return pd.DataFrame(mat, columns=[f"r{i}" for i in range(n_receptors)])


def _rotations(k=40, seed=0):
    rng = np.random.default_rng(seed)
    shifts = rng.choice(np.arange(1, N), size=k, replace=False)
    return np.stack([np.roll(np.arange(N), int(s)) for s in shifts], axis=1)


def test_covariate_must_match_the_atlas_length():
    with pytest.raises(ValueError):
        covariate_analysis({"d": np.zeros(N)}, _atlas(), np.zeros(N - 1))


def test_a_map_that_is_the_covariate_is_detected_as_mediated():
    """The confound case: the drug map IS the covariate, so nothing receptor-specific remains."""
    rng = np.random.default_rng(1)
    atlas = _atlas()
    covariate = atlas.to_numpy() @ rng.standard_normal(19)     # covariate lives in atlas space
    target = covariate + 0.3 * covariate.std() * rng.standard_normal(N)
    row = covariate_analysis({"d": target}, atlas, covariate, perm_indices=_rotations())[0]
    assert row.r_covariate > 0.9 and row.r_covariate_cv > 0.9
    assert row.r_basis > 0.8                                    # the ceiling looks great...
    assert row.r_basis_partialled < 0.4                         # ...but only via the covariate
    assert row.ceiling_lost_to_covariate > 0.4
    assert row.basis_gain_over_covariate < 0.1                  # the basis adds nothing


def test_receptor_signal_orthogonal_to_the_covariate_survives_partialling():
    """The real-signal case: partialling must not destroy an independent receptor effect."""
    rng = np.random.default_rng(2)
    atlas = _atlas()
    covariate = rng.standard_normal(N)                          # unrelated to the atlas
    target = residualize(atlas.to_numpy() @ rng.standard_normal(19), covariate)
    target = target + 0.2 * target.std() * rng.standard_normal(N)
    row = covariate_analysis({"d": target}, atlas, covariate, perm_indices=_rotations(k=60))[0]
    assert abs(row.r_covariate) < 0.3
    assert row.r_basis > 0.8 and row.r_basis_partialled > 0.8
    assert row.ceiling_lost_to_covariate < 0.15
    assert row.p_spun_partialled < 0.05                         # still beats a rotated atlas


def test_rotated_atlas_is_not_beaten_when_the_residual_owes_nothing_to_anatomy():
    """Negative control for the partialled anatomy test."""
    rng = np.random.default_rng(3)
    atlas = _atlas(seed=4)
    covariate = rng.standard_normal(N)
    grid = np.linspace(0, 4 * np.pi, N)
    target = sum(np.sin(grid + p) / (i + 1)
                 for i, p in enumerate(rng.uniform(0, 2 * np.pi, 6)))
    row = covariate_analysis({"d": target}, atlas, covariate,
                             perm_indices=_rotations(k=80, seed=6))[0]
    assert row.p_spun_partialled > 0.05


def test_adding_an_informative_covariate_improves_the_joint_fit():
    rng = np.random.default_rng(5)
    atlas = _atlas()
    covariate = rng.standard_normal(N)
    target = atlas.to_numpy() @ rng.standard_normal(19) + 3.0 * covariate
    row = covariate_analysis({"d": target}, atlas, covariate, perm_indices=None)[0]
    assert row.r_basis_plus_covariate > row.r_basis
    assert row.basis_gain_over_covariate > 0                    # each adds over the other alone


def test_spin_flags_and_missing_permutations_are_reported_not_silent():
    rng = np.random.default_rng(6)
    atlas = _atlas()
    target, covariate = rng.standard_normal(N), rng.standard_normal(N)
    plain = covariate_analysis({"d": target}, atlas, covariate, perm_indices=None)[0]
    assert not plain.spin and plain.n_spins == 0
    assert np.isnan(plain.r_spun_partialled) and np.isnan(plain.p_spun_partialled)
    spun = covariate_analysis({"d": target}, atlas, covariate, perm_indices=_rotations())[0]
    assert spun.spin and np.isfinite(spun.p_spun_partialled)


def test_partialling_a_covariate_equal_to_pc1_matches_the_pc1_residual_ceiling():
    """Cross-check against ceiling_confound: the same operation must give the same answer."""
    from smilesbrain.validation.ceiling_confound import ceiling_confounds

    rng = np.random.default_rng(7)
    atlas = _atlas()
    target = atlas.to_numpy() @ rng.standard_normal(19) + 0.5 * rng.standard_normal(N)
    pc1 = principal_components(atlas, k=1)[0][:, 0]
    via_covariate = covariate_analysis({"d": target}, atlas, pc1)[0].r_basis_partialled
    via_ceiling = ceiling_confounds({"d": target}, atlas)[0].r_residual
    assert via_covariate == pytest.approx(via_ceiling, abs=1e-9)


def test_frame_is_sorted_and_carries_the_derived_columns():
    rng = np.random.default_rng(8)
    atlas = _atlas()
    observed = {d: rng.standard_normal(N) for d in ("b", "a")}
    frame = rows_to_frame(covariate_analysis(observed, atlas, rng.standard_normal(N)))
    assert list(frame["drug"]) == ["a", "b"]
    assert {"r_covariate", "r_basis", "r_basis_partialled", "basis_gain_over_covariate",
            "ceiling_lost_to_covariate"} <= set(frame)
