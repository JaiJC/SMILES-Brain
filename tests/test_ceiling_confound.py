"""Ceiling confound checks: separate receptor-specific fit from one gradient and from smoothness."""

import numpy as np
import pandas as pd
import pytest

from smilesbrain.validation.ceiling_confound import (
    ceiling_confounds,
    cv_fit_r,
    principal_components,
    residualize,
    rows_to_frame,
    spin_atlas,
)

N_REGIONS = 100


def _atlas(n_receptors=19, seed=0, gradient_strength=1.0):
    """A collinear atlas: a shared gradient plus per-receptor structure, like the real one."""
    rng = np.random.default_rng(seed)
    gradient = np.linspace(-1, 1, N_REGIONS)[:, None]
    loadings = rng.normal(0, 1, (1, n_receptors))
    unique = rng.normal(0, 1, (N_REGIONS, n_receptors))
    mat = gradient_strength * gradient * loadings + unique
    mat = (mat - mat.mean(0)) / (mat.std(0) + 1e-12)
    return pd.DataFrame(mat, columns=[f"r{i}" for i in range(n_receptors)])


def _rotations(k=40, seed=0):
    """Cyclic shifts stand in for spherical spins: a permutation basis the tests can control."""
    rng = np.random.default_rng(seed)
    shifts = rng.choice(np.arange(1, N_REGIONS), size=k, replace=False)
    return np.stack([np.roll(np.arange(N_REGIONS), int(s)) for s in shifts], axis=1)


def test_principal_components_shape_and_variance_ordering():
    comps, var = principal_components(_atlas(), k=3)
    assert comps.shape == (N_REGIONS, 3)
    assert var[0] >= var[1] >= var[2] > 0 and var.sum() <= 1.0 + 1e-9
    strong = principal_components(_atlas(gradient_strength=6.0), k=3)[1]
    weak = principal_components(_atlas(gradient_strength=0.0), k=3)[1]
    assert strong[0] > weak[0]            # a stronger shared gradient concentrates PC1


def test_residualize_removes_the_component_and_keeps_orthogonal_signal():
    comp = np.linspace(-1, 1, N_REGIONS)
    other = np.cos(np.linspace(0, 6 * np.pi, N_REGIONS))
    assert abs(np.corrcoef(residualize(3 * comp + other, comp), comp)[0, 1]) < 1e-8
    kept = residualize(other, comp)
    assert np.corrcoef(kept, other)[0, 1] > 0.99
    block = residualize(np.column_stack([comp, other]), comp)
    assert block.shape == (N_REGIONS, 2) and abs(block[:, 0]).max() < 1e-8


def test_residualize_preserves_missing_entries():
    comp = np.linspace(-1, 1, N_REGIONS)
    target = comp.copy()
    target[:5] = np.nan
    assert np.isnan(residualize(target, comp)[:5]).all()


def test_spin_atlas_moves_every_column_together():
    atlas = _atlas()
    perm = _rotations(k=1)[:, 0]
    spun = spin_atlas(atlas, perm)
    original = atlas.to_numpy()
    np.testing.assert_allclose(np.corrcoef(spun.T), np.corrcoef(original.T), atol=1e-10)
    np.testing.assert_allclose(spun[:, 0], original[perm, 0])


def test_pc1_only_ceiling_is_high_when_the_target_is_that_gradient():
    """The confound case: a target that is just the shared gradient."""
    atlas = _atlas(gradient_strength=3.0)
    pc1 = principal_components(atlas, k=1)[0][:, 0]
    rng = np.random.default_rng(1)
    target = pc1 + 0.3 * rng.standard_normal(N_REGIONS)
    rows = ceiling_confounds({"grad": target}, atlas, perm_indices=_rotations())
    row = rows[0]
    assert row.r_pc1 > 0.8 and row.pc1_share > 0.9      # one component does nearly all the work
    assert row.r_residual < 0.4                          # nothing receptor-specific is left


def test_receptor_specific_target_survives_removing_pc1_and_beats_rotation():
    """The real-signal case: a weighting orthogonal to the gradient must survive both checks."""
    atlas = _atlas(gradient_strength=1.0)
    x = atlas.to_numpy()
    pc1 = principal_components(atlas, k=1)[0][:, 0]
    rng = np.random.default_rng(2)
    weights = rng.standard_normal(x.shape[1])
    target = residualize(x @ weights, pc1)               # built from receptors, not the gradient
    target = target + 0.2 * target.std() * rng.standard_normal(N_REGIONS)
    rows = ceiling_confounds({"spec": target}, atlas, perm_indices=_rotations(k=60))
    row = rows[0]
    assert row.r_full > 0.8 and row.r_residual > 0.8     # survives removing the gradient
    assert row.r_pc1 < 0.5 and row.pc1_share < 0.6       # one component is not enough
    assert row.r_spun_mean < row.r_full and row.p_spun < 0.05   # anatomy, not just smoothness


def test_smooth_target_unrelated_to_the_atlas_is_fit_as_well_by_a_rotated_atlas():
    """The decisive negative control: a rotated atlas must match the real one when the target
    owes its fit to smoothness and flexibility rather than to receptor anatomy."""
    atlas = _atlas(gradient_strength=0.0, seed=4)
    rng = np.random.default_rng(5)
    # A smooth target built from a basis independent of the atlas.
    phases = rng.uniform(0, 2 * np.pi, 6)
    grid = np.linspace(0, 4 * np.pi, N_REGIONS)
    target = sum(np.sin(grid + p) / (i + 1) for i, p in enumerate(phases))
    rows = ceiling_confounds({"smooth": target}, atlas, perm_indices=_rotations(k=80, seed=6))
    row = rows[0]
    assert row.p_spun > 0.05                             # not distinguishable from rotations
    assert row.r_spun_p95 >= row.r_full - 0.15


def test_spun_columns_are_reported_as_absent_without_permutations():
    atlas = _atlas()
    rng = np.random.default_rng(7)
    rows = ceiling_confounds({"d": rng.standard_normal(N_REGIONS)}, atlas, perm_indices=None)
    row = rows[0]
    assert row.n_spins == 0
    assert np.isnan(row.r_spun_mean) and np.isnan(row.p_spun)    # never a silent zero


def test_cv_fit_r_handles_missing_regions_and_degenerate_input():
    atlas = _atlas()
    rng = np.random.default_rng(8)
    target = atlas.to_numpy() @ rng.standard_normal(19)
    target[:10] = np.nan
    assert cv_fit_r(atlas.to_numpy(), target) > 0.8               # missing regions are skipped
    assert np.isnan(cv_fit_r(atlas.to_numpy()[:3], np.full(3, 1.0)))
    assert cv_fit_r(np.linspace(0, 1, N_REGIONS), target) == pytest.approx(
        cv_fit_r(np.linspace(0, 1, N_REGIONS)[:, None], target))   # 1-D basis accepted


def test_frame_has_one_row_per_drug_sorted_with_the_derived_share():
    atlas = _atlas()
    rng = np.random.default_rng(9)
    observed = {d: rng.standard_normal(N_REGIONS) for d in ("b", "a")}
    frame = rows_to_frame(ceiling_confounds(observed, atlas, perm_indices=_rotations(k=20)))
    assert list(frame["drug"]) == ["a", "b"]
    assert {"r_full", "r_pc1", "r_residual", "r_spun_mean", "p_spun", "pc1_share"} <= set(frame)
