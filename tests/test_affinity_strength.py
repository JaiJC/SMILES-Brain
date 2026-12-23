"""Dukart's association-strength-versus-affinity test: recovers signal, calibrated without it."""

import numpy as np
import pandas as pd
import pytest

from smilesbrain.validation.affinity_strength import (
    PKI_FLOOR,
    affinity_strength_test,
    association_strength_profile,
    pooled_strength_test,
    results_to_frame,
)

N = 80
KEYS = [f"r{i}" for i in range(12)]


def _atlas(seed=0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((N, len(KEYS)))
    m = (m - m.mean(0)) / m.std(0)
    return pd.DataFrame(m, columns=KEYS)


def test_strength_profile_is_absolute_fisher_z_in_atlas_order():
    atlas = _atlas()
    target = atlas["r0"].to_numpy() * 2.0            # perfectly correlated with r0
    prof = association_strength_profile(target, atlas)
    assert list(prof.index) == KEYS
    assert prof["r0"] > 5                             # |arctanh(~1)| is large, not clipped to inf
    assert np.isfinite(prof).all()
    flipped = association_strength_profile(-target, atlas)
    assert flipped["r0"] == pytest.approx(prof["r0"])  # absolute: sign is discarded


def test_planted_affinity_signal_is_recovered_with_the_expected_positive_sign():
    """Receptors the drug binds tightly contribute more to the map, so strength tracks pKi."""
    rng = np.random.default_rng(1)
    atlas = _atlas(2)
    pki = dict(zip(KEYS, rng.uniform(5, 10, len(KEYS))))
    # Weight magnitude must rise monotonically with pKi: |correlation| tracks |weight|, so a
    # weight centred on mid-pKi would encode a U-shape and correlate with nothing.
    weights = np.array([pki[k] for k in KEYS])                # all positive, rising with pKi
    target = atlas.to_numpy() @ weights + 0.3 * rng.standard_normal(N)
    res = affinity_strength_test("d", target, atlas, pki, n_perm=2000)
    assert res.r > 0.5 and res.p < 0.05 and res.supports_prediction
    assert res.n_receptors == len(KEYS) and res.floored == 0


def test_no_relationship_gives_a_calibrated_p_value():
    false_positives = []
    for seed in range(200):
        rng = np.random.default_rng(500 + seed)
        atlas = _atlas(seed)
        pki = dict(zip(KEYS, rng.uniform(5, 10, len(KEYS))))   # affinity unrelated to the map
        res = affinity_strength_test("d", rng.standard_normal(N), atlas, pki, n_perm=400,
                                     seed=seed)
        false_positives.append(res.p < 0.05)
    assert np.mean(false_positives) < 0.10                     # nominal 5%


def test_the_test_is_one_sided_so_an_inverted_relationship_does_not_pass():
    rng = np.random.default_rng(3)
    atlas = _atlas(4)
    pki = dict(zip(KEYS, rng.uniform(5, 10, len(KEYS))))
    weights = np.array([15.0 - pki[k] for k in KEYS])          # positive but falling with pKi
    target = atlas.to_numpy() @ weights + 0.3 * rng.standard_normal(N)
    res = affinity_strength_test("d", target, atlas, pki, n_perm=2000)
    assert res.r < 0 and res.p > 0.5 and not res.supports_prediction


def test_flooring_mirrors_dukart_and_is_off_by_default():
    rng = np.random.default_rng(5)
    atlas = _atlas(6)
    partial = {k: float(v) for k, v in zip(KEYS[:5], rng.uniform(6, 9, 5))}
    dropped = affinity_strength_test("d", rng.standard_normal(N), atlas, partial, n_perm=200)
    floored = affinity_strength_test("d", rng.standard_normal(N), atlas, partial, n_perm=200,
                                     floor_unmeasured=True)
    assert dropped.n_receptors == 5 and dropped.floored == 0
    assert floored.n_receptors == len(KEYS) and floored.floored == len(KEYS) - 5
    assert PKI_FLOOR == pytest.approx(5.0)


def test_too_few_or_constant_inputs_return_none():
    atlas = _atlas(7)
    rng = np.random.default_rng(8)
    assert affinity_strength_test("d", rng.standard_normal(N), atlas,
                                  {KEYS[0]: 7.0, KEYS[1]: 8.0}, n_perm=100) is None
    flat = {k: 7.0 for k in KEYS}                              # constant affinity
    assert affinity_strength_test("d", rng.standard_normal(N), atlas, flat, n_perm=100) is None


def test_pooled_test_recovers_a_shared_signal_and_shuffles_within_drug():
    rng = np.random.default_rng(9)
    atlas = _atlas(10)
    per_drug = {}
    for d in range(4):
        pki = dict(zip(KEYS, rng.uniform(5, 10, len(KEYS))))
        weights = np.array([pki[k] for k in KEYS])
        per_drug[f"d{d}"] = (atlas.to_numpy() @ weights + 0.4 * rng.standard_normal(N), pki)
    res = pooled_strength_test(per_drug, atlas, n_perm=1000)
    assert res.drug == "pooled" and res.r > 0.4 and res.p < 0.05
    assert res.n_receptors == 4 * len(KEYS)
    assert pooled_strength_test({}, atlas) is None


def test_pooled_test_is_calibrated_when_nothing_is_planted():
    """One null draw can land under 0.05 by chance, so calibration is measured over many."""
    atlas = _atlas(10)
    false_positives = []
    for seed in range(120):
        rng = np.random.default_rng(3000 + seed)
        drugs = {f"d{d}": (rng.standard_normal(N),
                           dict(zip(KEYS, rng.uniform(5, 10, len(KEYS))))) for d in range(4)}
        res = pooled_strength_test(drugs, atlas, n_perm=300, seed=seed)
        false_positives.append(res.p < 0.05)
    assert np.mean(false_positives) < 0.10


def test_frame_carries_the_verdict_column():
    rng = np.random.default_rng(11)
    atlas = _atlas(12)
    pki = dict(zip(KEYS, rng.uniform(5, 10, len(KEYS))))
    res = affinity_strength_test("d", rng.standard_normal(N), atlas, pki, n_perm=200)
    frame = results_to_frame([res])
    assert {"drug", "r", "p", "n_receptors", "supports_prediction"} <= set(frame)
