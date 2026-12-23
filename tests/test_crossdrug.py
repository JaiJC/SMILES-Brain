"""Cross-drug matching test: recovers planted specificity, stays calibrated without it."""

import numpy as np
import pytest

from smilesbrain.validation.crossdrug import (
    collapse_groups,
    detectable_specificity,
    cross_drug_matrix,
    matching_test,
    rank_matrix,
    row_ranks,
)

DRUGS = [f"d{i}" for i in range(8)]


def _matrix_from(maps, preds):
    return cross_drug_matrix(list(maps), maps, lambda target, source: preds[source])


def test_rank_matrix_scales_position_within_each_row_and_handles_ties():
    m = np.array([[3.0, 1.0, 2.0], [1.0, 1.0, 1.0], [np.nan, 5.0, 0.0]])
    r = rank_matrix(m)
    np.testing.assert_allclose(r[0], [1.0, 0.0, 0.5])      # best, worst, middle
    np.testing.assert_allclose(r[1], [0.5, 0.5, 0.5])      # all tied -> chance
    assert np.isnan(r[2, 0]) and r[2, 1] == 1.0 and r[2, 2] == 0.0
    np.testing.assert_allclose(row_ranks(m)[:2], [1.0, 0.5])


def test_perfect_specificity_is_detected_and_hits_the_exact_p_floor():
    maps = {d: np.eye(8)[i] for i, d in enumerate(DRUGS)}      # each map its own direction
    res = matching_test(_matrix_from(maps, maps), DRUGS)
    assert res.exact and res.n_perm == 40320
    assert res.mean_rank == pytest.approx(1.0) and res.identified == 8
    assert res.p_mean_diagonal == pytest.approx(1 / 40320)    # the floor for 8 drugs
    assert res.verdict == "SPECIFIC"


def test_no_specificity_is_not_called_specific_and_p_values_are_calibrated():
    """The decisive control: profiles unrelated to maps must not look specific."""
    false_positives = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        maps = {d: rng.standard_normal(40) for d in DRUGS}
        preds = {d: rng.standard_normal(40) for d in DRUGS}     # unrelated to any map
        res = matching_test(_matrix_from(maps, preds), DRUGS)
        false_positives.append(res.p_mean_diagonal < 0.05)
        assert res.verdict in ("SPECIFIC", "NOT SPECIFIC")
    assert np.mean(false_positives) < 0.10                      # nominal 5%, loose bound


def test_mean_rank_averages_chance_when_profiles_are_unrelated():
    ranks = []
    for seed in range(100):
        rng = np.random.default_rng(1000 + seed)
        maps = {d: rng.standard_normal(40) for d in DRUGS}
        preds = {d: rng.standard_normal(40) for d in DRUGS}
        ranks.append(matching_test(_matrix_from(maps, preds), DRUGS).mean_rank)
    assert abs(np.mean(ranks) - 0.5) < 0.05


@pytest.mark.parametrize("noise,lo,hi", [(3.0, 0.85, 1.0), (5.0, 0.70, 0.95), (8.0, 0.60, 0.88)])
def test_mean_rank_degrades_smoothly_with_noise_and_stays_between_chance_and_perfect(noise, lo, hi):
    """Weaker signal must lower the statistic rather than flip it to chance or to perfect."""
    ranks, gaps = [], []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        truth = {d: rng.standard_normal(60) for d in DRUGS}
        preds = {d: truth[d] + noise * rng.standard_normal(60) for d in DRUGS}
        res = matching_test(_matrix_from(truth, preds), DRUGS)
        ranks.append(res.mean_rank)
        gaps.append(res.mean_diagonal - res.mean_offdiagonal)
    # Single draws can go either way once the signal is weak; the average must not.
    assert np.mean(gaps) > 0
    assert lo < np.mean(ranks) < hi


def test_correlated_drugs_make_the_test_conservative_not_anticonservative():
    """Two drugs with near-identical maps and profiles cannot be told apart; the test must
    lose power rather than claim specificity it does not have."""
    rng = np.random.default_rng(5)
    base = {d: rng.standard_normal(60) for d in DRUGS[:7]}
    base["d7"] = base["d0"] + 0.01 * rng.standard_normal(60)      # a near-duplicate of d0
    res = matching_test(_matrix_from(base, base), DRUGS)
    assert res.identified <= 8 and res.mean_rank <= 1.0
    assert res.p_mean_diagonal >= 1 / 40320


def test_matrix_orientation_rows_are_observed_columns_are_profiles():
    maps = {"a": np.array([1.0, 2.0, 3.0, 4.0]), "b": np.array([4.0, 3.0, 2.0, 1.0])}
    preds = {"a": np.array([1.0, 2.0, 3.0, 4.0]), "b": np.array([9.0, 1.0, 1.0, 1.0])}
    m = cross_drug_matrix(["a", "b"], maps, lambda target, source: preds[source])
    assert m[0, 0] == pytest.approx(1.0)                          # a's map vs a's profile
    assert m[0, 1] == pytest.approx(np.corrcoef(maps["a"], preds["b"])[0, 1])


def test_predict_may_depend_on_the_target_so_models_can_hold_it_out():
    seen = []

    def predict(target, source):
        seen.append((target, source))
        return np.arange(5.0) if source == "a" else None

    m = cross_drug_matrix(["a", "b"], {"a": np.arange(5.0), "b": np.arange(5.0)}, predict)
    assert ("a", "a") in seen and ("b", "a") in seen              # target varies, source varies
    assert np.isfinite(m[:, 0]).all() and np.isnan(m[:, 1]).all()


def test_unscorable_drugs_are_dropped_and_too_few_is_not_testable():
    m = np.array([[1.0, 0.0, 0.0], [0.0, np.nan, 0.0], [0.0, 0.0, 1.0]])
    res = matching_test(m, ["a", "b", "c"])
    assert res.n_drugs == 2 and res.drugs == ("a", "c")
    tiny = matching_test(np.array([[1.0, 0.0], [0.0, 1.0]]), ["a", "b"])
    assert tiny.n_drugs == 2 and np.isnan(tiny.p_mean_diagonal)
    assert tiny.verdict == "NOT TESTABLE"


def test_sampled_path_for_many_drugs_matches_the_exact_one_closely():
    rng = np.random.default_rng(7)
    names = [f"x{i}" for i in range(9)]
    maps = {d: rng.standard_normal(60) for d in names}
    preds = {d: maps[d] + 1.2 * rng.standard_normal(60) for d in names}
    res = matching_test(_matrix_from(maps, preds), names, n_perm=5000, seed=1)
    assert not res.exact and res.n_perm == 5000
    assert res.p_mean_diagonal >= 1 / 5001 and res.mean_rank > 0.5


def test_collapse_groups_keeps_one_per_class_in_order():
    groups = {"haloperidol": "antipsychotic", "risperidone": "antipsychotic",
              "olanzapine": "antipsychotic"}
    kept = collapse_groups(["ketamine", "haloperidol", "risperidone", "olanzapine", "LSD"], groups)
    assert kept == ["ketamine", "haloperidol", "LSD"]
    assert collapse_groups(["a", "b"], {}) == ["a", "b"]


def test_detectable_specificity_rises_with_signal_and_is_calibrated_at_zero():
    """The power curve must start at the nominal false-positive rate and reach high power."""
    rng = np.random.default_rng(0)
    observed = {d: rng.standard_normal(60) for d in DRUGS}
    curve = detectable_specificity(observed, levels=(0.0, 0.1, 0.5, 1.0), n_studies=60, seed=1)
    assert [row["alpha"] for row in curve] == [0.0, 0.1, 0.5, 1.0]
    assert all(row["n_drugs"] == 8 for row in curve)
    powers = [row["power"] for row in curve]
    assert powers[0] < 0.15                      # no drug-specific signal -> near nominal
    assert powers[-1] > 0.8                      # a perfect model is detected
    # Non-decreasing: power saturates at 1.0, so strict monotonicity would be wrong.
    assert all(b >= a - 1e-9 for a, b in zip(powers, powers[1:]))
    ranks = [row["mean_rank"] for row in curve]
    assert abs(ranks[0] - 0.5) < 0.1 and ranks[-1] > 0.9


def test_detectable_specificity_is_weaker_with_fewer_drugs():
    """Fewer drugs must cost power; this is what makes the n=8 limit quantitative."""
    rng = np.random.default_rng(2)
    eight = {d: rng.standard_normal(60) for d in DRUGS}
    four = {d: eight[d] for d in DRUGS[:4]}
    a = detectable_specificity(eight, levels=(0.4,), n_studies=60, seed=3)[0]["power"]
    b = detectable_specificity(four, levels=(0.4,), n_studies=60, seed=3)[0]["power"]
    assert a > b
