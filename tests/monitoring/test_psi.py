"""Tests for the Population Stability Index and its binning.

The index is checked against values computed by hand rather than against whatever the
implementation happens to return, so a change in the formula fails the test instead of
redefining it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import income_mlops.monitoring.psi as P

# PSI for a two-bin population moving from 50/50 to 60/40, worked out by hand:
#   (0.6 - 0.5) * ln(0.6 / 0.5) + (0.4 - 0.5) * ln(0.4 / 0.5)
#   = 0.1 * 0.1823215568 - 0.1 * -0.2231435513
#   = 0.0405465108
HAND_COMPUTED = 0.040546510810816


class TestIndex:
    """The index itself."""

    def test_matches_a_hand_computed_value(self) -> None:
        value = P.population_stability_index({"a": 0.5, "b": 0.5}, {"a": 0.6, "b": 0.4})
        assert value == pytest.approx(HAND_COMPUTED, rel=1e-9)

    def test_identical_distributions_score_zero(self) -> None:
        shares = {"a": 0.2, "b": 0.3, "c": 0.5}
        assert P.population_stability_index(shares, shares) == 0.0

    def test_is_symmetric(self) -> None:
        """(p - q) * ln(p / q) is unchanged by swapping p and q."""
        first = {"a": 0.7, "b": 0.3}
        second = {"a": 0.2, "b": 0.8}
        assert P.population_stability_index(first, second) == pytest.approx(
            P.population_stability_index(second, first)
        )

    def test_grows_with_divergence(self) -> None:
        reference = {"a": 0.5, "b": 0.5}
        small = P.population_stability_index(reference, {"a": 0.55, "b": 0.45})
        large = P.population_stability_index(reference, {"a": 0.9, "b": 0.1})
        assert small < large

    def test_a_bin_missing_from_one_period_stays_finite(self) -> None:
        """Without the epsilon floor this would be infinite and the report unusable."""
        value = P.population_stability_index({"a": 0.5, "b": 0.5}, {"a": 1.0})
        assert math.isfinite(value)
        assert value > 1.0

    def test_a_bin_only_in_the_current_period_counts(self) -> None:
        """A category the reference never saw is drift, not something to ignore."""
        value = P.population_stability_index({"a": 1.0}, {"a": 0.9, "unseen": 0.1})
        assert value > 0.0

    def test_empty_input_scores_zero(self) -> None:
        assert P.population_stability_index({}, {"a": 1.0}) == 0.0
        assert P.population_stability_index({"a": 1.0}, {}) == 0.0


class TestTrafficLight:
    """Mapping the index onto stable / watch / drift."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0.0, P.STABLE),
            (0.0999, P.STABLE),
            (0.1, P.WATCH),  # the boundary is inclusive on the lower side
            (0.2499, P.WATCH),
            (0.25, P.DRIFT),
            (5.0, P.DRIFT),
        ],
    )
    def test_boundaries(self, value: float, expected: str) -> None:
        assert P.classify(value, 0.1, 0.25) == expected


class TestNumericBinning:
    """Binning numeric features, including the zero-inflated ones."""

    def test_a_spread_feature_gets_quantile_bins(self) -> None:
        binning = P.build_numeric_binning(np.arange(1000, dtype=float), bins=10)
        assert binning.mass_points == ()
        assert len(binning.labels) == 10

    def test_a_dominant_value_gets_its_own_bin(self) -> None:
        """This is the capital_gain case: 90 % zeros plus a thin tail."""
        reference = np.concatenate([np.zeros(900), np.arange(1, 101, dtype=float)])
        binning = P.build_numeric_binning(reference, bins=10)
        assert binning.mass_points == (0.0,)
        assert "= 0" in binning.labels
        assert len(binning.labels) > 1

    def test_zero_inflated_drift_is_detected(self) -> None:
        """Regression test for the defect this binning exists to fix.

        With plain decile edges `capital_gain` collapses to one bin whose share is 100 % in
        every period, so its index is identically zero however far the feature moves. Here a
        quarter of the zeros become non-zero and the index must notice.
        """
        reference = np.concatenate([np.zeros(900), np.arange(1, 101, dtype=float)])
        binning = P.build_numeric_binning(reference, bins=10)
        expected = P.shares(P.label_numeric(reference, binning))

        drifted = reference.copy()
        drifted[:225] = np.linspace(1, 100, 225)
        actual = P.shares(P.label_numeric(drifted, binning))

        assert P.population_stability_index(expected, actual) > 0.1

    def test_naive_deciles_would_have_been_blind(self) -> None:
        """Documents the problem itself, so the premise cannot rot unnoticed."""
        reference = np.concatenate([np.zeros(900), np.arange(1, 101, dtype=float)])
        deciles = np.quantile(reference, np.linspace(0.0, 1.0, 11))
        assert len(np.unique(deciles)) < len(deciles)

    def test_a_constant_reference_yields_a_single_mass_point(self) -> None:
        binning = P.build_numeric_binning(np.full(100, 7.0), bins=10)
        assert binning.mass_points == (7.0,)
        assert binning.edges == ()

    def test_a_new_value_in_a_constant_feature_is_not_filed_as_missing(self) -> None:
        """ "Arrived empty" and "arrived with a value never seen before" are different events."""
        binning = P.build_numeric_binning(np.full(100, 7.0), bins=10)
        labels = P.label_numeric(np.array([7.0, 9.0, np.nan]), binning)
        assert labels == ["= 7", P.UNSEEN_LABEL, P.MISSING_LABEL]

    def test_a_new_value_in_a_constant_feature_registers_as_drift(self) -> None:
        """The unseen bin must reach the index, not be quietly dropped from it."""
        reference = np.full(100, 7.0)
        binning = P.build_numeric_binning(reference, bins=10)
        expected = P.shares(P.label_numeric(reference, binning))

        current = np.concatenate([np.full(80, 7.0), np.full(20, 9.0)])
        actual = P.shares(P.label_numeric(current, binning))
        assert P.classify(P.population_stability_index(expected, actual), 0.1, 0.25) == P.DRIFT

    def test_values_beyond_the_reference_range_still_land_in_a_bin(self) -> None:
        """Dropping out-of-range traffic would understate drift instead of reporting it."""
        binning = P.build_numeric_binning(np.arange(100, dtype=float), bins=10)
        labels = P.label_numeric(np.array([-500.0, 500.0]), binning)
        assert all(label != P.MISSING_LABEL for label in labels)
        assert labels[0] == binning.labels[0]
        assert labels[1] == binning.labels[-1]

    def test_missing_values_get_their_own_label(self) -> None:
        binning = P.build_numeric_binning(np.arange(100, dtype=float), bins=10)
        assert P.label_numeric(np.array([np.nan]), binning) == [P.MISSING_LABEL]

    def test_labelling_the_reference_reproduces_the_bin_count(self) -> None:
        reference = np.arange(1000, dtype=float)
        binning = P.build_numeric_binning(reference, bins=10)
        assert set(P.shares(P.label_numeric(reference, binning))) == set(binning.labels)

    def test_shares_sum_to_one(self) -> None:
        binning = P.build_numeric_binning(np.arange(500, dtype=float), bins=8)
        shares = P.shares(P.label_numeric(np.arange(500, dtype=float), binning))
        assert sum(shares.values()) == pytest.approx(1.0)

    def test_an_empty_reference_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty reference"):
            P.build_numeric_binning(np.array([]), bins=10)

    def test_too_few_bins_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            P.build_numeric_binning(np.arange(10, dtype=float), bins=1)

    def test_nan_is_excluded_from_the_reference(self) -> None:
        binning = P.build_numeric_binning(np.array([1.0, np.nan, 1.0, 2.0]), bins=2)
        assert not any(math.isnan(point) for point in binning.mass_points)


class TestCategorical:
    """Categorical labelling."""

    def test_missing_is_a_category(self) -> None:
        labels = P.label_categorical(["a", None, "b", float("nan")])
        assert labels.count(P.MISSING_LABEL) == 2

    def test_values_are_stringified(self) -> None:
        assert P.label_categorical([1, "1"]) == ["1", "1"]

    def test_shares_of_an_empty_population(self) -> None:
        assert P.shares([]) == {}
