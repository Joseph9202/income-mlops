"""Population Stability Index, and the binning this dataset actually needs.

PSI compares how a population is distributed now against how it was distributed in a reference
period, bin by bin:

    PSI = sum over bins of (actual_share - expected_share) * ln(actual_share / expected_share)

The usual recipe bins numeric features on the reference's deciles. **On this dataset that
recipe is broken**, and measurably so: of the five numeric features, four produce duplicate
decile edges, and `capital_gain` — the model's most important feature by permutation importance
— collapses from eleven edges to two:

    capital_gain   deciles = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 99999]   (91.9 % zeros)
    capital_loss   deciles = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  4356]   (95.2 % zeros)
    hours_per_week deciles = [1, 24, 35, 40, 40, 40, 40, 40, 48, 55, 99]
    education_num  deciles = [1, 7, 9, 9, 9, 10, 10, 11, 13, 13, 16]

Dropping the duplicates leaves `capital_gain` with a single bin, whose share is 100 % by
definition in every period. The PSI would then be exactly 0 no matter how the feature drifts,
so the monitor would be blind precisely where the model is most sensitive.

The fix is to bin around the mass points instead of pretending they are not there: any value
holding at least ``1 / bins`` of the reference gets a bin of its own, and the remaining values
are split by quantiles across the bins that are left. For `capital_gain` that yields one bin
for the 91.9 % of zeros and nine bins covering the non-zero tail, so a change in how often
gains are reported moves the index.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Shares below this are treated as this value, so that a bin which is empty in one of the two
# periods contributes a large but finite amount instead of an infinity. 1e-6 is well below the
# smallest share a realistic traffic sample can resolve.
EPSILON = 1e-6

# Missing values are a category, not an absence: Phase 2 found missingness in `workclass` and
# `occupation` to be informative (positive rate 0.097 against 0.248), so a change in how often
# fields arrive empty is drift worth seeing.
MISSING_LABEL = "(missing)"

# A numeric value the reference never held, in a feature whose reference was entirely mass
# points. Kept apart from MISSING_LABEL so "arrived empty" and "arrived with a new value" are
# not reported as the same event.
UNSEEN_LABEL = "(unseen)"

STABLE = "stable"
WATCH = "watch"
DRIFT = "drift"


@dataclass(frozen=True)
class NumericBinning:
    """How one numeric feature's reference population is divided into bins.

    Attributes:
        mass_points: Values held by enough of the reference to deserve their own bin.
        edges: Quantile edges covering the values that are not mass points.
    """

    mass_points: tuple[float, ...]
    edges: tuple[float, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        """Every bin label, mass points first, in a stable order."""
        point_labels = tuple(f"= {point:g}" for point in self.mass_points)
        range_labels = tuple(
            f"({low:g}, {high:g}]" for low, high in zip(self.edges, self.edges[1:], strict=False)
        )
        return point_labels + range_labels


def build_numeric_binning(reference: Sequence[float] | np.ndarray, bins: int) -> NumericBinning:
    """Choose bins for a numeric feature from its reference population.

    Values holding at least ``1 / bins`` of the reference become single-value bins; the rest is
    split by quantiles over the bins that remain. See the module docstring for why.

    Args:
        reference: The reference population, missing values already removed.
        bins: Target number of bins.

    Returns:
        The binning to label both periods with.

    Raises:
        ValueError: If the reference is empty or ``bins`` is below 2.
    """
    if bins < 2:
        msg = f"bins must be at least 2, got {bins}"
        raise ValueError(msg)
    values = np.asarray(reference, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        msg = "cannot build a binning from an empty reference"
        raise ValueError(msg)

    uniques, counts = np.unique(values, return_counts=True)
    shares = counts / values.size
    mass_points = tuple(float(value) for value in uniques[shares >= 1.0 / bins])

    remainder = values[~np.isin(values, mass_points)]
    remaining_bins = bins - len(mass_points)
    if remainder.size == 0 or remaining_bins < 1:
        return NumericBinning(mass_points=mass_points, edges=())

    quantiles = np.linspace(0.0, 1.0, remaining_bins + 1)
    edges = np.unique(np.quantile(remainder, quantiles))
    if edges.size < 2:
        # The remainder is a single value as well; it becomes another mass point.
        return NumericBinning(
            mass_points=tuple(sorted({*mass_points, float(edges[0])})),
            edges=(),
        )
    # Open the outer edges so that values beyond the reference's range still land in a bin
    # instead of being dropped, which would silently understate drift.
    opened = edges.astype(float)
    opened[0] = -math.inf
    opened[-1] = math.inf
    return NumericBinning(mass_points=mass_points, edges=tuple(opened))


def label_numeric(values: Sequence[float] | np.ndarray, binning: NumericBinning) -> list[str]:
    """Assign each value to a bin label.

    Args:
        values: The values to label; NaN becomes ``MISSING_LABEL``.
        binning: The binning built from the reference.

    Returns:
        One label per value.
    """
    array = np.asarray(values, dtype=float)
    labels: list[str] = []
    range_labels = binning.labels[len(binning.mass_points) :]
    for value in array:
        if math.isnan(value):
            labels.append(MISSING_LABEL)
            continue
        matched = next((point for point in binning.mass_points if value == point), None)
        if matched is not None:
            labels.append(f"= {matched:g}")
            continue
        if not range_labels:
            # Every reference value was a mass point, so there is no range to place this in. It
            # is a value the reference never held, which is not the same thing as a missing one:
            # giving it its own label keeps it in the index, where a bin absent from the
            # reference contributes strongly, instead of hiding it among the nulls.
            labels.append(UNSEEN_LABEL)
            continue
        index = int(np.searchsorted(np.asarray(binning.edges[1:-1]), value, side="left"))
        labels.append(range_labels[min(index, len(range_labels) - 1)])
    return labels


def label_categorical(values: Iterable[object]) -> list[str]:
    """Turn categorical values into labels, with missing values as their own category."""
    return [MISSING_LABEL if pd.isna(value) else str(value) for value in values]


def shares(labels: Sequence[str]) -> dict[str, float]:
    """Compute each label's share of the population.

    Args:
        labels: Bin labels, one per observation.

    Returns:
        Label to share, summing to 1.0. An empty input gives an empty mapping.
    """
    if not labels:
        return {}
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    total = len(labels)
    return {label: count / total for label, count in counts.items()}


def population_stability_index(
    expected: Mapping[str, float],
    actual: Mapping[str, float],
    epsilon: float = EPSILON,
) -> float:
    """Compare two distributions over the same bins.

    Args:
        expected: Reference shares per bin.
        actual: Current shares per bin.
        epsilon: Floor applied to each share, so an empty bin stays finite.

    Returns:
        The index; 0.0 when the two distributions are identical, growing with divergence. The
        measure is symmetric: swapping the arguments gives the same number.
    """
    if not expected or not actual:
        return 0.0
    total = 0.0
    for label in {*expected, *actual}:
        expected_share = max(expected.get(label, 0.0), epsilon)
        actual_share = max(actual.get(label, 0.0), epsilon)
        total += (actual_share - expected_share) * math.log(actual_share / expected_share)
    return total


def classify(psi: float, watch_threshold: float, drift_threshold: float) -> str:
    """Map an index onto the traffic light.

    Args:
        psi: The index.
        watch_threshold: Below this the population is stable.
        drift_threshold: At or above this the population has drifted.

    Returns:
        ``stable``, ``watch`` or ``drift``.
    """
    if psi >= drift_threshold:
        return DRIFT
    if psi >= watch_threshold:
        return WATCH
    return STABLE
