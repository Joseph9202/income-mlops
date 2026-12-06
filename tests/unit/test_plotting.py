"""Tests for the shared figure style.

The palette is an accessibility commitment, not decoration: these tests pin the contract that
the EDA notebook and the Phase 5 reports rely on.
"""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib

matplotlib.use("Agg")  # headless backend: tests must not try to open a window

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes

from income_mlops.plotting import (
    SEQUENTIAL,
    SERIES,
    TARGET_COLORS,
    TARGET_LABELS,
    annotate_bars,
    apply_style,
    sequential_cmap,
)

HEX_LENGTH = 7


@pytest.fixture
def axes() -> Iterator[Axes]:
    figure, ax = plt.subplots()
    yield ax
    plt.close(figure)


def test_palette_entries_are_hex_colors() -> None:
    for color in (*SERIES, *SEQUENTIAL):
        assert color.startswith("#")
        assert len(color) == HEX_LENGTH


def test_target_colors_cover_both_classes() -> None:
    assert set(TARGET_COLORS) == {0, 1}
    assert set(TARGET_LABELS) == {0, 1}
    # The two classes must never share a colour.
    assert TARGET_COLORS[0] != TARGET_COLORS[1]


def test_sequential_ramp_is_a_single_hue_ordered_light_to_dark() -> None:
    """A magnitude ramp must darken monotonically, or it misreads as categorical."""
    luminance = [
        int(color[1:3], 16) * 0.299 + int(color[3:5], 16) * 0.587 + int(color[5:7], 16) * 0.114
        for color in SEQUENTIAL
    ]
    assert luminance == sorted(luminance, reverse=True)


def test_apply_style_sets_the_project_defaults() -> None:
    apply_style()
    assert matplotlib.rcParams["axes.spines.top"] is False
    assert matplotlib.rcParams["axes.spines.right"] is False
    assert matplotlib.rcParams["legend.frameon"] is False
    cycle_colors = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    assert cycle_colors == list(SERIES)


def test_sequential_cmap_spans_the_ramp() -> None:
    cmap = sequential_cmap()
    assert cmap.name == "income_blues"
    first, last = cmap(0.0), cmap(1.0)
    # Darkest end must be darker than the lightest end in every RGB channel.
    assert all(last[channel] <= first[channel] for channel in range(3))


def test_annotate_bars_labels_every_bar(axes: Axes) -> None:
    axes.bar(["a", "b", "c"], [0.1, 0.25, 0.5])
    annotate_bars(axes)
    labels = [text.get_text() for text in axes.texts]
    assert labels == ["10%", "25%", "50%"]


def test_annotate_bars_reads_widths_for_horizontal_bars(axes: Axes) -> None:
    axes.barh(["a", "b"], [0.2, 0.4])
    annotate_bars(axes, horizontal=True, fmt="{:.2f}")
    assert [text.get_text() for text in axes.texts] == ["0.20", "0.40"]


def test_annotate_bars_ignores_non_bar_containers(axes: Axes) -> None:
    """A line plot has no bars; annotating must be a no-op rather than an error."""
    axes.errorbar([0, 1], [1, 2], yerr=[0.1, 0.1])
    annotate_bars(axes)
    assert len(axes.texts) == 0
