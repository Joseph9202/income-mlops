"""Shared figure style, so the EDA notebook and the Phase 5 reports look like one document.

The palette is a validated categorical pair (blue / orange) plus a single-hue blue ramp for
magnitude encodings. It clears colour-vision-deficiency separation (worst all-pairs ΔE 24.7
protan) and 3:1 contrast against the chart surface, so series stay distinguishable in print and
for colourblind readers.
"""

from __future__ import annotations

from typing import Final

import matplotlib as mpl
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.container import BarContainer

# ----------------------------------------------------------------------------- palette
#: Categorical slots, assigned in fixed order and never cycled.
SERIES: Final = ("#2a78d6", "#eb6834")
#: Class-to-colour mapping for the binary target, used consistently in every figure.
TARGET_COLORS: Final = {0: SERIES[0], 1: SERIES[1]}
TARGET_LABELS: Final = {0: "<=50K", 1: ">50K"}

#: Single-hue ramp (light to dark) for continuous magnitude: heatmaps, shares.
SEQUENTIAL: Final = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")

SURFACE: Final = "#fcfcfb"
INK_PRIMARY: Final = "#0b0b0b"
INK_SECONDARY: Final = "#52514e"
INK_MUTED: Final = "#898781"
GRIDLINE: Final = "#e1e0d9"
BASELINE: Final = "#c3c2b7"


def sequential_cmap(name: str = "income_blues") -> LinearSegmentedColormap:
    """Build a continuous colormap from the single-hue ramp.

    Args:
        name: Colormap name.

    Returns:
        A light-to-dark blue colormap suitable for magnitude encodings.
    """
    return LinearSegmentedColormap.from_list(name, SEQUENTIAL)


def apply_style() -> None:
    """Apply the project's matplotlib defaults.

    Grid and axes are recessive, marks are thin, and the top/right spines are removed, so the
    data is the most prominent thing in the figure.
    """
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.8,
            "text.color": INK_PRIMARY,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 8,
            "patch.linewidth": 0,
            "axes.prop_cycle": cycler(color=list(SERIES)),
        }
    )


def annotate_bars(
    ax: Axes,
    *,
    fmt: str = "{:.0%}",
    horizontal: bool = False,
    padding: float = 3.0,
) -> None:
    """Label every bar in an axes directly, so values need no axis lookup.

    Args:
        ax: Axes holding bar containers.
        fmt: Format string applied to each bar's value.
        horizontal: Read widths instead of heights, for horizontal bars.
        padding: Offset in points between the bar end and its label.
    """
    for container in ax.containers:
        if not isinstance(container, BarContainer):
            continue
        values = [bar.get_width() if horizontal else bar.get_height() for bar in container]
        ax.bar_label(
            container,
            labels=[fmt.format(value) for value in values],
            padding=padding,
            fontsize=9,
            color=INK_SECONDARY,
        )
