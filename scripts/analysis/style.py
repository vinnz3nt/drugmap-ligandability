"""Matplotlib styling: one visual system for every figure in this folder.

Static PNGs on a white surface, so: light mode only, no interaction layer,
axis and direct labels carry the values.

Colour roles, following a validated palette:
  - categorical slots are assigned in fixed order and never cycled
  - sequential magnitude is a single blue hue, light -> dark
  - correlation (polarity) is a diverging blue <-> red with a grey midpoint
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# --- categorical slots, fixed order (light surface) -------------------------
SERIES = [
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]

# The two classes every figure here compares.
CLASS_COLORS = {False: "#257de0", True: "#f47230"}
CLASS_LABELS = {False: "not ligandable", True: "ligandable"}

# One colour per probe, taken from the first three slots (all-pairs safe).
PROBE_COLORS = {"KB02": SERIES[0], "KB03": SERIES[1], "KB05": SERIES[2]}

# --- chrome and ink ---------------------------------------------------------
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# --- ramps ------------------------------------------------------------------
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

# Diverging: two hues plus a neutral grey midpoint, equal steps per arm.
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red",
    ["#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd", "#efefef",
     "#f8c9c9", "#ec4647", "#c42728", "#8f1c1d"],
)


def apply() -> None:
    """Install the house style. Call once at the top of each script."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": ["DejaVu Sans"],
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,  # gridlines behind the marks, never across them
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK_SECONDARY,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "figure.dpi": 110,
        }
    )


def titles(ax, title: str, subtitle: str | None = None) -> None:
    """Title plus an optional quieter subtitle line underneath it."""
    ax.set_title(title, pad=22 if subtitle else 10)
    if subtitle:
        # Offset in points, not axes fraction, so the gap holds at any figure size.
        ax.annotate(
            subtitle,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0, 5),
            textcoords="offset points",
            fontsize=8.5,
            color=INK_SECONDARY,
            va="bottom",
            ha="left",
            annotation_clip=False,
        )
