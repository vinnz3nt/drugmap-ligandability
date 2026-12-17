"""Feature distributions, split by label.

For each probe:
  - small multiples of every continuous descriptor, ligandable vs not
  - the binary structural flags as a rate-per-class comparison

    uv run python scripts/analysis/02_distributions.py            # all probes
    uv run python scripts/analysis/02_distributions.py KB03        # one probe
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style  # noqa: E402
from common import (  # noqa: E402
    BINARY_FEATURES,
    FEATURE_GROUPS,
    PROBES,
    STRUCT_MOTIFS,
    load_probe,
    numeric_features,
    present,
    save_fig,
)

SUBDIR = "02_distributions"


def _ordered_features(df) -> list[str]:
    """Continuous descriptors only, grouped first; 0/1 flags get their own figure."""
    flags = set(BINARY_FEATURES) | set(STRUCT_MOTIFS)
    ordered: list[str] = []
    for cols in FEATURE_GROUPS.values():
        ordered += [c for c in present(df, cols) if c not in flags]
    for col in numeric_features(df):
        if col not in ordered and col not in flags:
            ordered.append(col)
    return ordered


def fig_histograms(probe: str, df) -> None:
    feats = _ordered_features(df)
    ncols = 4
    nrows = math.ceil(len(feats) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, feats):
        series = df[col].dropna()
        if series.nunique() <= 1:
            ax.set_visible(False)
            continue
        lo, hi = np.percentile(series, [0.5, 99.5])
        if lo == hi:
            lo, hi = series.min(), series.max()
        bins = np.linspace(lo, hi, 31)

        for flag, label in style.CLASS_LABELS.items():
            vals = df.loc[df["ligandable"] == flag, col].dropna()
            if not len(vals):
                continue
            ax.hist(
                vals,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=style.CLASS_COLORS[flag],
                label=label,
            )
        ax.set_title(col, fontsize=9.5, pad=6)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)

    for ax in axes[len(feats):]:
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2,
               bbox_to_anchor=(0.995, 1.0))
    fig.suptitle(
        f"{probe} - continuous feature distributions by label",
        x=0.01, y=0.998, ha="left", va="top",
        fontsize=12, fontweight="bold", color=style.INK,
    )
    fig.text(0.01, 0.978, f"density, {len(df):,} cysteine sites; "
             "axes clipped to the 0.5-99.5 percentile range",
             fontsize=8.5, color=style.INK_SECONDARY, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.962))
    save_fig(fig, f"{probe}_histograms", SUBDIR)
    plt.close(fig)


def fig_binary_flags(probe: str, df) -> None:
    cols = present(df, BINARY_FEATURES + STRUCT_MOTIFS)
    if not cols:
        return
    fig, ax = plt.subplots(figsize=(max(8.0, 0.45 * len(cols) + 2), 4.4))
    x = np.arange(len(cols))
    width = 0.38

    for i, (flag, label) in enumerate(style.CLASS_LABELS.items()):
        subset = df[df["ligandable"] == flag]
        rates = [float(subset[c].astype(float).mean()) * 100 for c in cols]
        ax.bar(x + (i - 0.5) * width, rates, width * 0.94,
               color=style.CLASS_COLORS[flag], label=label,
               linewidth=2, edgecolor=style.SURFACE)

    ax.set_xticks(x, cols, rotation=30, ha="right")
    ax.set_ylabel("share of sites (%)")
    ax.legend(loc="upper right")
    style.titles(ax, f"{probe} - structural flags by label",
                 "share of cysteines carrying each flag, within each class")
    save_fig(fig, f"{probe}_binary_flags", SUBDIR)
    plt.close(fig)


def main(argv: list[str]) -> None:
    style.apply()
    probes = tuple(a.upper() for a in argv[1:]) or PROBES
    for probe in probes:
        try:
            df = load_probe(probe)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] skipping {probe}: {type(exc).__name__}: {exc}")
            continue
        print(f"\n{probe}: {len(df):,} rows")
        fig_histograms(probe, df)
        fig_binary_flags(probe, df)


if __name__ == "__main__":
    main(sys.argv)
