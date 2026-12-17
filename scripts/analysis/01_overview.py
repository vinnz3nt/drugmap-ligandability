"""Overview: how big each probe config is, how the splits divide it, how
balanced the ligandable/not labels are, and how complete the columns are.

    uv run python scripts/analysis/01_overview.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style  # noqa: E402
from common import SPLITS, load_all, numeric_features, save_fig  # noqa: E402

SUBDIR = "01_overview"


def report(frames: dict) -> None:
    """Print the numbers the figures summarise, so the tables exist too."""
    print("\n=== rows per probe and split ===")
    for probe, df in frames.items():
        counts = df["split"].value_counts()
        parts = ", ".join(f"{s}={int(counts.get(s, 0))}" for s in SPLITS)
        print(f"{probe}: total={len(df)}  {parts}  columns={df.shape[1]}")

    print("\n=== label balance (share ligandable) ===")
    for probe, df in frames.items():
        rate = df["ligandable"].mean()
        n_pos = int(df["ligandable"].sum())
        print(f"{probe}: {rate:.1%} ligandable ({n_pos} of {len(df)})")
        for split in SPLITS:
            part = df[df["split"] == split]
            if len(part):
                print(f"    {split:<11} {part['ligandable'].mean():.1%} (n={len(part)})")

    print("\n=== column overlap ===")
    sets = {p: set(df.columns) for p, df in frames.items()}
    shared = set.intersection(*sets.values()) if sets else set()
    print(f"shared by all configs: {len(shared)} columns")
    for probe, cols in sets.items():
        only = cols - shared
        print(f"{probe}: {len(cols)} columns, {len(only)} not in every config")
        if only:
            print(f"    {sorted(only)}")


def fig_split_sizes(frames: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    probes = list(frames)
    x = np.arange(len(probes))
    bottom = np.zeros(len(probes))

    for i, split in enumerate(SPLITS):
        heights = [
            int((frames[p]["split"] == split).sum()) for p in probes
        ]
        ax.bar(
            x,
            heights,
            bottom=bottom,
            width=0.55,
            color=style.SERIES[i],
            label=split,
            linewidth=2,
            edgecolor=style.SURFACE,  # 2px surface gap between segments
        )
        bottom += np.array(heights, dtype=float)

    for xi, total in zip(x, bottom):
        ax.text(xi, total, f"{int(total):,}", ha="center", va="bottom",
                fontsize=9, color=style.INK)

    ax.set_xticks(x, probes)
    ax.set_ylabel("cysteine sites")
    ax.margins(y=0.12)
    ax.legend(loc="upper right")
    style.titles(ax, "Dataset size by probe",
                 "rows per split; the configs are far from equal in size")
    save_fig(fig, "split_sizes", SUBDIR)
    plt.close(fig)


def fig_label_balance(frames: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    probes = list(frames)
    x = np.arange(len(probes))
    width = 0.38

    for i, (flag, label) in enumerate(style.CLASS_LABELS.items()):
        shares = [float((frames[p]["ligandable"] == flag).mean()) * 100 for p in probes]
        bars = ax.bar(x + (i - 0.5) * width, shares, width * 0.94,
                      color=style.CLASS_COLORS[flag], label=label,
                      linewidth=2, edgecolor=style.SURFACE)
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5,
                     color=style.INK)

    ax.set_xticks(x, probes)
    ax.set_ylabel("share of sites (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")
    style.titles(ax, "Class balance per probe",
                 "a cysteine counts as ligandable above 60% probe engagement")
    save_fig(fig, "label_balance", SUBDIR)
    plt.close(fig)


def fig_missingness(frames: dict) -> None:
    """One row per feature, one panel per probe: share of missing values."""
    n = len(frames)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 7), sharey=False)
    axes = np.atleast_1d(axes)

    for ax, (probe, df) in zip(axes, frames.items()):
        feats = numeric_features(df, require_data=False)
        miss = (df[feats].isna().mean() * 100).sort_values()
        ax.barh(np.arange(len(miss)), miss.to_numpy(),
                color=style.PROBE_COLORS.get(probe, style.SERIES[0]), height=0.7)
        ax.set_yticks(np.arange(len(miss)), miss.index, fontsize=7)
        ax.set_xlabel("missing (%)")
        ax.set_xlim(0, max(5.0, float(miss.max()) * 1.25))
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        style.titles(ax, probe, f"{len(df):,} rows, {len(feats)} numeric features")

    fig.suptitle("Missing values by feature", x=0.01, y=0.998, ha="left",
                 va="top", fontsize=12, fontweight="bold", color=style.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save_fig(fig, "missingness", SUBDIR)
    plt.close(fig)


def main() -> None:
    style.apply()
    frames = load_all()
    if not frames:
        raise SystemExit("No configs loaded - check your Hugging Face login.")
    report(frames)
    print("\nfigures:")
    fig_split_sizes(frames)
    fig_label_balance(frames)
    fig_missingness(frames)


if __name__ == "__main__":
    main()
