"""Correlation heatmaps.

Per probe:
  - feature x feature Spearman correlation (clustered by similarity)
  - each feature's correlation with the ligandability label, ranked

    uv run python scripts/analysis/03_correlation.py
    uv run python scripts/analysis/03_correlation.py KB02
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style  # noqa: E402
from common import PROBES, load_probe, numeric_features, save_fig  # noqa: E402

SUBDIR = "03_correlation"
METHOD = "spearman"  # rank-based: these descriptors are mostly non-normal


def _cluster_order(corr: pd.DataFrame) -> list[str]:
    """Order features so correlated ones sit together.

    Uses scipy's hierarchical clustering when available, and falls back to a
    greedy nearest-neighbour walk so the script never hard-depends on scipy.
    """
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        dist = 1 - corr.abs().to_numpy()
        np.fill_diagonal(dist, 0.0)
        dist = (dist + dist.T) / 2
        order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
        return [corr.columns[i] for i in order]
    except Exception:  # noqa: BLE001 - ordering is cosmetic
        remaining = list(corr.columns)
        order = [remaining.pop(0)]
        while remaining:
            last = order[-1]
            nxt = max(remaining, key=lambda c: abs(corr.loc[last, c]))
            remaining.remove(nxt)
            order.append(nxt)
        return order


def fig_feature_matrix(probe: str, df: pd.DataFrame) -> pd.DataFrame:
    feats = numeric_features(df)
    corr = df[feats].corr(method=METHOD)
    order = _cluster_order(corr)
    corr = corr.loc[order, order]

    size = max(7.0, 0.42 * len(order) + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.92))
    im = ax.imshow(corr.to_numpy(), cmap=style.DIVERGING, vmin=-1, vmax=1)

    ax.set_xticks(np.arange(len(order)), order, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(order)), order, fontsize=7)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Annotate only the strong pairs, so the grid stays readable.
    if len(order) <= 32:
        for i in range(len(order)):
            for j in range(len(order)):
                v = corr.iat[i, j]
                if i != j and abs(v) >= 0.6:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=6, color="#ffffff")

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.ax.set_ylabel(f"{METHOD} rho", color=style.INK_SECONDARY, fontsize=8.5)
    cbar.outline.set_visible(False)

    style.titles(ax, f"{probe} - feature correlation",
                 f"{METHOD} rho, clustered; labelled where |rho| >= 0.6")
    fig.tight_layout()
    save_fig(fig, f"{probe}_feature_matrix", SUBDIR)
    plt.close(fig)
    return corr


def fig_label_correlation(probe: str, df: pd.DataFrame) -> pd.Series:
    feats = numeric_features(df)
    y = df["ligandable"].astype(float)
    corr = (
        df[feats]
        .apply(lambda s: s.corr(y, method=METHOD))
        .dropna()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(7.5, max(4.0, 0.26 * len(corr) + 1.5)))
    colors = [style.SERIES[0] if v < 0 else style.SERIES[7] for v in corr]
    ax.barh(np.arange(len(corr)), corr.to_numpy(), color=colors, height=0.7)
    ax.axvline(0, color=style.AXIS, linewidth=0.8)
    span = float(corr.abs().max()) or 0.1
    ax.set_xlim(-span * 1.3, span * 1.3)  # room for the direct labels
    ax.set_yticks(np.arange(len(corr)), corr.index, fontsize=7.5)
    ax.set_xlabel(f"{METHOD} rho with ligandability")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    # Direct-label the handful that actually matter.
    strongest = corr.reindex(corr.abs().sort_values(ascending=False).index[:6])
    for name, v in strongest.items():
        i = list(corr.index).index(name)
        ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right",
                fontsize=7.5, color=style.INK)

    style.titles(ax, f"{probe} - feature vs label",
                 "negative (blue) and positive (red) rank correlation; "
                 "top six labelled")
    fig.tight_layout()
    save_fig(fig, f"{probe}_label_correlation", SUBDIR)
    plt.close(fig)
    return corr


def main(argv: list[str]) -> None:
    style.apply()
    probes = tuple(a.upper() for a in argv[1:]) or PROBES
    for probe in probes:
        try:
            df = load_probe(probe)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] skipping {probe}: {type(exc).__name__}: {exc}")
            continue
        print(f"\n{probe}:")
        fig_feature_matrix(probe, df)
        corr = fig_label_correlation(probe, df)
        print("  strongest label correlations:")
        for name, v in corr.reindex(
            corr.abs().sort_values(ascending=False).index[:8]
        ).items():
            print(f"    {name:<20} {v:+.3f}")


if __name__ == "__main__":
    main(sys.argv)
