"""Compare the three probe configs against each other.

  - how many cysteine sites each pair of configs shares
  - where both cover a site, how often the labels agree
  - a standardised effect-size heatmap: feature x probe, ligandable vs not

Site identity differs between configs (KB02 carries uniprot/residue columns,
the KB03 example carries a single ``site`` string), so matching is attempted
on whichever key exists and is reported as missing when it does not.

    uv run python scripts/analysis/04_compare_probes.py
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style  # noqa: E402
from common import load_all, numeric_features, save_fig  # noqa: E402

SUBDIR = "04_probe_comparison"


def site_key(df: pd.DataFrame) -> pd.Series | None:
    """Best available per-site identifier, or None if the config has none."""
    if "site" in df.columns:
        return df["site"].astype(str)
    if {"uniprot_accession", "residue_number"} <= set(df.columns):
        return (
            df["uniprot_accession"].astype(str)
            + "_"
            + df["residue_number"].astype("Int64").astype(str)
        )
    return None


def fig_site_overlap(frames: dict) -> None:
    keys = {p: site_key(df) for p, df in frames.items()}
    usable = {p: set(k.dropna()) for p, k in keys.items() if k is not None}
    missing = [p for p, k in keys.items() if k is None]
    if missing:
        print(f"  [note] no site identifier in: {', '.join(missing)}")
    if len(usable) < 2:
        print("  [note] fewer than two configs carry a site key; "
              "skipping the overlap figure")
        return

    probes = list(usable)
    n = len(probes)
    mat = np.zeros((n, n), dtype=float)
    for i, a in enumerate(probes):
        for j, b in enumerate(probes):
            mat[i, j] = len(usable[a] & usable[b])

    fig, ax = plt.subplots(figsize=(1.6 * n + 4, 1.4 * n + 3.4))
    im = ax.imshow(mat, cmap=style.SEQUENTIAL_BLUE, aspect="equal")
    ax.set_xticks(np.arange(n), probes)
    ax.set_yticks(np.arange(n), probes)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    lo, hi = float(mat.min()), float(mat.max())
    for i in range(n):
        for j in range(n):
            # Ink colour follows the cell's position in the ramp, not its value.
            shade = (mat[i, j] - lo) / (hi - lo) if hi > lo else 0.0
            ax.text(j, i, f"{int(mat[i, j]):,}", ha="center", va="center",
                    fontsize=9,
                    color="#ffffff" if shade > 0.55 else style.INK)

    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.03)
    cbar.ax.set_ylabel("shared sites", color=style.INK_SECONDARY, fontsize=8.5)
    cbar.outline.set_visible(False)
    style.titles(ax, "Cysteine sites shared between probes",
                 "diagonal is each config's own site count")
    fig.tight_layout()
    save_fig(fig, "site_overlap", SUBDIR)
    plt.close(fig)

    print("  label agreement on shared sites:")
    for a, b in combinations(probes, 2):
        la = frames[a].assign(_k=keys[a]).drop_duplicates("_k").set_index("_k")["ligandable"]
        lb = frames[b].assign(_k=keys[b]).drop_duplicates("_k").set_index("_k")["ligandable"]
        common = la.index.intersection(lb.index)
        if len(common) == 0:
            print(f"    {a} vs {b}: no shared sites")
            continue
        agree = float((la[common] == lb[common]).mean())
        both = int((la[common] & lb[common]).sum())
        print(f"    {a} vs {b}: n={len(common):,}  agreement={agree:.1%}  "
              f"ligandable in both={both:,}")


def fig_effect_sizes(frames: dict) -> None:
    """Standardised mean difference (Cohen's d) per feature, per probe."""
    cols: dict[str, pd.Series] = {}
    for probe, df in frames.items():
        feats = numeric_features(df)
        pos = df.loc[df["ligandable"], feats]
        neg = df.loc[~df["ligandable"], feats]
        if not len(pos) or not len(neg):
            continue
        pooled = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
        d = (pos.mean() - neg.mean()) / pooled.replace(0, np.nan)
        cols[probe] = d

    if not cols:
        print("  [note] no usable classes; skipping the effect-size figure")
        return

    table = pd.DataFrame(cols)
    table = table.loc[table.abs().max(axis=1).sort_values(ascending=False).index]
    table = table.dropna(how="all")

    lim = float(np.nanmax(np.abs(table.to_numpy()))) or 1.0
    fig, ax = plt.subplots(figsize=(1.9 * table.shape[1] + 4,
                                    0.3 * len(table) + 2.6))
    im = ax.imshow(table.to_numpy(), cmap=style.DIVERGING,
                   vmin=-lim, vmax=lim, aspect="auto")

    ax.set_xticks(np.arange(table.shape[1]), table.columns)
    ax.set_yticks(np.arange(len(table)), table.index, fontsize=7.5)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(len(table)):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if abs(v) > 0.6 * lim else style.INK)

    cbar = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.02)
    cbar.ax.set_ylabel("Cohen's d", color=style.INK_SECONDARY, fontsize=8.5)
    cbar.outline.set_visible(False)

    style.titles(ax, "Ligandable vs not: standardised difference",
                 "positive (red) = higher in ligandable cysteines; "
                 "sorted by largest absolute effect")
    fig.tight_layout()
    save_fig(fig, "effect_sizes", SUBDIR)
    plt.close(fig)


def main() -> None:
    style.apply()
    frames = load_all()
    if len(frames) < 1:
        raise SystemExit("No configs loaded - check your Hugging Face login.")
    print("\nfigures:")
    fig_site_overlap(frames)
    fig_effect_sizes(frames)


if __name__ == "__main__":
    main()
