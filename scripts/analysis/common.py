"""Shared helpers for the DrugMap ligandability analysis scripts.

The dataset lives on the Hugging Face Hub as a gated repo:
    ymanasa2000/DrugMap_Ligandability
with one config per covalent probe: KB02, KB03, KB05.

Log in once on the ThinkPad before running anything here:
    uv run hf auth login
(and accept the terms on the dataset page in a browser).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DATASET_ID = "ymanasa2000/DrugMap_Ligandability"
PROBES = ("KB02", "KB03", "KB05")
SPLITS = ("train", "validation", "test")

# Repo root = two levels up from scripts/analysis/
ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(os.environ.get("DRUGMAP_FIG_DIR", ROOT / "figures"))
CACHE_DIR = Path(os.environ.get("DRUGMAP_CACHE_DIR", ROOT / "data" / "cache"))

# Columns that are identifiers / metadata rather than model features.
ID_COLUMNS = {
    "Unnamed: 0",
    "site",
    "uniprot_accession",
    "pdb_id",
    "gene_names",
    "entry_name",
    "protein_names",
    "ligand_name",
    "ligand_smiles",
    "residue_number",
}

# Continuous structural descriptors, grouped for readable figures.
FEATURE_GROUPS: dict[str, list[str]] = {
    "solvent_exposure": ["absolute_sasa", "rsa", "depth", "coord_number"],
    "half_sphere": ["hse_up", "hse_down"],
    "backbone_geometry": ["phi", "psi", "alpha", "kappa", "tco"],
    "hydrogen_bonds": ["h_nho1", "h_ohn1", "h_nho2", "h_ohn2"],
}

BINARY_FEATURES = [
    "pocket",
    "interface",
    "basic",
    "acidic",
    "polar",
    "cysteine",
    "structural",
    "aliphatic",
    "aromatic",
]

STRUCT_MOTIFS = [f"struct_motif_{c}" for c in "BEGHIPST"]


def label_column(df: pd.DataFrame, probe: str) -> str:
    """Return the name of the ligandability label column.

    The configs are not consistent: KB02 calls it ``is_active`` while the
    KB03 example on the dataset card names the column after the probe.
    """
    for candidate in ("is_active", probe, probe.lower(), "label"):
        if candidate in df.columns:
            return candidate
    raise KeyError(
        f"No label column found for {probe}. Columns: {sorted(df.columns)}"
    )


def load_probe(probe: str, cache: bool = True) -> pd.DataFrame:
    """Load every split of one probe config as a single DataFrame.

    Adds a ``split`` column and a normalised boolean ``ligandable`` column.
    Parquet copies are cached under ``data/cache/`` so repeat runs are fast
    and do not re-hit the Hub.
    """
    cache_path = CACHE_DIR / f"{probe}.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    from datasets import load_dataset  # imported lazily: slow and optional

    ds = load_dataset(DATASET_ID, probe)

    frames = []
    for split in ds:
        part = ds[split].to_pandas()
        part["split"] = split
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)

    col = label_column(df, probe)
    df["ligandable"] = df[col].astype(bool)
    df["probe"] = probe

    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


def load_all(probes: tuple[str, ...] = PROBES) -> dict[str, pd.DataFrame]:
    """Load each probe, skipping any that fail (e.g. a config that is absent)."""
    out: dict[str, pd.DataFrame] = {}
    for probe in probes:
        try:
            out[probe] = load_probe(probe)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"[warn] could not load {probe}: {type(exc).__name__}: {exc}")
    return out


def numeric_features(df: pd.DataFrame, require_data: bool = True) -> list[str]:
    """Numeric model features: no identifiers, no label, no split bookkeeping.

    With ``require_data=False``, all-NaN columns are kept - the missingness
    figure needs to show a column that is entirely empty.
    """
    drop = ID_COLUMNS | {"ligandable", "split", "probe", "is_active"} | set(PROBES)
    return [
        c
        for c in df.select_dtypes(include="number").columns
        if c not in drop and (not require_data or df[c].notna().any())
    ]


def present(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Filter a wishlist of columns down to those this config actually has."""
    return [c for c in columns if c in df.columns]


def save_fig(fig, name: str, subdir: str | None = None) -> Path:
    """Write a figure to the figures directory and report the path."""
    out_dir = FIG_DIR if subdir is None else FIG_DIR / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  wrote {path}")
    return path
