# Exploratory analysis

Basic data-distribution figures for the `ymanasa2000/DrugMap_Ligandability`
dataset: one config per covalent probe (KB02, KB03, KB05), each labelling
cysteine sites as ligandable or not.

## Setup (Ubuntu / ThinkPad)

```bash
uv sync                 # installs pandas, matplotlib, datasets, pyarrow, scipy
uv run hf auth login    # the dataset repo is gated; accept its terms in a browser too
```

## Run

```bash
uv run python scripts/analysis/run_all.py          # everything
uv run python scripts/analysis/02_distributions.py KB03   # one script, one probe
```

Figures land in `figures/<script>/*.png`; the printed tables go to stdout.
Override the output and cache locations with `DRUGMAP_FIG_DIR` and
`DRUGMAP_CACHE_DIR`.

## What each script produces

| Script | Figures |
|---|---|
| `01_overview.py` | rows per split, class balance per probe, missing values per feature |
| `02_distributions.py` | per-probe small multiples of every continuous descriptor by label; structural flag rates by label |
| `03_correlation.py` | per-probe feature × feature Spearman heatmap (clustered); feature-vs-label correlation ranking |
| `04_compare_probes.py` | shared-site heatmap and label agreement across probes; feature × probe effect-size heatmap (Cohen's d) |

`common.py` loads and caches the data (one Parquet file per probe under
`data/cache/`) and normalises the inconsistent label column: KB02 names it
`is_active`, while the KB03 example names it after the probe. `style.py` holds
the shared matplotlib theme and the colour roles.

## Notes on the data

- The configs are not the same size — KB02 is roughly 6.5k rows, KB03 roughly
  1.4k — and they do not carry the same columns, so treat cross-probe
  comparisons as provisional until you have checked the schemas yourself with
  `01_overview.py`.
- A cysteine counts as ligandable above 60% probe engagement
  (isoTOP-ABPP / iso-TMT, Takahashi et al. 2024).
- All figures are static PNGs on a white surface: two-class comparisons use a
  fixed blue/orange pair, magnitude uses a single blue ramp, and correlations
  use a blue–grey–red diverging ramp with a neutral midpoint.
