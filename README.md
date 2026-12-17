# Dune field age from wavelength

Estimates how long a desert dune field has been growing, from the spacing
(wavelength) of its dunes.

1. A Sentinel-2 tile is taken at each point of a 1/8° grid inside 15 dune fields.
2. A 2D FFT of each tile gives candidate wavelengths. For each tile, the peak
   nearest a hand measurement is chosen and checked by hand.
3. ERA5 hourly winds at each point give the sand flux and intermittency (the
   fraction of time sand moves) along the dune migration direction.
4. The wavelength is converted to model time with a growth law fitted to
   ReSCAL dune simulations. Flux and intermittency then convert model time
   to years.

This gives an age for each tile and one age per field.

> These ages estimate how long the dune *pattern* has been coarsening. They are
> not burial ages: OSL dates the last burial of the sampled sand. The two
> measure different things and are not expected to agree.

## Quick start

```bash
python3 run_dune_ages.py             # ages + maps from tile_inputs.csv (a few seconds)
python3 run_dune_ages.py --list      # every stage, in order, with what it reads and writes
```

Results: **`results/ages_per_field.csv`** (one age per field) and
`results/ages_per_tile.csv`.

## Pipeline

`run_dune_ages.py` is the map of the pipeline. Each stage's docstring lists its
inputs and outputs. Stages 1–7 are done: they produced **`tile_inputs.csv`, the
master record**, which is the only input to the ages. They are kept as the
record of how it was made. Their source spreadsheets are in the git tag
`archive/dev-full-2026-12-17`.

| # | Stage | Kind | Script | Writes |
|---|-------|------|--------|--------|
| 1 | points | frozen | `make_sampling_points_from_kmz_folder.py` | `sampling_points_all_regions_8thdeg.csv` (1005 points) |
| 2 | imagery | frozen | `run_pipeline_from_points.py` (uses `download_s2_box_SZA_luminance.py`, `fft_full_geotiff_multimode.py`) | `tiles_luminance_20m/`, `outputs_luminance_20m/` |
| 3 | measure | manual | — | `dune_migration_and_lambda_corrected.xlsx` (733 measured, 272 excluded by green fill) |
| 4 | wavelengths | frozen | `measure_wavelengths_nearest.py` | `final_wavelengths.csv` (hand-verified; do not rerun) |
| 5 | review | manual | `build_review_cache.py`, `migration_review_app.py` | `migration_review.csv` (reviewed migration directions) |
| 6 | wind | frozen | `reanalyze_intermittency_by_migration.py` | `results/intermittency_all_points.csv` |
| 7 | inputs | frozen | `build_tile_inputs.py` | **`tile_inputs.csv`**: the master record, one row per tile |
| 8 | ages | repeatable | `compute_ages.py` | `results/ages_per_tile.csv`, `results/ages_per_field.csv` |
| 9 | maps | repeatable | `plot_age_maps.py` | `figures/` |

**Frozen** stages ran once and their outputs are now data. In particular,
rerunning the imagery download can pick different scenes and change every
wavelength.

### Intermediate hand-validation files

Two files in the root are records of hand-validation steps whose results are
already in `tile_inputs.csv`. The ages do not read them; they are kept as the
record of that work.

- `final_wavelengths.csv`: for each tile, the FFT peak nearest the hand
  measurement, checked by hand. It became `lambda_m`, `hand_lambda_m`,
  `lambda_confidence` and `lambda_pct_diff_from_hand`.
- `migration_review.csv`: the migration direction of every tile, reviewed
  in the GUI (`migration_review_app.py`). It became `mig_deg` and
  `mig_review_status`.

## tile_inputs.csv: the master record

Every number the age calculation uses, for the 733 measured tiles, in one
table. The pipeline never rewrites it. Its columns and their sources are documented at the top of
`build_tile_inputs.py`.

It was assembled once from the hand measurements, the hand-verified FFT
wavelengths, the reviewed migration directions, the externally calculated
incipient wavelengths (`new_model_age_analysis.xlsx`), the grain properties
and the ERA5 wind analysis. Every source was joined on exact lat/lon except
the incipient-wavelength spreadsheet, which has no coordinates. Its rows were
matched by order, and every match was verified against the spreadsheet's own
intermittency value.

## Physics (`compute_ages.py`)

```
l0  = incipient_lambda / 43.429          model length unit, m
W   = lambda / l0                        modern wavelength in model units
N   = (W - 110.2) / 8.26e-5              linear growth law fitted to ReSCAL runs
t0  = 0.125 / (Qr * seconds_per_year)    years per model time unit
age = t0 * N / intermittency
```

`Qr` and the intermittency come from each above-threshold ERA5 hour,
cosine-projected onto the reviewed migration direction. A field's age is the
geometric mean of its tile ages, reported with n and the 16th–84th percentile
spread.

## Data not in git

The imagery (`tiles_luminance_20m/`, `outputs_luminance_20m/`), the review
image cache and the ERA5 time series (`~/Desktop/era5_wind_ts/`, one folder
per point) are too large for git. Nothing else backs them up.
`tile_inputs.csv` is tracked, so the ages need none of them.

## ReSCAL growth law

`model_fft_analysis.py` measures the dominant wavelength through time in the
ReSCAL simulation frames in `model_images/`. The growth-law coefficients in
`compute_ages.py` come from a fit to those wavelengths.
