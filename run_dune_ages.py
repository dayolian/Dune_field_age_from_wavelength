#!/usr/bin/env python3
"""
run_dune_ages.py -- the whole dune-age pipeline, in order, in one place.

Estimates the age of a dune field from the spacing of its dunes:

    Sentinel-2 tiles -> FFT -> one hand-verified wavelength per tile
    -> ERA5 wind: sand flux + intermittency along the migration direction
    -> tile_inputs.csv: THE MASTER RECORD, every input, one row per measured tile (733)
    -> spacing converted to years with a growth law fitted to ReSCAL runs
    -> an age per tile and one age per field

Stages 1-7 are DONE: together they produced tile_inputs.csv, which is now the
only input to the ages. They are kept here as the record of how it was made.
The everyday pipeline is just: tile_inputs.csv -> ages -> maps.

This script is the map of the pipeline. Each STAGE below says what it does,
what it reads and writes, and whether it may be rerun. The work itself is
done by the individual scripts it calls, which can also be run by hand.

    python3 run_dune_ages.py --list            # show every stage and its status
    python3 run_dune_ages.py                   # run the everyday stages (ages, maps)
    python3 run_dune_ages.py --stage ages      # run one stage
    python3 run_dune_ages.py --from wind       # run from a stage to the end
    python3 run_dune_ages.py --dry-run         # print the commands, run nothing

STAGE KINDS
    frozen      Done once; its outputs are data, now folded into tile_inputs.csv.
                Rerunning can silently change every downstream number (e.g.
                Earth Engine picks a new scene). Only runs with --allow-frozen.
                Their source spreadsheets are in _archive/ (local only; also in
                git tag archive/dev-full-2026-12-17).
    manual      A person does this (measuring, reviewing). The script prints
                instructions or launches the tool, nothing else.
    repeatable  Safe to rerun at any time; reproduces the same outputs from
                the same inputs.

METHOD
    Intermittency and sand flux come from every above-threshold ERA5 wind hour
    projected (cosine-weighted) onto the dune migration direction ("Method B").
    Migration directions are the manually reviewed ones in migration_review.csv.
    Growth law: linear fit to ReSCAL runs. t0 = Qs/Qr (no hysteresis factor).
    Every measured tile is used; there is no wind-agreement filter.
    The physics is documented in compute_ages.py.

    Cite results/ages_per_field.csv. Per-tile ages: results/ages_per_tile.csv.

All file locations are set in the CONFIG block below.
"""
import argparse
import os
import shlex
import subprocess
import sys

import pandas as pd

# =============================================================================
# CONFIG -- every path the pipeline uses
# =============================================================================
PY = sys.executable

# --- data outside this folder ---
ERA5_DIR = os.path.expanduser("~/Desktop/era5_wind_ts")  # one lat*_lon* folder per point, hourly u10/v10

# --- frozen / human-made inputs (in this folder) ---
KMZ_DIR       = "regions_kmz"                               # field polygons, file name = region name
POINTS_CSV    = "sampling_points_all_regions_8thdeg.csv"    # 1005 sampling points
TILES_DIR     = "tiles_luminance_20m"                       # Sentinel-2 GeoTIFFs, 20 m luminance
FFT_DIAG_DIR  = "outputs_luminance_20m"                     # FFT diagnostic PNGs per tile
TRUTH_XLSX    = "_archive/dune_migration_and_lambda_corrected.xlsx"  # hand measurements; green fill in col D = exclude
WAVELENGTHS   = "final_wavelengths.csv"                     # hand-verified wavelength per tile (733 + stubs)
PHYSICS_XLSX  = "_archive/new_model_age_analysis.xlsx"            # per-point incipient wavelength etc.
REVIEW_CSV    = "migration_review.csv"                      # reviewed migration directions (GUI)

# --- outputs ---
RESULTS_DIR      = "results"
WIND_CSV         = f"{RESULTS_DIR}/intermittency_all_points.csv"  # wind stage, all 1005 points
TILE_INPUTS      = "tile_inputs.csv"                               # MASTER RECORD: the only input to the ages
MAPS_DIR         = "figures"


# =============================================================================
# helpers
# =============================================================================
def run(cmd, dry):
    print("  $ " + " ".join(shlex.quote(c) for c in cmd))
    if not dry:
        subprocess.run(cmd, check=True)


def need(dry, *paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing and dry:
        print(f"  (not present yet: {', '.join(missing)})")
    elif missing:
        raise SystemExit(f"  missing input(s): {', '.join(missing)}")


# =============================================================================
# STAGES, in pipeline order
# =============================================================================
def stage_points(dry):
    """Lay a 0.125-degree grid of sampling points inside each field polygon.

    reads  regions_kmz/*.kmz
    writes sampling_points_all_regions_8thdeg.csv (1005 points, 15 fields)
    Settings are constants at the top of the script (KMZ_FOLDER, STEP, OUT_CSV).
    """
    run([PY, "make_sampling_points_from_kmz_folder.py"], dry)


def stage_imagery(dry):
    """Download a Sentinel-2 tile per point and extract every FFT peak.

    reads  sampling_points_all_regions_8thdeg.csv, Google Earth Engine (project dunefieldage)
    writes tiles_luminance_20m/*.tif, outputs_luminance_20m/*.png,
           results/modes_multimode_allregions_luminance_20m.csv (all candidate peaks)
    Calls download_s2_box_SZA_luminance.py; imports fft_full_geotiff_multimode.py.
    NEVER RERUN: Earth Engine may choose a different scene, which changes the
    imagery and therefore every wavelength. Existing tiles are skipped, but
    treat the tiles folder as data, not a cache.
    """
    run([PY, "run_pipeline_from_points.py", "--points_csv", POINTS_CSV,
         "--out_csv", f"{RESULTS_DIR}/modes_multimode_allregions_luminance_20m.csv",
         "--tiles_dir", TILES_DIR, "--diag_dir", FFT_DIAG_DIR], dry)


def stage_measure(dry):
    """Hand-measure dune spacing and migration direction on every tile.

    writes dune_migration_and_lambda_corrected.xlsx
        col A,B lat, lon      col C region
        col D FFT lambda -- its FILL COLOUR is the exclusion flag: green = exclude
              (no dunes, linear dunes, or imagery too coarse); else measured
        col E migration direction as a compass label (superseded by the review)
        col F hand-measured wavelength, m
    Done: 733 measured, 272 excluded. If Excel re-saves the sheet with theme
    colours instead of RGB, the green flags silently vanish -- the tile count
    checked by the inputs stage (733) is the guard.
    """
    print("  Manual stage: nothing to run. See the docstring above.")


def stage_wavelengths(dry):
    """Pick one FFT wavelength per tile: the peak nearest the hand measurement.

    reads  tiles_luminance_20m/, dune_migration_and_lambda_corrected.xlsx
    writes final_wavelengths.csv  (chosen_lambda_m, hand_lambda_m, confidence, source)
    These picks were verified by hand and are TRUSTED AS DATA -- do not rerun.
    The 8 rows with source = pending_manual_measurement are small fields still
    to be measured; they carry no wavelength and are skipped by the inputs stage.
    """
    run([PY, "measure_wavelengths_nearest.py", "--tiles_dir", TILES_DIR,
         "--truth", TRUTH_XLSX, "--out", WAVELENGTHS, "--tol", "0.25"], dry)


def stage_review(dry):
    """Review the dune migration direction of every tile against imagery and wind.

    reads  tiles, FFT diagnostics, ERA5, final_wavelengths.csv
    writes migration_review.csv (status approved/adjusted/unresolvable, reviewed_mig_deg)
    Done 2026-12-17 for all 733 tiles. To revisit tiles:
        python3 build_review_cache.py      # only if review_cache/ is missing
        python3 migration_review_app.py    # then open http://127.0.0.1:5057
    The line in the GUI points the way dunes migrate TOWARD; the wind rose
    shows where wind blows FROM. Every click is saved immediately.
    Commit migration_review.csv after a review session: it cannot be regenerated.
    """
    print("  Manual stage. Launch the GUI yourself:")
    print("    python3 migration_review_app.py   ->  http://127.0.0.1:5057")


def stage_wind(dry):
    """Wind record per point: threshold, intermittency and sand flux.

    reads  ERA5 hourly u10/v10, dune_migration_and_lambda_corrected.xlsx,
           migration_review.csv (reviewed directions replace col E),
           grain size/density per field (REGION_PROPS in the script)
    writes results/intermittency_all_points.csv  (all 1005 points)
    Used downstream: intermit_cosine_mig_pct and q_cosine_mig_m2s.
    intermit_net_algo_pct is also kept: it is the check value that ties each
    row of the physics spreadsheet to its point (see the inputs stage).
    """
    need(dry, TRUTH_XLSX, REVIEW_CSV, ERA5_DIR)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    run([PY, "reanalyze_intermittency_by_migration.py", "--base", ERA5_DIR,
         "--truth", TRUTH_XLSX, "--migration-review", REVIEW_CSV,
         "--out", WIND_CSV], dry)


def stage_inputs(dry):
    """Assemble tile_inputs.csv, the master record (DONE 2026-12-17; do not rebuild).

    reads  dune_migration_and_lambda_corrected.xlsx, final_wavelengths.csv,
           migration_review.csv, new_model_age_analysis.xlsx (incipient wavelength),
           dunefields_grainsizedensity.xlsx, results/intermittency_all_points.csv
    writes tile_inputs.csv (733 rows; column sources listed in build_tile_inputs.py)
    Joins on exact lat/lon. The physics spreadsheet has no coordinates, so its
    rows are matched by order and every row is verified against its own
    intermittency value; the build stops on any mismatch.
    """
    need(dry, TRUTH_XLSX, WAVELENGTHS, REVIEW_CSV, PHYSICS_XLSX, WIND_CSV)
    run([PY, "build_tile_inputs.py", "--wind", WIND_CSV, "--out", TILE_INPUTS, "--overwrite"], dry)


def stage_ages(dry):
    """Age of every tile, and one age per field.

    reads  tile_inputs.csv (nothing else)
    writes results/ages_per_tile.csv   W, N, t0, age per tile; reason if not aged
           results/ages_per_field.csv  geometric mean, n, 16th-84th pct spread -- cite this
    Expect 712 of 733 tiles aged (12 wind opposes migration, 8 below the
    growth-law intercept, 1 unresolvable direction).
    """
    need(dry, TILE_INPUTS)
    run([PY, "compute_ages.py", "--inputs", TILE_INPUTS, "--outdir", RESULTS_DIR], dry)


def stage_maps(dry):
    """Maps of tile ages, arrows along the reviewed migration direction (optional).

    reads  tile_inputs.csv
    writes figures/age_map_{global,panels}_migration.png
    Coastlines need cartopy, or a world GeoJSON passed with --coastlines.
    """
    need(dry, TILE_INPUTS)
    run([PY, "plot_age_maps.py", "--inputs", TILE_INPUTS, "--outdir", MAPS_DIR], dry)


#             name          kind          function            in default run
STAGES = [
    ("points",      "frozen",     stage_points,      False),
    ("imagery",     "frozen",     stage_imagery,     False),
    ("measure",     "manual",     stage_measure,     False),
    ("wavelengths", "frozen",     stage_wavelengths, False),
    ("review",      "manual",     stage_review,      False),
    ("wind",        "frozen",     stage_wind,        False),
    ("inputs",      "frozen",     stage_inputs,      False),
    ("ages",        "repeatable", stage_ages,        True),
    ("maps",        "repeatable", stage_maps,        True),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [s[0] for s in STAGES]
    ap.add_argument("--list", action="store_true", help="describe every stage and exit")
    ap.add_argument("--stage", nargs="+", choices=names, help="run only these stages")
    ap.add_argument("--from", dest="start", choices=names, help="run from this stage to the end")
    ap.add_argument("--dry-run", action="store_true", help="print commands without running them")
    ap.add_argument("--allow-frozen", action="store_true",
                    help="permit frozen stages to run (they overwrite data)")
    args = ap.parse_args()

    if args.list:
        for i, (name, kind, fn, dflt) in enumerate(STAGES, 1):
            first = fn.__doc__.strip().splitlines()[0]
            print(f"{i}. {name:12s} [{kind}]{'  (default)' if dflt else ''}\n   {first}")
        return

    if args.stage:
        todo = [s for s in STAGES if s[0] in args.stage]
    elif args.start:
        todo = STAGES[names.index(args.start):]
    else:
        todo = [s for s in STAGES if s[3]]

    for name, kind, fn, _ in todo:
        print(f"\n=== {name} [{kind}] ===")
        if kind == "frozen" and not args.allow_frozen:
            print("  skipped: frozen stage (outputs are data). Use --allow-frozen "
                  "only if you mean to regenerate them.")
            continue
        fn(args.dry_run)
    print("\ndone.")


if __name__ == "__main__":
    main()
