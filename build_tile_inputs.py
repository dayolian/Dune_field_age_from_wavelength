#!/usr/bin/env python3
"""
build_tile_inputs.py -- how tile_inputs.csv, the MASTER RECORD, was assembled:
one table with every input the age calculation needs, one row per measured
tile (733 rows). Run once on 2026-12-17. The pipeline does not rebuild it;
compute_ages.py reads tile_inputs.csv and nothing else. The source
spreadsheets now live in _archive/.

    python3 build_tile_inputs.py --wind results/intermittency_all_points.csv

Writes tile_inputs.csv. Every column, its units and its source:

  identity
    region, lat, lon          sampling point (dune_migration_and_lambda_corrected.xlsx)
    tile_basename             Sentinel-2 tile name (final_wavelengths.csv)
  wavelength
    lambda_m                  dune wavelength USED for the age: FFT peak nearest the
                              hand measurement, verified by hand (final_wavelengths.csv
                              chosen_lambda_m)
    hand_lambda_m             hand-measured wavelength (truth xlsx col F)
    lambda_confidence         high = FFT peak within 25% of hand value, else low
    lambda_pct_diff_from_hand
  migration direction (deg, 0 = N, clockwise, direction dunes move TOWARD)
    mig_deg                   USED: manually reviewed direction (migration_review.csv);
                              NaN for the one tile reviewed as unresolvable
    mig_original_deg, mig_original_label   original estimate (truth xlsx col E)
    mig_review_status         approved / adjusted / unresolvable
  sand
    grain_density_kgm3, grain_diameter_m   per field (dunefields_grainsizedensity.xlsx)
    incipient_lambda_m        incipient dune wavelength at this point (physics
                              spreadsheet new_model_age_analysis.xlsx col F)
  wind (ERA5 hourly, from reanalyze_intermittency_by_migration.py)
    u_star_cr_ms, U_cr_ms     threshold shear velocity / 10 m wind speed for transport
    n_hours, n_hours_above, pct_hours_above   record length and time above threshold
    intermittency_pct         USED: above-threshold hours weighted by cos(angle between
                              wind push direction and mig_deg), as % of all hours
    flux_m2s                  USED: per-hour sand flux projected onto mig_deg, averaged
                              over above-threshold hours
    wind_push_deg             direction the dominant above-threshold winds push sand
                              (informational only)

HOW ROWS ARE MATCHED
  Everything is joined on exact (lat, lon), except the physics spreadsheet,
  which has no coordinates. Its rows are, within each region, in the same order
  as the wind stage's output (ERA5 folder order) -- the convention it was built
  with. That pairing is VERIFIED on every row: the spreadsheet's own
  intermittency (col O) must equal the wind stage's intermit_net_algo_pct to
  within 0.01 percentage points, or the build stops.
"""
import argparse
import sys

import numpy as np
import openpyxl
import pandas as pd

TRUTH_XLSX = "_archive/dune_migration_and_lambda_corrected.xlsx"
PHYSICS_XLSX = "_archive/new_model_age_analysis.xlsx"
GRAIN_XLSX = "_archive/dunefields_grainsizedensity.xlsx"
WAVELENGTHS = "final_wavelengths.csv"
REVIEW_CSV = "migration_review.csv"
GREEN = "FF92D050"
COMPASS = {'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5, 'E': 90, 'ESE': 112.5,
           'SE': 135, 'SSE': 157.5, 'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5,
           'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5}


def key(lat, lon):
    return (round(float(lat), 3), round(float(lon), 3))


def load_truth():
    ws = openpyxl.load_workbook(TRUTH_XLSX)["Sheet1"]
    hdr = {ws.cell(1, c).value: c for c in range(1, ws.max_column + 1) if ws.cell(1, c).value}
    rows = []
    for r in range(2, ws.max_row + 1):
        lat = ws.cell(r, hdr["lat"]).value
        if lat is None:
            continue
        fill = ws.cell(r, hdr["FFT lambda"]).fill
        tag = fill.start_color.rgb if fill and fill.patternType else "NONE"
        lab = ws.cell(r, hdr["dune migration dir"]).value
        lab = str(lab).strip().upper() if lab else None
        rows.append(dict(region=str(ws.cell(r, hdr["region"]).value), lat=float(lat),
                         lon=float(ws.cell(r, hdr["lon"]).value), excluded=(tag == GREEN),
                         mig_original_label=lab, mig_original_deg=COMPASS.get(lab, np.nan)))
    return pd.DataFrame(rows)


def load_physics_matched(wind):
    """Incipient wavelength per point, matched to (lat, lon) by verified row order."""
    ws = openpyxl.load_workbook(PHYSICS_XLSX, data_only=True)["Sheet1"]
    p = pd.DataFrame([dict(region=str(ws.cell(r, 5).value), incipient_lambda_m=ws.cell(r, 6).value,
                           check_interm=ws.cell(r, 15).value)
                      for r in range(2, ws.max_row + 1) if ws.cell(r, 5).value])
    out = []
    for reg, g in p.groupby("region", sort=False):
        w = wind[wind.region == reg]
        if len(w) != len(g):
            sys.exit(f"physics/wind row count differs for {reg}: {len(g)} vs {len(w)}")
        diff = np.abs(g.check_interm.to_numpy(float) - w.intermit_net_algo_pct.to_numpy(float))
        if (diff >= 0.01).any():
            sys.exit(f"physics rows do not line up for {reg}: {(diff >= 0.01).sum()} rows "
                     f"disagree on intermittency")
        out.append(pd.DataFrame(dict(lat=w.lat.to_numpy(), lon=w.lon.to_numpy(),
                                     incipient_lambda_m=g.incipient_lambda_m.to_numpy(float))))
    out = pd.concat(out)
    print(f"physics: {len(out)} rows matched by row order, all verified against intermittency")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wind", required=True,
                    help="all-points output of reanalyze_intermittency_by_migration.py "
                         "(1005 rows, run with --migration-review)")
    ap.add_argument("--out", default="tile_inputs.csv")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing master record")
    args = ap.parse_args()
    import os
    if os.path.exists(args.out) and not args.overwrite:
        sys.exit(f"{args.out} exists and is the master record; pass --overwrite to replace it")

    wind = pd.read_csv(args.wind)
    if len(wind) != 1005:
        sys.exit(f"--wind must hold all 1005 points (has {len(wind)}); the physics "
                 f"spreadsheet's row order is defined over the full set")
    truth = load_truth()
    phys = load_physics_matched(wind)
    grain = pd.read_excel(GRAIN_XLSX).dropna(subset=["region"])
    grain = grain.rename(columns={"density (kg/m^3)": "grain_density_kgm3",
                                  "diameter (m)": "grain_diameter_m"})
    grain["region"] = grain["region"].astype(str).str.strip()
    wl = pd.read_csv(WAVELENGTHS)
    wl = wl[wl.source == "fft_peak_verified_by_hand"]
    rv = pd.read_csv(REVIEW_CSV)

    t = truth[~truth.excluded].copy()
    print(f"truth: {len(truth)} points, {truth.excluded.sum()} excluded (green), {len(t)} measured")

    def join(df, other, cols, name):
        o = other.copy()
        o["_k"] = [key(a, b) for a, b in zip(o.lat, o.lon)]
        o = o.drop_duplicates("_k").set_index("_k")[cols]
        df["_k"] = [key(a, b) for a, b in zip(df.lat, df.lon)]
        df = df.join(o, on="_k").drop(columns="_k")
        miss = df[cols[0]].isna().sum() if name != "review" else df["mig_review_status"].isna().sum()
        print(f"{name}: matched {len(df) - miss} of {len(df)} on exact lat/lon")
        return df

    wl = wl.rename(columns={"chosen_lambda_m": "lambda_m", "confidence": "lambda_confidence",
                            "pct_diff_from_hand": "lambda_pct_diff_from_hand"})
    t = join(t, wl, ["tile_basename", "lambda_m", "hand_lambda_m", "lambda_confidence",
                     "lambda_pct_diff_from_hand"], "wavelengths")
    rv = rv.rename(columns={"reviewed_mig_deg": "mig_deg", "status": "mig_review_status"})
    t = join(t, rv, ["mig_deg", "mig_review_status"], "review")
    t = join(t, phys, ["incipient_lambda_m"], "physics")
    w = wind.rename(columns={"u_star_cr": "u_star_cr_ms", "U_cr": "U_cr_ms",
                             "n_timesteps": "n_hours", "n_above": "n_hours_above",
                             "intermit_cosine_mig_pct": "intermittency_pct",
                             "q_cosine_mig_m2s": "flux_m2s"})
    w["pct_hours_above"] = 100.0 * w.n_hours_above / w.n_hours
    w["wind_push_deg"] = (w.center_algo_deg + 180.0) % 360.0
    w["_mig_check"] = w.mig_deg
    t = join(t, w, ["u_star_cr_ms", "U_cr_ms", "n_hours", "n_hours_above", "pct_hours_above",
                    "intermittency_pct", "flux_m2s", "wind_push_deg", "_mig_check"], "wind")
    t = t.merge(grain[["region", "grain_density_kgm3", "grain_diameter_m"]], on="region", how="left")

    # consistency checks
    same_mig = np.isclose(t.mig_deg, t._mig_check, equal_nan=True).all()
    if not same_mig:
        sys.exit("wind file was not run with the current migration_review.csv directions")
    if t.grain_density_kgm3.isna().any():
        sys.exit("a region has no grain properties")
    if len(t) != 733 or t.lambda_m.isna().any() or t.incipient_lambda_m.isna().any():
        sys.exit(f"expected 733 complete rows, got {len(t)}")

    cols = ["region", "lat", "lon", "tile_basename",
            "lambda_m", "hand_lambda_m", "lambda_confidence", "lambda_pct_diff_from_hand",
            "mig_deg", "mig_original_deg", "mig_original_label", "mig_review_status",
            "grain_density_kgm3", "grain_diameter_m", "incipient_lambda_m",
            "u_star_cr_ms", "U_cr_ms", "n_hours", "n_hours_above", "pct_hours_above",
            "intermittency_pct", "flux_m2s", "wind_push_deg"]
    t = t[cols].sort_values(["region", "lat", "lon"]).reset_index(drop=True)
    t.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(t)} tiles x {len(cols)} columns, all checks passed")


if __name__ == "__main__":
    main()
