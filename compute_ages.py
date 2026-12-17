#!/usr/bin/env python3
"""
compute_ages.py -- dune age for every tile, and one age per dune field.

    python3 compute_ages.py                       # reads tile_inputs.csv
    python3 compute_ages.py --inputs tile_inputs.csv --outdir results

Reads ONLY tile_inputs.csv (built by build_tile_inputs.py), which already holds
every number the calculation needs, one row per measured tile. No joins here.

PHYSICS (per tile)
    l0   = incipient_lambda_m / 43.429      field length unit: the model's incipient
                                            wavelength is 43.429 cells
    W    = lambda_m / l0                    modern wavelength in model units
    N    = (W - 110.2) / 8.26e-5            model time to grow to W, from the linear
                                            growth law fitted to ReSCAL runs
                                            (W = 110.2 + 8.26e-5 N)
    t0   = Qs / (Qr * seconds_per_year)     years per model time step;
                                            Qs = 0.125 (model flux), Qr = flux_m2s
    age  = t0 * N / (intermittency_pct/100) years, scaled up because sand only
                                            moves part of the time

    flux_m2s and intermittency_pct are "Method B": every above-threshold ERA5
    hour projected onto the reviewed migration direction (cosine weighting).

A tile gets no age (age_yr blank, reason in not_aged_reason) when:
    no_migration_direction   the one tile reviewed as unresolvable
    wind_opposes_migration   intermittency <= 0: the winds, net of the cosine
                             weighting, push against the reviewed direction
    W_below_intercept        W <= 110.2, below where the linear law starts

FIELD AGE
    Geometric mean of the tile ages in the field (ages span orders of magnitude,
    so the average is taken in log space). Reported with n and the spread:
    16th-84th percentile (the +-1 sigma range if log-ages are normal), min, max.

OUTPUTS
    results/ages_per_tile.csv    one row per tile (733), inputs used + W, N, t0, age
    results/ages_per_field.csv   one row per field -- cite this
"""
import argparse
import os

import numpy as np
import pandas as pd

# ---- model constants ----
MODEL_INCIP = 43.429           # incipient wavelength in the ReSCAL model, cells
QS_MODEL = 0.125               # model sand flux
LIN_M, LIN_B = 8.26e-5, 110.2  # linear growth law W = LIN_B + LIN_M * N
SEC_PER_YR = 31536000.0


def tile_ages(t):
    """Add l0, W, N, t0 and age to a tile_inputs table."""
    d = t.copy()
    d["l0_m"] = d.incipient_lambda_m / MODEL_INCIP
    d["W"] = d.lambda_m / d.l0_m
    d["N_model"] = (d.W - LIN_B) / LIN_M
    d["t0_yr"] = QS_MODEL / (d.flux_m2s * SEC_PER_YR)
    d["age_yr"] = d.t0_yr * d.N_model / (d.intermittency_pct / 100.0)
    d["wind_mig_offset_deg"] = np.abs((d.wind_push_deg - d.mig_deg + 180.0) % 360.0 - 180.0)

    reason = np.select(
        [d.mig_deg.isna(),
         ~(d.intermittency_pct > 0) | ~(d.flux_m2s > 0),
         ~(d.W > LIN_B)],
        ["no_migration_direction", "wind_opposes_migration", "W_below_intercept"],
        default="")
    d["not_aged_reason"] = reason
    d.loc[reason != "", "age_yr"] = np.nan
    return d


def field_ages(d):
    rows = []
    for reg, g in d.groupby("region"):
        a = g.age_yr.dropna().to_numpy()
        la = np.log10(a) if len(a) else np.array([np.nan])
        rows.append(dict(
            region=reg,
            n_tiles=len(g),
            n_aged=len(a),
            age_geomean_yr=10 ** la.mean() if len(a) else np.nan,
            age_median_yr=np.median(a) if len(a) else np.nan,
            age_p16_yr=np.percentile(a, 16) if len(a) else np.nan,
            age_p84_yr=np.percentile(a, 84) if len(a) else np.nan,
            age_min_yr=a.min() if len(a) else np.nan,
            age_max_yr=a.max() if len(a) else np.nan,
            log10_age_sd=la.std(ddof=1) if len(a) > 1 else np.nan,
            n_no_direction=int((g.not_aged_reason == "no_migration_direction").sum()),
            n_wind_opposes=int((g.not_aged_reason == "wind_opposes_migration").sum()),
            n_below_intercept=int((g.not_aged_reason == "W_below_intercept").sum()),
            W_median=g.W.median(),
            lambda_median_m=g.lambda_m.median(),
            intermittency_median_pct=g.intermittency_pct.median(),
            flux_median_m2s=g.flux_m2s.median(),
            wind_mig_offset_median_deg=g.wind_mig_offset_deg.median(),
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default="tile_inputs.csv")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    t = pd.read_csv(args.inputs)
    d = tile_ages(t)
    f = field_ages(d)

    os.makedirs(args.outdir, exist_ok=True)
    tile_cols = ["region", "lat", "lon", "tile_basename", "lambda_m", "incipient_lambda_m",
                 "mig_deg", "wind_push_deg", "wind_mig_offset_deg", "intermittency_pct",
                 "flux_m2s", "l0_m", "W", "N_model", "t0_yr", "age_yr", "not_aged_reason"]
    p_tile = os.path.join(args.outdir, "ages_per_tile.csv")
    p_field = os.path.join(args.outdir, "ages_per_field.csv")
    d[tile_cols].to_csv(p_tile, index=False)
    f.to_csv(p_field, index=False)

    n_aged = int(d.age_yr.notna().sum())
    print(f"{len(d)} tiles read from {args.inputs}; {n_aged} aged")
    for r, n in d.not_aged_reason[d.not_aged_reason != ""].value_counts().items():
        print(f"  not aged, {r}: {n}")
    print(f"\n{'field':24s} {'aged':>9} {'geomean yr':>11} {'16th-84th pct yr':>21}")
    for r in f.itertuples():
        print(f"{r.region:24s} {r.n_aged:>4}/{r.n_tiles:<4} {r.age_geomean_yr:>11.2e} "
              f"{r.age_p16_yr:>10.1e}-{r.age_p84_yr:<10.1e}")
    print(f"\nwrote {p_tile}\nwrote {p_field}")


if __name__ == "__main__":
    main()
