#!/usr/bin/env python3
"""
build_review_cache.py

Pre-generates the tile image + wind rose PNG for every measured point in
final_wavelengths.csv, and the review queue CSV that
migration_review_app.py reads/writes. Run once before launching the app;
rerun (safe, skips existing files) if new points get measured later.

Reuses the FFT diagnostic PNGs Alana's own pipeline already produced in
outputs_luminance_20m/ -- those are not regenerated here.
"""
import os
import glob
import numpy as np
import pandas as pd
import openpyxl
from osgeo import gdal
gdal.UseExceptions()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ERA5_BASE = os.path.expanduser("~/Desktop/era5_wind_ts")
TILE_DIR = "tiles_luminance_20m"
FFT_DIR = "outputs_luminance_20m"
CACHE_DIR = "review_cache"
QUEUE_CSV = "migration_review.csv"

Z_MEAS, KAPPA, Z0, RHO_AIR, A_THR, G, GAMMA = 10.0, 0.4, 1e-3, 1.225, 0.0123, 9.81, 0.0003
REGION_PROPS = {
    "AlNafudDesert": (2650.0, 0.00038), "Chad": (2650.0, 0.000125),
    "GrandErgOccidental": (2650.0, 0.0002), "GrandErgOrientalAlgeria": (2650.0, 0.00016),
    "Karakum": (2680.0, 0.000219), "LencoisMaranhensesBrazil": (2650.0, 0.000266),
    "LutDesert": (2650.0, 0.00018), "Namib": (2650.0, 0.0002),
    "RegistanDesert": (2640.0, 0.00017), "RubAlKhali": (2650.0, 0.000153),
    "Taklamakan": (2550.0, 0.000118), "Tengger": (2670.0, 0.0003),
    "Thar": (2660.0, 0.00018), "WesternSahara": (2650.0, 0.00023),
    "WhiteSands": (2300.0, 0.0004),
}
COMPASS = {'N':0,'NNE':22.5,'NE':45,'ENE':67.5,'E':90,'ESE':112.5,
           'SE':135,'SSE':157.5,'S':180,'SSW':202.5,'SW':225,'WSW':247.5,
           'W':270,'WNW':292.5,'NW':315,'NNW':337.5}


def load_migration_labels(xlsx):
    wb = openpyxl.load_workbook(xlsx)
    ws = wb["Sheet1"]
    out = {}
    for r in range(2, ws.max_row + 1):
        lat = ws.cell(row=r, column=1).value
        if lat is None:
            continue
        lon = ws.cell(row=r, column=2).value
        mig = ws.cell(row=r, column=5).value
        label = str(mig).strip().upper() if mig else None
        out[(round(float(lat), 2), round(float(lon), 2))] = label
    return out


def tile_png(tif_path, out_path):
    """Full-bleed, no margin -- image content fills the frame edge to edge
    so a JS overlay can use the displayed <img> box directly as the
    coordinate frame, no offset correction needed."""
    ds = gdal.Open(tif_path)
    arr = ds.GetRasterBand(1).ReadAsArray().astype(float)
    lo, hi = np.nanpercentile(arr, [1, 99])
    arr_s = np.clip((arr - lo) / (hi - lo), 0, 1)
    h, w = arr_s.shape
    fig = plt.figure(figsize=(5, 5 * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr_s, cmap="gray", origin="upper", aspect="auto")
    ax.axis("off")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _bare_rose(theta, vals, rmax, color, out_path):
    """Full-bleed square polar bars, no title/legend/ticks/direction lines --
    those are drawn client-side as an SVG overlay so the circle's centre and
    radius are exactly (50%,50%) and 50% of the rendered image box, always."""
    width = theta[1] - theta[0] if len(theta) > 1 else np.radians(10)
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_axes([0, 0, 1, 1], projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.bar(theta, vals, width=width * 0.9, color=color, edgecolor="white", linewidth=0.2)
    ax.set_ylim(0, max(rmax, 1e-9))
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.grid(True, color="#444", linewidth=0.4)
    ax.spines["polar"].set_visible(False)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def rose_png(lat, lon, rho_s, d, out_path_combined, out_path_zoom):
    """Returns (pct_above_threshold, wrote_zoom_bool)."""
    folder = os.path.join(ERA5_BASE, f"lat{lat:.2f}_lon{lon:.2f}")
    files = sorted(glob.glob(f"{folder}/era5_wind_*.csv"))
    us, vs = [], []
    for f in files:
        df = pd.read_csv(f, usecols=["u10", "v10"])
        us.append(df["u10"].to_numpy()); vs.append(df["v10"].to_numpy())
    u10, v10 = np.concatenate(us), np.concatenate(vs)
    spd = np.sqrt(u10**2 + v10**2)
    wdir = (270.0 - np.degrees(np.arctan2(v10, u10))) % 360.0
    sigma = rho_s / RHO_AIR
    u_star_cr = (A_THR * (sigma*G*d + GAMMA/(RHO_AIR*d)))**0.5
    U_cr = (u_star_cr/KAPPA) * np.log(Z_MEAS/Z0)
    above = spd >= U_cr
    pct_above = float(np.round(100 * above.mean(), 1))

    nbins = 36
    edges = np.linspace(0, 360, nbins + 1)
    theta = np.radians(0.5 * (edges[:-1] + edges[1:]))
    all_pct, _ = np.histogram(wdir, bins=edges); all_pct = 100 * all_pct / len(wdir)
    abv_pct, _ = np.histogram(wdir[above], bins=edges); abv_pct = 100 * abv_pct / len(wdir)

    # combined: both series on the same (all-hours) scale
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_axes([0, 0, 1, 1], projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    w = (edges[1] - edges[0]) * np.pi / 180 * 0.9
    ax.bar(theta, all_pct, width=w, color="#9fb8c8", edgecolor="white", linewidth=0.2)
    ax.bar(theta, abv_pct, width=w, color="#c0392b", edgecolor="white", linewidth=0.2)
    ax.set_ylim(0, max(all_pct.max() * 1.15, 1e-9))
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.grid(True, color="#444", linewidth=0.4)
    ax.spines["polar"].set_visible(False)
    fig.savefig(out_path_combined, dpi=120)
    plt.close(fig)

    wrote_zoom = False
    if pct_above < 10.0 and abv_pct.max() > 0:
        _bare_rose(theta, abv_pct, abv_pct.max() * 1.15, "#c0392b", out_path_zoom)
        wrote_zoom = True

    return pct_above, wrote_zoom


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    fw = pd.read_csv("final_wavelengths.csv")
    meas = fw[fw.source == "fft_peak_verified_by_hand"].copy()
    mig_map = load_migration_labels("_archive/dune_migration_and_lambda_corrected.xlsx")

    prior = {}
    if os.path.exists(QUEUE_CSV):
        old = pd.read_csv(QUEUE_CSV, dtype=str)
        for r in old.itertuples():
            prior[(r.region, round(float(r.lat), 3), round(float(r.lon), 3))] = dict(
                reviewed_label=r.reviewed_label or "", reviewed_mig_deg=r.reviewed_mig_deg or "",
                status=r.status or "pending", note=r.note or "")
        print(f"preserving review progress for {sum(1 for v in prior.values() if v['status'] != 'pending')} "
              f"already-reviewed tiles")

    rows = []
    n = len(meas)
    for i, r in enumerate(meas.itertuples(), 1):
        if i % 50 == 0:
            print(f"{i}/{n}")
        tb = r.tile_basename
        label = mig_map.get((round(r.lat, 2), round(r.lon, 2)))
        mig_deg = COMPASS.get(label) if label else None
        rho_s, d = REGION_PROPS[r.region]

        tif = f"{TILE_DIR}/{tb}.tif"
        tile_out = f"{CACHE_DIR}/{tb}_tile.png"
        rose_out = f"{CACHE_DIR}/{tb}_rose.png"
        rose_zoom_out = f"{CACHE_DIR}/{tb}_rose_zoom.png"

        try:
            tile_png(tif, tile_out)
            above_pct, wrote_zoom = rose_png(r.lat, r.lon, rho_s, d, rose_out, rose_zoom_out)
        except Exception as e:
            print(f"  FAILED {tb}: {e}")
            continue

        prev = prior.get((r.region, round(r.lat, 3), round(r.lon, 3)), {})
        rows.append(dict(
            region=r.region, lat=r.lat, lon=r.lon, tile_basename=tb,
            original_label=label or "", original_mig_deg=mig_deg if mig_deg is not None else "",
            reviewed_label=prev.get("reviewed_label", ""),
            reviewed_mig_deg=prev.get("reviewed_mig_deg", ""),
            status=prev.get("status", "pending"), note=prev.get("note", ""),
            chosen_lambda_m=r.chosen_lambda_m, confidence=r.confidence,
            pct_above_threshold=above_pct, has_zoom=wrote_zoom,
        ))

    out = pd.DataFrame(rows)
    out.to_csv(QUEUE_CSV, index=False)
    print(f"\nwrote {len(out)} rows to {QUEUE_CSV}")


if __name__ == "__main__":
    main()
