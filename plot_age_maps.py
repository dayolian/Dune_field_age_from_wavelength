#!/usr/bin/env python3
"""
plot_age_maps.py

Maps of tile ages. Each tile is an arrow coloured by its age (log scale).
By default the arrow points the way the dunes migrate (the reviewed direction,
mig_deg); --arrows wind points it the way the dominant ERA5 winds push sand.

Two figures: a global overview, and a grid of per-field panels.

Ages come from compute_ages.tile_ages() applied to tile_inputs.csv, so the
numbers are identical to results/ages_per_tile.csv. No constants are redefined.

Cartopy is used for coastlines if it is installed, and quietly skipped if not.

Usage:
    python3 plot_age_maps.py --inputs tile_inputs.csv --outdir figures
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# paper figure: nothing below 8pt. Set a generous baseline for anything
# not sized explicitly below.
matplotlib.rcParams.update({
    "font.size": 12,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.weight": "bold",
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titleweight": "bold",
})
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from compute_ages import tile_ages, LIN_B

from matplotlib.ticker import FuncFormatter
from matplotlib.collections import LineCollection

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except Exception:
    HAVE_CARTOPY = False

CMAP = "viridis"
LAND = "#e8dcc0"
OCEAN = "#cfe6f5"
COAST = "#5a5a5a"

_WORLD = None
COASTLINES_PATH = None


def world_outlines():
    """Continent/country outlines as a list of Nx2 lon/lat arrays, or None.

    Only used when cartopy is absent. Reads a GeoJSON with the plain json
    module, so it needs no geospatial libraries at all -- geopandas and fiona
    are bypassed entirely. Point the COASTLINES env var (or --coastlines) at a
    world GeoJSON; get one with:

      curl -L -o ~/Desktop/world.geojson \
        https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson
      export COASTLINES=~/Desktop/world.geojson
    """
    global _WORLD
    if _WORLD is not None:
        return _WORLD if len(_WORLD) else None

    path = COASTLINES_PATH or os.environ.get("COASTLINES")
    if path:
        path = os.path.expanduser(path)
    if not path or not os.path.exists(path):
        _WORLD = []
        return None

    import json
    try:
        with open(path) as fh:
            gj = json.load(fh)
    except Exception as e:
        print(f"  could not read {path}: {e}")
        _WORLD = []
        return None

    rings = []
    feats = gj.get("features", [gj]) if isinstance(gj, dict) else []
    for feat in feats:
        geom = feat.get("geometry") or feat
        t, co = geom.get("type"), geom.get("coordinates")
        if t == "Polygon":
            polys = [co]
        elif t == "MultiPolygon":
            polys = co
        else:
            continue
        for poly in polys:
            for ring in poly:
                a = np.asarray(ring, dtype=float)
                if a.ndim == 2 and a.shape[1] >= 2 and len(a) > 2:
                    rings.append(a[:, :2])
    _WORLD = rings
    return rings if rings else None


def deg_formatter(axis):
    """Tick labels like 30°N / 15°W."""
    pos, neg = ("N", "S") if axis == "y" else ("E", "W")
    def f(v, _):
        h = pos if v >= 0 else neg
        return f"{abs(v):g}\u00b0{h}"
    return FuncFormatter(f)


def build_tiles(args):
    """Per-tile ages with lat/lon and the arrow bearing."""
    d = tile_ages(pd.read_csv(args.inputs))
    d = d[d["age_yr"].notna()].copy()
    d["arrow_deg"] = d["mig_deg"] if args.arrows == "migration" else d["wind_push_deg"]
    d["logage"] = np.log10(d["age_yr"])
    return d


def draw_arrows(ax, df, norm, scale, width, edge=False):
    """Quiver of compass-bearing arrows coloured by log10 age."""
    ang = np.radians(df["arrow_deg"].to_numpy())
    u, v = np.sin(ang), np.cos(ang)      # bearing: 0=N, 90=E
    kw = dict(angles="uv", scale=scale, scale_units="width",
              width=width, cmap=CMAP, norm=norm, pivot="middle", zorder=3)
    if edge:
        kw.update(edgecolor="k", linewidth=0.3)
    if HAVE_CARTOPY and hasattr(ax, "projection"):
        kw["transform"] = ccrs.PlateCarree()
    return ax.quiver(df["lon"].to_numpy(), df["lat"].to_numpy(), u, v,
                     df["logage"].to_numpy(), **kw)


def style_axes(ax, lons, lats, pad_frac=0.12):
    """Lat/lon axes with a physically sensible aspect ratio."""
    lo0, lo1 = float(np.min(lons)), float(np.max(lons))
    la0, la1 = float(np.min(lats)), float(np.max(lats))
    dx = max(lo1 - lo0, 0.5); dy = max(la1 - la0, 0.5)
    px, py = dx * pad_frac, dy * pad_frac
    ax.set_xlim(lo0 - px, lo1 + px)
    ax.set_ylim(la0 - py, la1 + py)
    mid = np.radians((la0 + la1) / 2.0)
    # 1 deg lat is ~1/cos(lat) times longer than 1 deg lon on the ground
    ax.set_aspect(1.0 / max(np.cos(mid), 0.2))
    rings = world_outlines()
    if rings:
        ax.add_collection(LineCollection(rings, colors=COAST, linewidths=0.5,
                                         zorder=0))
    ax.xaxis.set_major_formatter(deg_formatter("x"))
    ax.yaxis.set_major_formatter(deg_formatter("y"))
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.tick_params(labelsize=10)


def add_colorbar(fig, norm, label, cax=None, ax=None):
    sm = ScalarMappable(norm=norm, cmap=CMAP); sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, ax=ax, fraction=0.025, pad=0.02,
                      extend="both")
    lo, hi = int(np.floor(norm.vmin)), int(np.ceil(norm.vmax))
    ticks = list(range(lo, hi + 1))
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"$10^{{{t}}}$" for t in ticks])
    cb.ax.tick_params(labelsize=14)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    cb.set_label(label, fontsize=16, fontweight="bold")
    return cb


def cartopy_axes(ax, lons, lats, pad, label_size=10, labels=True):
    """Coastlines, land/ocean fill and lat/lon gridlines.

    labels=False draws plain (unlabelled) gridlines, which avoids cartopy's
    labelled-gridliner transform that goes singular on very small panels.
    """
    ax.add_feature(cfeature.OCEAN, facecolor=OCEAN, zorder=0)
    ax.add_feature(cfeature.LAND, facecolor=LAND, zorder=0)
    ax.add_feature(cfeature.COASTLINE, edgecolor=COAST, linewidth=0.6, zorder=2)
    ax.add_feature(cfeature.BORDERS, edgecolor=COAST, linewidth=0.25,
                   alpha=0.5, zorder=2)
    ax.add_feature(cfeature.LAKES, facecolor=OCEAN, edgecolor=COAST,
                   linewidth=0.3, zorder=1)
    lo0, lo1 = float(np.min(lons)), float(np.max(lons))
    la0, la1 = float(np.min(lats)), float(np.max(lats))
    # enforce a minimum span so single-point (or nearly colinear) regions
    # don't collapse the extent to zero width, which makes cartopy's
    # gridline transform singular and crashes the draw.
    MIN_SPAN = 1.0
    if lo1 - lo0 < MIN_SPAN:
        cx = (lo0 + lo1) / 2.0
        lo0, lo1 = cx - MIN_SPAN / 2.0, cx + MIN_SPAN / 2.0
    if la1 - la0 < MIN_SPAN:
        cy = (la0 + la1) / 2.0
        la0, la1 = cy - MIN_SPAN / 2.0, cy + MIN_SPAN / 2.0
    dx = max(lo1 - lo0, 0.5) * pad
    dy = max(la1 - la0, 0.5) * pad
    ax.set_extent([lo0 - dx, lo1 + dx, la0 - dy, la1 + dy],
                  crs=ccrs.PlateCarree())
    if not labels:
        # plain gridlines only -- no labelled gridliner, so no singular
        # transform on tiny single-point panels
        return ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4,
                            color="gray", linestyle=":")
    try:
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.4,
                          color="gray", linestyle=":")
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": label_size, "weight": "bold"}
        gl.ylabel_style = {"size": label_size, "weight": "bold"}
        return gl
    except Exception:
        return ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4,
                            color="gray", linestyle=":")


def plot_global(d, norm, outpath, title):
    if HAVE_CARTOPY:
        fig = plt.figure(figsize=(16, 8))
        ax = plt.axes(projection=ccrs.PlateCarree())
        cartopy_axes(ax, d.lon, d.lat, pad=0.10, label_size=14)
    else:
        fig = plt.figure(figsize=(16, 8))
        ax = plt.axes()
        style_axes(ax, d.lon, d.lat, pad_frac=0.08)

    draw_arrows(ax, d, norm, scale=45, width=0.0022)
    # dedicated colorbar axis on the right, so it doesn't steal from / crop
    # the map axis the way ax=ax + bbox_inches="tight" can on a wide geoaxes
    fig.subplots_adjust(left=0.04, right=0.90, top=0.93, bottom=0.06)
    # suptitle places relative to the figure, so a wide-short cartopy map
    # (which shrinks the axes vertically) can't swallow or clip it
    fig.suptitle(title, fontsize=20, y=0.93, fontweight="bold")
    cax = fig.add_axes([0.915, 0.15, 0.015, 0.7])
    add_colorbar(fig, norm, "dune field age (yr)", cax=cax)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"  wrote {outpath}")


def plot_panels(d, norm, outpath, title, ncols=4):
    regs = sorted(d.region.unique())
    nrows = int(np.ceil(len(regs) / ncols))
    kw = {"subplot_kw": {"projection": ccrs.PlateCarree()}} if HAVE_CARTOPY else {}
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), **kw)
    axes = np.atleast_1d(axes).ravel()
    for ax, reg in zip(axes, regs):
        g = d[d.region == reg]
        if HAVE_CARTOPY:
            cartopy_axes(ax, g.lon, g.lat, pad=0.18, label_size=9, labels=False)
        else:
            style_axes(ax, g.lon, g.lat, pad_frac=0.18)
        draw_arrows(ax, g, norm, scale=26, width=0.007, edge=True)
        gm = float(np.exp(np.mean(np.log(g["age_yr"]))))
        ax.set_title(f"{reg}\nn={len(g)}   geomean {gm:.2e} yr", fontsize=10)
    for ax in axes[len(regs):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15, y=0.995)
    fig.tight_layout(rect=[0, 0.02, 0.93, 0.97])
    cax = fig.add_axes([0.945, 0.12, 0.012, 0.72])
    add_colorbar(fig, norm, "age (yr)", cax=cax)
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outpath}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="tile_inputs.csv")
    ap.add_argument("--arrows", default="migration", choices=["migration", "wind"],
                    help="migration: reviewed dune migration direction (default); "
                         "wind: direction the dominant ERA5 winds push sand")
    ap.add_argument("--coastlines", default=None,
                    help="world GeoJSON for continent outlines (only needed "
                         "if cartopy is not installed)")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    global COASTLINES_PATH
    COASTLINES_PATH = args.coastlines

    d = build_tiles(args)
    print(f"{len(d)} tiles with ages, {d.region.nunique()} regions")
    if HAVE_CARTOPY:
        print("  cartopy found: coastlines and labelled gridlines enabled")
    elif world_outlines() is not None:
        print(f"  drawing outlines from {COASTLINES_PATH or os.environ.get('COASTLINES')}")
    else:
        print("  no coastline data: install cartopy or pass --coastlines PATH")

    # Shared colour scale across both figures, clipped to the 2nd-98th
    # percentile: tiles just above the linear intercept (W = 110.2) have ages
    # near zero and would otherwise wash out the scale.
    lo, hi = np.percentile(d.logage, [2, 98])
    norm = Normalize(vmin=np.floor(lo), vmax=np.ceil(hi))
    print(f"colour scale (2nd-98th pct): {10**norm.vmin:.0e} to {10**norm.vmax:.0e} yr")

    near = d[d["W"] < 130]
    if len(near):
        print(f"NOTE: {len(near)} tiles have W < 130, close to the linear "
              f"intercept of {LIN_B} where the age collapses toward zero")

    what = ("dune migration direction (reviewed)" if args.arrows == "migration"
            else "direction ERA5 winds push sand")
    sub = f"arrows: {what} | Method B | linear growth law"
    os.makedirs(args.outdir, exist_ok=True)
    plot_global(d, norm, os.path.join(args.outdir, f"age_map_global_{args.arrows}.png"),
                "Dune field ages")
    plot_panels(d, norm, os.path.join(args.outdir, f"age_map_panels_{args.arrows}.png"),
                "Dune field ages by region\n" + sub)


if __name__ == "__main__":
    main()
