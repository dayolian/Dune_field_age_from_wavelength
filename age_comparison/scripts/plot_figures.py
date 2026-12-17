"""Compare our dune-field ages with published dune and desert ages.

  fig_A_ages_vs_published.png      one row per field: tile ages, field geometric mean and
                                   16th-84th percentile, over the published age bands
  fig_B_scatter_1to1.png           published age vs our field age, 1:1 line. x = geometric
                                   midpoint of the published range

Usage (defaults shown; run from anywhere):
  python3 age_comparison/scripts/plot_figures.py \
      [results/ages_per_tile.csv] [age_comparison/published_ages.csv] [age_comparison/figures]

Field age is defined as in compute_ages.py: geometric mean of the tile ages, spread = 16th-84th
percentile. Tiles with no age (blank age_yr) are skipped.
Published ages: rows of published_ages.csv with use == 1, kind == dune or desert, and a
region_key matching our 'region'. Published ages are in ka; our ages are in years."""
import os, argparse, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # age_comparison/
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('ages', nargs='?', default=os.path.join(ROOT, 'results', 'ages_per_tile.csv'))
ap.add_argument('published', nargs='?', default=os.path.join(HERE, 'published_ages.csv'))
ap.add_argument('outdir', nargs='?', default=os.path.join(HERE, 'figures'))
ap.add_argument('--age-col', default='age_yr', help='per-tile age column, in years')
args = ap.parse_args()
AGE_COL = args.age_col
tiles = pd.read_csv(args.ages); PUB = args.published
tiles = tiles[tiles[AGE_COL].notna() & (tiles[AGE_COL] > 0)]   # tiles with no age are skipped
OUT = args.outdir.rstrip('/') + '/'; os.makedirs(OUT, exist_ok=True)

# ---------- published ages ----------
def load_published(path):
    p = pd.read_csv(path)
    p = p[(p.use == 1) & p.region_key.notna() & (p.region_key.astype(str).str.len() > 0)]
    out = {'dune': {}, 'desert': {}}
    for r in p.itertuples():
        if r.kind not in out: continue
        lo, hi = r.low_ka, r.high_ka
        if np.isnan(lo) and np.isnan(hi): continue
        lo = hi if np.isnan(lo) else lo; hi = lo if np.isnan(hi) else hi   # one-sided -> single value
        out[r.kind].setdefault(r.region_key, []).append((float(lo), float(hi)))
    return out['dune'], out['desert']
dune, desert = load_published(PUB)

# ---------- styling ----------
NAMES = {'LencoisMaranhensesBrazil': 'Lençóis Maranhenses', 'GrandErgOrientalAlgeria': 'Grand Erg Oriental',
         'GrandErgOccidental': 'Grand Erg Occidental', 'WesternSahara': 'Western Sahara', 'AlNafudDesert': 'Al Nafud',
         'RubAlKhali': "Rub' al Khali", 'LutDesert': 'Lut', 'RegistanDesert': 'Registan', 'WhiteSands': 'White Sands'}
N = lambda r: NAMES.get(r, r)
BLUE, AQUA, ORANGE = '#257de0', '#00a888', '#f47230'; TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
AGE_TICKS = {1: '1 ka', 10: '10 ka', 100: '100 ka', 1e3: '1 Ma', 1e4: '10 Ma', 1e5: '100 Ma', 1e6: '1 Ga'}
def age_axis(ax, axis='x'):
    getattr(ax, f'set_{axis}scale')('log'); getattr(ax, f'set_{axis}lim')(1, 1e6)
    getattr(ax, f'set_{axis}ticks')(list(AGE_TICKS)); getattr(ax, f'set_{axis}ticklabels')(list(AGE_TICKS.values()))
def style(ax):
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']: ax.spines[s].set_color('#bbbbbb')
    ax.tick_params(colors=TXT2, labelsize=9); ax.minorticks_off()
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
def header(fig, title, sub):
    fig.suptitle(title, x=0.015, ha='left', fontsize=13.5, fontweight='bold', color=TXT, y=.985)
    fig.text(0.015, 0.94, sub, fontsize=9.3, color=TXT2)

ages = {r: g[AGE_COL].values / 1e3 for r, g in tiles.groupby('region')}   # ka
span = lambda b: (min(l for l, _ in b), max(h for _, h in b))
def field_stats(v):
    """Same definition as compute_ages.py: geometric mean, 16th and 84th percentile."""
    return 10 ** np.mean(np.log10(v)), np.percentile(v, 16), np.percentile(v, 84)

# ================= Figure A: vertical list of regions =================
regs = list(ages)
gA = sorted([r for r in regs if r in desert], key=lambda r: -span(desert[r])[1])
gB = sorted([r for r in regs if r not in desert and r in dune], key=lambda r: -span(dune[r])[1])
gC = sorted([r for r in regs if r not in desert and r not in dune])
order = gA + gB + gC; n = len(order)
fig, ax = plt.subplots(figsize=(11, 8.4), dpi=200); rng = np.random.default_rng(0)
for i, r in enumerate(order):
    y = n - 1 - i
    for bands, col, a in ((desert, ORANGE, .32), (dune, AQUA, .38)):
        for lo, hi in bands.get(r, []):
            if hi / lo < 1.15: lo, hi = lo / 1.1, hi * 1.1
            ax.fill_between([lo, hi], y - .36, y + .36, color=col, alpha=a, lw=0, zorder=1)
    v = ages[r]
    ax.scatter(v, y + rng.uniform(-.22, .22, len(v)), s=7, color=BLUE, alpha=.28, lw=0, zorder=2)
    m, lo, hi = field_stats(v); lo = max(lo, 1)
    ax.plot([lo, hi], [y, y], color=BLUE, lw=2.2, solid_capstyle='round', zorder=3)
    ax.plot(m, y, 'o', ms=8, color=BLUE, mec='white', mew=1.6, zorder=4)
ax.set_yticks(range(n)); ax.set_yticklabels([f'{N(r)} ({len(ages[r])})' for r in order[::-1]], fontsize=9.5, color=TXT)
labels = [(0, 'Desert / sand-sea age published (oldest first)'), (len(gA), 'Only dune ages published (oldest first)'),
          (len(gA) + len(gB), 'No published age')]
for k, lab in labels:
    if k > 0: ax.axhline(n - k - .5, color='#bbbbbb', lw=.8)
    if (k == 0 and gA) or (k == len(gA) and gB and k > 0) or (k == len(gA) + len(gB) and gC):
        ax.text(1.15, n - k - .55, lab, fontsize=8, color=TXT2, va='top' if k else 'bottom', style='italic')
age_axis(ax); ax.set_ylim(-.6, n + .05); style(ax); ax.grid(axis='y', visible=False)
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
ax.set_xlabel('Age (log scale)', fontsize=9.5, color=TXT2)
header(fig, 'DuneAges field ages vs. published dune and desert ages',
       'Small dots are individual tiles; large dot is the field geometric mean, line spans the tile 16th to 84th percentile. Tile counts in brackets.')
fig.legend(handles=[Line2D([], [], color=BLUE, marker='o', lw=2.2, mec='white', label='our age (linear growth law)'),
                    Patch(color=AQUA, alpha=.38, label='published dune construction / turnover (OSL, TL, ¹⁴C)'),
                    Patch(color=ORANGE, alpha=.32, label='published desert or sand-sea onset, sand residence')],
           loc='upper left', bbox_to_anchor=(0.01, .925), ncol=3, frameon=False, fontsize=8.8, labelcolor=TXT)
fig.text(0.015, 0.01, f'Our ages: {os.path.basename(args.ages)}. Published ages: {os.path.basename(PUB)} (use = 1). '
         'Each band is one study; overlaps read darker.', fontsize=8, color=TXT2)
fig.tight_layout(rect=(0, .02, 1, .9)); fig.savefig(OUT + 'fig_A_ages_vs_published.png', facecolor='white'); plt.close(fig)

# ================= Figure B: 1:1 scatter =================
fig, ax = plt.subplots(figsize=(9.5, 9), dpi=200)
age_axis(ax, 'x'); age_axis(ax, 'y')
ax.fill_between([1, 1e6], [.1, 1e5], [10, 1e7], color='#f2f2f2', zorder=0)
ax.plot([1, 1e6], [1, 1e6], color=TXT2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(2.2e5, 1.5e5, '1:1', color=TXT2, fontsize=8.5, rotation=45)
ax.text(1.6, 40, 'within 10×', color='#999999', fontsize=8, rotation=45)
pts = []
for bands, col, mk in ((dune, AQUA, 'o'), (desert, ORANGE, 's')):
    for r, b in bands.items():
        if r not in ages: continue
        v = ages[r]; med, q1, q3 = field_stats(v)
        lo, hi = span(b)
        x = np.sqrt(lo * hi)
        ax.plot([lo, hi], [med, med], color=col, lw=1.5, alpha=.85, zorder=2)
        ax.plot([x, x], [max(q1, 1), q3], color=col, lw=1.5, alpha=.85, zorder=2)
        ax.plot(x, med, mk, ms=8.5, color=col, mec='white', mew=1.4, zorder=3)
        pts.append((x, med, N(r)))
style(ax)
ax.set_xlabel('Published age (geometric midpoint; horizontal bar = full published range)', color=TXT2, fontsize=9.5)
ax.set_ylabel('Our field age (geometric mean; vertical bar = tile 16th-84th percentile)', color=TXT2, fontsize=9.5)
# place labels greedily so they don't overlap each other or the markers
fig.canvas.draw(); rend = fig.canvas.get_renderer(); placed = []
mk_boxes = [ax.transData.transform((x, y)) for x, y, _ in pts]
cands = [(7, 5, 'left', 'bottom'), (7, -5, 'left', 'top'), (-7, 5, 'right', 'bottom'), (-7, -5, 'right', 'top'),
         (0, 9, 'center', 'bottom'), (0, -9, 'center', 'top'), (14, 14, 'left', 'bottom'), (-14, -14, 'right', 'top'),
         (14, -14, 'left', 'top'), (-14, 14, 'right', 'bottom'), (24, 0, 'left', 'center'), (-24, 0, 'right', 'center')]
for (x, y, lab) in sorted(pts, key=lambda p: -p[1]):
    best = None
    for dx, dy, ha, va in cands:
        t = ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va, fontsize=8.3, color=TXT, zorder=5)
        bb = t.get_window_extent(rend).expanded(1.04, 1.1)
        hits = sum(bb.overlaps(o) for o in placed) + sum(bb.contains(px, py) for px, py in mk_boxes)
        if best is None or hits < best[0]:
            if best: best[1].remove()
            best = (hits, t, bb)
        else: t.remove()
        if hits == 0: break
    placed.append(best[2])
ax.legend(handles=[Line2D([], [], marker='o', color=AQUA, lw=0, mec='white', ms=8, label='vs. published dune age'),
                   Line2D([], [], marker='s', color=ORANGE, lw=0, mec='white', ms=8, label='vs. published desert / sand-sea age')],
          loc='lower right', frameon=False, fontsize=9, labelcolor=TXT)
header(fig, 'Our field age vs. published age', 'Points on the dashed line agree; above it, ours is older.')
fig.tight_layout(rect=(0, 0, 1, .935)); fig.savefig(OUT + f'fig_B_scatter_1to1.png', facecolor='white'); plt.close(fig)
print('wrote', OUT + 'fig_A_ages_vs_published.png', 'and', OUT + 'fig_B_scatter_1to1.png')
