#!/usr/bin/env python3
"""
migration_review_app.py

Local GUI for manually reviewing/adjusting the hand-measured migration
direction for every measured tile. Shows, per tile: the plain satellite
image, the wind rose (all wind vs. above-threshold wind), and the FFT
diagnostic Alana's own pipeline already produced. The migration direction
is set by clicking/dragging directly on the tile image or the wind rose --
both carry the same draggable line, kept in sync.

Progress is saved to migration_review.csv after every action, so the
session is resumable -- closing the browser or stopping this script loses
nothing; relaunching jumps back to the first pending tile.

Run:
    python3 build_review_cache.py      # once, builds images + queue CSV
    python3 migration_review_app.py    # starts the server
Then open http://127.0.0.1:5057 in a browser.
"""
import os
import pandas as pd
from flask import Flask, request, redirect, url_for, send_file, render_template_string

QUEUE_CSV = "migration_review.csv"
CACHE_DIR = "review_cache"
FFT_DIR = "outputs_luminance_20m"

app = Flask(__name__)


def load_queue():
    df = pd.read_csv(QUEUE_CSV, dtype={"original_label": str, "reviewed_label": str, "note": str})
    for c in ["original_label", "reviewed_label", "note", "status"]:
        df[c] = df[c].fillna("")
    return df


def save_queue(df):
    df.to_csv(QUEUE_CSV, index=False)


def first_pending_index(df):
    pend = df.index[df["status"] == "pending"]
    return int(pend[0]) if len(pend) else 0


PAGE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Migration direction review</title>
<style>
  body { font-family: -apple-system, "Segoe UI", sans-serif; background:#1c1e20; color:#e8e4da; margin:0; }
  .wrap { max-width: 1500px; margin: 0 auto; padding: 16px 24px 60px; }
  header { display:flex; justify-content:space-between; align-items:baseline; border-bottom:2px solid #444; padding-bottom:10px; margin-bottom:16px; }
  header h1 { font-size:20px; margin:0; }
  .progress { font-family: monospace; color:#b8b19a; font-size:14px; }
  .meta { display:flex; gap:18px; flex-wrap:wrap; margin-bottom:14px; font-family:monospace; font-size:13px; color:#b8b19a; }
  .meta b { color:#e8e4da; }
  .status-pill { padding:2px 10px; border-radius:12px; font-size:12px; font-family:monospace; }
  .status-pending { background:#3a2c16; color:#d99a4e; }
  .status-approved { background:#1c2e32; color:#6fb0c0; }
  .status-adjusted { background:#38232a; color:#d98ba0; }
  .status-unresolvable { background:#333; color:#999; }
  .panels { display:flex; gap:14px; flex-wrap:wrap; align-items:flex-start; }
  .panel { background:#222426; border:1px solid #35362f; border-radius:8px; padding:10px; flex:1; min-width:300px; text-align:center; }
  .panel h3 { font-size:13px; color:#b8b19a; margin:0 0 8px; font-weight:500; }
  .imgwrap { position:relative; display:inline-block; width:100%; }
  .imgwrap img { width:100%; display:block; border-radius:4px; background:#111; }
  .imgwrap svg { position:absolute; top:0; left:0; width:100%; height:100%; cursor:crosshair; touch-action:none; }
  .legend-line { font-size:11px; color:#999; margin-top:6px; }
  .legend-line .orig { color:#1f6f3f; } .legend-line .pick { color:#d99a4e; }
  .readout { font-family:monospace; font-size:15px; color:#d99a4e; margin-top:6px; }
  .compass-presets { display:flex; flex-wrap:wrap; gap:4px; margin-top:8px; justify-content:center; }
  .compass-presets button { padding:4px 8px; font-size:11px; }
  .controls { margin-top:18px; display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  button { font-family:inherit; font-size:14px; padding:9px 16px; border-radius:6px; border:1px solid #555; background:#2a2c2e; color:#e8e4da; cursor:pointer; }
  button:hover { background:#35373a; }
  button.primary { background:#3a2c16; border-color:#d99a4e; color:#f3d9ae; }
  button.danger { background:#38232a; border-color:#d98ba0; color:#f0c2d0; }
  button.toggle { background:#1c2e32; border-color:#6fb0c0; color:#bfe3ea; }
  nav { margin-top:18px; display:flex; gap:10px; }
  .note-box { margin-top:12px; }
  .note-box input { width:100%; padding:6px; background:#1c1e20; border:1px solid #444; color:#e8e4da; border-radius:4px; font-family:inherit; }
  .fft-panel img { width:100%; border-radius:4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Migration direction review</h1>
    <div class="progress">{{ i+1 }} / {{ n }} &mdash; {{ n_pending }} pending</div>
  </header>

  <div class="meta">
    <span><b>{{ row.region }}</b></span>
    <span>lat {{ "%.2f"|format(row.lat) }}, lon {{ "%.2f"|format(row.lon) }}</span>
    <span>&lambda; = {{ "%.0f"|format(row.chosen_lambda_m) if row.chosen_lambda_m == row.chosen_lambda_m else "n/a" }} m</span>
    <span>confidence: {{ row.confidence }}</span>
    <span>{{ row.pct_above_threshold }}% hours above threshold</span>
    <span class="status-pill status-{{ row.status }}">{{ row.status }}</span>
  </div>

  <div class="panels">
    <div class="panel">
      <h3>Tile image (north up) &mdash; click/drag to set direction</h3>
      <div class="imgwrap">
        <img id="tileImg" src="{{ url_for('img', tb=row.tile_basename, kind='tile') }}">
        <svg id="tileOverlay" viewBox="0 0 100 100" preserveAspectRatio="none"></svg>
      </div>
      <div class="legend-line"><span class="orig">- - -</span> original &nbsp; <span class="pick">&mdash;&#9658;</span> your pick (arrow = direction dunes migrate toward)</div>
    </div>

    <div class="panel">
      <h3>Wind rose &mdash; click/drag to set direction</h3>
      <div class="imgwrap">
        <img id="roseImg" src="{{ url_for('img', tb=row.tile_basename, kind='rose') }}">
        <svg id="roseOverlay" viewBox="0 0 100 100" preserveAspectRatio="none"></svg>
      </div>
      {% if row.has_zoom == True or row.has_zoom == 'True' %}
      <button class="toggle" onclick="toggleZoom()" style="margin-top:8px;">Toggle above-threshold-only view (rescaled)</button>
      {% endif %}
      <div class="legend-line">blue = all hours &nbsp; red = above threshold</div>
      <div class="readout" id="angleReadout">--</div>
      <div class="compass-presets" id="presets"></div>
    </div>

    <div class="panel fft-panel">
      <h3>FFT diagnostic (Alana's pipeline)</h3>
      <img src="{{ url_for('img', tb=row.tile_basename, kind='fft') }}">
    </div>
  </div>

  <div class="note-box">
    <input id="noteInput" type="text" placeholder="optional note" value="{{ row.note }}">
  </div>

  <div class="controls">
    <button class="primary" onclick="submitAction('approve')">Approve original ({{ row.original_label or 'none recorded' }})</button>
    <button class="primary" onclick="submitAction('adjust')">Save my picked direction</button>
    <button class="danger" onclick="submitAction('unresolvable')">Flag unresolvable / no dune</button>
    <button onclick="go({{ i-1 }})">&larr; Previous</button>
    <button onclick="go({{ i+1 }})">Skip / Next &rarr;</button>
  </div>

  <nav>
    <form onsubmit="event.preventDefault(); go(parseInt(document.getElementById('jumpBox').value)-1);">
      jump to <input id="jumpBox" type="number" min="1" max="{{ n }}" style="width:60px" value="{{ i+1 }}"> <button type="submit">Go</button>
    </form>
  </nav>
</div>

<script>
const compass = {N:0,NNE:22.5,NE:45,ENE:67.5,E:90,ESE:112.5,SE:135,SSE:157.5,S:180,SSW:202.5,SW:225,WSW:247.5,W:270,WNW:292.5,NW:315,NNW:337.5};
const origDeg = {{ (row.original_mig_deg if (row.original_mig_deg == row.original_mig_deg and row.original_mig_deg != "") else -1) }};
let currentAngle = origDeg >= 0 ? origDeg : 0;

// Geometry is done in on-screen pixels (each overlay's viewBox is set to its
// rendered size), so angles are true compass angles even on the non-square
// tile image. Angles: 0 = north (up), clockwise. Lines point TOWARD the
// migration direction; the arrowhead marks that end.
const SVGNS = "http://www.w3.org/2000/svg";
const BACK_FRAC = 0.35;   // pick line also extends this fraction of the radius past the centre, opposite the arrow

function makeLine(svg, color, dash) {
  const ln = document.createElementNS(SVGNS, "line");
  ln.setAttribute("stroke", color);
  ln.setAttribute("stroke-width", 2.2);
  if (dash) ln.setAttribute("stroke-dasharray", dash);
  svg.appendChild(ln);
  return ln;
}

function makeHead(svg, color) {
  const p = document.createElementNS(SVGNS, "polygon");
  p.setAttribute("fill", color);
  svg.appendChild(p);
  return p;
}

function geom(svg) {
  const r = svg.getBoundingClientRect();
  const w = r.width || 100, h = r.height || 100;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  return { cx: w / 2, cy: h / 2, R: 0.46 * Math.min(w, h) };
}

function unit(deg) {
  const a = deg * Math.PI / 180;
  return [Math.sin(a), -Math.cos(a)];
}

// Draws one direction marker: line from (centre - backFrac*R) to near the
// tip, plus an optional arrowhead at the tip.
function setArrow(svg, ln, head, deg, backFrac) {
  const g = geom(svg);
  const [dx, dy] = unit(deg);
  const L = Math.max(10, 0.1 * g.R), W = 0.5 * L;   // arrowhead length / half-width
  const tx = g.cx + g.R * dx, ty = g.cy + g.R * dy;
  const end = head ? g.R - 0.7 * L : g.R;            // stop line inside the arrowhead
  ln.setAttribute("x1", g.cx - backFrac * g.R * dx); ln.setAttribute("y1", g.cy - backFrac * g.R * dy);
  ln.setAttribute("x2", g.cx + end * dx);            ln.setAttribute("y2", g.cy + end * dy);
  if (head) {
    const bx = tx - L * dx, by = ty - L * dy, px = -dy, py = dx;
    head.setAttribute("points",
      `${tx},${ty} ${bx + W * px},${by + W * py} ${bx - W * px},${by - W * py}`);
  }
}

const tileSvg = document.getElementById("tileOverlay");
const roseSvg = document.getElementById("roseOverlay");
let tileOrig = null, roseOrig = null;
if (origDeg >= 0) {
  tileOrig = makeLine(tileSvg, "#1f6f3f", "4,3");
  roseOrig = makeLine(roseSvg, "#1f6f3f", "4,3");
}
const tilePick = makeLine(tileSvg, "#d99a4e", null);
const rosePick = makeLine(roseSvg, "#d99a4e", null);
const tileHead = makeHead(tileSvg, "#d99a4e");
const roseHead = makeHead(roseSvg, "#d99a4e");

function redraw() {
  if (tileOrig) { setArrow(tileSvg, tileOrig, null, origDeg, 0); setArrow(roseSvg, roseOrig, null, origDeg, 0); }
  setArrow(tileSvg, tilePick, tileHead, currentAngle, BACK_FRAC);
  setArrow(roseSvg, rosePick, roseHead, currentAngle, BACK_FRAC);
  document.getElementById('angleReadout').textContent = Math.round(currentAngle) + ' deg';
}
redraw();
// Sizes are only known once the images load; redraw then and on resize.
document.getElementById('tileImg').addEventListener('load', redraw);
document.getElementById('roseImg').addEventListener('load', redraw);
window.addEventListener('resize', redraw);

function angleFromEvent(svg, evt) {
  const rect = svg.getBoundingClientRect();
  const x = evt.clientX - rect.left - rect.width / 2;
  const y = evt.clientY - rect.top - rect.height / 2;
  let angle = Math.atan2(x, -y) * 180 / Math.PI;
  return ((angle % 360) + 360) % 360;
}

let dragging = false;
function startDrag(evt) { dragging = true; updateFromEvent(evt); evt.preventDefault(); }
function updateFromEvent(evt) {
  const svg = evt.currentTarget === tileSvg || evt.target.closest('#tileOverlay') ? tileSvg : roseSvg;
  currentAngle = angleFromEvent(svg, evt);
  redraw();
}
[tileSvg, roseSvg].forEach(svg => {
  svg.addEventListener('pointerdown', startDrag);
});
window.addEventListener('pointermove', (evt) => { if (dragging) updateFromEvent(evt); });
window.addEventListener('pointerup', () => { dragging = false; });

const presetDiv = document.getElementById('presets');
for (const [label, deg] of Object.entries(compass)) {
  const b = document.createElement('button');
  b.textContent = label;
  b.onclick = () => { currentAngle = deg; redraw(); };
  presetDiv.appendChild(b);
}

const roseUrl = "{{ url_for('img', tb=row.tile_basename, kind='rose') }}";
const roseZoomUrl = "{{ url_for('img', tb=row.tile_basename, kind='rose_zoom') }}";
let zoomed = false;
function toggleZoom() {
  zoomed = !zoomed;
  document.getElementById('roseImg').src = zoomed ? roseZoomUrl : roseUrl;
}

function go(idx) { window.location.href = '/review/' + idx; }

function submitAction(action) {
  const form = new FormData();
  form.append('action', action);
  form.append('angle', currentAngle);
  form.append('note', document.getElementById('noteInput').value);
  fetch('/save/{{ i }}', { method: 'POST', body: form })
    .then(() => go({{ i+1 }}));
}
</script>
</body>
</html>
"""


@app.route("/")
def home():
    df = load_queue()
    return redirect(url_for("review", i=first_pending_index(df)))


@app.route("/review/<int:i>")
def review(i):
    df = load_queue()
    n = len(df)
    i = max(0, min(i, n - 1))
    row = df.iloc[i]
    n_pending = int((df["status"] == "pending").sum())
    return render_template_string(PAGE, row=row, i=i, n=n, n_pending=n_pending)


@app.route("/save/<int:i>", methods=["POST"])
def save(i):
    df = load_queue()
    action = request.form.get("action")
    angle = request.form.get("angle")
    note = request.form.get("note", "")

    df.at[i, "note"] = note
    if action == "approve":
        df.at[i, "status"] = "approved"
        df.at[i, "reviewed_mig_deg"] = df.at[i, "original_mig_deg"]
        df.at[i, "reviewed_label"] = df.at[i, "original_label"]
    elif action == "adjust":
        df.at[i, "status"] = "adjusted"
        df.at[i, "reviewed_mig_deg"] = float(angle)
        df.at[i, "reviewed_label"] = ""
    elif action == "unresolvable":
        df.at[i, "status"] = "unresolvable"
        df.at[i, "reviewed_mig_deg"] = ""
        df.at[i, "reviewed_label"] = ""

    save_queue(df)
    return ("", 204)


@app.route("/img/<tb>/<kind>")
def img(tb, kind):
    if kind == "tile":
        path = f"{CACHE_DIR}/{tb}_tile.png"
    elif kind == "rose":
        path = f"{CACHE_DIR}/{tb}_rose.png"
    elif kind == "rose_zoom":
        path = f"{CACHE_DIR}/{tb}_rose_zoom.png"
    elif kind == "fft":
        path = f"{FFT_DIR}/{tb}_multimode.png"
    else:
        return "bad kind", 400
    if not os.path.exists(path):
        return "missing", 404
    return send_file(path)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5057, debug=False)
