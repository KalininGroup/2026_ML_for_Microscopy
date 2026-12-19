"""Cycle 13C: Build zero-install, self-contained interactive HTML Bias-Explorer App."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack.detect_track import discover_and_segment_defects
from spectrotrack.drift import build_aligned_cube, estimate_drift_multichannel_posegraph
from spectrotrack.io_ibw import load_ibw_dataset
from spectrotrack.preprocess import compress_current_asinh, masked_row_destripe, preprocess_all_frames


FLAG_COLORS = {
    "RELIABLE": "#16a34a",
    "WEAK_SIGNAL": "#d97706",
    "INDISTINGUISHABLE_BLIND": "#64748b",
    "SATURATED_CLIPPED": "#dc2626",
    "UNRELIABLE_ARTIFACT": "#9333ea",
}


def _file_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii") if path.exists() else ""


def _render_pair_b64(raw_img, aln_img, scan_nm, defects, idx, bv) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    for ax, img, title in (
        (axes[0], raw_img, f"Raw .ibw ({bv:+.1f} V)"),
        (axes[1], aln_img, f"Aligned & Destriped ({bv:+.1f} V)"),
    ):
        vmin, vmax = np.percentile(img, [2, 98])
        ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax, extent=[0, scan_nm, scan_nm, 0])
        ax.set_xlabel("X (nm)", fontsize=8)
        ax.set_ylabel("Y (nm)", fontsize=8)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7.5)
    for d in defects:
        fl = str(d.tracking_table.iloc[idx]["reliability_flag"])
        col = FLAG_COLORS.get(fl, "#00ffcc")
        cy, cx = d.centroid_yx_nm
        axes[1].add_patch(patches.Circle((cx, cy), d.radius_nm, fill=False, ec=col, lw=2.0, ls="-" if fl == "RELIABLE" else "--"))
        axes[1].text(cx, cy - d.radius_nm - 2.0, d.defect_id, color=col, ha="center", fontweight="bold", fontsize=8.5)
    fig.tight_layout()
    buf_png = io.BytesIO()
    fig.savefig(buf_png, format="png", dpi=90)
    plt.close(fig)
    # Re-encode as crisp JPEG (quality=82) -> ~8-10x smaller self-contained HTML!
    from PIL import Image
    buf_png.seek(0)
    buf_jpg = io.BytesIO()
    Image.open(buf_png).convert("RGB").save(buf_jpg, format="JPEG", quality=82, optimize=True)
    return base64.b64encode(buf_jpg.getvalue()).decode("ascii")


def main():
    frames_raw, sdir = load_ibw_dataset(ROOT / "data" / "raw" / "Dataset 1", sweep_direction="pos_to_neg")
    proc, rail_a, noise_a, asinh_a = preprocess_all_frames(frames_raw)
    shifts, _ = estimate_drift_multichannel_posegraph(proc, asinh_scale_a=asinh_a)
    cube = build_aligned_cube(proc, shifts, "Dataset 1", "MoS2", sdir, asinh_a, rail_a, noise_a)
    defects, _, _, _ = discover_and_segment_defects(cube)

    # Sort unique biases ascending (-2.0 V -> +2.0 V) for intuitive slider
    unique_b = sorted(set(round(float(b), 2) for b in cube.biases_v))
    d1_iv = pd.read_csv(ROOT / "outputs" / "real_run" / "Dataset 1" / "D1_iv_raw.csv")
    d2_iv = pd.read_csv(ROOT / "outputs" / "real_run" / "Dataset 1" / "D2_iv_raw.csv")

    slider_data = []
    for bv in unique_b:
        idx = int(np.argmin(np.abs(cube.biases_v - bv)))
        raw_img = compress_current_asinh(frames_raw[idx].current_trace, asinh_a)
        aln_img = masked_row_destripe(
            compress_current_asinh(0.5 * (cube.current_trace[idx] + cube.current_retrace[idx]), asinh_a),
            cube.valid_fov_mask,
        )
        img_b64 = _render_pair_b64(raw_img, aln_img, cube.scan_size_nm, defects, idx, bv)
        r1 = d1_iv.iloc[int(np.argmin(np.abs(d1_iv["bias_v"].values - bv)))]
        r2 = d2_iv.iloc[int(np.argmin(np.abs(d2_iv["bias_v"].values - bv)))]
        slider_data.append(
            {
                "bias": bv,
                "img": img_b64,
                "d1_flag": str(defects[0].tracking_table.iloc[idx]["reliability_flag"]),
                "d2_flag": str(defects[1].tracking_table.iloc[idx]["reliability_flag"]) if len(defects) > 1 else "N/A",
                "d1_i": round(float(r1["i_def_mean_nA"]), 4),
                "bg_i": round(float(r1["i_bg_mean_nA"]), 4),
                "d2_i": round(float(r2["i_def_mean_nA"]), 4),
            }
        )

    act_ds1 = pd.read_csv(ROOT / "outputs" / "digital_twin" / "active_sweep_dataset1.csv").to_dict(orient="records")
    act_ds3 = pd.read_csv(ROOT / "outputs" / "digital_twin" / "active_sweep_dataset3.csv").to_dict(orient="records")
    val_cards = json.loads((ROOT / "outputs" / "real_run" / "valency_mcp" / "valency_attribution_cards.json").read_text(encoding="utf-8"))
    bib_text = (ROOT / "outputs" / "real_run" / "valency_mcp" / "references.bib").read_text(encoding="utf-8") if (ROOT / "outputs" / "real_run" / "valency_mcp" / "references.bib").exists() else ""

    gif_active_b64 = _file_b64(ROOT / "outputs" / "animations" / "active_agent_sweep_DS3.gif")
    fig5_b64 = _file_b64(ROOT / "outputs" / "digital_twin" / "fig5_dt_stress_test_dataset1.png")
    fig8_b64 = _file_b64(ROOT / "outputs" / "real_run" / "fig8_valency_halo_hypothesis_test.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SpectroTrack-MCP — Interactive Bias & Digital Twin Explorer</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; background: #0f172a; color: #f1f5f9; }}
  header {{ background: linear-gradient(90deg, #1e3a8a, #0f172a); padding: 18px 28px; border-bottom: 1px solid #334155; }}
  header h1 {{ margin: 0; font-size: 22px; }}
  header p {{ margin: 4px 0 0; color: #94a3b8; font-size: 13px; }}
  .tabs {{ display: flex; gap: 8px; padding: 12px 28px; background: #1e293b; border-bottom: 1px solid #334155; }}
  .tab {{ padding: 8px 16px; border-radius: 6px; cursor: pointer; background: #334155; color: #e2e8f0; border: none; font-weight: 600; }}
  .tab.active {{ background: #2563eb; color: #fff; }}
  .panel {{ display: none; padding: 22px 28px; max-width: 1200px; margin: 0 auto; }}
  .panel.active {{ display: block; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  .controls {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }}
  input[type=range] {{ flex: 1; min-width: 260px; accent-color: #3b82f6; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; color: #fff; }}
  .btn {{ background: #2563eb; color: #fff; border: none; padding: 7px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  img.full {{ width: 100%; max-width: 960px; border-radius: 8px; display: block; margin: 10px auto; background: #fff; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .kpi {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px; text-align: center; }}
  .kpi .v {{ font-size: 22px; font-weight: 700; color: #38bdf8; }}
  .kpi .l {{ font-size: 12px; color: #94a3b8; }}
  pre {{ background: #0f172a; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; color: #cbd5e1; max-height: 260px; }}
  a {{ color: #60a5fa; }}
</style>
</head>
<body>
<header>
  <h1>SpectroTrack-MCP — Interactive Microscopy Explorer (Challenge 1.24)</h1>
  <p>Asylum Research .ibw Multi-Channel Drift &amp; GP Spectroscopy &bull; Official pycroscopy/DTMicroscope Active Agent &bull; Live 6-Tool Valency MCP</p>
</header>
<div class="tabs">
  <button class="tab active" onclick="showTab(0)">1. Live Bias Explorer (−2 V ↔ +2 V)</button>
  <button class="tab" onclick="showTab(1)">2. Autonomous DTMicroscope Agent</button>
  <button class="tab" onclick="showTab(2)">3. Valency MCP &amp; Halo Physics Test</button>
</div>

<div id="tab0" class="panel active">
  <div class="card">
    <div class="controls">
      <button class="btn" id="playBtn" onclick="togglePlay()">▶ Play Sweep</button>
      <label><b>Applied Bias:</b> <span id="biasLbl">+2.0 V</span></label>
      <input type="range" id="biasSlider" min="0" max="{len(slider_data)-1}" value="{len(slider_data)-1}" oninput="updateBias(this.value)"/>
      <span class="badge" id="bD1">D1: RELIABLE</span>
      <span class="badge" id="bD2">D2: RELIABLE</span>
    </div>
    <img id="scanImg" class="full" alt="cAFM Frame"/>
    <div class="controls" style="justify-content:center; font-size:13px; color:#cbd5e1;">
      <span>D1 Current: <b id="valD1">0</b> nA</span> |
      <span>D2 Current: <b id="valD2">0</b> nA</span> |
      <span>Local Background: <b id="valBg">0</b> nA</span>
    </div>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">Synchronized I–V Curve (Red Cursor Tracks Bias Slider)</h3>
    <svg id="ivSvg" viewBox="0 0 820 220" style="width:100%; height:220px; background:#0f172a; border-radius:8px;"></svg>
  </div>
</div>

<div id="tab1" class="panel">
  <div class="card">
    <div class="controls">
      <label><b>Active Agent Budget (out of 41 Biases):</b> <span id="kLbl">12</span></label>
      <input type="range" id="kSlider" min="0" max="{len(act_ds3)-1}" value="4" oninput="updateBudget(this.value)"/>
    </div>
    <div class="grid2" style="margin-top:14px;">
      <div class="kpi"><div class="v" id="kSaved">70.7%</div><div class="l">Scan Time Saved (~16 min/sweep)</div></div>
      <div class="kpi"><div class="v" id="kDs3Rmse">0.0201 nA</div><div class="l">Dataset 3 Active I–V RMSE (vs Uniform <span id="kDs3Unif">0.0381</span> nA)</div></div>
      <div class="kpi"><div class="v" id="kDs3Corr">0.9992 / 0.9972</div><div class="l">Dataset 3 Active I–V / dI/dV Correlation</div></div>
      <div class="kpi"><div class="v" id="kRecall">100% / 100%</div><div class="l">Mid-Gap Recall (Dataset 1 / Dataset 3)</div></div>
    </div>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">Watch Autonomous GP Agent Steer DTMicroscope (Steps 4 → 12)</h3>
    <img class="full" src="data:image/gif;base64,{gif_active_b64}" alt="Active Agent GIF"/>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">Option A: Official DTMicroscope Artefact Stress Test (8 Regimes)</h3>
    <img class="full" src="data:image/png;base64,{fig5_b64}" alt="DT Stress Test"/>
  </div>
</div>

<div id="tab2" class="panel">
  <div class="card">
    <h3 style="margin-top:0;">Closed-Loop Valency Hypothesis Test: 2D Band-Bending Halo Screening</h3>
    <img class="full" src="data:image/png;base64,{fig8_b64}" alt="Valency Halo Hypothesis Test"/>
  </div>
  <div class="card">
    <h3 style="margin-top:0;">Live 6-Tool Valency MCP Defect Attributions (https://labs.valency.io/mcp)</h3>
    <div id="valCards"></div>
  </div>
  <div class="card">
    <div class="controls" style="justify-content:space-between;">
      <h3 style="margin:0;">Auto-Exported Verified BibTeX (references.bib)</h3>
      <button class="btn" onclick="copyBib()">Copy BibTeX</button>
    </div>
    <pre id="bibPre"></pre>
  </div>
</div>

<script>
const SLIDER_DATA = {json.dumps(slider_data)};
const ACT_DS1 = {json.dumps(act_ds1)};
const ACT_DS3 = {json.dumps(act_ds3)};
const VAL_CARDS = {json.dumps(val_cards)};
const BIB_TEXT = {json.dumps(bib_text)};
const FLAG_COLORS = {json.dumps(FLAG_COLORS)};

let timer = null;
function showTab(idx) {{
  document.querySelectorAll('.tab').forEach((b, i) => b.classList.toggle('active', i === idx));
  document.querySelectorAll('.panel').forEach((p, i) => p.classList.toggle('active', i === idx));
}}

function drawIvSvg(curIdx) {{
  const svg = document.getElementById('ivSvg');
  const W = 820, H = 220, padL = 50, padR = 20, padT = 18, padB = 28;
  const maxY = Math.max(...SLIDER_DATA.map(d => Math.max(Math.abs(d.bg_i), Math.abs(d.d1_i), 1.0)));
  const minY = -0.35;
  const mapX = v => padL + ((v + 2.0) / 4.0) * (W - padL - padR);
  const mapY = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);
  const poly = key => SLIDER_DATA.map(d => `${{mapX(d.bias).toFixed(1)}},${{mapY(d[key]).toFixed(1)}}`).join(' ');
  const cur = SLIDER_DATA[curIdx];
  const cx = mapX(cur.bias).toFixed(1);
  svg.innerHTML = `
    <line x1="${{padL}}" y1="${{mapY(0).toFixed(1)}}" x2="${{W-padR}}" y2="${{mapY(0).toFixed(1)}}" stroke="#334155" stroke-dasharray="4"/>
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="5,3" points="${{poly('bg_i')}}"/>
    <polyline fill="none" stroke="#f87171" stroke-width="2.4" points="${{poly('d1_i')}}"/>
    <polyline fill="none" stroke="#fbbf24" stroke-width="2.0" points="${{poly('d2_i')}}"/>
    <line x1="${{cx}}" y1="${{padT}}" x2="${{cx}}" y2="${{H-padB}}" stroke="#22c55e" stroke-width="2"/>
    <circle cx="${{cx}}" cy="${{mapY(cur.d1_i).toFixed(1)}}" r="5" fill="#f87171"/>
    <text x="${{padL+6}}" y="16" fill="#38bdf8" font-size="11">-- Background</text>
    <text x="${{padL+105}}" y="16" fill="#f87171" font-size="11">— D1 Defect</text>
    <text x="${{padL+190}}" y="16" fill="#fbbf24" font-size="11">— D2 Defect</text>
    <text x="${{mapX(-2)}}" y="${{H-8}}" fill="#94a3b8" font-size="11">-2.0 V</text>
    <text x="${{mapX(0)-14}}" y="${{H-8}}" fill="#94a3b8" font-size="11">0.0 V</text>
    <text x="${{mapX(2)-34}}" y="${{H-8}}" fill="#94a3b8" font-size="11">+2.0 V</text>
  `;
}}

function updateBias(i) {{
  const idx = parseInt(i);
  const d = SLIDER_DATA[idx];
  document.getElementById('biasLbl').textContent = (d.bias >= 0 ? '+' : '') + d.bias.toFixed(1) + ' V';
  document.getElementById('scanImg').src = 'data:image/jpeg;base64,' + d.img;
  const b1 = document.getElementById('bD1');
  b1.textContent = 'D1: ' + d.d1_flag; b1.style.background = FLAG_COLORS[d.d1_flag] || '#475569';
  const b2 = document.getElementById('bD2');
  b2.textContent = 'D2: ' + d.d2_flag; b2.style.background = FLAG_COLORS[d.d2_flag] || '#475569';
  document.getElementById('valD1').textContent = d.d1_i.toFixed(3);
  document.getElementById('valD2').textContent = d.d2_i.toFixed(3);
  document.getElementById('valBg').textContent = d.bg_i.toFixed(3);
  drawIvSvg(idx);
}}

function togglePlay() {{
  const btn = document.getElementById('playBtn');
  if (timer) {{ clearInterval(timer); timer = null; btn.textContent = '▶ Play Sweep'; return; }}
  btn.textContent = '⏸ Pause';
  timer = setInterval(() => {{
    const s = document.getElementById('biasSlider');
    s.value = (parseInt(s.value) + 1) % SLIDER_DATA.length;
    updateBias(s.value);
  }}, 240);
}}

function updateBudget(i) {{
  const idx = parseInt(i);
  const r3 = ACT_DS3[idx], r1 = ACT_DS1[Math.min(idx, ACT_DS1.length - 1)];
  document.getElementById('kLbl').textContent = r3.budget_k + ' / 41';
  document.getElementById('kSaved').textContent = r3.scan_time_saved_pct.toFixed(1) + '%';
  document.getElementById('kDs3Rmse').textContent = r3.active_iv_rmse_nA.toFixed(4) + ' nA';
  document.getElementById('kDs3Unif').textContent = r3.uniform_iv_rmse_nA.toFixed(4);
  document.getElementById('kDs3Corr').textContent = r3.active_iv_corr.toFixed(4) + ' / ' + r3.active_didv_corr.toFixed(4);
  document.getElementById('kRecall').textContent = Math.round(r1.active_midgap_recall*100) + '% / ' + Math.round(r3.active_midgap_recall*100) + '%';
}}

function copyBib() {{
  navigator.clipboard.writeText(BIB_TEXT);
  alert('Copied verified BibTeX to clipboard!');
}}

document.getElementById('bibPre').textContent = BIB_TEXT;
document.getElementById('valCards').innerHTML = VAL_CARDS.map(c => {{
  const top = c.candidate_identities[0] || {{}};
  const cits = (top.citations || []).map(x => `<li><em>${{x.title}}</em> — <code>${{x.doi_or_arxiv || ''}}</code></li>`).join('');
  return `<div style="background:#0f172a; border-left:4px solid #3b82f6; padding:10px 14px; margin:10px 0; border-radius:4px;">
    <b>${{c.uid}}</b> (Cluster ${{c.cluster_id}}) &rarr; <span style="color:#38bdf8">${{top.defect_family}}</span>
    (Score: <b>${{top.composite_evidence_score}}</b> | Obs: ${{top.observable_fit_score}}, Lit: ${{top.valency_literature_score}})
    <ul style="margin:6px 0 0;">${{cits}}</ul></div>`;
}}).join('');

updateBias(SLIDER_DATA.length - 1);
updateBudget(4);
</script>
</body>
</html>
"""
    out_path = ROOT / "outputs" / "SpectroTrack_Interactive_Explorer.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"[Explorer] Built interactive HTML app: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
