/* AFM TRIAD — local offline workbench frontend (vanilla JS, no external dependencies) */
"use strict";
const lastResults = { simulate: null, assess: null, reconstruct: null };
const SUBS = { detail: "Detail / information", noise: "Noise suppression", line: "Scan-line / artifact quality", consistency: "Forward–backward consistency" };

function esc(s) { return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function fmt(v, d) { const n = Number(v); if (!isFinite(n)) return "—"; return n.toFixed(d == null ? 3 : d); }
function num(id, d) { const el = document.getElementById(id); const v = parseFloat(el.value); return isFinite(v) ? v : d; }
function radioVal(name) { const el = document.querySelector('input[name="' + name + '"]:checked'); return el ? el.value : ""; }
function setStatus(id, msg, cls) { const el = document.getElementById(id); el.textContent = msg; el.className = "status" + (cls ? " " + cls : ""); }

function showTab(name) {
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function zoomImage(src) { document.getElementById("modalImg").src = src; document.getElementById("imgModal").classList.remove("hidden"); }
function closeImage() { document.getElementById("imgModal").classList.add("hidden"); }
document.addEventListener("keydown", e => { if (e.key === "Escape") closeImage(); });

async function api(path, body) {
  let res;
  try { res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) }); }
  catch (e) { throw new Error("Cannot reach the local AFM TRIAD server. Is the application still running?"); }
  let j = null;
  try { j = await res.json(); } catch (e) { throw new Error("The local server returned an unreadable response."); }
  if (!res.ok || !j.ok) throw new Error((j && j.error) ? j.error : ("Request failed with status " + res.status));
  return j;
}

function downloadB64(b64, filename) {
  const bin = atob(b64); const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const blob = new Blob([bytes], { type: "application/zip" });
  const url = URL.createObjectURL(blob); const a = document.createElement("a");
  a.href = url; a.download = filename || "AFM-TRIAD-export.zip"; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 800);
}
function exportButton(module, label) {
  return '<div class="export-row"><button class="secondary" onclick="openReport(\'' + module + '\')">Open scientific report (HTML)</button><button class="secondary" onclick="exportResult(\'' + module + '\')">⬇ Download ' + esc(label || "results") + ' (ZIP: report HTML + CSV + JSON)</button></div>';
}
const reportUrls = {};
function openReport(module) {
  const r = lastResults[module];
  if (!r || !r.report_html) { alert("Run the module first."); return; }
  const blob = new Blob([r.report_html], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  reportUrls[module] = url;
  window.open(url, "_blank");
}
function exportResult(module) {
  const r = lastResults[module];
  if (!r || !r.export_zip_b64) { alert("Run the module first."); return; }
  downloadB64(r.export_zip_b64, r.export_filename || "AFM-TRIAD-results.zip");
}

/* ============================== SIMULATE ============================== */
function toggleSimCustom() {
  const custom = document.getElementById("sim_programme").value === "custom";
  document.getElementById("sim_custom_box").classList.toggle("hidden", !custom);
}
function resetSimulate() {
  document.getElementById("sim_programme").value = "nominal";
  const defaults = { sim_heat_rate: 3.0, sim_hold_temp: 37.0, sim_hold_dur: 300, sim_cool_rate: 3.0, sim_ambient: 25.0, sim_settle: 240, sim_c_stage: 18, sim_c_holder: 30, sim_c_scanner: 2.0, sim_g_sh: 0.25, sim_noise: 1.0 };
  for (const k in defaults) document.getElementById(k).value = defaults[k];
  toggleSimCustom(); setStatus("sim_status", "Defaults restored. Press Run.", "");
}
async function runSimulate() {
  const btn = document.getElementById("sim_run"); btn.disabled = true;
  setStatus("sim_status", "Running the thermal RC network, virtual sensors and raster scan… (about 5–10 s)", "busy");
  const programme = document.getElementById("sim_programme").value;
  const payload = { programme: programme, ambient_C: num("sim_ambient", 25), settle_s: num("sim_settle", 240),
    c_stage: num("sim_c_stage", 18), c_holder: num("sim_c_holder", 30), c_scanner: num("sim_c_scanner", 2), g_stage_holder: num("sim_g_sh", 0.25), noise_scale: num("sim_noise", 1) };
  if (programme === "custom") Object.assign(payload, { heating_rate_C_per_min: num("sim_heat_rate", 3), hold_temperature_C: num("sim_hold_temp", 37), hold_duration_s: num("sim_hold_dur", 300), cooling_rate_C_per_min: num("sim_cool_rate", 3) });
  try {
    const r = await api("/api/simulate", payload); lastResults.simulate = r; renderSimulate(r);
    setStatus("sim_status", "Completed in " + r.summary.runtime_sec + " s. Synthetic digital twin with assumed illustrative parameters — not experimental calibration.", "ok");
  } catch (e) {
    setStatus("sim_status", "Error: " + e.message, "err");
    document.getElementById("sim_results").innerHTML = '<div class="placeholder"><h3>Simulation could not run</h3><p>' + esc(e.message) + '</p></div>';
  } finally { btn.disabled = false; }
}
function renderSimulate(r) {
  const s = r.summary;
  const cards = [["Peak |Δx|", fmt(s.peak_abs_dx_um, 3) + " µm", "lateral displacement amplitude"], ["Peak |Δy|", fmt(s.peak_abs_dy_um, 3) + " µm", "lateral displacement amplitude"], ["Peak |Δz|", fmt(s.peak_abs_dz_nm, 1) + " nm", "vertical displacement amplitude"], ["Δx during hold", fmt(s.dx_change_during_hold_um, 3) + " µm", "drift while stage programme holds at plateau"], ["Δz during hold", fmt(s.dz_change_during_hold_nm, 1) + " nm", "continued vertical drift during constant hold"], ["Raster image RMSE", fmt(s.image_rmse_nm, 2) + " nm", "distorted vs reference map (160×160 preview)"], ["Primary peak |Δx|", fmt(s.peak_abs_dx_um, 3) + " µm", "primary programme"], ["Comparison peak |Δx|", fmt(s.comparison_peak_abs_dx_um, 3) + " µm", "separate comparison programme"]];
  let html = '<h2>SIMULATE results · ' + esc(s.label) + '</h2><div class="stat-grid">' + cards.map(c => '<div class="stat-card"><div class="v">' + esc(c[1]) + '</div><div class="l"><b>' + esc(c[0]) + '</b> — ' + esc(c[2]) + '</div></div>').join("") + '</div>';
  html += '<div class="kv"><span class="badge warn">Synthetic digital twin</span> Hold window: ' + fmt(s.hold_start_s, 1) + '–' + fmt(s.hold_end_s, 1) + ' s · x rate at hold start ' + fmt(s.dx_rate_hold_start_um_per_s * 1000, 3) + ' nm/s · z rate at hold start ' + fmt(s.dz_rate_hold_start_nm_per_s, 3) + ' nm/s (drift continues after temperature begins to plateau).</div>';
  html += '<div class="figure-card"><img src="' + r.figures.thermal + '" alt="Internal thermal response and virtual sensor readings" onclick="zoomImage(this.src)"><div class="cap"><b>Thermal response and virtual sensor readings.</b> Left/top: four internal nodes and prescribed stage programme; bottom: four virtual sensors with AR(1) readout noise. Shaded region = constant-temperature hold.</div></div>';
  html += '<div class="figure-card"><img src="' + r.figures.displacement + '" alt="XYZ displacement over time" onclick="zoomImage(this.src)"><div class="cap"><b>Time-dependent relative displacement.</b> Lateral x/y drift (µm) and vertical z drift (nm); dotted lines and shading mark the hold. Model read-out is linear in internal thermal excess states.</div></div>';
  html += '<div class="figure-card"><img src="' + r.figures.maps + '" alt="Reference and distorted height maps" onclick="zoomImage(this.src)"><div class="cap"><b>Single raster scan distortion.</b> Reference synthetic surface, distorted scan (lateral shift + vertical drift sampled at each pixel timestamp), and difference map. White scale bar = 1 µm; preview grid 160×160.</div></div>';
  html += '<div class="figure-card"><img src="' + r.figures.comparison + '" alt="Separate temperature programme comparison" onclick="zoomImage(this.src)"><div class="cap"><b>Separate temperature-programme evaluation.</b> Primary programme vs ' + esc(s.comparison_programme) + ' under identical model parameters, illustrating how heating rate and hold duration change drift.</div></div>';
  html += '<div class="section-title">Scientific limitations</div><p class="warn-text">Synthetic digital twin with illustrative assumed parameters (capacitances, conductances, thermal expansion coefficients); no fitting to or calibration against a real AFM instrument. Preview scan 160×160; standalone project reports full 256×256 validation including zero-excitation, equilibrium, plateau continuation and synthetic injection/recovery tests.</p>';
  html += exportButton("simulate", "SIMULATE results");
  document.getElementById("sim_results").innerHTML = html;
}

/* ============================== ASSESS ============================== */
function toggleAssessSource() {
  const src = radioVal("assess_source");
  document.getElementById("assess_demo_box").classList.toggle("hidden", src !== "demo");
  document.getElementById("assess_upload_box").classList.toggle("hidden", src !== "nhf_upload");
}
function resetAssess() {
  document.querySelector('input[name="assess_source"][value="demo"]').checked = true;
  document.getElementById("assess_variant").value = "clean";
  document.getElementById("assess_file").value = ""; toggleAssessSource();
  setStatus("assess_status", "Reset. Use the synthetic demo or upload an authorized NHF file.", "");
}
function readFileB64(inputId) {
  return new Promise((resolve, reject) => {
    const f = document.getElementById(inputId).files[0];
    if (!f) { reject(new Error("Choose a .nhf file first.")); return; }
    const rd = new FileReader();
    rd.onload = () => resolve({ name: f.name, data: rd.result });
    rd.onerror = () => reject(new Error("Could not read the selected file."));
    rd.readAsDataURL(f);
  });
}
async function runAssess() {
  const btn = document.getElementById("assess_run"); btn.disabled = true;
  const source = radioVal("assess_source");
  setStatus("assess_status", "Computing quality score and artifact indicators…", "busy");
  try {
    const payload = { source: source };
    if (source === "demo") payload.demo_variant = document.getElementById("assess_variant").value;
    else { const f = await readFileB64("assess_file"); payload.filename = f.name; payload.file_base64 = f.data; }
    const r = await api("/api/assess", payload); lastResults.assess = r; renderAssess(r);
    const warn = (r.summary.warnings && r.summary.warnings.length) ? (" Warnings: " + r.summary.warnings.join("; ")) : " No warning flags raised.";
    setStatus("assess_status", "Completed in " + r.summary.runtime_sec + " s. Score " + fmt(r.summary.score, 1) + " / 100." + warn, "ok");
  } catch (e) {
    setStatus("assess_status", "Error: " + e.message, "err");
    document.getElementById("assess_results").innerHTML = '<div class="placeholder"><h3>Assessment could not run</h3><p>' + esc(e.message) + '</p></div>';
  } finally { btn.disabled = false; }
}
function renderAssess(r) {
  const s = r.summary, subs = s.subscores;
  let html = '<h2>ASSESS results</h2>';
  html += '<div class="score-hero"><div class="score-big">' + fmt(s.score, 1) + '<small> / 100</small></div><div class="score-meta"><div class="title">Image-quality score</div><div class="sub">' + esc(s.source_label) + '</div><div class="sub"><span class="badge ' + (s.status.indexOf("Synthetic") >= 0 ? "warn" : "") + '">' + esc(s.status) + '</span></div></div></div>';
  html += '<div class="bars">';
  for (const k of ["detail", "noise", "line", "consistency"]) { const v = Number(subs[k]); html += '<div class="bar-row"><div>' + esc(SUBS[k]) + '</div><div class="bar-track"><div class="bar-fill" style="width:' + Math.max(0, Math.min(100, v)).toFixed(1) + '%"></div></div><div class="bar-val">' + fmt(v, 1) + '</div></div>'; }
  html += '</div>';
  if (s.warnings && s.warnings.length) html += '<p class="warn-text"><b>Warnings:</b> ' + esc(s.warnings.join("; ")) + '</p>';
  html += '<div class="section-title">Artifact and quality indicators</div><div class="table-wrap"><table class="data"><thead><tr><th>Indicator</th><th>Meaning</th><th class="num">Value</th><th>Unit</th></tr></thead><tbody>';
  const defs = { genuine_detail_nm: ["Reproducible genuine detail", "nm"], coh_mid_nm: ["Coherent mid-band detail", "nm"], coh_coarse_nm: ["Coherent coarse-band detail", "nm"], noise_sigma_nm: ["Robust noise estimate", "nm"], row_offset_excess_nm: ["Excess scan-row offsets", "nm"], col_offset_excess_nm: ["Excess column offsets", "nm"], spike_fraction: ["Spike fraction", "fraction"], n_spike_pixels: ["Spike pixel count", "pixels"], ncc_mid: ["Mid-band forward/backward NCC", "—"], ncc_coarse: ["Coarse-band forward/backward NCC", "—"], ncc_full_detrended: ["Full detrended NCC", "—"], rms_T_mid_nm: ["Forward mid-band RMS", "nm"], rms_H_mid_nm: ["Backward mid-band RMS", "nm"], max_abs_h_sigma: ["Max robust z-score", "σ"] };
  for (const k in r.indicators) { const d = defs[k] || [k, ""]; const v = Number(r.indicators[k]); html += '<tr><td><b>' + esc(k) + '</b></td><td>' + esc(d[0]) + '</td><td class="num">' + (Math.abs(v) < 0.001 && v !== 0 ? v.toExponential(2) : fmt(v, 4)) + '</td><td>' + esc(d[1]) + '</td></tr>'; }
  html += '</tbody></table></div>';
  html += '<div class="figure-card"><img src="' + r.figures.topography + '" alt="Forward, backward and difference topography map" onclick="zoomImage(this.src)"><div class="cap"><b>Topography used for assessment.</b> Forward and backward maps (nm) and their difference; scale bar 250 nm. Input: ' + esc(s.source_label) + '.</div></div>';
  html += '<div class="section-title">Baseline metrics (for comparison with the proposed score)</div><div class="table-wrap"><table class="data"><thead><tr><th>Baseline</th><th class="num">Value</th></tr></thead><tbody>';
  for (const k in r.baselines) html += '<tr><td>' + esc(k) + '</td><td class="num">' + fmt(r.baselines[k], 4) + '</td></tr>';
  html += '</tbody></table></div>';
  html += '<p class="warn-text"><b>Interpretation limits:</b> no verified real quality labels are available; filename groups are not labels; synthetic demo inputs are generated analytically; the score does not prove tip degradation. Scientific evidence lives in Challenge 1.12 evaluation on 40 real scans.</p>';
  html += exportButton("assess", "ASSESS results");
  document.getElementById("assess_results").innerHTML = html;
}

/* ============================== RECONSTRUCT ============================== */
function toggleReconSource() {
  const src = radioVal("recon_source");
  document.getElementById("recon_demo_box").classList.toggle("hidden", src !== "demo");
  document.getElementById("recon_upload_box").classList.toggle("hidden", src !== "nhf_upload");
}
function resetReconstruct() {
  document.querySelector('input[name="recon_source"][value="demo"]').checked = true;
  document.getElementById("recon_curve_index").value = 0; document.getElementById("recon_fraction").value = "0.1";
  document.getElementById("recon_mask").value = "uniform"; document.getElementById("recon_method").value = "pca";
  document.getElementById("recon_file").value = ""; document.getElementById("recon_curve_range").textContent = "(0–47)";
  document.getElementById("recon_curve_index").max = 47;
  toggleReconSource(); setStatus("recon_status", "Reset. Press Reconstruct.", "");
}
async function runReconstruct() {
  const btn = document.getElementById("recon_run"); btn.disabled = true;
  const source = radioVal("recon_source"); setStatus("recon_status", "Training PCA / reconstructing curves…", "busy");
  try {
    const payload = { source: source, fraction: parseFloat(document.getElementById("recon_fraction").value), mask: document.getElementById("recon_mask").value, method: document.getElementById("recon_method").value, curve_index: parseInt(document.getElementById("recon_curve_index").value, 10) };
    if (source === "nhf_upload") { const f = await readFileB64("recon_file"); payload.filename = f.name; payload.file_base64 = f.data; }
    const r = await api("/api/reconstruct", payload); lastResults.reconstruct = r; renderReconstruct(r);
    setStatus("recon_status", "Completed. Selected curve RMSE " + fmt(r.selected_curve.rmse_nN, 3) + " nN; peak-force error " + fmt(r.selected_curve.peak_abs_err_nN, 3) + " nN; adhesion error " + fmt(r.selected_curve.adh_abs_err_nN, 3) + " nN.", "ok");
  } catch (e) {
    setStatus("recon_status", "Error: " + e.message, "err");
    document.getElementById("recon_results").innerHTML = '<div class="placeholder"><h3>Reconstruction could not run</h3><p>' + esc(e.message) + '</p></div>';
  } finally { btn.disabled = false; }
}
function renderReconstruct(r) {
  const sc = r.selected_curve, sel = r.selected;
  let html = '<h2>RECONSTRUCT results</h2>';
  html += '<div class="kv"><span class="badge ' + (r.meta.source === "demo" ? "warn" : "") + '">' + (r.meta.source === "demo" ? "Synthetic demo curves — not experimental data" : "User-supplied NHF file (interactive demo)") + '</span> Curve index ' + sc.index + ' · ' + fmt(sel.fraction * 100, 0) + '% retained (' + sel.k_retained + ' samples) · ' + esc(sel.sampling) + ' mask · ' + esc(r.meta.method) + '</div>';
  const cards = [["Curve RMSE", fmt(sc.rmse_nN, 3) + " nN", "selected held-out curve"], ["Curve MAE", fmt(sc.mae_nN, 3) + " nN", "selected curve"], ["nRMSE", fmt(sc.nrmse_pct, 2) + " %", "of original curve range"], ["|ΔPeak force|", fmt(sc.peak_abs_err_nN, 3) + " nN", "approach maximum"], ["|ΔAdhesion|", fmt(sc.adh_abs_err_nN, 3) + " nN", "retract pull-off minimum"], ["Retained samples", sel.k_retained + " of " + r.meta.samples, "payload reduction " + fmt(100 * (1 - sel.k_retained / r.meta.samples), 1) + "%"]];
  html += '<div class="stat-grid">' + cards.map(c => '<div class="stat-card"><div class="v">' + esc(c[1]) + '</div><div class="l"><b>' + esc(c[0]) + '</b> — ' + esc(c[2]) + '</div></div>').join("") + '</div>';
  if (sel.method === "pca") html += '<div class="kv">PCA rank selected on training validation: <b>' + sel.pca_rank + '</b>; ridge: <b>' + sel.pca_ridge + '</b>. Training-only selection; test curve not used.</div>';
  html += '<div class="figure-card"><img src="' + r.figures.curve + '" alt="Original versus reconstructed force curve" onclick="zoomImage(this.src)"><div class="cap"><b>Original versus reconstructed force curve.</b> Black: original held-out waveform; coloured dots: retained samples; coloured line: reconstruction. Dotted vertical line = closest-approach sample. Units: force nN, time µs.</div></div>';
  html += '<div class="figure-card"><img src="' + r.figures.comparison + '" alt="Method comparison at selected fraction and mask" onclick="zoomImage(this.src)"><div class="cap"><b>Method comparison at ' + fmt(sel.fraction * 100, 0) + '% retained samples (' + esc(sel.sampling) + ' mask).</b> Pooled mean curve RMSE, peak-force MAE and adhesion-magnitude MAE over all ' + (r.demo_n_test_curves || 0) + ' held-out test curves of this session (log scale, nN).</div></div>';
  html += '<div class="section-title">Method comparison — ' + fmt(sel.fraction * 100, 0) + '% retained, ' + esc(sel.sampling) + ' mask</div><div class="table-wrap"><table class="data"><thead><tr><th>Method</th><th class="num">Curve RMSE (nN)</th><th class="num">Peak MAE (nN)</th><th class="num">Adhesion MAE (nN)</th><th class="num">PCA rank</th><th class="num">PCA ridge</th></tr></thead><tbody>';
  for (const row of r.comparison) { html += '<tr' + (row.method === sel.method ? ' style="background:#e4f4f5;font-weight:700"' : '') + '><td>' + esc(String(row.method).toUpperCase()) + '</td><td class="num">' + fmt(row.pooled_rmse_nN, 4) + '</td><td class="num">' + fmt(row.pooled_peak_mae_nN, 4) + '</td><td class="num">' + fmt(row.pooled_adh_mae_nN, 4) + '</td><td class="num">' + esc(row.pca_rank === "" ? "—" : row.pca_rank) + '</td><td class="num">' + esc(row.pca_ridge === "" ? "—" : row.pca_ridge) + '</td></tr>'; }
  html += '</tbody></table></div>';
  html += '<div class="section-title">Data-size comparison (estimated raw int16 curve payload)</div><div class="table-wrap"><table class="data"><thead><tr><th>Retained target</th><th class="num">Samples kept (k)</th><th class="num">Retained fraction</th><th class="num">Payload reduction</th><th class="num">Retained bytes*</th><th class="num">Raw bytes*</th></tr></thead><tbody>';
  for (const row of r.data_size) html += '<tr><td>' + fmt(row.fraction * 100, 0) + '%' + (row.fraction === 1 ? ' (identity reference)' : '') + '</td><td class="num">' + row.k_retained + '</td><td class="num">' + fmt(row.retained_pct, 1) + '%</td><td class="num">' + fmt(row.estimated_payload_reduction_pct, 1) + '%</td><td class="num">' + Number(row.retained_bytes_estimate).toLocaleString() + '</td><td class="num">' + Number(row.raw_bytes_estimate).toLocaleString() + '</td></tr>';
  html += '</tbody></table></div><div class="kv small-note">*Byte estimates cover the curves evaluated in this interactive session only (for uploaded NHF interactive mode a small training subset is used). The scientific project Challenge 1.14 reports full grouped evaluation across all 9 official files and 73,728 held-out curves per condition, plus PCA model overhead.</div>';
  html += '<p class="warn-text"><b>Limitations:</b> offline subsampling only — no instrument acquisition-time reduction was measured. Force is calibrated WaveMode NMA interaction force, not independent quasi-static spectroscopy. Synthetic demo inputs are analytical, not experimental data; interactive uploaded-NHF results are demonstration outputs, not the full grouped study.</p>';
  html += exportButton("reconstruct", "RECONSTRUCT results");
  document.getElementById("recon_results").innerHTML = html;
}

async function quitApp() {
  const st = document.getElementById("quit_status"); st.className = "status"; st.textContent = "Shutting down local server…";
  try { await fetch("/api/shutdown", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }); } catch (e) {}
  st.className = "status ok"; st.textContent = "AFM TRIAD has shut down. You can close this tab.";
}
window.addEventListener("DOMContentLoaded", async () => {
  toggleSimCustom(); toggleAssessSource(); toggleReconSource();
  try { const j = await (await fetch("/api/defaults")).json(); if (j.ok && j.demo_curves) { const max = j.demo_curves - 1; const inp = document.getElementById("recon_curve_index"); inp.max = max; document.getElementById("recon_curve_range").textContent = "(0–" + max + ")"; } } catch (e) {}
  try {
    const q = new URLSearchParams(location.search); const auto = q.get("autorun");
    if (auto === "simulate") { showTab("simulate"); setTimeout(runSimulate, 120); }
    else if (auto === "assess") { showTab("assess"); if (q.get("variant")) document.getElementById("assess_variant").value = q.get("variant"); setTimeout(runAssess, 120); }
    else if (auto === "reconstruct") { showTab("reconstruct"); setTimeout(runReconstruct, 120); }
  } catch (e) {}
});
