/* The calibration tab: entry 2 (challenge 3.7), drawn from window.CALIB (docs/court/calib-data.js, built by
   scripts/import_calibration.py from the 3.7 repository's results/court.json). */
(function () {
  "use strict";
  const REPO37 = "https://github.com/tammy357/microscopy-challenge-3.7";
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const f = (x, d = 4) => (x == null ? "–" : Number(x).toFixed(d));
  const FROM = { CsUnc: "TEM focal series", Cc: "not identifiable: chosen on the curve", dE: "not identifiable: chosen on the curve", convTEM: "TEM focal series",
    magCal: "TEM focal series and HAADF-STEM", camLCal: "gold diffraction", ellip: "gold diffraction", ellipAng: "gold diffraction", sourceSize: "HAADF-STEM",
    scanAspect: "HAADF-STEM", scanShear: "HAADF-STEM" };
  const UNIT = { CsUnc: "mm", Cc: "mm", dE: "eV", convTEM: "mrad", ellipAng: "°", sourceSize: "Å", scanShear: "°" };

  function ridgeSVG(D, i) {
    const R = D.ridge, w = 520, h = 190, pad = 38;
    const xs = R.map((r) => r.dE), x0 = Math.min(...xs), x1 = Math.max(...xs);
    const X = (v) => pad + ((v - x0) / (x1 - x0)) * (w - pad - 12);
    const Y = (v) => h - 28 - (v / 100) * (h - 48);
    const line = (key) => R.map((r, j) => `${j ? "L" : "M"}${X(r.dE).toFixed(1)},${Y(key(r)).toFixed(1)}`).join("");
    let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:620px" role="img" aria-label="expected score along the curve">`;
    for (const v of [0, 25, 50, 75, 100]) s += `<line x1="${pad}" x2="${w - 12}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eef0f4"/><text x="${pad - 6}" y="${Y(v) + 3}" font-size="10" text-anchor="end" fill="#667085">${v}</text>`;
    s += `<path d="${line((r) => r.score_Cc)}" fill="none" stroke="#2b59c3" stroke-width="1.6"/>`;
    s += `<path d="${line((r) => r.score_dE)}" fill="none" stroke="#a15c07" stroke-width="1.6" stroke-dasharray="4 3"/>`;
    s += `<path d="${line((r) => (r.score_Cc + r.score_dE) / 2)}" fill="none" stroke="#1d2433" stroke-width="2.2"/>`;
    const r = R[i];
    s += `<line x1="${X(r.dE)}" x2="${X(r.dE)}" y1="${Y(100)}" y2="${Y(0)}" stroke="#b42318" stroke-width="1.2"/>`;
    const pick = D.profile.dE;
    s += `<text x="${X(pick)}" y="${Y(100) - 4}" font-size="10" text-anchor="middle" fill="#1d2433">submitted</text><line x1="${X(pick)}" x2="${X(pick)}" y1="${Y(100)}" y2="${Y(96)}" stroke="#1d2433"/>`;
    for (const v of [0.3, 0.5, 0.7, 0.9, 1.1]) if (v >= x0 && v <= x1) s += `<text x="${X(v)}" y="${h - 12}" font-size="10" text-anchor="middle" fill="#667085">${v}</text>`;
    s += `<text x="${(w + pad) / 2}" y="${h - 1}" font-size="10" text-anchor="middle" fill="#667085">energy spread dE (eV) on the curve; Cc follows from the focal spread</text>`;
    return s + `</svg>`;
  }


  function cacheSVG(C) {
    const w = 520, h = 200, pad = 44, x = C.offsets.map((v) => v * 1e4), lo = Math.min(...C.fresh_process, ...C.one_process);
    const a = C.one_process.map((v) => v - lo), b = C.fresh_process.map((v) => v - lo), top = Math.max(...a, ...b);
    const X = (v) => pad + ((v - x[0]) / (x[x.length - 1] - x[0])) * (w - pad - 12), Y = (v) => h - 30 - (v / top) * (h - 50);
    let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:620px" role="img" aria-label="deviance against magnification, one process and fresh processes">`;
    for (const v of [-3, -2, -1, 0, 1, 2, 3]) s += `<text x="${X(v)}" y="${h - 14}" font-size="10" text-anchor="middle" fill="#667085">${v}</text>`;
    s += `<text x="${(w + pad) / 2}" y="${h - 1}" font-size="10" text-anchor="middle" fill="#667085">magCal minus its true value (× 10⁻⁴)</text>`;
    s += `<line x1="${X(0)}" x2="${X(0)}" y1="${Y(top)}" y2="${Y(0)}" stroke="#98a2b3" stroke-dasharray="2 3"/>`;
    s += `<path d="${b.map((v, j) => `${j ? "L" : "M"}${X(x[j]).toFixed(1)},${Y(v).toFixed(1)}`).join("")}" fill="none" stroke="#1d2433" stroke-width="1.8"/>`;
    let st = "";
    a.forEach((v, j) => { st += `${j ? "L" : "M"}${X(x[j]).toFixed(1)},${Y(v).toFixed(1)}`; if (j < a.length - 1) st += `L${X(x[j + 1]).toFixed(1)},${Y(v).toFixed(1)}`; });
    s += `<path d="${st}" fill="none" stroke="#b42318" stroke-width="1.8" stroke-dasharray="5 3"/>`;
    s += `<text x="${(w + pad) / 2}" y="14" font-size="10" text-anchor="middle" fill="#1d2433">solid: a fresh TEM-view process for every value</text>`;
    s += `<text x="${(w + pad) / 2}" y="28" font-size="10" text-anchor="middle" fill="#b42318">dashed: one long-lived process, sweeping upwards</text>`;
    return s + `</svg>`;
  }

  window.renderCalib = function (el, D) {
    const tol = D.tolerances;
    const rows = Object.keys(D.profile).map((k) => {
      const sd = D.sd[k];
      return `<tr><td>${esc(k)}</td><td>${esc(f(D.profile[k], k === "ellipAng" || k === "scanShear" ? 3 : 5))} ${esc(UNIT[k] || "")}</td><td>${sd != null ? esc(f(sd, 6)) : "–"}</td><td>${esc(tol[k])}</td><td>${esc(FROM[k])}</td></tr>`;
    }).join("");
    const syn = D.synthetic, n = syn.length;
    const med = (a) => { const b = [...a].sort((x, y) => x - y); return b.length ? (b.length % 2 ? b[(b.length - 1) / 2] : (b[b.length / 2 - 1] + b[b.length / 2]) / 2) : null; };
    const ident = Object.keys(D.profile).filter((k) => k !== "Cc" && k !== "dE");
    const v1 = D.synthetic_v1 || [];
    const identMed = (a) => med(a.flatMap((x) => ident.map((k) => x.per[k])));
    const synRow = n ? `<p>On ${n} synthetic mystery instruments with known answers, scored by the organisers' <code>score_profile.py</code>: total ${syn.map((x) => x.total.toFixed(1)).join(", ")} (median ${med(syn.map((x) => x.total)).toFixed(1)}). The nine identifiable parameters score a median of ${identMed(syn).toFixed(1)}${v1.length ? ` (${identMed(v1).toFixed(1)} for the same instruments before we found the cache trap below)` : ""}; Cc and dE, which no method can separate, ${med(syn.flatMap((x) => [x.per.Cc, x.per.dE])).toFixed(1)}.</p>` : "";
    const cxAll = D.crossexam.crossexam;
    const cxRows = cxAll ? Object.entries(cxAll.rows).filter(([k]) => !["Cc", "dE"].includes(k)).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${f(v.truth)}</td><td>${f(v.fitted)}</td><td>${(v.shift >= 0 ? "+" : "") + f(v.shift)}</td><td>${tol[k] ? (Math.abs(v.shift) / tol[k]).toFixed(2) : "–"}</td></tr>`).join("") : "";
    const abl = Object.entries(D.crossexam).filter(([k]) => k !== "crossexam").map(([k, v]) => {
      const r = v.rows;
      return `<tr><td>${esc(v.reality)}</td><td>${f(r.focal_spread_A.fitted, 1)} Å</td><td>${f(r.convTEM.fitted, 3)}</td><td>${f(r.sourceSize.fitted, 3)} Å</td><td>${f(v.deviance_per_px.tem, 2)} / ${f(v.deviance_per_px.stem, 2)}</td></tr>`;
    }).join("");
    el.innerHTML = `
      <div class="cards2">
        <div>
          <h2>Entry 2, challenge 3.7: calibrate, then cross-examine</h2>
          <p>Eleven hidden parameters of a mystery instrument, from a TEM focal series, a gold diffraction pattern and a HAADF image.
          Every acquisition is fitted pixel by pixel with TEM-view itself; at the answer the residuals are pure counting noise
          (Poisson deviance per pixel ${f(D.deviance_per_px.tem, 2)}, ${f(D.deviance_per_px.stem, 2)} and ${f(D.deviance_per_px.diffraction, 2)}).
          <a href="${REPO37}" target="_blank" rel="noopener">The repository</a>; its
          <a href="${REPO37}/blob/main/docs/calibration-certificate.md" target="_blank" rel="noopener">calibration certificate</a> gives every value with its expanded uncertainty, budget and traceability.</p>
          <table><tr><th>Parameter</th><th>Value</th><th>1σ</th><th>Tolerance</th><th>Read from</th></tr>${rows}</table>
          ${synRow}
        </div>
        <div>
          <h2>Walk along the curve the data cannot see</h2>
          <p>TEM-view uses Cc and dE only through their focal spread, here ${f(D.focal_spread, 2)} Å. Every point on this curve gives
          images that are identical pixel for pixel (largest difference ${D.checks.max_abs_image_difference_same_D}), so the data cannot choose.
          The scorer still wants one value of each: the lines show the expected score if Cc and dE were drawn uniformly from the allowed
          ranges (blue: Cc, brown dashed: dE, black: their mean). Predicted from the source code and committed before fitting.</p>
          <input type="range" id="ridgeSlide" min="0" max="${D.ridge.length - 1}" value="0" style="width:100%;max-width:620px">
          <div id="ridgePlot"></div>
          <div id="ridgeRead" class="kv"></div>
        </div>
      </div>
      <h2>Cross-examination: a microscope with the six physics fixes, calibrated with TEM-view as shipped</h2>
      <p>Our repaired twin from the 3.9 audit stands in for a microscope that obeys the physics TEM-view leaves out. It recorded the same
      acquisitions with the profile above; the same code then calibrated them with TEM-view as shipped.</p>
      <div class="cards2"><div><table><tr><th>Parameter</th><th>True</th><th>Calibrated</th><th>Shift</th><th>Shift / tolerance</th></tr>${cxRows}
      <tr><td>deviance per pixel, TEM / STEM</td><td colspan="4">${cxAll ? f(cxAll.deviance_per_px.tem, 2) + " / " + f(cxAll.deviance_per_px.stem, 2) : ""}: the twin can no longer reproduce the data</td></tr></table></div>
      <div>${abl ? `<table><tr><th>Reality: one fix at a time</th><th>Focal spread</th><th>convTEM</th><th>Source size</th><th>Deviance TEM / STEM</th></tr>${abl}</table><p class="muted">True values: focal spread ${f(cxAll.rows.focal_spread_A.truth, 1)} Å, convTEM ${f(cxAll.rows.convTEM.truth, 3)} mrad, source size ${f(cxAll.rows.sourceSize.truth, 3)} Å.</p>` : ""}</div></div>
      ${D.cache ? `<h2>A trap in the twin: the image depends on what you simulated before</h2>
      <div class="cards2"><div><p>TEM-view caches each projected potential under a key that rounds the pixel size to 10⁻⁴ Å. In one long-lived
      session, an image at a new magnification can reuse the potential built for an earlier, slightly different one, so the same settings
      give different images depending on history. A calibration moves the magnification by exactly such tiny steps, so a local optimiser
      stops on a step edge. The plot is the same five TEM images of a synthetic instrument with a known answer, compared with its data at
      each magnification: in one process (dashed) the misfit jumps and freezes; with a fresh process for every value (solid) it is smooth,
      with its minimum at the true value. Our final pipeline starts a fresh process whenever the magnification changes.</p></div>
      <div>${cacheSVG(D.cache)}</div></div>` : ""}
      ${D.trackb ? `<h2>Track B on real data: the organisers' own graphene video</h2>
      <p>${esc(D.trackb.source)}. ${D.trackb.frames} frames; graphene's 1.42 Å bonds are the ruler.</p>
      <table><tr><th>Measured</th><th>Real microscope</th><th>TEM-view</th></tr>
      <tr><td>Field of view</td><td>${f(D.trackb.field_nm, 1)} nm (pixel ${f(D.trackb.pixel_A, 4)} Å), not the 16 nm the frames are labelled with</td><td>–</td></tr>
      <tr><td>Scan aspect, shear (frame to frame, ${D.trackb.frames_used} frames)</td><td>${f(D.trackb.scanAspect.mean, 4)} ± ${f(D.trackb.scanAspect.sd, 4)}, ${f(D.trackb.scanShear.mean, 2)} ± ${f(D.trackb.scanShear.sd, 2)}°</td><td>one value of each per profile</td></tr>
      <tr><td>Carbon column width (FWHM)</td><td>${f(D.trackb.fwhm_real, 3)} ± ${f(D.trackb.fwhm_real_sd, 3)} Å</td><td>at least ${f(Math.min(...Object.values(D.trackb.fwhm_twin)), 3)} Å at any source size</td></tr>
      <tr><td>Si/C Z exponent (${D.trackb.n_si} Si atoms)</td><td>${f(D.trackb.z_real.mean, 2)} ± ${f(D.trackb.z_real.sd, 2)}</td><td>${f(Math.min(...D.trackb.z_twin_smallest_source), 2)} to ${f(Math.max(...D.trackb.z_twin_smallest_source), 2)} at the smallest source size, up to ${f(D.trackb.z_twin[1], 2)} at larger ones</td></tr></table>` : ""}`;
    const slide = el.querySelector("#ridgeSlide");
    let best = 0;
    D.ridge.forEach((r, j) => { if (Math.abs(r.dE - D.profile.dE) < Math.abs(D.ridge[best].dE - D.profile.dE)) best = j; });
    slide.value = best;
    const draw = () => {
      const i = +slide.value, r = D.ridge[i];
      el.querySelector("#ridgePlot").innerHTML = ridgeSVG(D, i);
      el.querySelector("#ridgeRead").textContent = `dE ${r.dE.toFixed(3)} eV, Cc ${r.Cc.toFixed(3)} mm: the same images. Expected score: Cc ${r.score_Cc.toFixed(1)}, dE ${r.score_dE.toFixed(1)}, mean ${((r.score_Cc + r.score_dE) / 2).toFixed(1)}.`;
    };
    slide.oninput = draw;
    draw();
  };
})();
