"""Two-page write-up docs/summary.pdf (HTML printed by headless Chrome), every number from the result files.

    python scripts/render_summary.py [--repo-url URL] [--pages-url URL] [--chrome google-chrome]
"""
import argparse, base64, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from render_docs import numbers, SHORT, f


def img(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="<repository URL>")
    ap.add_argument("--pages-url", default="<GitHub Pages URL>")
    ap.add_argument("--chrome", default="google-chrome")
    a = ap.parse_args()
    n, M, R, eh = numbers()
    font = lambda w: base64.b64encode((ROOT / "site" / "fonts" / f"atkinson-hyperlegible-latin-{w}-normal.woff2").read_bytes()).decode()
    dev, syn = M["dev"]["score"], M["synthetic_validation"]["score"]
    srows = "".join(
        f"<tr><td>{l}</td><td>{dev[l]['n']}</td><td>{f(dev[l]['exact'])}</td><td>{f(dev[l]['near'])}</td><td>{f(dev[l]['coverage_2sigma'])}</td>"
        f"<td>{syn[l]['n']}</td><td>{f(syn[l]['exact'])}</td><td>{f(syn[l]['near'])}</td><td>{f(syn[l]['coverage_2sigma'])}</td></tr>"
        for l in ("easy", "medium", "hard"))
    short = {"wong2020/fig1c_low_res": "Wong 2020", "oh2021/fig1c": "Oh 2021", "wong2020/fig1c_high_res": "Wong 2020 high-res (hole side)",
             "choi2021natphys/fig4a": "Choi 2021 (AB site)"}
    rrows = ""
    for r in R["panels"]:
        key = f"{r['dataset']}/{r['panel']}"
        fit, pub, qb = r["fit"], r["published"], r["qmc_bootstrap"]["qmc_strained"]
        dLs = r["L_qmc"]["qmc_strained"] - r["L_ipt_best"]
        pa = r["eh"]["p_agree_bootstrap"]
        rrows += (f"<tr><td>{short.get(key, key)}</td><td class='nw'>{f(fit['theta'])} ± {f(fit['theta_sigma'],2)}</td>"
                  f"<td>{pub['theta'] if pub['theta'] is not None else '–'}</td><td>{f(fit['eps'],0)}, {f(fit['w0w1'],1)}</td>"
                  f"<td>{f(r['misfit']['mean_rho'])} / {f(r['misfit']['mean_rho_null'])}</td>"
                  f"<td>{(f(100*pa,0) + ' %') if pa is not None else '–'}</td>"
                  f"<td class='nw'>{('+' if dLs>0 else '')}{f(dLs,1)} [{f(qb['lo'],0)}, {f(qb['hi'],0)}]</td></tr>")
    P_ = R["panels"]
    span = lambda xs, d=2: f(min(xs), d) if f(min(xs), d) == f(max(xs), d) else f"{f(min(xs), d)}–{f(max(xs), d)}"
    rho, rho0 = [r["misfit"]["mean_rho"] for r in P_], [r["misfit"]["mean_rho_null"] for r in P_]
    out = [r["misfit"]["frac_outside"] for r in P_]
    pa = [r["eh"]["p_agree_bootstrap"] for r in P_ if r["eh"]["p_agree_bootstrap"] is not None]
    from render_docs import rng, ipt_below_qmc
    bl = [
        f"<b>Every real map fails the fit test.</b> Mean column correlation {span(rho)}, against {span(rho0)} for {n['n_rep']} "
        f"replicates of each fitted model through the organisers' forward model; {span([100*x for x in out], 0)} % of columns fall outside "
        "the replicates' 95 % range.",
        f"<b>Electron and hole sides disagree.</b> Fitted alone, they want different parameters on {n['n_eh_disagree']} of the "
        f"{n['n_eh_tested']} panels that cover both; resampled, they agree in {span([100*x for x in pa], 0)} % of draws, against "
        + (f"{f(100*eh['agree_rate'],0)} % of {eh['n']} fresh synthetic maps." if eh else "synthetic maps."),
        f"<b>Strain is a lead.</b> Strained CT-QMC (0.15 %) beats every IPT grid point and unstrained CT-QMC on {n['n_strained_best']} of "
        f"{n['n_panels']} maps, but "
        + ("on none of them" if n['n_strained_robust'] == 0 else f"on only {n['n_strained_robust']} of them")
        + " in ≥ 95 % of bootstrap draws: not yet a measurement.",
        f"<b>Pinned windows separate the theories.</b> The peak sits within 4 meV of E<sub>F</sub> over {rng(R, 'data')} of fillings in the "
        f"data, {rng(R, 'ipt')} for the best IPT cascade, {rng(R, 'qmc_unstrained')} for unstrained and {rng(R, 'qmc_strained')} for "
        "strained CT-QMC (same order with a high-pass on both). "
        + ("IPT pins less than CT-QMC, as the organisers warn, yet the data pin less than both: ε read off an IPT fit is biased, and strain "
           "moves the theory towards the data." if ipt_below_qmc(R) else "Strain moves the theory towards the data."),
    ]
    bullets = "".join(f"<li>{b}</li>" for b in bl)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@font-face{{font-family:A;font-weight:400;src:url(data:font/woff2;base64,{font(400)}) format("woff2")}}
@font-face{{font-family:A;font-weight:700;src:url(data:font/woff2;base64,{font(700)}) format("woff2")}}
@page{{size:A4;margin:12mm 13mm 11mm 13mm}}
body{{font-family:A,sans-serif;font-size:9.4pt;line-height:1.32;color:#1D2127;margin:0}}
h1{{font-size:16pt;margin:0 0 .6mm;letter-spacing:-.01em}} .sub{{color:#4E5660;margin:0 0 2.2mm}}
h2{{font-size:10.6pt;margin:2.6mm 0 1mm}} p{{margin:0 0 1.3mm}} ol,ul{{margin:0 0 1.2mm;padding-left:4.6mm}} li{{margin:0 0 .5mm}}
table{{border-collapse:collapse;width:100%;font-size:8.3pt;margin:.6mm 0 1.4mm;font-variant-numeric:tabular-nums}}
th,td{{padding:.7mm 1.2mm;border-bottom:.3mm solid #D3D7DB;text-align:right}} th:first-child,td:first-child{{text-align:left}}
th{{color:#4E5660;font-weight:400}} .nw{{white-space:nowrap}} img{{width:100%;display:block}}
.cap{{font-size:8pt;color:#4E5660;margin:.6mm 0 1.6mm}} .pb{{break-before:page}} .grp{{text-align:center;color:#1D2127}}
</style></head><body>
<h1>Cascade Court: calibrated verdicts on magic-angle graphene</h1>
<p class="sub">MIC Hackathon 3, challenge 2.3 (Cascade Hunters). For every tunnelling map of magic-angle graphene: which theory
cascade made it, how sure we can be, where the theory fails, what to measure next, and how few spectra a self-driving microscope needs.
Code, results and the interactive page are in the repository; its README reproduces every number on a laptop CPU.</p>
<h2>Method: invert the organisers' microscope model, then calibrate</h2>
<ol>
<li><b>Bank every theory:</b> all 86 IPT cascades (plus two CT-QMC references) at four resolution levels, shifted in 0.3 mV steps:
1.2 million template spectra.</li>
<li><b>Correlate every column:</b> one matrix product; evidence −log(1 − ρ²), the likelihood with free scale, offset and noise.</li>
<li><b>Search the instrument:</b> an exact, bounded search in C over 34 481 gate maps and 435 tip-shift models per cascade.</li>
<li><b>Calibrated verdict:</b> p(cascade | map) ∝ exp(L/T), T = {n['T']} from {n['n_cal']} fresh maps (rule of three); the answer maximises
P(near hit) + 0.1 P(exact hit).</li>
</ol>
<h2>Scored task</h2>
<table><tr><th></th><th class="grp" colspan="4">dev (organisers)</th><th class="grp" colspan="4">fresh synthetic (our seeds)</th></tr>
<tr><th>level</th><th>maps</th><th>exact</th><th>near</th><th>inside 2σ</th><th>maps</th><th>exact</th><th>near</th><th>inside 2σ</th></tr>{srows}</table>
<p>Weighted near-hit score <b>{n['dev_overall']}</b> on dev and <b>{n['syn_overall']}</b> on fresh maps (organisers' baseline: 0.833 dev,
0.842 test); the 240 test rows carry σ's, and the posterior expects a near-hit rate of {n['exp_near']} there. Nothing is trained on answers.</p>
<img src="{img(ROOT / 'docs' / 'fig_scores.png')}">
<p class="cap"><b>Figure 1.</b> Left: stated probability of the top cascade against how often it is right, {n['n_val']} fresh maps (point
size: maps per bin; dashed: perfect calibration). Middle: log-evidence of the CT-QMC references minus the best of the 86 IPT cascades on
each real map, same instrument search (bars: 95 % range over 2000 block-bootstrap draws of the fillings). Right: share of fillings with
the main peak within 4 meV of E<sub>F</sub>.</p>
<h2>Beyond the leaderboard</h2>
<ul>
<li><b>Self-driving STS.</b> With the forward model as a virtual instrument, the Court picks each next gate voltage where the plausible
cascades disagree and stops at P(near hit) ≥ 0.95, without being given the gate calibration. On {n['sd_maps']} fresh maps it stopped after a
median of {n['sd_median']} spectrum (mean {n['sd_mean']}; a full map has about {n['sd_full']}: about {n['sd_fold']}× fewer), with
{n['sd_near_stop']} near hits. One spectrum at the window centre gives {n['sd_near1_agent']} near hits, one at the band edge, where a
sweep starts, {n['sd_near1_sweep']}. Probabilities on partial maps are cross-fitted on half the sessions and tested on the other half.</li>
<li><b>One twist, three views.</b> Each blind θ becomes the moiré period and diffraction-spot splitting that STM and 4D-STEM measure
(Wong 2020: {n['tw_wong']} from spectra, {n['tw_wong_pub']} published).</li>
<li><b>Ask the Court.</b> Claude (Anthropic) answers visitors from the computed results through a Vercel function that keeps the API
key off the page; the facts it may use are written by the same code that makes the page.</li>
</ul>
<h2 class="pb">Real samples, fitted blind</h2>
<table><tr><th>panel</th><th>θ (°), ± bootstrap</th><th>θ published</th><th>ε, w0/w1</th><th>mean ρ: data / replicates</th>
<th>e/h halves agree</th><th>strained CT-QMC vs best IPT</th></tr>{rrows}</table>
<img src="{img(ROOT / 'docs' / 'fig_real.png')}">
<p class="cap"><b>Figure 2.</b> Wong et al. 2020, Fig. 1c, with its smooth background removed (high-pass {n['highpass']} meV): measured map,
best IPT cascade through the fitted microscope model, and their difference. Bottom: misfit per column against the 95 % range of
{n['n_rep']} replicates of the fitted model through the organisers' forward model.</p>
<h2>Where the theory fails</h2>
<ul>{bullets}</ul>
<h2>What to measure next, and limits</h2>
<p>On every real sample the plausible cascades disagree most at ν ≈ +3 to +3.9, where the data stop: extend the gate sweep there.
Energy resolution is not the bottleneck: {n['rx_strain_42']} of the strained–unstrained contrast survives 4.2 K and 1 mV rms lock-in
modulation. <b>Limits.</b> Posteriors are over the 86 grid points; the CT-QMC references are single parameter points, so strain is
detected, not fitted; self-driving sessions run on the simulator, where the theory holds exactly.</p>
</body></html>"""
    with tempfile.TemporaryDirectory() as d:
        h = Path(d) / "summary.html"
        h.write_text(html)
        out = ROOT / "docs" / "summary.pdf"
        subprocess.run([a.chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", h.as_uri()], check=True, capture_output=True)
    print("docs/summary.pdf written")


if __name__ == "__main__":
    main()
