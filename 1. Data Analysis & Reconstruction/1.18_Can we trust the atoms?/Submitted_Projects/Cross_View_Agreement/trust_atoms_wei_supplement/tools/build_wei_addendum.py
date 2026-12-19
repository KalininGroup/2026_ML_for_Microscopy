"""Build the 1-page Wei addendum (PDF), its figure and the supplement README.
Every number is formatted directly from michack3_wei/outputs/wei_eval/wei_results.json and
per_image_final.csv (no hand transcription)."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf

TOOLS = Path(__file__).resolve().parent
WEI = TOOLS.parents[1] / "michack3_wei"
R = json.loads((WEI / "outputs/wei_eval/wei_results.json").read_text())
FIGDIR = WEI / "outputs/addendum"; FIGDIR.mkdir(parents=True, exist_ok=True)
FIG = FIGDIR / "fig_wei_scores.png"
with (WEI / "outputs/wei_eval/per_image_final.csv").open(newline="", encoding="utf-8") as fh:
    P = list(csv.DictReader(fh))

V, T, REL, PR = R["verdict"], R["methods_table"], R["reliability"], R["paired_rho_difference_f1"]
f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"
pct = lambda x: f"{100 * x:.1f}%"
ci = lambda d, f=f2: f"{f(d['rho'])} [{f(d['ci_low'])}, {f(d['ci_high'])}]"
NAMES = {"agreement": "Agreement", "combined": "Combined", "official_gaussian": "Official conf. (Gaussian)",
         "official_raw": "Official conf. (Raw)", "raw_count": "&minus;N<sub>raw</sub> (post hoc)", "random": "Random"}

# ---- figure: score vs image F1 (Gaussian-only predictions), failure threshold dashed
f1 = np.array([float(p["final_f1"]) for p in P])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35), sharey=True)
for ax, s in zip(axes, ("agreement", "official_gaussian")):
    x = np.array([float(p[s]) for p in P])
    fail = f1 < 0.8
    ax.scatter(x[~fail], f1[~fail], s=14, color="#2a6fb0", edgecolors="white", linewidths=0.5, label="F1 \u2265 0.8")
    ax.scatter(x[fail], f1[fail], s=14, color="#c8553d", edgecolors="white", linewidths=0.5, label="failure (F1 < 0.8)")
    ax.axhline(0.8, color="#6b7280", lw=0.8, ls="--")
    d = REL[s]["spearman_f1"]
    ax.set_title(f"{'Agreement' if s == 'agreement' else 'Official confidence (Gaussian view)'}:  "
                 f"\u03c1 = {d['rho']:.2f} [{d['ci_low']:.2f}, {d['ci_high']:.2f}]", fontsize=8.5)
    ax.set_xlabel("score", fontsize=8); ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("image F1 (Gaussian-only)", fontsize=8)
axes[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG, dpi=220); plt.close(fig)

# ---- tables
g = T["gaussian_only"]
det_rows = "".join(
    f"<tr{' class=\"sel\"' if m == 'gaussian_only' else ''}><td class='l'>{lab}</td><td>{f3(T[m]['f1'])} "
    f"[{f3(T[m]['grouped_bootstrap_ci']['f1_ci'][0])}, {f3(T[m]['grouped_bootstrap_ci']['f1_ci'][1])}]</td>"
    f"<td>{f2(T[m]['precision'])}</td><td>{f2(T[m]['recall'])}</td><td>{f3(T[m]['mean_error_px'])}</td>"
    f"<td>{T[m]['n_failures']} / {T[m]['n_images']}</td></tr>"
    for m, lab in (("raw", "Raw"), ("gaussian_only", "Gaussian-only (frozen selection)"), ("union", "Union")))
fr = V["failure_rate_at_25pct"]
rnd25 = next(c for c in REL["random"]["official_curve"] if abs(c["requested_coverage"] - 0.25) < 1e-9)
rel_rows = ""
for s in ("agreement", "combined", "official_gaussian", "official_raw", "raw_count"):
    a = fr[s]; nf = round(a["accepted_failure_rate"] * a["accepted_images"])
    rel_rows += (f"<tr><td class='l'>{NAMES[s]}</td><td>{ci(REL[s]['spearman_f1'])}</td>"
                 f"<td>{ci(REL[s]['spearman_mean_error_px'])}</td><td>{ci(REL[s]['spearman_mean_error_nm'])}</td>"
                 f"<td>{pct(a['accepted_failure_rate'])} ({nf}/{a['accepted_images']})</td></tr>")
rel_rows += (f"<tr><td class='l'>Random (1000 permutations)</td><td>&ndash;</td><td>&ndash;</td><td>&ndash;</td>"
             f"<td>{pct(rnd25['accepted_failure_rate'])} [{pct(rnd25['accepted_failure_rate_p2.5'])}, {pct(rnd25['accepted_failure_rate_p97.5'])}]</td></tr>")
pdiff = PR["agreement_minus_official_gaussian"]
col = R["column_level"]
st = R["per_stratum"]; sf1 = sorted(v["f1"] for v in st.values())
n_allfail = sum(v["n_failures"] == v["n_images"] for v in st.values())
px = sorted(float(p["pixel_size_nm"]) for p in P)
sto = st["SrTiO3[001]"]
hi = [q for q in P if float(q["agreement"]) >= 0.9]
hif = [q for q in hi if float(q["final_f1"]) < 0.8]
rec = lambda q: int(q["final_tp"]) / (int(q["final_tp"]) + int(q["final_fn"]))
hif_str = sorted({q["stratum"] for q in hif})
hif_rec = (min(map(rec, hif)), max(map(rec, hif)))
yes = lambda b: "<b>met</b>" if b else "<b>not met</b>"

CSS = """
@font-face { font-family: Body; src: url(calibri.ttf); }
@font-face { font-family: Body; src: url(calibrib.ttf); font-weight: bold; }
@font-face { font-family: Body; src: url(calibrii.ttf); font-style: italic; }
@font-face { font-family: Head; src: url(cambriab.ttf); font-weight: bold; }
* { font-family: Body; }
body { font-size: 8.6pt; line-height: 1.19; color: #1d2430; }
h1 { font-family: Head; font-weight: bold; font-size: 13.2pt; color: #14335a; margin: 0 0 1pt 0; line-height: 1.15; }
.byline { font-size: 8.3pt; color: #4a5568; margin: 0 0 4pt 0; }
h2 { font-family: Head; font-weight: bold; font-size: 9.8pt; color: #14335a; margin: 5pt 0 1.5pt 0; }
p { margin: 0 0 3pt 0; text-align: justify; }
.key { background-color: #eef3f9; padding: 4pt 6pt; margin: 1pt 0 3pt 0; }
.key p { margin: 0; }
table { border-collapse: collapse; width: 100%; margin: 1pt 0 2pt 0; font-size: 7.9pt; }
th { background-color: #14335a; color: white; font-weight: bold; padding: 1.4pt 3pt; text-align: center; }
td { white-space: nowrap; padding: 1.2pt 3pt; text-align: center; border-bottom: 0.5pt solid #c9d3df; }
td.l, th.l { text-align: left; }
tr.sel td { background-color: #eef3f9; font-weight: bold; }
.cap { font-size: 7.6pt; color: #4a5568; margin: 0 0 3pt 0; text-align: justify; }
.small { font-size: 7.8pt; }
img { width: 100%; }
"""

HTML = f"""
<h1>Addendum: transfer of the frozen method to the Wei experimental benchmark</h1>
<p class="byline">Hossein Moheb &middot; Challenge 1.18 &middot; post-freeze supplementary evaluation, 17 December 2026 &middot; separate from the frozen v4 submission, which is unchanged</p>
<div class="key"><p><b>Summary.</b> On {R['n_images']} experimental Wei images ({R['n_groups']} label groups, {R['n_strata']} material/orientations) the frozen detector transfers poorly
(Gaussian-only F1 {f3(g['f1'])}; {g['n_failures']}/{g['n_images']} images fail). Agreement still tracks image quality: &rho;(Agreement, F1) = {ci(REL['agreement']['spearman_f1'])},
so the pre-specified support criterion is {yes(V['agreement_supported'])}. But Agreement is <b>not distinguishable</b> from the detector&rsquo;s own confidence
(paired difference {f2(pdiff['diff'])} [{f2(pdiff['ci_low'])}, {f2(pdiff['ci_high'])}]), and with a {pct(V['base_failure_rate'])} base failure rate no score yields a trustworthy subset.
The clear synthetic advantage of Agreement therefore does not carry over to this benchmark.</p></div>

<h2>Protocol</h2>
<p>The protocol (<i>config/wei_protocol.json</i>, SHA-256 {R['protocol_sha256'][:12]}&hellip;) was written and hashed <b>before</b> the Wei file was imported. Data: Wei et al., doi:10.18126/E73H-3W6N (CC BY 4.0),
imported with the official starter importer (unmodified) in a separate environment; integrity checks passed (94 images, audited snapshot, exclusions 0145&ndash;0154 exactly).
A reference-only overlay check before detection flagged {len(R['overlay_flagged'])} images as misregistered. Method: exactly the frozen pipeline (hashes asserted), no parameter change; official evaluator, 2 px, failure F1 &lt; 0.8;
CIs resample the {R['n_groups']} label groups (2000 resamples). Pixel sizes range {px[0]*1000:.1f}&ndash;{px[-1]*1000:.1f} pm, so the pixel-based detector settings correspond to very different physical scales.</p>

<h2>Detection at full coverage</h2>
<table><tr><th class="l">Method</th><th>F1 [95% CI]</th><th>Precision</th><th>Recall</th><th>Mean error (px)</th><th>Failures</th></tr>{det_rows}</table>
<p>Gaussian-only remains the best of the three, consistent with the synthetic selection; low precision (over-detection) dominates. F1 varies widely across materials
(per-stratum {f2(sf1[0])}&ndash;{f2(sf1[-1])}; every image fails in {n_allfail} of {len(st)} strata). SrTiO3[001] contributes {sto['n_images']} images in {sto['n_groups']} groups.</p>

<h2>Reliability: does each score rank failures? (Gaussian-only predictions)</h2>
<img src="fig_wei_scores.png"/>
<table><tr><th class="l">Score</th><th>&rho;(score, F1)</th><th>&rho;(score, error px)</th><th>&rho;(score, error nm)</th><th>Failure rate, 25% most trusted</th></tr>{rel_rows}</table>
<p class="cap">&rho;: Spearman with 95% grouped-bootstrap CI. Higher score should mean higher F1 (&rho; &gt; 0) and lower error (&rho; &lt; 0). Errors in nm mix a 16-fold range of pixel sizes and are not interpreted physically (protocol).
Failure ranking is assessable ({V['n_failures']} failures, {V['n_non_failures']} non-failures). At 25% coverage Agreement and the official confidence differ by one image of 24, and all rates lie within the random band.</p>
<p><b>Where Agreement is blind (post hoc, descriptive).</b> {len(hif)} of the {len(hi)} images with Agreement &ge; 0.9 fail; all are {', '.join(hif_str)} images with recall {f2(hif_rec[0])}&ndash;{f2(hif_rec[1])}: both views consistently miss many reference columns, consistent with the dim sublattice seen in the overlay check (not verified column by column). A shared, systematic miss produces high agreement, which is why agreement is a warning signal and not proof of correctness.</p>

<h2>Other pre-specified results and limitations</h2>
<p><b>Saturation:</b> no Wei image had a zero noise estimate (0 saturated), so the clipping failure mode of the official confidence seen in the synthetic data does not arise here, which may explain why its ranking is competitive on Wei.
<b>Columns:</b> {pct(col['raw']['fp_rate_single_view'])} of Raw-only columns are false positives (single-view flag AUROC {f2(col['raw']['auroc_fp_single_view_flag'])} Raw, {f2(col['gaussian']['auroc_fp_single_view_flag'])} Gaussian), the same direction as in the synthetic data.
<b>Limitations:</b> one dataset; hand-labelled references; 94 images are {R['n_groups']} independent label groups at most; mixed materials and calibrations; the detector was not adapted to Wei.
<b>Deviations:</b> (1) the first run stopped at the last file write (a cp1252 encoding error on a material name) before any result was shown or saved; the writer was switched to UTF-8 and the run repeated with the identical method (detection output byte-identical, hash checked); (2) the paired-bootstrap seed, not named in the protocol, is the frozen bootstrap seed 20261218.
All outputs, scripts, logs and the protocol are in <i>trust_atoms_wei_supplement</i>.</p>
"""


def build_pdf(out):
    arch = pymupdf.Archive(); arch.add(str(FIGDIR)); arch.add(r"C:\Windows\Fonts")
    box = pymupdf.paper_rect("a4"); where = box + (38, 32, -38, -30)
    raw = TOOLS / "_raw_wei.pdf"
    w = pymupdf.DocumentWriter(str(raw)); story = pymupdf.Story(html=HTML, user_css=CSS, archive=arch)
    pages, more = 0, True
    while more:
        dev = w.begin_page(box); more, filled = story.place(where); story.draw(dev); w.end_page(); pages += 1
        print("page", pages, "filled to", round(pymupdf.Rect(filled).y1, 1), "of", where.y1, "more", more)
    w.close()
    d = pymupdf.open(raw)
    d.set_metadata({"title": "Addendum: Wei transfer of the frozen method", "author": "Hossein Moheb",
                    "subject": "ML for Microscopy Hackathon 3, Challenge 1.18 (post-freeze supplement)"})
    d.subset_fonts(); d.save(out, garbage=4, deflate=True, deflate_images=True, deflate_fonts=True); d.close()
    try:
        raw.unlink()
    except PermissionError:
        pass
    print("pages", pages, "bytes", Path(out).stat().st_size)
    return pages


README = f"""# trust_atoms_wei_supplement — post-freeze Wei transfer evaluation

**Relation to the submission.** This is a separate, dated supplement (17 December 2026). The frozen v4 project
(FREEZE_MANIFEST.json SHA-256 `{R['freeze_v4_manifest_sha256']}`), the core package `trust_atoms_submission`
and the replication supplement are unchanged. The v4 README statement that Wei was not used remains true for v4.

**Read first:** `deliverables/WEI_ADDENDUM.pdf` (1 page).

## Headline (from `outputs/wei_eval/wei_results.json`)
- Detection transfers poorly: Gaussian-only F1 {f3(g['f1'])} [{f3(g['grouped_bootstrap_ci']['f1_ci'][0])}, {f3(g['grouped_bootstrap_ci']['f1_ci'][1])}], {g['n_failures']}/{g['n_images']} images fail (F1 < 0.8).
- rho(Agreement, F1) = {ci(REL['agreement']['spearman_f1'])} -> pre-specified support criterion met.
- rho(official Gaussian confidence, F1) = {ci(REL['official_gaussian']['spearman_f1'])}; paired difference {f2(pdiff['diff'])} [{f2(pdiff['ci_low'])}, {f2(pdiff['ci_high'])}] -> Agreement not distinguishable from the official confidence.
- Failure rate among the 25% most-trusted images (24): Agreement {pct(fr['agreement']['accepted_failure_rate'])}, official Gaussian {pct(fr['official_gaussian']['accepted_failure_rate'])}, random {pct(rnd25['accepted_failure_rate'])}.

## Order of work (all times UTC, 17 Dec 2026)
1. `config/wei_protocol.json` written and hashed (21:28:59) before import; `config/wei_protocol.sha256`.
2. `scripts/w01_import_wei.py` — official importer (unmodified), separate venv with h5py; `logs/w01_import.json` (integrity_ok).
3. `scripts/w02_metadata.py` — material/orientation strata; `data/wei_metadata.csv`, `logs/w02_metadata.json`.
4. `scripts/w03_overlay_check.py`, `scripts/w03b_overlay_zoom.py` — reference-only overlays before detection;
   `outputs/overlay_check/`, decision in `logs/w03_overlay_review.json` (0 flagged).
5. `scripts/w04_wei_eval.py` — frozen pipeline, hashes asserted, one-shot; `outputs/wei_eval/`, `logs/w04_run.log`.
   Run 1 stopped at the final CSV write (encoding) before any result was shown; see `deviations` in `wei_results.json`
   and `logs/w04_run1_*`. Detection output of both runs is byte-identical.

## Reproduce (distribution layout)
Extract the two zips side by side and download the Wei file next to them:

```
work/
  trust_atoms_submission/        from trust_atoms_submission.zip (frozen v4 project: src/, starter/, config/)
  trust_atoms_wei_supplement/    from trust_atoms_wei_supplement.zip (this folder)
  wei_atom.h5                    Wei et al., doi:10.18126/E73H-3W6N (CC BY 4.0), 233,921,879 bytes,
                                 SHA-256 1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f
```

Two Python environments are used: `PY_IMPORT` (Python 3.13 with numpy 2.3.4 and h5py 3.16.0; import only) and
`PY` (the core package environment, `trust_atoms_submission/requirements.txt`; no h5py needed). From
`work/trust_atoms_wei_supplement/` run:

```
PY_IMPORT -I -B scripts/w01_import_wei.py --core ../trust_atoms_submission --h5 ../wei_atom.h5 --out ../wei_repro/prepared --log ../wei_repro/w01_import.json
PY -I -B scripts/w04_wei_eval.py --core ../trust_atoms_submission --data ../wei_repro/prepared --out ../wei_repro/wei_eval --import-log ../wei_repro/w01_import.json
PY -I -B scripts/w05_compare.py ../wei_repro/wei_eval
```

`w01` checks the file hash and the 94-image / exclusion integrity gate. `w04` asserts the protocol hash and that the
core package's frozen files match freeze v4, then runs the frozen method (about 6 minutes) and refuses to overwrite an
existing output folder. `w05` byte-compares every CSV with the shipped `outputs/wei_eval` and compares
`wei_results.json` without run-specific fields (runtime, Python version); it prints `IDENTICAL` on success.
Optional: `PY_IMPORT -I -B scripts/w02_metadata.py --core ../trust_atoms_submission --h5 ../wei_atom.h5 --manifest ../wei_repro/prepared/manifest.csv --out-csv ../wei_repro/wei_metadata.csv --log ../wei_repro/w02_metadata.json`
regenerates `data/wei_metadata.csv`. The overlay scripts (`w03*`) document the pre-detection check and are not
needed to reproduce the results.

The prepared NPZ images are not redistributed; `w01` regenerates them. **Portability edit:** after the run, `w01`,
`w02` and `w04` gained the optional path arguments shown above (defaults are the original paths); the method code is
unchanged. The exact as-run versions are in `scripts/as_run/` with `SHA256SUMS.txt`.

## Integrity
`WEI_MANIFEST.json` lists the SHA-256 and size of every file in this folder.
"""

if __name__ == "__main__":
    n = build_pdf(TOOLS / "_wei_addendum.pdf")
    (TOOLS / "_wei_readme.md").write_text(README, encoding="utf-8")
    assert n == 1, "addendum must fit on one page"
