"""Two-page project write-up (DOCX; the build converts it to PDF). Numbers from numbers.collect()."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
NAVY = RGBColor(0x0B, 0x1F, 0x3A)
BLUE = RGBColor(0x1F, 0x7A, 0xE0)
MUTED = RGBColor(0x5B, 0x6B, 0x7F)
FONT = "Inter"


def _shade(cell, hex_fill):
    tc = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc.append(shd)


def para(doc, parts, size=9.5, after=4, align=None, color=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 1.12
    if align:
        p.alignment = align
    for seg in (parts if isinstance(parts, list) else [parts]):
        t, bold = (seg, False) if isinstance(seg, str) else seg
        r = p.add_run(t)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = FONT
        if color:
            r.font.color.rgb = color
    return p


def heading(doc, t):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(t)
    r.bold = True
    r.font.size = Pt(12)
    r.font.name = FONT
    r.font.color.rgb = BLUE


def bullet(doc, parts, size=9.5):
    p = para(doc, parts, size=size, after=1)
    p.style = doc.styles["List Bullet"]
    p.paragraph_format.left_indent = Inches(0.22)
    return p


def fix_widths(t, widths):
    t.autofit = False
    grid = t._tbl.tblGrid
    for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[j] * 1440)))
    for row in t.rows:
        for j, w in enumerate(widths):
            row.cells[j].width = Inches(w)


def table(doc, header, rows, widths, bold_col=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        _shade(c, "0B1F3A")
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold, r.font.size, r.font.name = True, Pt(8.5), FONT
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.rows[i + 1].cells[j]
            if i % 2 == 0:
                _shade(c, "F4F7FB")
            c.text = ""
            r = c.paragraphs[0].add_run(v)
            r.font.size, r.font.name = Pt(8.5), FONT
            r.bold = j == bold_col
    fix_widths(t, widths)
    for i, row in enumerate(t.rows):
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.keep_with_next = i < len(t.rows) - 1  # never split a table across pages
    return t


def picture(doc, path, width, caption=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(path), width=Inches(width))
    if caption:
        para(doc, caption, size=8, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)


def build(out: Path, N: dict, figs: dict) -> Path:
    from .numbers import ENHANCER_NAMES, fmt
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(9.5)
    for s in doc.sections:
        s.page_width, s.page_height = Inches(8.27), Inches(11.69)
        s.left_margin = s.right_margin = Inches(0.7)
        s.top_margin = s.bottom_margin = Inches(0.55)

    head = doc.add_table(rows=1, cols=2)
    fix_widths(head, [0.95, 5.9])
    lc, rc = head.rows[0].cells
    lc.paragraphs[0].add_run().add_picture(str(DOCS / "SAAR_Lab_Logo.png"), width=Inches(0.7))
    p = rc.paragraphs[0]
    r = p.add_run("Can we trust the atoms?")
    r.bold, r.font.size, r.font.name, r.font.color.rgb = True, Pt(22), FONT, NAVY
    r = rc.add_paragraph().add_run("Does image enhancement improve atomic-column measurement, and can we tell when "
                                   "it fails?")
    r.font.size, r.font.name, r.font.color.rgb = Pt(11), FONT, MUTED
    r = rc.add_paragraph().add_run("MIC Hackathon 3 · Challenge 1.18 · SAAR Lab · "
                                   "github.com/SAAR-Lab/mic-can-we-trust-atoms")
    r.font.size, r.font.name, r.font.color.rgb = Pt(8.5), FONT, BLUE

    heading(doc, "Problem")
    para(doc, ["STEM analysis pipelines often denoise an image before locating atomic columns. Denoising makes a "
               "lattice easier to see, but it can shift peaks, merge neighbours, erase weak columns or invent new "
               "ones. We ask two questions: ", ("does enhancement improve the measurement", True), " (detection "
               "and position), and ", ("can a system tell, image by image and column by column, when its own "
               "output should not be trusted", True), "? Rules: one-to-one matching within 2 px; an image fails "
               "when F1 < 0.8; the same detector before and after enhancement; every choice frozen on development "
               "scenes before evaluation."])

    heading(doc, "Approach: one frozen pipeline")
    picture(doc, figs["pipeline"], 5.3)
    for parts in [
        [("Leak-free protocol. ", True), "Development scenes split by scene into dev-train (networks) and dev-calib "
         "(tuning, main-track choice, confidence, threshold); 404 test scenes opened once, after a freeze record "
         "whose fingerprint every evaluation stage re-checks. Intervals resample scenes."],
        [("Fair comparison. ", True), "Nine enhancers feed the unchanged starter detector (v1); a threshold-free "
         "PR curve (AP) separates real gains from shifted operating points. Every reference column is labelled "
         "rescued, destroyed, invented, shifted or lost; re-noising gives bias and spread against the Cramér-Rao "
         "bound."],
        [("Calibrated trust. ", True), "image_confidence = calibrated P(F1 ≥ 0.8) from reference-free cues, with a "
         "one-sided domain guard and a Learn-then-Test acceptance threshold; each column gets P(true) and a 90 % "
         "conformal error bound. Learned detectors form a separate track."],
    ]:
        bullet(doc, parts)

    heading(doc, "Part 1 · Does enhancement help the measurement?")
    rows = sorted(N["ladder_table"], key=lambda r: -(r["f1_v1"] or 0))
    para(doc, [("Same detector v1, 4 848 synthetic evaluation images (404 scenes). ", True),
               "Every enhancer raises F1 and its scene-bootstrap interval never overlaps raw; the threshold-free AP "
               "ranks them the same way. The starter's published numbers are first reproduced to the fourth "
               "decimal."], after=2)
    table(doc, ["Enhancer", "F1", "Error (px)", "Failures", "AP"],
          [[ENHANCER_NAMES[r["method"]], fmt(r["f1_v1"]), fmt(r["err_v1"], 4), fmt(r["fail_v1"], 3, True),
            fmt(r["ap_v2"])] for r in rows], [2.2, 1.0, 1.0, 1.0, 1.0], bold_col=0)
    imgs = [figs[k] for k in ("attribution", "crlb") if k in figs]
    if imgs:
        t = doc.add_table(rows=1, cols=len(imgs))
        for c, im in zip(t.rows[0].cells, imgs):
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.paragraphs[0].add_run().add_picture(str(im), width=Inches(2.95))
        para(doc, "Left: columns rescued and destroyed by each enhancer (percent of reference columns). Right: "
                  "position spread over 20 re-noisings divided by the Cramér-Rao bound (12 scenes).", size=8,
             color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=3)
    bv = {(r["method"], int(r["level"])): r["sd_over_crlb"] for r in (N.get("crlb") or [])}
    tr = {(t["method"], t["detector"]): t for t in N["tracks"]}
    pl, ht = tr.get(("raw", "plseg")), tr.get(("raw", "heat"))
    for parts in [
        [("Where the gain comes from. ", True), f"On raw images the detector's false positives equal "
         f"{N['fp_raw_pct']:.1f} % of reference columns. BM3D, NLM, TV and wavelet gain F1 mostly by removing them "
         "while destroying as many true columns as they rescue; median and wavelet invent columns (4.9 and 2.3 %). "
         "Only the learned denoisers and the Gaussian filter rescue more than they destroy and improve positions."],
        [("The physical limit. ", True), f"The raw spread is {bv.get(('raw', 3), 0):.1f}× the Cramér-Rao bound at "
         f"noise level 3; the supervised U-Net brings it to {bv.get(('unet_sbd', 3), 0):.2f}× (bias ≈ 0.1 px, "
         "reported), BM3D barely moves it. The best enhancer compensates a sub-optimal estimator; it adds no "
         "information."],
        [("Measure on raw. ", True), f"Learned detectors on raw images reach F1 {pl['f1']:.3f} (ParticleLocSeg, "
         f"{pl['err']:.2f} px) and {ht['f1']:.3f} (heatmap U-Nets); every enhancer placed before them lowers F1. "
         "Enhancement helps a weak fixed detector, not a strong learned one (separate, declared track)."],
    ]:
        bullet(doc, parts)
    ex = N["exp_tracks"]
    def lab(m, d):
        if d in ("v1", "v2"):
            return f"{'raw' if m == 'raw' else ENHANCER_NAMES[m]} + {d}"
        return {"plseg": "ParticleLocSeg on raw", "heat": "heatmap U-Nets on raw"}[d]
    para(doc, [("Transfer to the 10 experimental images (frozen). ", True),
               f"The U-Net trained only on simulation improves positions; its F1 gain at 2 px is within the "
               f"intervals; classical denoisers bring nothing; detector v2 "
               f"falls to F1 {N['exp_v2_raw_f1']:.2f}. The median reference-to-fit distance is "
               f"{N['annotation_floor']:.3f} px: smaller errors cannot be resolved."], after=2)
    table(doc, ["Track", "F1 [95 % interval]", "Error (px)", "F1 at 0.5 px"],
          [[lab(t["method"], t["detector"]), f"{t['f1']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]", f"{t['err']:.3f}",
            fmt(t["f1_05"]) if t["f1_05"] is not None else "–"] for t in ex], [2.4, 1.8, 1.1, 1.1], bold_col=0)

    heading(doc, "Part 2 · When can the output be trusted?")
    table(doc, ["Track (4 848 images)", "Failures", "AUROC, ours", "AUROC, starter", "AUGRC ours / oracle"],
          [[lab(t["method"], t["detector"]), f"{100 * t['fail']:.1f} %", f"{t['auroc']:.3f}",
            f"{t['auroc_starter']:.3f}", f"{t['augrc']:.4f} / {t['augrc_oracle']:.4f}"] for t in N["tracks"]],
          [2.2, 0.9, 1.1, 1.2, 1.5], bold_col=0)
    oy = N["official_yields"] or []
    ry = {c: y for c, y, _ in (N["raw_yields"] or [])}
    para(doc, [("Calibration and coverage. ", True), f"P(F1 ≥ 0.8) has an expected calibration error of "
               f"{N['ece_pooled']['v1']:.3f} for detector v1 (43 632 image-method pairs); the 90 % conformal column "
               f"bound covers {100 * N['col_bound_cov']:.1f} % of true columns. Official reliable yield of the main "
               "track: " + ", ".join(f"{y:.3f} at {c:.0%}" for c, y, _ in oy) +
               f" (raw + v1: {ry.get(0.75, 0):.3f} at 75 %)."])
    if N.get("threshold") is not None and N.get("accept_target") is not None:
        para(doc, [("Certified threshold. ", True), "Learn-then-Test on dev-calib scenes (fixed sequence, targets "
                   f"5 % then 10 %) certifies at most {100 * N['accept_target']:.0f} % failures among accepted images "
                   f"(probability 95 %) at threshold {N['threshold']:g}; 5 % needs more scenes. Test scenes: "
                   f"{100 * N['accept_coverage']:.1f} % accepted, {100 * N['accept_fail']:.1f} % of them failing."])
    else:
        para(doc, [("Acceptance threshold. ", True), "No threshold could be certified at the pre-registered risk "
                   "targets with the available calibration scenes; the method reports this instead of guessing."])
    if N.get("wei_main_f1") is not None:
        lo, hi = N["wei_main_ci"]
        para(doc, [(f"Wei ({N['wei_n']} real images, frozen). ", True),
                   f"Main track F1 {N['wei_main_f1']:.3f} [{lo:.3f}, {hi:.3f}] against {N['wei_raw_f1']:.3f} raw; "
                   f"{ENHANCER_NAMES.get(N['wei_best_method'], N['wei_best_method'])} transfers best "
                   f"({N['wei_best_f1']:.3f}). The confidence still ranks failures (AUROC "
                   f"{N['wei_auroc_guarded']:.3f}; {100 * N['wei_fail_25']:.1f} % failures in the 25 % most "
                   f"confident, {100 * N['wei_main_fail']:.1f} % overall) but is not calibrated there."])

    heading(doc, "What the data do not establish, and how to reproduce")
    para(doc, ["Scores measure agreement with reference coordinates, not atomic positions. The ladder is not "
               "dose-calibrated; ten experimental images are one source; Wei shares labels in 64 groups. The "
               "certified threshold holds only for scenes like the dev-calib scenes. ",
               ("python -m trust118.run_all --stage all", True), " or the Kaggle / Colab notebook; tables: "
               f"reports/{N['run_label']}/; details: SOLUTION.md. Data: ParticleLocSeg (Zenodo 10887716), "
               "Wei et al. (MDF), CC BY 4.0."])
    doc.core_properties.title = "Can we trust the atoms?"
    doc.core_properties.author = "SAAR Lab"
    doc.save(out)
    return out
