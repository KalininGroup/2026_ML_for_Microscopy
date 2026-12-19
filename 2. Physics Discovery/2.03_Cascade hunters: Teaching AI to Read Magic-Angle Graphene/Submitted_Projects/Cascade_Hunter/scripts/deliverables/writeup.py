"""Two-page project write-up (DOCX; the build converts it to PDF)."""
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
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
    return t


def build(out: Path, figs: dict) -> Path:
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
    r = p.add_run("Cascade Hunter")
    r.bold, r.font.size, r.font.name, r.font.color.rgb = True, Pt(22), FONT, NAVY
    p2 = rc.add_paragraph()
    r = p2.add_run("Reading the physics behind magic-angle graphene spectra, by re-rendering them")
    r.font.size, r.font.name, r.font.color.rgb = Pt(11), FONT, MUTED
    p3 = rc.add_paragraph()
    r = p3.add_run("MIC Hackathon 3 · Challenge 2.3 (Cascade Hunters) · SAAR Lab · github.com/SAAR\u2011Lab/cascade\u2011hunters")
    r.font.size, r.font.name, r.font.color.rgb = Pt(8.5), FONT, BLUE

    heading(doc, "Problem")
    para(doc, ["Twisted bilayer graphene near 1.1° shows a ", ("cascade", True),
               ": as electrons are added, the main spectral peak pins at the Fermi level and resets at integer "
               "fillings. Each tunnelling map hides three theory parameters (twist angle θ, screening ε, tunnelling "
               "ratio w0/w1), but the microscope distorts it: unknown gate calibration, broadening, tip gating, "
               "transmission and noise. Task 2 asks for the generating theory node of 240 hidden pseudo-experiments; "
               "task 3 asks where the real samples sit, and whether theory describes them."])

    heading(doc, "Approach: analysis by synthesis")
    para(doc, ["We do not train a classifier to guess the label: ", ("we invert the public generator.", True),
               " For every candidate cascade we re-render the map without noise, fit the instrument until the "
               "current is reproduced, and rank candidates by that fit. A network may propose candidates; it never "
               "decides."])
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(DOCS / "cascade_hunter_pipeline.png"), width=Inches(6.6))
    for parts in [
        [("Exact operator. ", True), "render.py re-implements the generator; it matches it to 3 × 10⁻¹⁴ (gate G1). "
         "The current channel carries no additive noise (G0), so a per-column scale removes jitter and glitches."],
        [("Gate-map search. ", True), "The gate calibration acts through a staircase with zero gradient, so we "
         "build a column × filling cost table and test ~195,000 gate maps by lookup before refining."],
        [("Profiled fit. ", True), "Column scales and a degree-5 Legendre transmission are profiled out; tip "
         "gating, temperature, lock-in and broadening are fitted by bounded least squares. The shortlist widens "
         "10 → 20 → 40 → 86 when no candidate fits, with a rescue from new tip-gating starts."],
        [("Decision. ", True), "Misfits become calibrated probabilities (τ = 0.44, fitted on dev); the answer is the "
         "node with the highest expected near-hit under the scorer's own tolerance; σ from the posterior, at the near-hit floors for 238 of 240 maps."],
    ]:
        bullet(doc, parts)

    heading(doc, "Task 2 results (official development split, 60 maps)")
    table(doc, ["", "Easy", "Medium", "Hard", "Weighted (1:2:3)"],
          [["Near hits", "100 %", "100 %", "95 %", "0.975  (baseline 0.833)"],
           ["Exact hits", "100 %", "100 %", "90 %", ""]],
          [1.2, 1.0, 1.0, 1.0, 2.6], bold_col=4)
    para(doc, "", after=2)
    para(doc, ["The true cascade has the lowest misfit on 59 of 60 maps (smallest margin ×3.1). The one miss was an "
               "optimisation stall, now fixed by the rescue step. All 240 hidden maps are predicted with σ "
               "(submissions/hunter_test.csv); the official test score is not public, so we claim none (dev bootstrap 0.93\u20111.00)."])

    heading(doc, "Task 3: real STM maps, fitted blind")
    para(doc, "The same engine fits the dI/dV of real maps with a χ² objective, priors from each panel's metadata, "
              "and the CT-QMC reference as an extra candidate. The authors' twist angle is read only after the fit.")
    table(doc, ["Map", "T", "Best node θ / ε / w0/w1", "χ²/dof", "Measured θ"],
          [["Wong 2020 fig. 1c, low res", "6 K", "1.08 / 4 / 0.7", "929", "1.06°"],
           ["Wong 2020 fig. 1c, high res", "6 K", "1.08 / 4 / 0.7", "1520", "1.06°"],
           ["Wong 2020, hole side only", "6 K", "1.08 / 4 / 0.7", "1004", "1.06°"],
           ["Oh 2021 Device B (same device)", "0.2 K", "1.00 / 4 / 0.7", "77", "1.06°"],
           ["Wong 2020, electron side only", "6 K", "1.00 / 4 / 0.8", "259", "1.06°"],
           ["Oh 2021 Device A fig. 1c (0.4 % strain)", "0.2 K", "1.10 / 5 / 0.8", "472", "1.13°"],
           ["Oh 2021 Device A fig. 1d", "0.2 K", "1.04 / 10 / 0.9", "91", "1.13°"]],
          [2.5, 0.6, 1.8, 0.8, 1.1], bold_col=2)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(figs["wong"]), width=Inches(6.4))
    para(doc, "Wong 2020 fig. 1c at 6 K: data, best IPT node (θ 1.08°, ε 4, w0/w1 0.7) through the fitted "
              "instrument, and residual.", size=8, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    for parts in [
        [("Consistency. ", True), "ε = 4 and w0/w1 = 0.7 on all three maps of the Wong device (two resolutions at "
         "6 K, Device B at 0.2 K). θ = 1.08° vs 1.06° measured at 6 K; at 0.2 K a gap at the Fermi level that the normal-state "
         "grid lacks pulls θ to 1.00°: θ is identified to about ±0.04°."],
        [("What drives the fit. ", True), "The χ² gap between nodes comes from the branch energies, not from the "
         "weight at the Fermi level. The hole side alone gives the whole-map answer: the side the theory describes."],
        [("Solver bias, measured. ", True), "Running IPT at the assumed QMC point narrows the pinned "
         "windows by 40 % (1.55 vs 2.60). On 8 blind QMC-made maps the decision gets w0/w1 right 8/8 but ε off by +3 "
         "(θ by −0.03), with misfits ~1000× those of on-grid maps: a fitted ε is biased up."],
        [("Missing physics. ", True), "On the electron side and near neutrality the theory fails. We excluded "
         "constant-current feedback, tip band bending, heterostrain ≤ 0.15 %, temperature, f-f hopping and the "
         "THF particle-hole terms by direct test; what remains is a band asymmetry beyond the THF model (untested), "
         "an ordered state (Oh's K-IVC-like gap at 0.2 K) or a local effect (tip, AA site)."],
    ]:
        bullet(doc, parts)

    heading(doc, "Reproduce")
    para(doc, [("pip install -e \".[hunt]\" && bash scripts/run_all.sh", True),
               "  (tasks 2 and 3; also on GitHub Actions). Unit tests: pytest\u00a0\u2011q. Deliverables: "
               "python scripts/build_deliverables.py. Details: SOLUTION.md and SUBMIT.md."])
    doc.core_properties.title = "Cascade Hunter"
    doc.core_properties.author = "SAAR Lab"
    doc.save(out)
    return out
