"""Build the 2-page project summary from one content spec.

Outputs (deliverables/):
  Find_It_Measure_It_Project_Summary.pdf    reportlab; the build fails unless it is exactly 2 pages
  Find_It_Measure_It_Project_Summary.docx   python-docx, same content, fonts and margins

All numbers are taken from outputs/figures/summary.json and outputs/evaluation/find_it_results.json
where they exist; the rest are quoted from the saved agent runs (see README.md). No API key needed.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "deliverables"
REPO_URL = "https://github.com/AadityaInnit/MicroscopyHackathon_AadityaVichare"
NAVY, ACCENT, GREY, ZEBRA = "#12233d", "#b8621b", "#555555", "#eaf0f7"
BODY_PT, SMALL_PT = 9.2, 8.0
MARGIN_IN = 0.6
PAGE_W_IN, PAGE_H_IN = 8.5, 11.0


# ----------------------------------------------------------------------------- content
def numbers():
    s = json.loads((FIG / "summary.json").read_text())
    ev = json.loads((ROOT / "outputs" / "evaluation" / "find_it_results.json").read_text())
    return s, ev


def spec():
    s, ev = numbers()
    b = s["brass"]["bsd_vs_afm"]
    p = s["polymer"]["bsd_vs_afm"]
    att = b["attribution_summary"]
    agg = ev["agent_leak_free_summary"]

    def topo_row(name, d):
        h, sfs = d["bsd_height_vs_afm"], d["instrument_sfs_height_vs_afm"]
        return [name, f"{h['r2']:.2f}", f"{h['rmse_nm']:.1f}", f"{h['scale_a']:.2f}",
                f"{sfs['r2']:.2f} / {sfs['scale_a']:.2f}", f"{d['afm_noise_floor_trace_vs_retrace_nm']:.1f}"]

    return [
        ("title", "Find It, Measure It: AI-guided correlative SEM, BSD, EDS and AFM microscopy"),
        ("subtitle", f"Aaditya Vichare · Hackathon Challenge 1.22 (Quantum Design FusionScope data) · code, runs "
                     f"and figures: {REPO_URL}"),
        ("p", [("Summary. ", True),
               ("We built a two-part system. A deterministic correlative engine registers every open-format "
                "export (SE, 4-quadrant BSD, EDS, AFM/FIRE) into shared micrometre coordinates, reconstructs "
                "height from the BSD quadrants, separates topographic from compositional contrast and proposes "
                "regions of interest, each with an explicit uncertainty. A Claude agent (Opus 5.5) then drives "
                "the engine through five tools in a closed loop and logs a validated, ranked plan for the next "
                "AFM, FIRE or EDS measurement. The agent can be steered with a plain-English request. All three "
                "samples run end to end for about $0.50-0.60 per sample.", False)]),

        ("h", "Approach"),
        ("bullets", [
            ("Registration. ", "JSON sidecars give each channel a world-µm frame; masked FFT normalised "
                               "cross-correlation refines it (coarse-to-fine, scale sweep, sub-pixel peak, "
                               "tile-based σ). A match is accepted only if four gates pass (peak z ≥ 6, NCC ≥ 0.12, "
                               "peak ratio ≥ 1.05, two image representations agree); otherwise the stage position "
                               "is kept with σ = 10 µm rather than forcing a wrong alignment."),
            ("Contrast model. ", "BSD quadrant asymmetry → slopes → integrated (Frankot-Chellappa) height. "
                                 "Composition = BSD sum minus the part predictable from slope features, "
                                 "cross-checked with EDS; every pixel is labelled composition, topography or mixed."),
            ("Agent loop. ", "list channels → survey image → BSD-vs-AFM residual and uncertainty maps → "
                             "high-resolution crops with EDS spectra → plan. The plan tool rejects plans until "
                             "the evidence has been inspected, and validates coordinates, modality field of view, "
                             "pixel size and that every cited channel exists. Prompt caching keeps > 99.9 % of "
                             "input tokens cached."),
        ]),

        ("h", "Task 1: explain the contrast"),
        ("p", [("On brass, ", False),
               (f"{att['class_fractions']['composition']*100:.1f} % of the AFM overlap is classed composition, "
                f"{att['class_fractions']['topography']*100:.1f} % topography and "
                f"{att['class_fractions']['mixed']*100:.1f} % mixed. ", False),
               (f"{b['fraction_of_overlap_misread_composition']*100:.1f} % of the area is composition that BSD "
                f"misreads as relief, ", False),
               ("concentrated on the pit rim, where the residual reaches +99 nm. Removing topography lowers the "
                f"composition-slope correlation from {att['raw_bsd_sum_vs_afm_slope_corr']:.2f} to "
                f"{att['corrected_composition_vs_afm_slope_corr']:.2f} overall; in the flat matrix it is "
                f"{att['corrected_composition_vs_afm_slope_corr_matrix_only']:.2f}, so the remaining leakage sits "
                "on the steep pit walls, which we label mixed rather than over-interpret. After correction, BSD "
                "barely sees the α/β phases (r = 0.02 with the EDS Zn fraction), so the agent sends EDS, not BSD, "
                "to phase questions.", False)]),

        ("imgrow", [("brass_2_bsd_vs_afm_residual.png", 3.55), ("brass_1_registered_panel.png", 3.35)],
         "Figure 1. Brass. Left: BSD-reconstructed height vs AFM, residuals and per-pixel contrast attribution. "
         "Right: all channels registered into one µm frame."),

        ("h", "Task 2: predict surface geometry"),
        ("table", [["field", "R² vs AFM", "RMSE (nm)", "height scale", "instrument SfS R² / scale",
                    "AFM noise (nm)"],
                   topo_row("brass main", b), topo_row("polymer fine", p)],
         [1.05, 0.85, 0.85, 0.95, 1.65, 1.05],
         "Table 1. BSD-derived height vs AFM over the registered overlap. Noise = AFM trace/retrace RMS."),
        ("p", [("Brass height matches AFM to the AFM's own noise level with the correct height scale, whereas "
                "the instrument's shape-from-shading reconstruction has a similar R² but overstates relief by "
                "about 40 % (AFM ≈ 0.71 × SfS). On the low-Z polymer, quadrant contrast is weak (R² 0.46); the agent recognises "
                "this and sends FIRE rather than trusting BSD height. The Nb3Sn wire has no BSD quadrants.",
                False)]),

        ("pagebreak",),
        ("h", "Task 3: find features from a natural-language request"),
        ("p", [("--query ", True),
               ("appends an operator request; the agent must restate it as measurable criteria from engine "
                "channels and justify each proposal against them (blind runs refuse it). For \"Find Cu-rich "
                "regions with notable surface relief and recommend where to measure roughness\", it defined "
                "Cu-rich as Zn-rich mask ≈ 0 or Zn fraction ≤ ~0.34 with Cu z > 0, and notable relief as > 21.7 nm "
                "(2× AFM noise). We checked every box against the EDS phase map (field: 49 % Zn-rich). "
                "Run: 7 turns, $0.58, accepted with no validator warnings.", False)]),
        ("imgtable", "brass_5_task3_query.png", 4.25,
         [["#", "modality", "target", "Zn-rich"],
          ["1", "AFM 20 nm", "-193 nm pit (ROI 23)", "0.20"],
          ["2", "AFM 6 nm", "+59.5 nm bump", "0.01"],
          ["3", "AFM 20 nm", "Cu/Zn Rq strip", "0.45*"],
          ["4", "EDS SI", "ROI 5: particle?", "0.19"],
          ["5", "EDS SI", "survey-field pit", "n/a"]],
         [0.25, 0.75, 1.3, 0.5],
         "Figure 2 / Table 2. Default plan vs query-steered plan on the EDS phase map (orange = Cu-rich). "
         "*Rank 3 deliberately straddles both phases to compare roughness."),
        ("p", [("Honest reading: ", True),
               ("the locations largely match the default plan, because they were already the strongest "
                "anomalies. Steering changed the criteria, modality and ranking (ROI 9 moved from FIRE to a 6 nm "
                "AFM scan, rank 3 → 2), and the agent stated that the Cu vs Zn roughness difference "
                "(13.1 vs 9.9 nm) is below the 10.9 nm noise floor, so it added a dedicated scan to settle it.",
                False)]),

        ("h", "Task 4: transfer across samples, and confidence"),
        ("bullets", [
            ("Brass: ", "AFM → SEM z = 20.8, σ = 0.10 µm (10 µm stage offset recovered); EDS σ = 0.63 µm. "
                        "Plan: the pit, the BSD-dark pit floor and a +60 nm bump that BSD smooths away."),
            ("Polymer: ", "AFM and FIRE register with z > 20; EDS is too weak to register (z = 4.9) and stays "
                          "nominal with σ = 10 µm. Plan: FIRE where BSD topography fails (broad-field RMSE "
                          "4.2× noise) and on particles outside the AFM footprint."),
            ("Nb3Sn wire: ", "EDS → SE z = 31.8; the 20 µm AFM registers directly to SE (z = 11.3, σ = 0.11 µm) "
                             "despite a 19 µm stage offset; the 60 µm AFM is rejected (z ≤ 5.4; features 1.5-2× "
                             "too large) and its σ propagates into every plan. Plan: AFM re-scan to recalibrate, "
                             "EDS on the Ta-rich pits."),
        ]),

        ("h", "Blind \"Find It\" benchmark (Nb3Sn)"),
        ("table", [["method", "IoU with hidden scan", "defect enrichment"],
                   ["random box (expectation)", "0.163", "0.99"],
                   ["SE-variance heuristic", "0.165", "1.04"],
                   ["engine only", "0.013", "0.96"],
                   [f"engine + agent (mean of {agg['n_runs']} leak-free runs)", f"{agg['iou_gt']['mean']:.3f}",
                    f"{agg['defect_enrichment']['mean']:.2f}"],
                   ["the hidden scan itself", "1.000", "0.90"]],
         [3.1, 1.6, 1.6],
         "Table 3. The 20 µm AFM is hidden; ground truth is its registered frame."),
        ("p", [("A negative result, reported as such: ", True),
               ("the operator scanned a clean, representative bundle (defect enrichment 0.90), while the agent "
                "consistently targets the anomalous Ta-spot/crack cluster (centre spread 2.7 µm across runs). "
                "A fair benchmark needs an independently measured target. One early blind run leaked, through a "
                "field note, that the hidden scan existed; it is excluded and leak checks are now case-insensitive.",
                False)]),

        ("h", "Limitations and next steps"),
        ("p", [("Registration is translation + scale only (no drift model); steep walls mix shadowing, tip "
                "convolution and Z asymmetry; BSD-only edge regions carry predicted uncertainty only; agent "
                "plans vary between runs. Next: drift-aware registration, a benchmark built on independently "
                "confirmed defects, and letting the agent trigger acquisitions on the instrument and re-plan. ",
                False),
               ("Reproducibility: ", True),
               ("29 offline unit tests; every agent trace, plan, overlay and report is saved in the repository.",
                False)]),
    ]


# ----------------------------------------------------------------------------- PDF (reportlab)
def build_pdf(blocks, path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (Image as RLImage, KeepTogether, ListFlowable, ListItem, PageBreak,
                                    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

    sup = "/System/Library/Fonts/Supplemental/"
    pdfmetrics.registerFont(TTFont("Arial", sup + "Arial.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Bold", sup + "Arial Bold.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Italic", sup + "Arial Italic.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-BoldItalic", sup + "Arial Bold Italic.ttf"))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic",
                       boldItalic="Arial-BoldItalic")

    body = ParagraphStyle("body", fontName="Arial", fontSize=BODY_PT, leading=BODY_PT * 1.25, spaceAfter=3)
    cap = ParagraphStyle("cap", parent=body, fontName="Arial-Italic", fontSize=SMALL_PT,
                         leading=SMALL_PT * 1.2, textColor=colors.HexColor(GREY), spaceAfter=4)
    h = ParagraphStyle("h", parent=body, fontName="Arial-Bold", fontSize=11, leading=13,
                       textColor=colors.HexColor(ACCENT), spaceBefore=5, spaceAfter=2)
    title = ParagraphStyle("t", parent=body, fontName="Arial-Bold", fontSize=13, leading=16,
                           textColor=colors.HexColor(NAVY), spaceAfter=2)
    subtitle = ParagraphStyle("st", parent=body, fontSize=SMALL_PT, leading=SMALL_PT * 1.25,
                              textColor=colors.HexColor(GREY), spaceAfter=5)
    cell = ParagraphStyle("cell", parent=body, fontSize=SMALL_PT, leading=SMALL_PT * 1.15, spaceAfter=0)
    cellh = ParagraphStyle("cellh", parent=cell, fontName="Arial-Bold", textColor=colors.white)

    def esc(t):
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def runs_html(runs):
        return "".join(f"<b>{esc(t)}</b>" if bold else esc(t) for t, bold in runs)

    def table(rows, widths):
        data = [[Paragraph(esc(c), cellh if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
        t = Table(data, colWidths=[w * inch for w in widths], hAlign="LEFT")
        st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
              ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c5cfdb")),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
              ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor(ZEBRA)) for i in range(2, len(rows), 2)]
        t.setStyle(TableStyle(st))
        return t

    def img(name, w_in):
        iw, ih = Image.open(FIG / name).size
        return RLImage(str(FIG / name), width=w_in * inch, height=w_in * inch * ih / iw)

    story = []
    for blk in blocks:
        k = blk[0]
        if k == "title":
            story.append(Paragraph(esc(blk[1]), title))
        elif k == "subtitle":
            story.append(Paragraph(esc(blk[1]), subtitle))
        elif k == "h":
            story.append(Paragraph(esc(blk[1]), h))
        elif k == "p":
            story.append(Paragraph(runs_html(blk[1]), body))
        elif k == "bullets":
            items = [ListItem(Paragraph(runs_html([(hd, True), (bd, False)]), body), leftIndent=10,
                              value="•") for hd, bd in blk[1]]
            story.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=10,
                                      bulletColor=colors.HexColor(ACCENT), bulletFontSize=BODY_PT))
        elif k == "table":
            _, rows, widths, caption = blk
            story.append(KeepTogether([table(rows, widths), Spacer(1, 2), Paragraph(esc(caption), cap)]))
        elif k == "imgrow":
            _, imgs, caption = blk
            t = Table([[img(n, w) for n, w in imgs]], colWidths=[w * inch + 6 for _, w in imgs], hAlign="CENTER")
            t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
            story.append(KeepTogether([t, Paragraph(esc(caption), cap)]))
        elif k == "imgtable":
            _, name, w_in, rows, widths, caption = blk
            t = Table([[img(name, w_in), table(rows, widths)]],
                      colWidths=[w_in * inch + 8, sum(widths) * inch + 4], hAlign="LEFT")
            t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
            story.append(KeepTogether([t, Paragraph(esc(caption), cap)]))
        elif k == "pagebreak":
            story.append(PageBreak())

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Arial", 7.5)
        canvas.setFillColor(colors.HexColor(GREY))
        canvas.drawString(MARGIN_IN * inch, 0.35 * inch, "Find It, Measure It · project summary")
        canvas.drawRightString((PAGE_W_IN - MARGIN_IN) * inch, 0.35 * inch, f"{doc.page} / 2")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=MARGIN_IN * inch, rightMargin=MARGIN_IN * inch,
                            topMargin=0.5 * inch, bottomMargin=0.55 * inch,
                            title="Find It, Measure It: project summary", author="Aaditya Vichare")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return doc.page


# ----------------------------------------------------------------------------- DOCX (python-docx)
def build_docx(blocks, path):
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    rgb = lambda h: RGBColor.from_string(h.lstrip("#"))
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(PAGE_W_IN), Inches(PAGE_H_IN)
    sec.left_margin = sec.right_margin = Inches(MARGIN_IN)
    sec.top_margin, sec.bottom_margin = Inches(0.5), Inches(0.55)
    sec.footer_distance = Inches(0.3)
    st = doc.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(BODY_PT)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    st.paragraph_format.space_after = Pt(3)
    st.paragraph_format.space_before = Pt(0)
    st.paragraph_format.line_spacing = 1.08

    fp = sec.footer.paragraphs[0]
    r = fp.add_run("Find It, Measure It · project summary")
    r.font.size, r.font.color.rgb = Pt(7.5), rgb(GREY)

    def para(runs, size=BODY_PT, color=None, italic=False, after=3, before=0, indent=None):
        p = doc.add_paragraph()
        p.paragraph_format.space_after, p.paragraph_format.space_before = Pt(after), Pt(before)
        if indent is not None:
            p.paragraph_format.left_indent = Inches(indent)
            p.paragraph_format.first_line_indent = Inches(-0.14)
        for t, bold in runs:
            rr = p.add_run(t)
            rr.bold, rr.italic = bold, italic
            rr.font.size = Pt(size)
            if color:
                rr.font.color.rgb = rgb(color)
        return p

    def shade(cell, hexcolor):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hexcolor.lstrip("#"))
        tcPr.append(shd)

    def cell_margins(tbl, top=20, bottom=20, left=60, right=60):
        tblPr = tbl._tbl.tblPr
        mar = OxmlElement("w:tblCellMar")
        for side, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:w"), str(v))
            el.set(qn("w:type"), "dxa")
            mar.append(el)
        tblPr.append(mar)

    def fix_widths(tbl, widths):
        """Fixed layout + explicit grid/cell widths so Word and viewers honour column widths."""
        tbl.autofit = False
        tblPr = tbl._tbl.tblPr
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        tblPr.append(lay)
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW")
            tblPr.append(tblW)
        tblW.set(qn("w:w"), str(int(sum(widths) * 1440)))
        tblW.set(qn("w:type"), "dxa")
        for j, gc in enumerate(tbl._tbl.tblGrid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[j] * 1440)))
        for row in tbl.rows:
            for j, c in enumerate(row.cells):
                c.width = Inches(widths[j])

    def table(rows, widths, container=None):
        tbl = (container or doc).add_table(rows=len(rows), cols=len(rows[0]))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
        fix_widths(tbl, widths)
        cell_margins(tbl)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = tbl.cell(i, j)
                c.width = Inches(widths[j])
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                rr = p.add_run(str(val))
                rr.font.size = Pt(SMALL_PT)
                if i == 0:
                    rr.bold = True
                    rr.font.color.rgb = rgb("#ffffff")
                    shade(c, NAVY)
                elif i % 2 == 0:
                    shade(c, ZEBRA)
        return tbl

    def caption(text):
        para([(text, False)], size=SMALL_PT, color=GREY, italic=True, after=4, before=2)

    def borderless(tbl):
        tblPr = tbl._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:val"), "nil")
            b.append(el)
        tblPr.append(b)

    pending_break = False
    for blk in blocks:
        k = blk[0]
        if k == "title":
            para([(blk[1], True)], size=13, color=NAVY, after=2)
        elif k == "subtitle":
            para([(blk[1], False)], size=SMALL_PT, color=GREY, after=5)
        elif k == "h":
            para([(blk[1], True)], size=11, color=ACCENT, after=2, before=5)
        elif k == "p":
            para(blk[1])
        elif k == "bullets":
            for hd, bd in blk[1]:
                para([("•  ", True), (hd, True), (bd, False)], indent=0.14)
        elif k == "table":
            _, rows, widths, cap = blk
            table(rows, widths)
            caption(cap)
        elif k == "imgrow":
            _, imgs, cap = blk
            t = doc.add_table(rows=1, cols=len(imgs))
            borderless(t)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            fix_widths(t, [w + 0.1 for _, w in imgs])
            for j, (n, w) in enumerate(imgs):
                c = t.cell(0, j)
                c.paragraphs[0].add_run().add_picture(str(FIG / n), width=Inches(w))
            caption(cap)
        elif k == "imgtable":
            _, name, w_in, rows, widths, cap = blk
            t = doc.add_table(rows=1, cols=2)
            borderless(t)
            c0, c1 = t.cell(0, 0), t.cell(0, 1)
            fix_widths(t, [w_in + 0.15, sum(widths) + 0.15])
            c0.paragraphs[0].add_run().add_picture(str(FIG / name), width=Inches(w_in))
            table(rows, widths, container=c1)  # python-docx appends the required trailing paragraph
            c1._tc.remove(c1.paragraphs[0]._p)   # drop the empty leading paragraph
            caption(cap)
        elif k == "pagebreak":
            pending_break = True
            continue
        if pending_break and doc.paragraphs:
            # first paragraph emitted after the break starts page 2
            for par in doc.paragraphs[::-1]:
                if par.text.strip():
                    par.paragraph_format.page_break_before = True
                    break
            pending_break = False
    doc.core_properties.title = "Find It, Measure It: project summary"
    doc.core_properties.author = "Aaditya Vichare"
    doc.save(path)


def main():
    OUT.mkdir(exist_ok=True)
    blocks = spec()
    pdf = OUT / "Find_It_Measure_It_Project_Summary.pdf"
    pages = build_pdf(blocks, pdf)
    if pages != 2:
        sys.exit(f"PDF has {pages} pages; content must fit exactly 2")
    docx_path = OUT / "Find_It_Measure_It_Project_Summary.docx"
    build_docx(blocks, docx_path)
    for p in (pdf, docx_path):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.2f} MB")
    print("PDF: exactly 2 pages")


if __name__ == "__main__":
    main()
