"""Build the 2-page METRIX project summary (PDF + Markdown) from one content source.

Rebuilt 18 Dec 2026 (final ~10:30 ICT: v2, notebooks, UI, scientific contribution) to cover the frozen METRIX v1 results, the Workbench, the
METRIX-U1 supplement and two actual figures from claude_u1/figures/.
Numbers are copied from results/v1_outer/ and claude_u1/results/u1_comparison.csv
(see docs/EXPECTED-OUTPUT-MATRIX-FINAL.md); nothing here is recomputed.

Usage:  C:\\Python314\\python.exe scripts\\build_project_summary.py
Outputs: docs/PROJECT-SUMMARY.pdf (guarded to <= 2 pages) and docs/PROJECT-SUMMARY.md
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "docs" / "PROJECT-SUMMARY.pdf"
OUT_MD = ROOT / "docs" / "PROJECT-SUMMARY.md"
FIG7 = ROOT / "claude_u1" / "figures" / "fig7_policy_comparison.png"
FIG4 = ROOT / "claude_u1" / "figures" / "fig4_failures.png"

NAVY = HexColor("#0B132B")
TEAL = HexColor("#2A9D8F")
INK = HexColor("#111827")
MUTED = HexColor("#4B5563")
LINE = HexColor("#D7DEE8")
LIGHT = HexColor("#F3F6FA")
TEAL_BG = HexColor("#E7F4F1")
AMBER_BG = HexColor("#FFF7E8")

FONT_DIR = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("SegoeUI", str(FONT_DIR / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("SegoeUI-Bold", str(FONT_DIR / "segoeuib.ttf")))
pdfmetrics.registerFont(TTFont("SegoeUI-Italic", str(FONT_DIR / "segoeuii.ttf")))
pdfmetrics.registerFont(TTFont("Consolas", str(FONT_DIR / "consola.ttf")))
registerFontFamily("SegoeUI", normal="SegoeUI", bold="SegoeUI-Bold", italic="SegoeUI-Italic",
                   boldItalic="SegoeUI-Bold")

FS = 7.55  # body font size (pt)
BODY = ParagraphStyle("body", fontName="SegoeUI", fontSize=FS, leading=FS * 1.27, textColor=INK,
                      spaceAfter=1.6)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=8, bulletIndent=0, spaceAfter=0.6,
                     bulletFontName="SegoeUI-Bold", bulletFontSize=FS, bulletColor=TEAL)
H = ParagraphStyle("h", fontName="SegoeUI-Bold", fontSize=9.2, leading=11, textColor=NAVY,
                   spaceBefore=3.2, spaceAfter=1.2)
TITLE = ParagraphStyle("t", fontName="SegoeUI-Bold", fontSize=15, leading=17, textColor=NAVY)
SUB = ParagraphStyle("s", fontName="SegoeUI", fontSize=8, leading=10, textColor=MUTED)
QUOTE = ParagraphStyle("q", parent=BODY, fontName="SegoeUI-Italic", textColor=HexColor("#1F2937"))
CAP = ParagraphStyle("c", parent=BODY, fontSize=6.7, leading=8.2, textColor=MUTED)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=6.9, leading=8.2, spaceAfter=0)

REPO = "https://github.com/dFRYXlab/METRIX"

# ----------------------------------------------------------------------------- content
# Block types: ("h", text) ("p", text) ("q", text) ("b", [items]) ("table", rows, note)
#              ("fig", path, caption, width_frac) ("figtext", path, caption, [items])
CONTENT = [
    ("p", "**Status (18 Dec 2026).** Controlled, retrospective proof of concept on the official starter data. "
          "The outer test was exposed before the design freeze, so every outer number is retrospective; "
          "effective n = 3 specimens. **Frozen METRIX v1 is not better than equal-cost random upgrades on "
          "all-region error.** The project owner holds final acceptance authority."),
    ("h", "1. Challenge and Expected Output (Challenge 3.19, Know When to Stop)"),
    ("q", "\u201cBuild a workflow that estimates eutectic-carbide area fraction, reports uncertainty, and decides "
          "whether to accept the measurement, request another available observation or flag an unreliable result. "
          "[\u2026] A useful result is an executable notebook and decision trace showing when extra observations help "
          "and when they do not. Compare measurement error, accepted-region coverage, wrong-stop rate and cumulative "
          "observation cost against fixed acquisitions and random upgrades. Evaluate on held-out specimens and include "
          "the training-average fraction as a sanity baseline.\u201d Requirement-by-requirement evidence: "
          "`docs/EXPECTED-OUTPUT-MATRIX-FINAL.md` (15 requirements: 9 PASS, 5 PARTIAL, and R7 (PASS for "
          "comparison done, FAIL for superiority over random))."),
    ("h", "2. Scientific problem"),
    ("p", "Carbide area fraction in high-chromium cast iron is a pixel count, but SEM contrast changes with detector "
          "(SE/BSE), dwell, specimen state and etchant, so a plausible segmentation can be systematically wrong on an "
          "unseen specimen. The question is whether the instrument can tell, from the views it has acquired, when the "
          "evidence is sufficient, and whether one more (expensive) view would change the answer."),
    ("h", "3. Approach (frozen METRIX v1, T = 0.70, fixed on training-only inner validation)"),
    ("b", ["Data: 3 specimens (AsCast, Q980_0h_WC, Q980_9h_AC), 12 ROIs, 4 registered views each (SE/BSE \u00d7 "
           "low/high dwell). Specimen-held-out folds; labels are read only by the evaluator after each decision.",
           "Otsu segmentation per view; BSE fractions are used raw; SE-low receives one additive offset fitted on "
           "training specimens only. Estimate = mean of BSE and calibrated SE.",
           "Stage 1 buys the cheap pair BSE-low + SE-low and computes D = 1 \u2212 IoU(mask_BSE, mask_SE). "
           "D \u2264 0.70 \u2192 **ACCEPT**; otherwise **REQUEST** BSE-high; if still D > 0.70 \u2192 "
           "**ABSTAIN** (flag as unreliable).",
           "Cost = documented dwell-based proxy, dwell [\u00b5s] \u00d7 pixel count summed over the requested views "
           "(not time or dose). Wrong stop = ACCEPT with |error| > 5 pp."]),
    ("h", "4. Software"),
    ("b", ["**METRIX Workbench** (`workbench/serve.py --port 8765`, no API key): replays recorded views as a "
           "sequential acquisition (unacquired views return HTTP 403) and shows the per-step decision trace and cost. "
           "Evaluation mode reveals the reference only after the decision; a Benchmark tab shows the comparison. At "
           "start-up it re-checks all 12 ROIs against the frozen `results/v1_outer/rows.csv` (12/12, 0 mismatches).",
           "**METRIX-U1 supplement** (`claude_u1/`; retrospective; runs next to frozen v1 and does not replace it): "
           "reports u_sens, u_det and a training-observed bias envelope B_train through an access-logged sequential "
           "store, shown in the Workbench \u201cU1 supplement\u201d tab. Corrections: "
           "`claude_u1/METRIX-U1-CORRECTIONS-v1.0.1.md`.",
           "**Workbench UI (18 Dec):** reworked for 1920\u00d71080, 1366\u00d7768 and 1024\u00d7768 screens; replay, "
           "Evaluation, U1, Benchmark and ROI navigation exercised in a real browser with 0 console errors. "
           "Screenshots: `workbench/docs/screenshots/final-2026-12-18/`.",
           "**Executed notebooks** (local harness, stored outputs, 0 errors): `01_getting_started` (7/7 cells), "
           "`02_METRIX_v1_results` (6/6; recomputes all 7 policies from `rows.csv`, matching `summary.json` within "
           "1e-9) and `03_METRIX_supplementary` (11/11). Colab was not tested."]),
    ("h", "5. Actual results (12 held-out ROIs, tolerance 5 pp, macro over specimens)"),
    ("table", [
        ["Policy", "Coverage", "All-region MAE (pp)", "Accepted MAE (pp)", "Wrong stops", "Cost proxy (\u00d710\u2076)"],
        ["Training mean (sanity baseline)", "12/12", "14.26", "14.26", "12", "5.0"],
        ["Always BSE-low (fixed)", "12/12", "15.67", "15.67", "9", "5.0"],
        ["Always BSE-high (fixed)", "12/12", "14.41", "14.41", "8", "130.9"],
        ["Calibrated SE-low alone (fixed)", "12/12", "10.19", "10.19", "8", "10.1"],
        ["Low-dwell pair BSE+SE, fused (fixed)", "12/12", "11.30", "11.30", "8", "10.1"],
        ["Equal-cost random upgrades (20 seeds)", "12/12", "11.27 \u00b1 0.06", "11.27 \u00b1 0.06", "8", "20.6"],
        ["**METRIX v1 adaptive (frozen)**", "**11/12**", "**11.32**", "**8.20**", "**7**", "**20.6**"],
        ["METRIX-U1, \u03c4 = 5 pp (supplement)", "0/12", "11.30", "\u2014", "0", "10.1"],
        ["METRIX-v2a, pre-registered (exploratory)", "11/12", "13.06", "10.27", "9", "10.1"],
     ], "Sources: `results/v1_outer/policies_summary.csv`, `claude_u1/results/u1_comparison.csv`, "
        "`metrix_v2/RESULTS.md`. "
        "Random = mean \u00b1 SD over seeds 0\u201319. U1 accepts nothing, so its 0 wrong stops come at 0 coverage "
        "and are **not** superior performance."),
    ("h", "6. Benchmark comparison"),
    ("fig", FIG7, "**Fig. 1** (`claude_u1/figures/fig7_policy_comparison.png`). Error, coverage, wrong stops and "
                  "cost proxy for frozen v1 against fixed acquisitions, equal-cost random upgrades, the training "
                  "mean and U1. \u201cImmediate abstention\u201d is a post-hoc comparator (same decisions, no BSE-high "
                  "purchase), not frozen v1.", 1.0),
    ("b", ["**Versus random:** at equal cost, v1 all-region MAE is 11.32 pp vs 11.27 \u00b1 0.06 pp, so v1 is "
           "**not better**. Its accepted-MAE advantage (8.20 pp at coverage 11/12) comes mostly from abstaining on "
           "the one gross failure; 7/11 acceptances are wrong at 5 pp.",
           "**Versus fixed acquisitions and the sanity baseline:** v1 is lower than always-low (15.67), always-high "
           "(14.41, at 6.4\u00d7 the cost) and the training mean (14.26). The low-dwell pair alone gives 11.30 pp at "
           "half the v1 cost; the best fixed choice is calibrated SE-low (10.19 pp).",
           "**METRIX-v2 (negative):** three variants pre-registered at 09:15 ICT and fitted on training data only "
           "all reach 13.06 pp all-region MAE, worse than random (11.27) and the frozen pair (11.30); none beats a "
           "coverage-matched random gate on wrong stops. v1 is not replaced."]),
    ("h", "7. Failure analysis: when extra observations help and when they do not"),
    ("figtext", FIG4, "**Fig. 2** (`claude_u1/figures/fig4_failures.png`). Wrong stops: agreement despite error, "
                      "shared error, the gross failure, per-specimen error.",
     ["**Shared bias is invisible to the gate.** All 4 Q980_9h_AC ROIs are accepted and all 4 exceed 5 pp "
      "(accepted MAE 13.11 pp); e.g. Q980_9h_AC_Detail_Vilella is accepted with a 20.9 pp error.",
      "**The gate does catch the gross failure.** AsCast_Detail_Nital (D_low 0.925, D_high 0.924) is escalated, "
      "then abstained, which avoids accepting a 40.5 pp error. It is the only REQUEST in the frozen run.",
      "**Extra observation rarely helps.** Retrospectively, adding BSE-high improved |error| by mean +0.84 pp "
      "(median +0.09; 7/12 improved; range \u22120.75 to +7.49) and changed **0/12** 5 pp outcomes at about "
      "12.5\u00d7 the per-ROI cost. On the one ROI v1 escalated it did not help (\u22120.16 pp).",
      "**Why (U1):** detector agreement cannot reveal an error shared by both detectors (an algebraic identity), "
      "and the training-observed bias, 11.6\u201314.6 pp, exceeds the 5 pp tolerance in every fold. U1 ranges are "
      "non-probabilistic and **not** confidence intervals (reference inside the envelope for 10/12 ROIs)."]),
    ("h", "8. Scientific contribution (details: `docs/SCIENTIFIC-CONTRIBUTION.md`)"),
    ("b", ["**Agreement is not accuracy.** All 7 wrong stops have D_low 0.54\u20130.68, inside the \u201cagreement\u201d "
           "region; in 6/7 both detectors miss the reference in the same direction; Q980_9h_AC is 4/4 wrong. D sees "
           "only the differential error, never the error the detectors share.",
           "**More of the same modality does not remove shared error.** BSE-low and BSE-high training residuals "
           "correlate at r = 0.97; the BSE-high view changed 0/12 5 pp outcomes (retrospective).",
           "**Reliability, coverage and cost interact.** Abstention raises accepted accuracy only by lowering "
           "coverage. Immediate abstention gives the same decisions as v1 at half the cost. Post-hoc T-sweep: T = 0.50 "
           "\u2192 coverage 0.25, accepted MAE 2.07 pp, cost 135.9\u00d710\u2076; T = 0.70 \u2192 0.92, 8.20 pp, "
           "20.6\u00d710\u2076.",
           "**Demonstrated:** a working, traceable accept / request / abstain loop on recorded views that catches "
           "gross segmentation failures, benchmarked against every control the challenge names. **Unresolved:** "
           "knowing when to stop at 5 pp needs an independent reference signal, not more agreement or more dwell."]),
    ("h", "9. Limitations"),
    ("b", ["n = 3 specimens and 12 ROIs: descriptive statements only, no significance or confidence-interval claims. "
           "The outer test was exposed before the freeze, so all outer results are retrospective.",
           "Reference annotations are approximate; \u201cerror\u201d means disagreement with them. SE-high is never "
           "used by v1. Cost is a proxy, not acquisition time or dose. No prospective acquisition test was possible.",
           "Uncertainty is reported but not calibrated (R2 PARTIAL); 0/3 specimens reach 5 pp all-region MAE."]),
    ("h", "10. Reproduction"),
    ("p", "`$env:PYTHONPATH='src'; python scripts/run_outer.py --data data/processed --output results/v1_outer` "
          "\u00b7 `python claude_u1/verify_u1_v101.py` \u00b7 `python claude_u1/make_figures.py` \u00b7 "
          "`python workbench/serve.py --port 8765` \u00b7 executed notebooks 01\u201303. Data: Zenodo "
          "doi:10.5281/zenodo.21931379. Code: " + REPO + ". Deliverables: A0 poster `poster/METRIX-Poster-A0.pdf`; "
          "figures `claude_u1/figures/`."),
    ("h", "11. Claude attribution"),
    ("p", "Frozen METRIX v1 is deterministic and uses no LLM at runtime (development agents are listed in "
          "`docs/AGENT-EXECUTION-LOG.md`). The METRIX-U1 supplement and its corrections, the figure set in "
          "`claude_u1/figures/`, the METRIX-v2 experiment, the Workbench U1 integration and UI work, notebook "
          "execution, the Expected Output matrix, the poster, this summary and the video were produced with Claude "
          "(Anthropic; Opus 5.5, `claude-opus-5-5`, in Claude Code) under owner direction. Frozen v1 was not changed. "
          "The Claude usage cost is not verified in this document."),
]


# ----------------------------------------------------------------------------- PDF
def rl(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Consolas" size="6.9" color="#1F3A5F">\1</font>', text)
    return text


def img_flow(path: Path, width: float) -> Image:
    """Embed a downsampled copy (<= 2400 px wide, about 300 dpi at full text width)."""
    im = PILImage.open(path).convert("RGB")
    w, h = im.size
    if w > 2400:
        im = im.resize((2400, round(h * 2400 / w)), PILImage.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    buf.seek(0)
    return Image(buf, width=width, height=width * h / w)


def build_pdf():
    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, leftMargin=30, rightMargin=30, topMargin=26,
                            bottomMargin=24, title="METRIX project summary", author="dFRYX LAB",
                            subject="Microscopy Hackathon 3, Challenge 3.19")
    cw = A4[0] - 60
    story = [Paragraph("METRIX \u2014 Reliability-Aware Microstructure Analysis", TITLE),
             Paragraph("dFRYX LAB \u00b7 Microscopy Hackathon 3 \u00b7 Challenge 3.19 \u201cKnow When to Stop\u201d "
                       "\u00b7 Project summary, 18 Dec 2026 \u00b7 " + REPO, SUB),
             Spacer(1, 4)]
    for blk in CONTENT:
        kind = blk[0]
        if kind == "h":
            story.append(Paragraph(rl(blk[1]), H))
        elif kind == "p":
            story.append(Paragraph(rl(blk[1]), BODY))
        elif kind == "q":
            t = Table([[Paragraph(rl(blk[1]), QUOTE)]], colWidths=[cw])
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                                   ("LINEBEFORE", (0, 0), (0, -1), 2.5, TEAL),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 3),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story.append(t)
        elif kind == "b":
            story += [Paragraph(rl(it), BUL, bulletText="\u2022") for it in blk[1]]
        elif kind == "table":
            rows = [[Paragraph(rl(c) if r else "<b>%s</b>" % rl(c), CELL) for c in row]
                    for r, row in enumerate(blk[1])]
            t = Table(rows, colWidths=[cw * f for f in (0.33, 0.10, 0.16, 0.15, 0.10, 0.16)], repeatRows=1)
            st = [("BACKGROUND", (0, 0), (-1, 0), HexColor("#DCE6F2")),
                  ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
                  ("TOPPADDING", (0, 0), (-1, -1), 1.3), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3),
                  ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
            for r, row in enumerate(blk[1]):
                if "METRIX v1" in row[0]:
                    st.append(("BACKGROUND", (0, r), (-1, r), TEAL_BG))
                if "random" in row[0]:
                    st.append(("BACKGROUND", (0, r), (-1, r), AMBER_BG))
            t.setStyle(TableStyle(st))
            story += [t, Paragraph(rl(blk[2]), CAP)]
        elif kind == "fig":
            story.append(KeepTogether([img_flow(blk[1], cw * blk[3]), Paragraph(rl(blk[2]), CAP)]))
        elif kind == "figtext":
            story.append(KeepTogether([img_flow(blk[1], cw * 0.86), Paragraph(rl(blk[2]), CAP)]))
            story += [Paragraph(rl(it), BUL, bulletText="\u2022") for it in blk[3]]

    def footer(c, d):
        c.saveState()
        c.setFont("SegoeUI", 6.5)
        c.setFillColor(MUTED)
        c.drawString(30, 12, "METRIX project summary \u00b7 retrospective proof of concept \u00b7 numbers "
                             "copied from frozen result files; see docs/EXPECTED-OUTPUT-MATRIX-FINAL.md")
        c.drawRightString(A4[0] - 30, 12, f"page {d.page}")
        c.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)


# ----------------------------------------------------------------------------- Markdown
def build_md():
    out = ["# METRIX \u2014 Reliability-Aware Microstructure Analysis", "",
           "**dFRYX LAB \u00b7 Microscopy Hackathon 3 \u00b7 Challenge 3.19 \u201cKnow When to Stop\u201d \u00b7 "
           "Project summary, 18 Dec 2026**", "",
           "> Rendered 2-page PDF: [`PROJECT-SUMMARY.pdf`](PROJECT-SUMMARY.pdf). The PDF and this file are "
           "generated from one source by `scripts/build_project_summary.py`.", ""]
    for blk in CONTENT:
        kind = blk[0]
        if kind == "h":
            out += [f"## {blk[1]}", ""]
        elif kind == "p":
            out += [blk[1], ""]
        elif kind == "q":
            out += ["> " + blk[1], ""]
        elif kind == "b":
            out += [f"- {it}" for it in blk[1]] + [""]
        elif kind == "table":
            rows = blk[1]
            out.append("| " + " | ".join(rows[0]) + " |")
            out.append("|---|" + "---:|" * (len(rows[0]) - 1))
            out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
            out += ["", blk[2], ""]
        elif kind in ("fig", "figtext"):
            rel = "../" + blk[1].relative_to(ROOT).as_posix()
            out += [f"![{blk[1].stem}]({rel})", "", blk[2], ""]
            if kind == "figtext":
                out += [f"- {it}" for it in blk[3]] + [""]
    OUT_MD.write_text("\n".join(out), encoding="utf-8")


def page_count() -> int:
    data = OUT_PDF.read_bytes()
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", data))


if __name__ == "__main__":
    build_pdf()
    build_md()
    n = page_count()
    print(f"wrote {OUT_PDF} ({n} pages) and {OUT_MD}")
    if n > 2:
        raise SystemExit("PROJECT-SUMMARY.pdf exceeds 2 pages")
