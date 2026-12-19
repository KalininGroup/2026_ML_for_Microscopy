"""Build output/CNT_3_6_Full_Report.pdf - a ~40-page, newbie-friendly report.

Challenge-first narrative for Task 3.6 (Sample-Efficient Carbon Nanotube
Characterization Using Autonomous TEM).  Written so a reader new to both
machine learning and electron-microscopy characterisation can follow it.
Reads the already-computed result JSON/CSV and figures; does not re-run.

    python3 archive_code/build_full_report.py
Requires: reportlab, Pillow.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
VIS = OUT / "visualisations"
DATA = OUT / "results_data"
PDF = OUT / "CNT_3_6_Full_Report.pdf"

# ---- palette ----
NAVY = colors.HexColor("#0B3C49")
TEAL = colors.HexColor("#00616E")
RUST = colors.HexColor("#AB4C27")
GREY = colors.HexColor("#3f4a4f")
LIGHT = colors.HexColor("#EAF2F4")
LIGHT2 = colors.HexColor("#F6F9FA")
AMBER = colors.HexColor("#FFF4E3")
GREEN = colors.HexColor("#E8F3EC")

ss = getSampleStyleSheet()


def st(name, **kw):
    kw.setdefault("fontName", "Helvetica")
    kw.setdefault("textColor", GREY)
    return ParagraphStyle(name, parent=ss["Normal"], **kw)


S = {
    "title": st("title", fontName="Helvetica-Bold", fontSize=26, leading=31,
                textColor=NAVY, alignment=TA_CENTER),
    "subtitle": st("subtitle", fontSize=13, leading=18, textColor=TEAL, alignment=TA_CENTER),
    "h1": st("h1", fontName="Helvetica-Bold", fontSize=15, leading=18.5, textColor=NAVY,
             spaceBefore=10, spaceAfter=4),
    "h2": st("h2", fontName="Helvetica-Bold", fontSize=11.2, leading=14.2, textColor=TEAL,
             spaceBefore=8, spaceAfter=3),
    "body": st("body", fontSize=9.7, leading=13.4, spaceAfter=5.0, alignment=TA_JUSTIFY),
    "bullet": st("bullet", fontSize=9.7, leading=13.1, leftIndent=12, spaceAfter=2.5),
    "cap": st("cap", fontSize=8.1, leading=10.8, textColor=GREY, alignment=TA_CENTER,
              spaceAfter=3),
    "cell": st("cell", fontSize=8.5, leading=11.1),
    "cellw": st("cellw", fontSize=8.5, leading=11.1, textColor=colors.white),
    "callout": st("callout", fontSize=9.1, leading=12.8),
    "toc": st("toc", fontSize=10, leading=15),
    "small": st("small", fontSize=8.4, leading=11.4, textColor=GREY),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def B(t):
    return Paragraph(t, S["bullet"], bulletText="\u2022")


def fig(name, caption, width_mm=150, wide=False):
    path = VIS / name
    if not path.exists():
        return []
    with PILImage.open(path) as im:
        w, h = im.size
    # Cap displayed width so figures sit inline with text instead of being
    # bumped to a fresh page (which left large whitespace gaps).
    # Multi-panel figures need the full text width to stay legible.
    width = min(width_mm, 172 if wide else 128) * mm
    img = Image(str(path), width=width, height=width * h / w)
    cap = Paragraph(caption, S["cap"])
    # Only keep image+caption together; do not reserve a whole page.
    return [Spacer(1, 0.8 * mm), KeepTogether([img, cap]), Spacer(1, 1.5 * mm)]


def table(headers, rows, widths, header_color=TEAL):
    data = [[Paragraph(f"<b>{h}</b>", S["cellw"]) for h in headers]]
    for r in rows:
        data.append([Paragraph(str(c), S["cell"]) for c in r])
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9C6CA")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT2]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def callout(title, text, bg=LIGHT, border=NAVY):
    inner = [[Paragraph(f"<b>{title}</b>", S["callout"])],
             [Paragraph(text, S["callout"])]]
    t = Table(inner, colWidths=[172 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.8, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return KeepTogether([t, Spacer(1, 2.5 * mm)])


def jargon(term, text):
    return callout("\U0001F4D8  Jargon buster: " + term, text, bg=GREEN, border=TEAL)


# ---- load real results ----
dt = json.loads((DATA / "digital_twin_mixture_summary.json").read_text())
dc = json.loads((DATA / "detector_calibration.json").read_text())
sl = json.loads((DATA / "survey_lengths.json").read_text())
ms = json.loads((DATA / "multiseed_eval.json").read_text())
pa = json.loads((DATA / "multiseed_paired_analysis.json").read_text())
pv = json.loads((DATA / "protocol_validation.json").read_text())
_ps_csv = DATA / "digital_twin_mixture_per_specimen.csv"
ps_rows = list(csv.DictReader(_ps_csv.open())) if _ps_csv.exists() else []
MP = dt["mixture_params"]
PRIOR = dt["prior"]["mean_w1_nm"]
LEGACY = dt["comparison_legacy_published"]["legacy_prior_mean_w1_nm"]
IMP = abs(dt["comparison_legacy_published"]["mixture_prior_improvement_pct"])
agg = ms["aggregates"]
PD = ms["paired_posterior_minus_cdf"]
_v_toc = pv["legacy"]["detections"] + pv["protocol"]["detections"]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    if doc.page > 1:
        canvas.drawString(18 * mm, 11 * mm, "CNT 3.6 - Sample-Efficient Autonomous TEM Characterisation")
        canvas.drawRightString(192 * mm, 11 * mm, f"Page {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#CBD6DA"))
        canvas.line(18 * mm, 13.5 * mm, 192 * mm, 13.5 * mm)
    canvas.restoreState()


story = []

# ============================ COVER ============================
story += [
    Spacer(1, 40 * mm),
    Paragraph("Challenge 3.6", st("k", fontName="Helvetica-Bold", fontSize=13,
                                  textColor=RUST, alignment=TA_CENTER)),
    Spacer(1, 4 * mm),
    Paragraph("Sample-Efficient Carbon Nanotube<br/>Characterization Using Autonomous TEM",
              S["title"]),
    Spacer(1, 7 * mm),
    Paragraph("A complete, beginner-friendly technical report:<br/>"
              "the problem, the science, the method, and the results", S["subtitle"]),
    Spacer(1, 14 * mm),
]
cover_banner = Table([[Paragraph(
    "An autonomous agent learns to drive an electron microscope by itself \u2014 "
    "choosing what to image and when to stop \u2014 to measure the diameters of "
    "carbon nanotubes <b>accurately</b> and in the <b>least instrument time</b>.<br/><br/>"
    f"<b>Headline result:</b> a recipe-based starting estimate cuts the error from "
    f"<b>{LEGACY:.2f} nm</b> to <b>{PRIOR:.2f} nm</b> (~{IMP:.0f}% lower) at zero microscope "
    f"time, and the literature TEM protocol plus Bayesian imaging update lowers it further to "
    f"<b>{agg['active_posterior']['mean_w1_nm']:.2f} nm</b> (paired difference "
    f"{pa['posterior_minus_prior']['mean_delta_nm']:+.3f} nm, 95% CI "
    f"{pa['posterior_minus_prior']['ci95_nm'][0]:+.3f} to "
    f"{pa['posterior_minus_prior']['ci95_nm'][1]:+.3f}).",
    st("cb", fontSize=11, leading=16, alignment=TA_CENTER))]], colWidths=[168 * mm])
cover_banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                                  ("BOX", (0, 0), (-1, -1), 0.8, NAVY),
                                  ("TOPPADDING", (0, 0), (-1, -1), 12),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), 12)]))
story += [cover_banner, Spacer(1, 20 * mm),
          Paragraph("Built on the organiser's <b>temtwin</b> simulator (cab-ucf/tem_sim) and "
                    "the <b>tem_cnt_data</b> specimen library. All results are from live "
                    "simulator runs.", st("cf", fontSize=9, textColor=GREY, alignment=TA_CENTER)),
          PageBreak()]

# Headings never end a page on their own.
S["h1"].keepWithNext = 1
S["h2"].keepWithNext = 1

# ============================ CONTENTS AND HELPERS ============================
from reportlab.platypus.tableofcontents import TableOfContents

S["toctitle"] = st("toctitle", fontName="Helvetica-Bold", fontSize=17, leading=21,
                   textColor=NAVY, spaceAfter=8)
GUIDE_ITEM = st("guideitem", fontSize=8.8, leading=12.0, leftIndent=10, spaceAfter=1.5)


def guide(title, items):
    """A 'how to read this' box placed before a figure or table."""
    body = [Paragraph(f"<b>{title}</b>", S["callout"]), Spacer(1, 1.5 * mm)]
    body += [Paragraph("\u2022 " + it, GUIDE_ITEM) for it in items]
    t = Table([[body]], colWidths=[172 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF5F7")),
        ("BOX", (0, 0), (-1, -1), 0.6, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return KeepTogether([t, Spacer(1, 2 * mm)])


class ReportDoc(SimpleDocTemplate):
    """Records top-level headings so the contents fits on one page."""

    def afterFlowable(self, flowable):
        style = getattr(flowable, "style", None)
        if isinstance(flowable, Paragraph) and style is not None and style.name == "h1":
            text = " ".join(flowable.getPlainText().replace("\xa0", " ").split())
            self.notify("TOCEntry", (0, text, self.page))


# ---- a designed contents page: sections grouped into parts, two columns ----
TOC_PART = st("tocpart", fontName="Helvetica-Bold", fontSize=8.6, leading=11,
              textColor=colors.white)
TOC_NUM = st("tocnum", fontName="Helvetica-Bold", fontSize=9.6, leading=12.0, textColor=TEAL)
TOC_TITLE = st("toctitle_i", fontName="Helvetica-Bold", fontSize=9.2, leading=11.6, textColor=NAVY)
TOC_BLURB = st("tocblurb", fontSize=7.6, leading=9.8, textColor=colors.HexColor("#5C6E74"))
TOC_PAGE = st("tocpage", fontName="Helvetica-Bold", fontSize=9.2, leading=11.6, textColor=TEAL,
              alignment=TA_CENTER)

# Short title + one-line "what you get", keyed by section number.
TOC_ITEMS = {
    "1": ("Executive summary", "What was built, what it scores, what is uncertain"),
    "2": ("The challenge in plain words", "The task, the budget and the rules of the game"),
    "3": ("Background: carbon nanotubes", "What a tube is and why its diameter matters"),
    "4": ("Background: how a TEM sees atoms", "Lenses, contrast and why walls look like dark bands"),
    "5": ("Background: the ML ideas you need", "Priors, posteriors, active choice, uncertainty"),
    "6": ("The scoring rule", "Wasserstein-1 distance and instrument time"),
    "7": ("The data and the simulator", "58 specimens, hidden generator rules and artifacts"),
    "8": ("System overview", "The five steps and the microscope presets"),
    "9": ("Step 1 \u2014 Starting estimate", "Turning a reactor log into a diameter distribution"),
    "10": ("Step 2 \u2014 Survey and target", "Finding tubes cheaply, then zooming in"),
    "11": ("Step 3 \u2014 Measuring a tube", "From a noisy frame to a diameter and a confidence"),
    "12": ("Step 4 \u2014 Building the estimate", "CDF blend against the Bayesian update"),
    "13": ("Step 5 \u2014 Knowing when to stop", "The stopping rule and the time it saves"),
    "14": ("Measuring tube length", "What works, and why length is not yet reported"),
    "15": ("The tube-finder, measured", "Recall, width bias and the defocus/Fresnel experiment"),
    "16": ("Two ways to measure a diameter", "Our detector, the literature protocol, and the evidence"),
    "17": ("Imaging artifacts", "Defocus, beam damage, support film, tilt \u2014 measured"),
    "18": ("Results", "Prior, active imaging and baselines over three seeds"),
    "19": ("Statistical significance", "Paired bootstrap intervals and what they allow"),
    "20": ("Discussion", "Principles, limitations and what they mean"),
    "21": ("Future work", "The next experiments, in priority order"),
    "22": ("Frequently asked questions", "Short answers to the obvious objections"),
    "23": ("Glossary", "Every term used, in plain language"),
    "A": ("Appendix A \u2014 Per-specimen results", "All 25 specimens, protocol detector, 3 seeds"),
}
TOC_PARTS_LEFT = [
    ("PART I", "Orientation", ["1", "2", "3", "4", "5", "6"]),
    ("PART II", "What we are given", ["7", "8"]),
    ("PART III", "How the agent works", ["9", "10", "11", "12", "13", "14"]),
]
TOC_PARTS_RIGHT = [
    ("PART IV", "Can we trust a number?", ["15", "16", "17"]),
    ("PART V", "Results and evidence", ["18", "19"]),
    ("PART VI", "Reflection and reference", ["20", "21", "22", "23", "A"]),
]
TOC_PATHS = [
    ("In ten minutes", "1 → 18 → 19", "The claim, the numbers behind it, and how certain they are."),
    ("New to microscopy or ML", "3 → 4 → 5 → 6", "Everything the rest of the report assumes, from scratch."),
    ("Judging the measurement", "15 → 16 → 17", "Where the error came from, how it was fixed, what still bites."),
    ("Reproducing the work", "8 → 9–13 → Appendix A", "Presets, each step of the loop, and every specimen score."),
]


def _toc_column(parts, pages, width_mm=84.0):
    data, cmds = [], []
    w_num, w_page = 8.0, 9.0
    w_title = width_mm - w_num - w_page
    for part_no, part_name, keys in parts:
        data.append([Paragraph(f"{part_no}&nbsp;&nbsp;&nbsp;{part_name.upper()}", TOC_PART), "", ""])
        r = len(data) - 1
        cmds += [("SPAN", (0, r), (2, r)), ("BACKGROUND", (0, r), (2, r), NAVY),
                 ("LEFTPADDING", (0, r), (2, r), 5), ("TOPPADDING", (0, r), (2, r), 3),
                 ("BOTTOMPADDING", (0, r), (2, r), 3)]
        for key in keys:
            title, blurb = TOC_ITEMS.get(key, (key, ""))
            page = pages.get(key, "")
            data.append([Paragraph(key, TOC_NUM),
                         [Paragraph(title, TOC_TITLE), Paragraph(blurb, TOC_BLURB)],
                         Paragraph(str(page), TOC_PAGE)])
            r = len(data) - 1
            cmds += [("LINEBELOW", (0, r), (2, r), 0.3, colors.HexColor("#DCE6E9"))]
    t = Table(data, colWidths=[w_num * mm, w_title * mm, w_page * mm])
    t.setStyle(TableStyle(cmds + [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (0, -1), 0), ("RIGHTPADDING", (0, 0), (0, -1), 2),
        ("LEFTPADDING", (1, 0), (1, -1), 0), ("RIGHTPADDING", (1, 0), (1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    return t


def _toc_glance(width_mm):
    facts = [
        ("Task", "Estimate each specimen's nanotube diameter distribution from a reactor log "
                 "and at most 12 TEM frames"),
        ("Evidence", f"3 seeds \u00d7 25 held-out specimens, paired bootstrap intervals, "
                     f"{_v_toc} detector-level comparisons on identical frames"),
        ("Headline", f"W1 {LEGACY:.2f} \u2192 {PRIOR:.3f} nm from the log alone, "
                     f"{agg['active_posterior']['mean_w1_nm']:.3f} nm after protocol imaging"),
        ("New in this version", "Hidden dataset rules (\u00a77), the defocus/Fresnel experiment "
                                "(\u00a715), the literature protocol (\u00a716) and the artifact "
                                "study (\u00a717)"),
    ]
    rows = [[Paragraph("REPORT AT A GLANCE", TOC_PART), ""]]
    cmds = [("SPAN", (0, 0), (1, 0)), ("BACKGROUND", (0, 0), (1, 0), TEAL),
            ("LEFTPADDING", (0, 0), (1, 0), 5), ("TOPPADDING", (0, 0), (1, 0), 3),
            ("BOTTOMPADDING", (0, 0), (1, 0), 3)]
    for name, text in facts:
        rows.append([Paragraph(name, TOC_TITLE), Paragraph(text, TOC_BLURB)])
        r = len(rows) - 1
        cmds.append(("LINEBELOW", (0, r), (1, r), 0.3, colors.HexColor("#DCE6E9")))
    t = Table(rows, colWidths=[24 * mm, (width_mm - 24.0) * mm])
    t.setStyle(TableStyle(cmds + [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 1), (-1, -1), 0), ("RIGHTPADDING", (0, 1), (0, -1), 3),
        ("TOPPADDING", (0, 1), (-1, -1), 4.4), ("BOTTOMPADDING", (0, 1), (-1, -1), 4.4),
    ]))
    return t


def _toc_paths(width_mm):
    rows = [[Paragraph("FOUR WAYS TO READ THIS REPORT", TOC_PART), ""]]
    cmds = [("SPAN", (0, 0), (1, 0)), ("BACKGROUND", (0, 0), (1, 0), TEAL),
            ("LEFTPADDING", (0, 0), (1, 0), 5), ("TOPPADDING", (0, 0), (1, 0), 3),
            ("BOTTOMPADDING", (0, 0), (1, 0), 3)]
    for name, route, why in TOC_PATHS:
        rows.append([Paragraph(route, TOC_NUM),
                     [Paragraph(name, TOC_TITLE), Paragraph(why, TOC_BLURB)]])
        r = len(rows) - 1
        cmds.append(("LINEBELOW", (0, r), (1, r), 0.3, colors.HexColor("#DCE6E9")))
    t = Table(rows, colWidths=[24 * mm, (width_mm - 24.0) * mm])
    t.setStyle(TableStyle(cmds + [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 1), (-1, -1), 0), ("RIGHTPADDING", (0, 1), (0, -1), 3),
        ("TOPPADDING", (0, 1), (-1, -1), 4.4), ("BOTTOMPADDING", (0, 1), (-1, -1), 4.4),
    ]))
    return t


class DesignedContents(TableOfContents):
    """Same page-number bookkeeping as reportlab's TOC, but our own layout."""

    def wrap(self, availWidth, availHeight):
        pages = {}
        for level, text, page, *_ in (self._lastEntries or self._entries):
            token = text.split()[0]
            if token.lower() == "appendix":
                token = text.split()[1]
            pages[token] = page
        col_w = (availWidth / mm - 4.0) / 2.0
        left = [_toc_column(TOC_PARTS_LEFT, pages, col_w), Spacer(1, 6 * mm),
                _toc_glance(col_w)]
        right = [_toc_column(TOC_PARTS_RIGHT, pages, col_w), Spacer(1, 6 * mm),
                 _toc_paths(col_w)]
        self._table = Table([[left, right]],
                            colWidths=[col_w * mm, col_w * mm], hAlign="LEFT")
        self._table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (0, 0), 4 * mm),
            ("RIGHTPADDING", (1, 0), (1, 0), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        self.width, self.height = self._table.wrapOn(self.canv, availWidth, availHeight)
        return self.width, self.height


contents = DesignedContents()
contents.dotsMinLevel = 99
toc_head = Table([[[Paragraph("Contents", S["toctitle"]),
                    Paragraph("Six parts: the problem and the science, what we are given, how the agent works, "
                              "how good each measurement is, what the results show, and what is still open.",
                              st("tocsub", fontSize=9, leading=12.4, textColor=GREY))]]],
                 colWidths=[172 * mm])
toc_head.setStyle(TableStyle([
    ("LINEBELOW", (0, 0), (-1, -1), 1.2, TEAL),
    ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
]))
story += [toc_head, Spacer(1, 5 * mm), contents, PageBreak()]

# ============================ 1. EXECUTIVE SUMMARY ============================
story += [
    P("1 &nbsp; Executive summary", "h1"),
    P("Carbon nanotubes are microscopic cylinders of carbon whose <b>diameter</b> decides "
      "whether they behave like a metal wire or a semiconductor. When a factory grows a batch, "
      "the key quality question is: <i>what is the distribution of diameters across the whole "
      "batch?</i> Answering it means using a transmission electron microscope (TEM) \u2014 a huge, "
      "expensive instrument \u2014 to image and measure individual tubes, which is slow, skilled work."),
    P("This project builds an <b>autonomous agent</b>: software that drives the microscope by "
      "itself. It starts from an educated guess, surveys the sample, zooms in on promising tubes, "
      "measures the spacing of their walls, and keeps refining an estimate of the diameter "
      "distribution \u2014 all while spending as little costly microscope time as possible. Success is "
      "measured by how close the estimated distribution is to the truth (a quantity called the "
      "<b>Wasserstein-1 distance</b>, in nanometres; lower is better) per second of instrument time."),
    P("The single most important finding is that the <b>starting estimate matters more than the "
      "imaging</b>. By encoding a simple physical rule the data obeys \u2014 the main tube diameter is "
      f"about <b>0.85 times the catalyst particle size</b> used to grow it \u2014 the error at zero "
      f"instrument time drops from a previous <b>{LEGACY:.2f} nm</b> to <b>{PRIOR:.2f} nm</b>, an "
      f"improvement of roughly <b>{IMP:.0f}%</b> for free. A second iteration adds the literature "
      f"TEM diameter protocol (outer wall edge next to the Fresnel fringe at Scherzer defocus, inner "
      f"wall minima, straight/FFT/suspended checks). On identical validation frames it cuts outer MAE "
      f"from 1.47 to 0.19 nm and inner MAE from 0.59 to 0.22 nm. With that detector, the Bayesian "
      f"update lowers the 3-seed held-out error further from {PRIOR:.3f} to "
      f"<b>{agg['active_posterior']['mean_w1_nm']:.3f} nm</b>, a paired difference of "
      f"{pa['posterior_minus_prior']['mean_delta_nm']:+.3f} nm (95% CI "
      f"{pa['posterior_minus_prior']['ci95_nm'][0]:+.3f} to "
      f"{pa['posterior_minus_prior']['ci95_nm'][1]:+.3f}; better on "
      f"{pa['posterior_minus_prior']['better']} of 25 specimens). It is a small but now statistically "
      f"significant gain; under the legacy detector the same comparison was \u22120.019 nm with an "
      f"interval that included zero. The CDF blend and fixed imaging remain worse than the prior. "
      f"Every number in this report comes from running the agent live on the organiser's microscope "
      f"simulator."),
    callout("Who this report is for",
            "You do <b>not</b> need a background in machine learning or electron microscopy. "
            "Sections 3\u20135 teach the ideas from scratch, and green \u201cjargon buster\u201d boxes explain "
            "each technical term the first time it appears.", bg=AMBER, border=RUST),
    Spacer(1, 7 * mm),
]

# ============================ 2. THE CHALLENGE ============================
story += [
    P("2 &nbsp; The challenge in plain words", "h1"),
    P("The task set by the organisers (UCF, challenge 3.6) is:"),
    callout("Challenge 3.6 \u2014 as stated",
            "<i>Develop an agent that optimises TEM measurements to estimate diameter "
            "distributions of carbon-nanotube samples in the shortest possible time.</i>"),
    P("Breaking that sentence down:"),
    B("<b>\u201cAn agent\u201d</b> \u2014 a computer program that makes its own decisions (where to move, "
      "what magnification to use, when to stop), rather than following a fixed script or waiting "
      "for a human."),
    B("<b>\u201coptimises TEM measurements\u201d</b> \u2014 it chooses the imaging conditions and the "
      "measurements cleverly, instead of taking every possible picture."),
    B("<b>\u201cdiameter distributions\u201d</b> \u2014 the answer is not a single number but the whole "
      "spread of diameters in the sample (some tubes are thin, some thick)."),
    B("<b>\u201cin the shortest possible time\u201d</b> \u2014 microscope time is the scarce, expensive "
      "resource, so the agent must be <i>sample-efficient</i>: get a good answer from few images."),
    P("The inputs and expected outputs given in the brief are summarised below."),
    table(["Given to us (input)", "Expected from us (output)"],
          [["A microscope <b>simulator</b> and its API (temtwin) that produces realistic TEM images.",
            "<b>Autonomous</b> selection of imaging conditions and measurements."],
           ["TEM datasets of single-, double- and multi-walled nanotubes (20\u201380 images per sample).",
            "Automated estimation of nanotube <b>diameter</b> (and length)."],
           ["The true geometry of each specimen (used only to score, never seen by the agent).",
            "Accurate diameter <b>distributions</b> with minimal acquisition time, i.e. a low "
            "Wasserstein distance to ground truth over time."]],
          [86, 86]),
    P("The rest of this report explains the science behind the problem, the design of the agent, "
      "and what the results actually show \u2014 building every idea up from the basics."),
    Spacer(1, 7 * mm),
]

# ============================ 3. BACKGROUND: CNTs ============================
story += [
    P("3 &nbsp; Background 1 \u2014 What is a carbon nanotube, and why measure its diameter?", "h1"),
    P("A <b>carbon nanotube (CNT)</b> is a sheet of carbon atoms (the same material as pencil "
      "graphite) rolled into a hollow cylinder. They are astonishingly small: a typical nanotube "
      "is only a few <b>nanometres</b> across."),
    jargon("nanometre (nm)",
           "One nanometre is one-billionth of a metre (0.000000001 m). A human hair is about "
           "80,000 nm thick, so a 2 nm nanotube is roughly <b>40,000 times thinner than a hair</b>. "
           "Diameters in this project live in the range ~1\u201320 nm."),
    P("Nanotubes come in three flavours, all of which appear in the datasets:"),
    B("<b>Single-walled</b> \u2014 one rolled sheet (one cylinder)."),
    B("<b>Double-walled</b> \u2014 a cylinder inside another cylinder."),
    B("<b>Multi-walled</b> \u2014 many nested cylinders, like tree rings."),
    P("Why does the diameter matter so much? Because it controls the nanotube's properties:"),
    B("<b>Electrical behaviour:</b> depending on diameter (and how the sheet is rolled), a "
      "nanotube can conduct electricity like a <b>metal wire</b> or behave like a <b>semiconductor</b> "
      "(the material transistors are made from). For electronics you must know and control this."),
    B("<b>Strength, heat and light:</b> mechanical strength, thermal conductivity and optical "
      "absorption all shift with diameter."),
    P("So when a reactor grows a batch of billions of nanotubes, the central quality-control "
      "question is the <b>diameter distribution</b>: are they tightly clustered around the target "
      "width (a good batch) or spread out and off-target (a poor one)? Measuring that distribution "
      "well, and cheaply, is exactly what this project automates."),
    jargon("distribution",
           "A <b>distribution</b> describes how a quantity varies across a population. Instead of "
           "\u201cthe diameter is 2 nm\u201d, it says \u201c30% of tubes are near 1.2 nm, 40% near 2.8 nm, and so "
           "on.\u201d We represent it by its <b>quantiles</b> \u2014 the diameter below which 1%, 2%, ... "
           "99% of tubes fall \u2014 which is just a sorted list describing the whole spread."),
    Spacer(1, 7 * mm),
]

# ============================ 4. BACKGROUND: TEM ============================
story += [
    P("4 &nbsp; Background 2 \u2014 How a transmission electron microscope sees atoms", "h1"),
    P("Ordinary light microscopes cannot see objects much smaller than the wavelength of light "
      "(~500 nm), so a 2 nm nanotube is completely invisible to them. A <b>transmission electron "
      "microscope (TEM)</b> solves this by using a beam of <b>electrons</b> instead of light."),
    jargon("transmission electron microscope (TEM)",
           "A TEM fires a focused beam of electrons <i>through</i> a very thin sample. Electrons "
           "have a far smaller effective wavelength than light, so they can resolve features down "
           "to the size of atoms. A camera below the sample records the pattern the electrons form "
           "after passing through \u2014 that pattern is the image."),
    P("A few consequences of how a TEM works shape the whole project:"),
    B("<b>It is expensive and slow.</b> A TEM is a multi-million-pound instrument that costs "
      "hundreds of pounds per hour to run, and finding and measuring tubes by hand is skilled, "
      "time-consuming work. This is why <b>sample efficiency</b> \u2014 a good answer from few images "
      "\u2014 is the whole point."),
    B("<b>Magnification trades field of view for detail.</b> At low magnification you see a wide "
      "area but little detail (good for <i>finding</i> tubes). At high magnification you see a tiny "
      "patch in fine detail (good for <i>measuring</i> a tube's walls). The agent must switch "
      "between the two."),
    B("<b>Focus and settings matter.</b> How sharply the microscope is focused (the "
      "<b>defocus</b>), the brightness, and the exposure all change how clearly the walls show up. "
      "Choosing them well is part of the agent's job."),
    P("Crucially for this challenge, a hollow nanotube imaged in a TEM shows up as two parallel "
      "dark bands \u2014 the projected walls. The tube's <b>outer diameter is the distance between the "
      "outer edges of those bands</b>, next to the bright Fresnel fringe outside each wall; the "
      "dark minima mark the inner walls (Section 15 shows this with a defocus experiment). Measuring the diameter "
      "therefore means detecting these <b>paired wall fringes</b> and reading the right edges, in "
      "nanometres, using the image's known pixel size."),
    jargon("paired wall fringe",
           "The two walls of a hollow tube appear as two close, parallel dark bands in the image. "
           "The outer diameter is the distance between their outer edges, beside the bright Fresnel "
           "fringe; the dark minima mark the inner walls. Finding and reading these wall-band pairs "
           "reliably, even when faint or crowded, is the core measurement problem."),
    P("What a TEM image actually looks like", "h2"),
    P("The picture below shows a simulated TEM frame alongside the mask the detector builds of the "
      "tubes it finds. The dark, elongated streaks are nanotubes; the detector's task is to locate "
      "them and measure the spacing of their walls."),
]
story += fig("05_synthetic_frame_and_mask.png",
             "A simulated TEM frame (left) and the detected-tube mask with measured diameters "
             "(right). This illustrative frame is from the project's synthetic demo scope.",
             width_mm=150)
story += [PageBreak()]

# ============================ 5. BACKGROUND: ML ============================
story += [
    P("5 &nbsp; Background 3 \u2014 The machine-learning ideas you need", "h1"),
    P("This project is not a deep neural network. It is a <b>decision-making agent</b> that combines "
      "a statistical model with image analysis. Here are the handful of ML ideas it relies on, "
      "each explained from scratch."),
    P("A. Prior knowledge (a \u201cbest guess before looking\u201d)", "h2"),
    P("A <b>prior</b> is what you believe before you have any new evidence. If a weather app says "
      "\u201cit usually rains here in April\u201d before looking at today's clouds, that is a prior. In this "
      "project, the prior is a first guess of the diameter distribution based only on the "
      "<b>reactor recipe</b> \u2014 how the batch was grown \u2014 before any microscope image is taken."),
    jargon("prior",
           "A <b>prior</b> is an initial estimate made from background knowledge, before seeing "
           "the specific new data. A good prior can be surprisingly accurate on its own \u2014 and as "
           "this report shows, improving the prior was the biggest win of the whole project."),
    P("B. Updating beliefs with evidence (Bayesian thinking)", "h2"),
    P("Once you look at the clouds, you update your rain forecast. Combining a prior with new "
      "evidence to get an improved estimate (the <b>posterior</b>) is the essence of <b>Bayesian "
      "updating</b>. Here, each nanotube the agent measures is a piece of evidence that nudges the "
      "estimated distribution."),
    jargon("posterior",
           "The <b>posterior</b> is the updated belief after combining the prior with new "
           "measurements. \u201cBayesian\u201d simply means doing this update in a principled, probability-"
           "based way instead of ad-hoc."),
    P("C. Active, sequential decisions", "h2"),
    P("The agent does not take all its images at once. It takes one, learns from it, and decides "
      "what to do next \u2014 where to move, what magnification to use, whether to stop. Choosing "
      "actions to gather the most useful information is called <b>active learning</b> or "
      "<b>active sensing</b>. It is what makes the agent <i>sample-efficient</i>."),
    P("D. Calibration", "h2"),
    P("Instruments are rarely perfect: a measurement may read systematically a little high or low. "
      "<b>Calibration</b> means measuring that error on known examples and correcting for it. We "
      "calibrate the tube-finder's tendency to under-measure diameters (Section 15)."),
    P("E. Evaluation with repeats and uncertainty", "h2"),
    P("A single run can be lucky or unlucky. Serious evaluation <b>repeats</b> the experiment with "
      "different random <b>seeds</b> and reports not just an average but an <b>uncertainty range</b> "
      "(a confidence interval), so you know whether a difference is real or noise (Section 19)."),
    jargon("seed",
           "Computers make \u201crandom\u201d choices from a starting number called a <b>seed</b>. Fixing "
           "the seed makes a run repeatable; changing it gives an independent repeat of the "
           "experiment. Averaging over several seeds tells you the true typical performance."),
    Spacer(1, 7 * mm),
]

# ============================ 6. SCORING ============================
story += [
    P("6 &nbsp; The scoring rule: Wasserstein distance and instrument time", "h1"),
    P("To know whether the agent is doing well, we compare its estimated diameter distribution "
      "with the true one (which the simulator knows but hides from the agent). The comparison uses "
      "the <b>Wasserstein-1 distance</b>, often written <b>W1</b>."),
    jargon("Wasserstein-1 distance (W1)",
           "Imagine the estimated distribution and the true distribution as two piles of sand "
           "arranged along a ruler of diameters. W1 is the <b>minimum total amount of sand you must "
           "move, times how far you move it,</b> to turn one pile into the other. It is measured in "
           "nanometres here. <b>W1 = 0</b> means a perfect match; larger W1 means a worse estimate. "
           "It is also called the \u201cearth-mover's distance.\u201d"),
    P("W1 is a natural choice because it respects <i>how far off</i> the estimate is, not just "
      "whether it is wrong. Estimating a 2 nm tube as 2.1 nm is penalised far less than estimating "
      "it as 8 nm \u2014 exactly the behaviour we want for diameters."),
    P("A worked example", "h2"),
    P("Suppose the truth is \u201chalf the tubes are 2 nm, half are 4 nm\u201d and your estimate is \u201chalf "
      "are 2 nm, half are 5 nm.\u201d Half of the \u2018sand\u2019 is already in the right place (the 2 nm "
      "half); the other half must move from 5 nm to 4 nm, a distance of 1 nm. Because that is half "
      "the total sand moving 1 nm, the W1 is 0.5 \u00d7 1 = <b>0.5 nm</b>. If instead your estimate had "
      "been \u201challf 2 nm, half 4.2 nm,\u201d only half the sand moves 0.2 nm, giving W1 = 0.1 nm \u2014 a "
      "better score, because you were closer. This is why a W1 of 0.44 nm (our reactor-log starting "
      "estimate) is a genuinely tight match, while 1.7 nm (the old method) is noticeably loose."),
    callout("Reading W1 numbers in this report",
            "As a rough feel: W1 under ~0.5 nm is a good match for these samples; around 1\u20132 nm is "
            "loose; several nm means the estimate is badly off. The agent's job is to push W1 as "
            "low as possible using as little instrument time as possible."),
    P("The second half of the score is <b>instrument time</b>: the simulated seconds a real "
      "microscope would spend moving the stage and exposing the camera. The challenge rewards a "
      "<b>low W1 per unit of instrument time</b> \u2014 being both accurate and fast. A policy that "
      "achieves a slightly lower W1 but takes twice as long is not necessarily better."),
    callout("Two different clocks",
            "<b>Instrument time</b> is simulated microscope seconds \u2014 the scarce resource the "
            "score charges for (the agent's budget is 12 frames, about 21 s). <b>Wall-clock time</b> "
            "is how long the computer takes to <i>simulate</i> those images, which is far longer "
            "because the physics is expensive to compute. Only instrument time counts in the score."),
    Spacer(1, 7 * mm),
]

# ============================ 7. DATA + SIMULATOR ============================
story += [
    P("7 &nbsp; The data and the simulator", "h1"),
    P("No team in the challenge had a real electron microscope. The organisers instead provide two things: "
      "a library of specimen files describing nanotube samples, and a simulator that turns a specimen file into "
      "realistic microscope images. Both shape every later result, so this section explains what each contains, "
      "what the agent is and is not allowed to see, and what the data themselves reveal before any imaging."),
    P("The simulator", "h2"),
    P("The simulator, called <b>temtwin</b>, is published by the organisers as cab-ucf/tem_sim. It is written in "
      "Rust with a Python interface, and for this report it was compiled from source on the machine that ran the "
      "experiments. It behaves like a real transmission electron microscope driven through software. The agent "
      "sets controls such as magnification, focus, beam brightness and image shift, moves the stage, and acquires "
      "frames. A frame is a 384 by 384 pixel image, and every action advances a simulated instrument clock."),
    P("Each frame is computed by <b>multislice</b> simulation. The specimen's atoms are divided into thin slices, "
      "and an electron wave is passed through them one slice at a time. The result is then filtered through a model "
      "of the objective lens at 80 kV with a spherical aberration of 1 mm, and finally recorded by a simulated camera "
      "that adds shot noise in proportion to the exposure. The support film, contamination and the hole edges in the "
      "film all appear in the image, so the agent faces the same clutter as on a real instrument."),
    jargon("multislice simulation",
           "A method that computes a microscope image from first principles. The sample is cut into thin layers, and the "
           "electron wave is updated layer by layer as the atoms scatter it. It is accurate but expensive, which is why "
           "simulating one frame takes the computer far longer than the frame's exposure would take on a real microscope."),
    P("The simulator also holds the ground truth, meaning the position, diameter, wall count and length of every tube. "
      "The agent never receives it. It is used in two places only: to score the agent's final answer, and, during "
      "development, to measure how well the tools perform on training specimens (Section 15)."),
    P("What a specimen file contains", "h2"),
    P("Each specimen is a short text file in TOML format. The first line is the reactor log. The rest describes the "
      "physical sample, which the simulator reads and the agent does not."),
    table(["Part of the file", "What it describes", "Visible to the agent?"],
          [["Reactor log (line 1)", "Catalyst particle size (nm), temperature (\u00b0C), feed rate, and growth time (min).",
            "<b>Yes</b>, the only specimen information it gets."],
           ["Support film", "An amorphous carbon film with holes in it ('holey carbon'), plus a contamination level.",
            "No. It sees the film only in images."],
           ["Growth settings", "Tube density, clumping, the distribution of tube lengths, catalyst and soot particles.",
            "No."],
           ["Populations", "One or more groups of tubes. Each has a weight (its share), a median diameter and a spread, "
            "a range of wall counts, bundling and bending.", "No. This is the answer being estimated."]],
          [36, 92, 44]),
    Spacer(1, 3 * mm),
    P("The true diameter distribution is fully defined by the populations block. Each population is a log-normal "
      "curve with a given median and spread, and the populations are mixed in proportion to their weights. The "
      "score compares the agent's estimate with this mixture."),
    P("The three specimen sets", "h2"),
    table(["Set", "Specimens", "Used for", "Catalyst (nm)", "Temperature (\u00b0C)"],
          [["Training", "33", "Fitting the prior and calibrating tools", "1.21 to 16.66", "669 to 933"],
           ["Evaluation", "25", "Measuring performance; drawn from other syntheses", "1.22 to 16.66", "665 to 1,090"],
           ["Test", "28", "Final judging; encrypted until the challenge ends", "unknown", "unknown"]],
          [24, 20, 62, 30, 36]),
    Spacer(1, 3 * mm),
    P("Every figure in this report uses the training and evaluation sets only. The test set was never opened."),
    P("What the data reveal before any imaging", "h2"),
    P("Plotting the specimens' main diameter against their catalyst size shows the most important fact in the "
      "dataset, and plotting their temperatures shows the main risk."),
    guide("How to read the two-panel data figure", [
        "Left panel: each point is one specimen. Horizontal axis: catalyst size from the reactor log. Vertical axis: "
        "median diameter of the specimen's largest population, read from the hidden truth.",
        "Teal circles are training specimens and orange squares are evaluation specimens. The dashed line is "
        "diameter = 0.85 \u00d7 catalyst.",
        "Right panel: how many specimens were grown at each temperature, for each set. The dashed vertical line marks "
        "the hottest training run.",
    ]),
]
story += fig("method_01_specimen_rule.png",
             "Left: main-population median diameter against catalyst size for all 58 public specimens. Right: reactor "
             "temperatures in the training and evaluation sets.", width_mm=160, wide=True)
story += [
    P("In the left panel every point lies on the dashed line. Across all 58 specimens the ratio of main diameter to "
      "catalyst size is between 0.848 and 0.852. The catalyst size alone therefore predicts where the main population "
      "sits to within half a per cent. A rule this exact is unusual in real chemistry, and it is almost certainly built "
      "into the program that generated the specimens. Learning it from the training set is legitimate, but real reactor "
      "logs would follow it far less closely. Section 20 returns to this caveat."),
    P("The right panel shows the risk. The training specimens were grown at up to 933 \u00b0C, but 18 of the 25 "
      "evaluation specimens were grown hotter, up to 1,090 \u00b0C. A model that learns how diameter depends on "
      "temperature from the training set must extrapolate to most of the evaluation set. This is why the earlier, "
      "flexible prior did badly (Section 9)."),
    P("Hidden rules in the specimen files", "h2"),
    P("A direct analysis of all 58 public specimen files (33 training, 25 evaluation) shows that most hidden values are "
      "set by simple formulas, much of each file never changes, and the rest is genuinely random. The score does not use "
      "the tubes the simulator places: <i>score.py</i> builds the true distribution from each population's share, median "
      "and spread, floors it at 0.4 nm and takes 1,000 quantiles from 200,000 random draws. That sampling adds a noise "
      "floor of about 0.005 nm (worst case 0.021 nm), negligible next to scores of about 0.4 nm."),
    table(["Hidden field", "What determines it", "Evidence across the 58 files"],
          [["Main-population median", "0.85 \u00d7 catalyst size, exactly",
            "Largest deviation 0.0046 nm, inside the \u00b10.005 nm rounding of the logged catalyst"],
           ["Double-walled partner", "Present only if main diameter < 2.5 nm; size exactly 1.35\u00d7; share \u2248 "
            "1.2 \u00d7 feed<sup>1.5</sup>", "23 of 25 specimens below 2.5 nm, 0 of 33 above; ratio 1.3500 every time; "
            "share within \u00b10.02 of the feed formula"],
           ["Diameter spread (sigma)", "Random; one value per specimen, shared by all its populations",
            "Range 0.10\u20130.35; |correlation| with any log value \u2264 0.23"],
           ["Hidden thin and thick families", "Random",
            "8 specimens each; thin 0.27\u20130.60\u00d7 main, thick 2.2\u20133.8\u00d7 main"],
           ["Single-walled bundling and bending", "Temperature, exactly",
            "Share = 0.000888 \u00d7 T \u2212 0.0774; second bundle = 30 \u00d7 share \u2212 12; bend = 20,000 \u00d7 share "
            "\u2212 6,000. Double-walled tubes usually take half the share (17 of 23)"],
           ["Median tube length; soot", "Growth time / temperature and feed, with scatter",
            "Length log\u2013log slope 0.95 (raw r = 0.89), floor 300 nm; soot r = \u22120.77 with T, +0.51 with feed"],
           ["Tube density; tip-catalyst share; support film, contamination, clumping",
            "Random; or constant in every file",
            "Density and tip share show no log relation; film, hole sizes (500\u20131,400 nm) and 6 nm layer are "
            "identical in all 58 files"]],
          [34, 62, 76]),
    Spacer(1, 2 * mm),
    P("Two figures show the extra populations and the temperature-driven patterns. Wall count follows the main diameter: "
      "single-walled up to 2.32 nm, double-walled 2.44\u20132.96 nm, 2\u20134 walls 3.27\u20134.59 nm, and 3\u20139 walls "
      "from 7.7 nm upward. Multi-walled bundling takes one of two fixed presets."),
]
story += fig("dataset_02_populations.png",
             "Size of every extra population relative to the main one. Double-walled partners sit exactly on the 1.35\u00d7 "
             "line and appear only for main diameters below 2.5 nm.", width_mm=160, wide=True)
story += fig("dataset_03_hidden_rules.png",
             "Left: single-walled bundling is an exact linear function of temperature. Middle: median tube length grows "
             "with growth time, with a floor at 300 nm. Right: soot falls with temperature.", width_mm=160, wide=True)
story += [
    P("Artifacts of the data generator", "h2"),
    P("These patterns are consequences of how the specimens were generated, and a real CVD dataset would not show them: "
      "rules without scatter (real diameter-to-catalyst ratios are roughly 0.6\u20131.0, not an exact 0.85); sharp "
      "thresholds (the double-walled partner only below 2.5 nm, fixed wall-count boundaries, the 300 nm length floor); one "
      "spread per specimen shared by all populations; and identical sample preparation in all 58 files. Eval S16 (20% of "
      "its distribution) and train S18 (8%) contain populations below 0.4 nm that the score and simulator clamp to exactly "
      "0.4 nm. The largest logged catalyst, 16.66 nm, appears in both splits and gives the same 14.16 nm main diameter; "
      "this may be a generator cap, though there are only two cases. No reactor log or specimen seed repeats, so "
      "coincident values (for example feed 0.31 or time 7.0) are rounding, not leakage."),
    P("<b>The split difference is temperature.</b> The 18 of 25 evaluation runs hotter than any training run (up to "
      "1,090 \u00b0C) do not follow different diameter rules, because temperature does not enter the scored diameters. But "
      "hotter evaluation runs have more strongly bundled thin tubes (mean bundling share 0.79 versus 0.64 in training). "
      "Bundles are where our detector struggled, so the evaluation set is harder to image even though its diameters obey "
      "the same rules. The analysis has limits: it infers patterns from 58 files, \u201cexact\u201d means exact to the "
      "rounding of the log and stored numbers, and the encrypted 28-specimen test set was not opened and may differ."),
    callout("Why this matters for everything that follows",
            "The reactor log fixes where the main population sits but not how spread out it is, and it gives no warning of "
            "hidden populations. Imaging must discover exactly that random part: each specimen's spread and the hidden thin "
            "and thick families. Because real data would not obey these exact rules, results here overstate how well a "
            "reactor-log prior would transfer to real samples.", bg=AMBER, border=RUST),
    Spacer(1, 3 * mm),
]

# ============================ 8. SYSTEM OVERVIEW ============================
story += [
    P("8 &nbsp; System overview: the agent at a glance", "h1"),
    P("This section describes the agent as a whole before Sections 9 to 13 take each part in turn. It covers the loop "
      "the agent runs, the imaging settings it can choose from, the information it is allowed to use, and how it "
      "actually spent its budget in the live runs."),
    P("The loop", "h2"),
    table(["Stage", "What happens", "Covered in"],
          [["0. Prior", "Read the reactor log and predict a diameter distribution, before any frame.", "Section 9"],
           ["1. Survey", "Take a low-magnification frame at the next stage position and nominate up to two "
            "promising targets.", "Section 10"],
           ["2. Target", "Shift the view onto a target and take a high-magnification frame, with settings chosen "
            "from the current estimate.", "Section 10"],
           ["3. Measure", "Find wall bands, read inner and outer diameters (outer = wall edge next to the Fresnel "
            "fringe), check straight/FFT/suspended, and score confidence.", "Sections 11 and 16"],
           ["4. Update", "Fold the new diameters into the distribution estimate.", "Section 12"],
           ["5. Stop?", "End the run if the estimate has stopped changing; otherwise return to stage 1 or 2.",
            "Section 13"]],
          [24, 110, 38]),
    Spacer(1, 3 * mm),
    P("The budget is 12 frames per specimen, and a survey counts as a frame just as a high-magnification shot does. The "
      "loop is greedy: it always images a pending target before taking a new survey. After a frame that yields tubes, it "
      "discards any remaining targets and surveys afresh, so that it does not measure the same tube twice."),
    P("The imaging settings available", "h2"),
    P("The agent does not tune every control continuously. It chooses among four preset combinations, each suited to a "
      "different job. All use 80 kV and 384 by 384 pixels in the protocol run (an optional 60 kV setting is available)."),
    table(["Preset", "Zoom", "Field width", "Pixel size", "Exposure", "Defocus", "Used for"],
          [["Survey", "6,000\u00d7", "1,280 nm", "3.33 nm", "1.0 s", "\u22124,000 nm", "Finding tubes"],
           ["Wide", "85,000\u00d7", "90 nm", "0.235 nm", "1.5 s", "\u221277.5 nm", "Wide tubes, or a retry"],
           ["Balanced", "120,000\u00d7", "64 nm", "0.167 nm", "1.5 s", "\u221277.5 nm", "The default measurement"],
           ["Thin", "170,000\u00d7", "45 nm", "0.118 nm", "2.0 s", "\u221277.5 nm", "Thin tubes"]],
          [21, 19, 21, 19, 24, 24, 44]),
    Spacer(1, 3 * mm),
    guide("Reading the settings table", [
        "Field width is how much of the specimen one frame shows. A survey frame is 20 times wider than a balanced "
        "frame, so it covers 400 times the area.",
        "Pixel size sets the finest detail. A 1.5 nm tube spans about 9 pixels in a balanced frame but less than half "
        "a pixel in a survey frame. That is why a tube can be found in a survey but not measured there.",
        "Defocus is set deliberately. The survey is strongly defocused to make tubes stand out as dark lines; the "
        "protocol measurement presets use the extended Scherzer defocus (\u221277.5 nm at 80 kV, Cs = 1 mm) so wall "
        "and Fresnel-fringe contrast are balanced. The legacy detector's \u221228/\u221242/\u221265 nm recipes remain "
        "available via <i>--detector legacy</i>.",
    ]),
    P("What the agent may and may not use", "h2"),
    P("The agent receives the reactor log, the frames it acquires, and the readouts a real operator would see, such as "
      "the stage position and the pixel size. It does not receive the specimen file beyond line 1, the simulator's ground "
      "truth, or any information about other specimens except through the prior fitted on the training set. This boundary "
      "is enforced in the code: the function that runs an experiment is never given the specimen path or the Truth object."),
    P("How the budget was actually spent", "h2"),
    P("The archived live run on the 25 evaluation specimens (legacy detector, seed 19, blend update) recorded every "
      "frame, which shows where the time went."),
    table(["Quantity", "Value", "What it means"],
          [["Frames taken", "299 of a possible 300", "Only one run stopped early."],
           ["Survey frames", "213 (71%), 8.5 per run", "Most of the budget is spent looking for targets."],
           ["Measurement frames", "86 (69 targets, 17 fallback fields)", "A fallback field is a final balanced frame at the next grid position, taken when no target is pending at frame 12."],
           ["Measurement frames that found a tube", "30 of 86 (35%)", "Two in three targeted frames yielded nothing."],
           ["Runs with no tube found at all", "9 of 25", "These runs return the prior unchanged."],
           ["Detections per run", "median 2, range 0 to 13", "The posterior usually rests on very few tubes."],
           ["Measurement settings used", "Balanced 43, Wide 30, Thin 13", "Wide is mostly the retry after an empty frame."]],
          [48, 46, 78]),
    Spacer(1, 3 * mm),
    P("A separate test of the survey step on five evaluation specimens (125 survey frames) found that about 6 in 10 survey "
      "frames nominated no target at all, which matches the pattern above."),
    callout("Significance of the budget picture",
            "The agent is survey-bound. Seven frames in ten are spent finding targets, only about one targeted frame in three "
            "produces a measurement, and a typical run ends with two tubes measured. Any gain from imaging has to come from that "
            "small amount of evidence, which is why the prior dominates the results. It also points to where time could be saved: "
            "fewer empty surveys and more usable targets per survey.", bg=AMBER, border=RUST),
    Spacer(1, 3 * mm),
]

# ============================ 9. THE PRIOR ============================
story += [
    P("9 &nbsp; Step 1: the starting estimate from the reactor log", "h1"),
    P("Before taking any frame, the agent predicts the whole diameter distribution from the four reactor values. This "
      "prediction costs no instrument time, and Section 18 shows that it is responsible for most of the agent's accuracy. "
      "This section explains why a recipe can predict diameters at all, why the earlier model failed, how the new model is "
      "built and fitted, and where it still goes wrong."),
    P("Why a recipe can predict diameter", "h2"),
    P("In chemical vapour deposition, carbon nanotubes grow from small metal catalyst particles. The tube forms around the "
      "particle, so its diameter is closely tied to the particle's size. Temperature, feed rate and growth time also affect "
      "the result, mainly through how many walls form and how varied the tubes are. In this dataset the catalyst link is "
      "exact (Section 7), so the catalyst size is by far the most useful input."),
    P("The earlier model and why it failed", "h2"),
    P("The earlier version of the agent used a flexible statistical model called kernel ridge regression. It predicted each "
      "of the 1,000 quantiles of the log-diameter from all four reactor values, by weighting the training specimens according "
      "to how similar their recipes were. Its settings were chosen by leave-one-out testing on the training set, which gave an "
      "error of 1.15 nm. On the evaluation set the error was 1.70 nm."),
    P("Two things went wrong. First, a proportional law is hard to learn from 33 points when all four inputs are treated "
      "alike: the model had to discover that only catalyst size matters, and that it acts as a simple ratio. Second, 18 of "
      "the 25 evaluation specimens were grown hotter than any training specimen, so the model had to extrapolate in "
      "temperature, and similarity-weighted models extrapolate poorly."),
    jargon("kernel ridge regression",
           "A method that predicts a new case as a weighted blend of the training cases, giving more weight to cases with "
           "similar inputs. It is flexible, but when a new case lies outside the range of the training inputs it falls back "
           "towards an average and can be badly wrong."),
    P("The new model: a two-population mixture", "h2"),
    P("The new prior writes the expected shape of the distribution down directly, with a handful of adjustable constants:"),
    B("<b>Main population.</b> A log-normal curve with median = catalyst_ratio \u00d7 catalyst size and spread = sigma."),
    B("<b>Double-wall population.</b> Added only if the main median is below a threshold. Its median is a fixed multiple "
      "of the main median, it has the same spread, and its share relative to the main population is a constant times the "
      "feed rate."),
    B("<b>Output.</b> The two curves are mixed by their shares, and the 1,000 quantiles of the mixture are computed, with "
      "a floor of 0.4 nm."),
    P("The model uses only two of the four reactor values, catalyst size and feed rate. Temperature and growth time are "
      "ignored, which removes the temperature extrapolation problem entirely."),
    P("How the constants were fitted", "h2"),
    P("The five constants were fitted on the 33 training specimens only. The fit started from the values suggested in the "
      "review. It then adjusted one constant at a time, trying every value on a grid and keeping any value that lowered the "
      "average training error. Four full passes over the five constants were made. The quantity minimised was the mean W1 "
      "between the predicted and true training distributions."),
    table(["Constant", "Fitted value", "Value in the specimen files", "Comment"],
          [["Catalyst ratio", "0.85", "0.848 to 0.852", "Recovered almost exactly."],
           ["Spread (sigma)", "0.22", "0.10 to 0.35, varies by specimen", "One shared value; the log cannot predict it."],
           ["Double-wall threshold", "2.5 nm", "Present almost only below about 2.5 nm", "Consistent with the files."],
           ["Double-wall position", "1.525\u00d7", "exactly 1.35\u00d7", "Pushed outward; see below."],
           ["Double-wall share", "0.60 \u00d7 feed", "about 0.7 to 1.07 \u00d7 feed", "Left at its starting value."]],
          [36, 24, 52, 60]),
    Spacer(1, 3 * mm),
    P("Two fitted constants differ from the values in the files, which reveals what the fit optimises. It minimises score "
      "error, not parameter error. With one shared spread and no way to represent the hidden thick populations, moving the "
      "second peak outward to 1.525\u00d7 lowers the average W1 by covering some of that thicker mass. The constants are "
      "therefore a score-optimal compromise rather than a description of how the specimens were made. That matters for the "
      "Bayesian update in Section 12, which treats this structure as the model to be refined."),
    P("How well the prior performs", "h2"),
    P("The mean W1 is 0.519 nm on the training specimens and 0.437 nm on the evaluation specimens, against 1.70 nm for the "
      "earlier model. The two values are close, which suggests the fit did not merely memorise the training set. The new prior "
      "is better than the old one on 21 of the 25 evaluation specimens."),
    P("Where the prior succeeds and where it fails", "h2"),
    guide("How to read the three-panel prior figure", [
        "Each panel is one evaluation specimen. Horizontal axis: quantile, the fraction of tubes. Vertical axis: diameter on "
        "a logarithmic scale, so equal steps are equal ratios.",
        "Grey: the true distribution. Dashed teal: the recipe prior. The shaded area between them is what the W1 score measures.",
        "A vertical jump in the grey curve is a second population appearing at a different size.",
    ]),
]
story += fig("method_02_prior_cases.png",
             "Recipe prior against the true distribution for three evaluation specimens: a near-perfect case, a hidden "
             "thick population, and a spread mismatch.", width_mm=160, wide=True)
story += [
    P("<b>S12 (W1 0.02 nm).</b> The two curves are almost identical. This specimen has a thin main population at 1.04 nm "
      "and a double-wall group at 1.35 times that size, exactly the structure the model expects, with a spread close to 0.22."),
    P("<b>S1 (W1 1.12 nm).</b> The grey curve jumps at about the 0.63 quantile, from under 2 nm to about 3.5 nm. This "
      "specimen contains a hidden population at 4.4 nm, about 3.8 times the main diameter and 37% of the tubes. The prior "
      "cannot know this; its curve stays thin throughout, and the shaded gap above the jump accounts for most of the error."),
    P("<b>S15 (W1 1.32 nm).</b> There is a single population at 13.6 nm with a spread of only 0.10. The prior places its "
      "median almost correctly, where the curves cross near the middle, but uses the shared spread of 0.22. The prior is "
      "therefore too wide at both ends. Because the error grows with tube size, a spread mismatch on a 13.6 nm tube costs "
      "far more W1 than the same mismatch on a 1 nm tube."),
    P("The six hardest evaluation specimens follow these two patterns. S1, S3 and S5 contain hidden thick populations at "
      "3.1 to 3.8 times the main diameter. S8, S9 and S15 are wide single-population specimens with spreads of 0.34, 0.10 and "
      "0.10, all far from 0.22. Together these six account for 58% of the prior's total error."),
    callout("Significance",
            "The prior removes about three-quarters of the earlier error at no instrument cost, and it does so by encoding one "
            "physical relation rather than by fitting a flexible model. What remains is concentrated in a few specimens and "
            "has two causes, hidden populations and unusual spread. Neither can be learned from the log. These two errors define "
            "the job of imaging: find hidden populations and measure the spread. The size of the gain also depends on the "
            "0.85 rule, which real reactor logs are unlikely to follow so exactly.", bg=GREEN, border=TEAL),
    Spacer(1, 3 * mm),
]

# ============================ 10. SURVEY ============================
story += [
    P("10 &nbsp; Step 2: surveying and choosing where to look", "h1"),
    P("A high-magnification frame shows a very small piece of the specimen, so pointing it at random would mostly image "
      "empty film. The agent therefore first takes a wide, low-magnification survey, picks promising places from it, and only "
      "then zooms in. This section explains how the survey works, how targets and imaging settings are chosen, and how well "
      "the step performs."),
    P("Why a survey is needed", "h2"),
    P("A balanced high-magnification frame covers 64 by 64 nm. A survey frame covers 1,280 by 1,280 nm, which is 400 times "
      "the area. Tubes are long but thin and sparsely spread over the film, so a blind high-magnification shot usually lands "
      "on empty film. That is why the fixed-grid baseline, which never surveys, almost never finds a tube (Section 18), while a "
      "survey frame often has one or more tubes in view."),
    P("Where the agent surveys", "h2"),
    P("Survey positions come from a 5 by 5 grid with 1.45 micrometres between points. The agent starts at the grid point "
      "nearest the centre and then visits the others in a random order fixed by the run's seed. The beam is blanked while the "
      "stage moves so that the specimen is not exposed during travel, and each move is charged as instrument time. The fixed "
      "baseline uses a tighter grid, with 0.65 micrometres between points."),
    P("How targets are picked from a survey frame", "h2"),
    B("Restrict the search to the illuminated disc in the middle of the frame, because the bright edge of the beam is often "
      "the strongest line in the image and would otherwise be mistaken for a tube."),
    B("Clip the brightest and darkest 1% of pixels, then turn dark lines into bright ridges by subtracting a broad blur from "
      "a narrow one."),
    B("Repeat at 23 orientations, every 8 degrees. At each orientation, smooth the ridge along the line direction over "
      "roughly 100 nm, which rewards long straight strokes and suppresses noise and short specks."),
    B("Accept a location only if its ridge strength is at least 5.2 times the frame's typical noise, and if each third of the "
      "stretch is individually stronger than 1.3 times the noise. This guards against a single bright dot posing as a line."),
    B("Keep up to three locations at least 160 nm apart. The agent images the best two by shifting the beam (image shift) "
      "rather than moving the stage, which is faster and keeps the target centred."),
    P("Choosing the measurement settings", "h2"),
    P("Before each targeted frame the agent picks one of the measurement presets in Section 8, using simple rules applied to "
      "its current estimate:"),
    table(["Condition, checked in order", "Preset chosen", "Reason"],
          [["The previous targeted frame found nothing", "Wide (85,000\u00d7)", "Larger field, more chance of catching the tube."],
           ["30% of the estimated tubes are thinner than 1.6 nm", "Thin (170,000\u00d7)", "Finer pixels to resolve close walls."],
           ["The estimated median is above 6 nm", "Wide (85,000\u00d7)", "Wide tubes fit better in a larger field."],
           ["Otherwise", "Balanced (120,000\u00d7)", "Default compromise."]],
          [64, 36, 72]),
    Spacer(1, 3 * mm),
    P("In the live run these rules chose Balanced 43 times, Wide 30 times and Thin 13 times. Most Wide choices were retries "
      "after an empty frame rather than a response to wide tubes. These are the 'autonomous selection of imaging conditions' "
      "the challenge asks for. They are rule-based rather than learned, and the thresholds were set when the agent was written "
      "and not tuned in this project."),
    P("What a survey and a target look like", "h2"),
    guide("How to read panels 1 and 2 of the frame figure", [
        "Panel 1 is a real survey frame from the simulator (training specimen S3). The large faint circle is the edge of the "
        "illuminated disc; the dark curved strokes are nanotubes.",
        "The circles mark the two targets the agent nominated. The orange one is the target it imaged next.",
        "Panel 2 is the high-magnification frame taken at that target. It shows only 64 nm, so the tube fills the frame as a broad "
        "dark band crossing it diagonally, and the image is visibly noisier because each pixel receives fewer electrons.",
        "Panel 3 belongs to Section 11 and is explained there.",
    ]),
]
story += fig("method_03_survey_target.png",
             "A real simulator sequence on training specimen S3: survey frame with nominated targets (1), the high-"
             "magnification frame at the chosen target with its detection (2), and the intensity profile across that tube (3).",
             width_mm=165, wide=True)
story += [
    P("Panel 1 shows why the survey works: tubes are visible as long dark strokes even at 3.3 nm per pixel, although they "
      "are far too thin to be measured there. It also shows the difficulty. Only a few tubes are in view, one stroke continues "
      "beyond the illuminated disc, and the hole edges and the disc edge are themselves line-like features. In panel 2 the "
      "target was correct: the tube crosses the field and the detector found it."),
    P("How well the survey step performs", "h2"),
    P("In the live run 213 survey frames produced 69 targets, and 86 measurement frames produced 30 frames with a detected "
      "tube. In the separate test of 125 survey frames, about 6 in 10 nominated no target. The survey step has not been tested "
      "against ground truth the way the measurement step has (Section 15), so how many nominated targets are real tubes, and how "
      "many real tubes are missed, is unknown."),
    callout("Significance",
            "Surveying first is what makes measurement possible at all: without it, high-magnification frames almost never "
            "contain a tube. But it consumes about 70% of the budget, and only about a third of targeted frames pay off. "
            "The most direct ways to save instrument time are to waste fewer surveys, to use all three nominated targets rather "
            "than two, and to check the target picker against ground truth so that false targets can be filtered out.",
            bg=AMBER, border=RUST),
    Spacer(1, 3 * mm),
]

# ============================ 11. MEASURE DIAMETER ============================
story += [
    P("11 &nbsp; Step 3: measuring a nanotube's diameter", "h1"),
    P("A hollow tube seen side-on in a high-magnification frame appears as two parallel dark lines, one for each wall. The "
      "distance between the lines is the outer diameter. This section explains how the detector finds such line pairs in a "
      "noisy frame, how it decides how much to trust each one, what its output looks like in practice, and what a separate "
      "synthetic test does and does not show."),
    callout("Note on the detector described in this section",
            "The algorithm in this section is the <b>legacy</b> paired-fringe detector, retained for comparison and "
            "available with <i>--detector legacy</i>. The current default is the literature protocol described in "
            "Section 16: it reads the outer wall edge next to the bright Fresnel fringe at Scherzer defocus, records "
            "inner and outermost-minima diameters separately, and adds straight, FFT and suspended checks. Sections 16, "
            "18 and 19 use the new protocol numbers.", bg=GREEN, border=TEAL),
    P("Why two lines", "h2"),
    P("An electron passing through the middle of a hollow tube crosses only two thin layers of carbon, one at the top and one "
      "at the bottom. An electron passing near either edge travels along a wall for a long way and is scattered much more. Each "
      "wall therefore shows up as a dark line, with a lighter interior between them. For a multi-walled tube each line is "
      "thicker, because several walls lie side by side, but the outer edges still mark the diameter."),
    P("How the detector works", "h2"),
    B("<b>Normalise.</b> Invert the frame so walls become bright, subtract the median, and divide by a noise estimate taken "
      "from differences between neighbouring pixels. Clip extreme values."),
    B("<b>Try every orientation.</b> Rotate the frame in 5-degree steps, 36 orientations in all, so that at one of them the "
      "tube runs horizontally."),
    B("<b>Enhance wall contrast.</b> Subtract a broad blur from a light blur across the tube direction, which keeps narrow lines "
      "and removes slow brightness changes."),
    B("<b>Average along the tube.</b> Average short stretches of 12, 24 and 42 nm along the tube direction to build a profile "
      "across it. Averaging is what lifts a faint wall above the noise."),
    B("<b>Find candidate walls.</b> Look for peaks in that profile that stand out by at least 2.7 times the local noise."),
    B("<b>Pair them.</b> Consider pairs of peaks between 0.55 nm and 32 nm apart. Reject a pair unless both walls are strong "
      "(at least 3.2 times the noise, and the weaker at least a third of the stronger), and unless the pair persists across all "
      "three thirds of the stretch."),
    B("<b>Measure.</b> Refine each wall position to a fraction of a pixel by fitting a parabola to the peak, and multiply the "
      "spacing by the pixel size to get the diameter in nanometres."),
    B("<b>Measure the visible length.</b> Extend along the tube while both walls stay present. Mark the length as censored if "
      "the tube reaches the frame edge."),
    B("<b>Score and filter.</b> Give each pair a confidence between 0.1 and 1 from its wall strength. Keep pairs with confidence "
      "of at least 0.48 and a visible length of at least 8 nm, remove duplicates of the same tube, and keep at most six per frame."),
    P("Only detections with a confidence of at least 0.6 enter the distribution estimate; the others are recorded but not used. "
      "The width correction from Section 15 is applied to those that do."),
    P("A detection, step by step", "h2"),
    guide("How to read panel 3 of the frame figure (above)", [
        "Horizontal axis: distance across the tube in nanometres, centred on the detection.",
        "Vertical axis: image intensity, the number of electrons counted, averaged along a stretch of the tube.",
        "The two dashed lines are the wall positions the detector chose. The arrow between them is the measured diameter.",
    ]),
    P("The profile in panel 3 shows the two dips that define a tube: one at about \u22123.2 nm and one at about +3.2 nm, with a "
      "brighter interior between them. The measured diameter is 6.44 nm, with a confidence of 0.52. That passes the detector's "
      "own threshold of 0.48 but falls short of the 0.6 needed to enter the distribution, so this particular detection would be "
      "recorded and then set aside. The simulator reports the tube in this field as 7.9 nm across, so the reading is about "
      "1.4 nm too small. That is the size of under-reading that Section 15 measures for wide tubes. The jagged profile shows "
      "how much noise remains even after averaging, and why a single frame can easily miss a fainter tube."),
    P("What the detector's output looks like", "h2"),
    guide("How to read the detection scatter", [
        "Each point is one detection from the archived organiser run (active policy). Horizontal axis: visible length of the "
        "tube segment. Vertical axis: diameter after the width correction.",
        "Circles were used in the distribution (confidence of at least 0.6); crosses were recorded but discarded. Colour shows "
        "the confidence, from dark (low) to yellow (high).",
    ]),
]
story += fig("08_tube_detections.png",
             "Archived detections: diameter against visible segment length, coloured by confidence. Circles were used; "
             "crosses were discarded.", width_mm=145)
story += [
    P("The run produced 76 detections on 18 specimens; 37 of them, on 12 specimens, were confident enough to use. Confidence "
      "rises strongly with visible length (correlation 0.66). Only 19% of segments shorter than 12 nm pass, against 82% of "
      "segments of 20 nm or more. Most used detections (22 of 37) are below 5 nm, but a cluster of long, high-confidence wide "
      "tubes between 7 and 18 nm is what moved the hard wide specimens in Section 18."),
    P("Two consequences follow. A short glimpse of a tube is usually discarded, so a tube that crosses only a corner of the "
      "frame contributes nothing. Confidence also measures how clearly the walls were seen, not whether the diameter is "
      "correct: a long, clear wide tube is trusted highly even though wide tubes are the ones most under-read (Section 15)."),
    P("A synthetic check, and what it actually shows", "h2"),
    P("Early in the project the measurement idea was tested on a simplified synthetic microscope, where 100 tubes of known "
      "diameter were drawn: 60 around 1.2 nm and 40 around 2.8 nm. This check used a separate, simpler measurement routine "
      "that outlines each tube and measures its width, not the wall-pair detector described above. Its results are shown "
      "below because they illustrate an important lesson, not because they validate the detector used on temtwin."),
    guide("How to read the synthetic comparison", [
        "Left panel: histograms of the true diameters (grey) and the estimated diameters (teal).",
        "Right panel: the same data as cumulative curves. Each curve rises from 0 to 1, and its value at a diameter is the "
        "fraction of tubes at or below that diameter. Where the two curves are far apart horizontally, the estimate is wrong "
        "by that many nanometres.",
    ]),
]
story += fig("06_synthetic_true_vs_est.png",
             "Synthetic check: true against estimated diameters (left: histograms; right: cumulative curves).", width_mm=145, wide=True)
story += [
    P("The estimate captures the thin group well, but the 2.8 nm group is almost entirely missing. The largest estimate is "
      "2.34 nm, while the true diameters reach 3.18 nm. The estimated mean is 1.39 nm against a true 1.81 nm, and the estimated "
      "spread is half the true spread. In the cumulative curves this shows as a large horizontal gap above the 0.6 level: the "
      "estimate has already reached 0.9 at about 2 nm, where the truth is still at 0.6."),
    guide("How to read the synthetic convergence", [
        "Left panel: error (W1) against the number of tubes measured so far. Right panel: the same error against instrument time.",
        "If measurements were unbiased, both curves would fall steadily towards zero as more tubes were measured.",
    ]),
]
story += fig("07_synthetic_w1_convergence.png",
             "Synthetic check: W1 against the number of tubes measured (left) and against instrument time (right).", width_mm=145, wide=True)
story += [
    P("The error does not converge. It falls to a minimum of 0.32 nm at about 24 tubes and then rises to 0.445 nm by 63 tubes. "
      "Earlier wording in this project described this as the expected convergence behaviour, which it is not. As more tubes are "
      "measured, more thin-tube measurements accumulate and the estimate settles more firmly on the wrong answer."),
    callout("Significance",
            "Measuring more tubes does not fix a measurement that systematically misses some tubes; it only makes the wrong answer "
            "more confident. The same risk applies to the real detector, which finds wide tubes two to three times as often as "
            "mid-sized ones and under-reads wide tubes by about 1.4 nm (Section 15). This is why the report puts detector recall and width "
            "calibration ahead of simply imaging for longer.", bg=AMBER, border=RUST),
    Spacer(1, 3 * mm),
]

# ============================ 12. UPDATE ============================
story += [
    P("12 &nbsp; Step 4 \u2014 Turning measurements into a distribution", "h1"),
    P("Every frame in which the detector finds a tube gives one diameter and one confidence score. "
      "The agent must combine these few measurements with the recipe-based prior to produce one "
      "updated distribution, and that distribution is what the score is computed on. How the "
      "evidence is combined is a design choice with real consequences: it decides whether a "
      "handful of noisy measurements can overturn a good starting estimate. This section explains "
      "the two rules that were compared, why the second one was built, and what the comparison "
      "later showed (Sections 18 and 19)."),
    P("What goes in and what comes out", "h2"),
    P("The input is a list of detections, each with a diameter in nanometres and a confidence "
      "between 0 and 1, plus the prior. The output is an updated distribution of the same form. "
      "The distribution is stored as 1,000 numbers: the diameter below which 0.05%, 0.15%, 0.25% "
      "and so on up to 99.95% of the tubes fall. These numbers are called quantiles. Storing the "
      "whole curve rather than one average matters, because the score compares the entire curve "
      "with the true one."),
    guide("How to read a stored distribution", [
        "The value at quantile 0.5 is the median: half the tubes are thinner and half are thicker.",
        "A steep, nearly vertical stretch means many tubes share almost the same diameter.",
        "A flat stretch means a gap: few tubes have diameters in that range.",
        "A step in the curve usually means one or more measured tubes pulled the estimate towards "
        "their diameter.",
    ]),
    P("Method A: blend the measurements into the prior", "h2"),
    P("The first rule treats the prior as a set of pseudo-measurements: a fixed amount of evidence "
      "spread across its quantiles. A setting called strength says how much the prior is worth. In "
      "the calibrated runs it was 4, the equivalent of four real tubes. Each detected tube is then "
      "added to the set with a weight equal to its confidence, after a small correction for how "
      "visible tubes of that size are. The updated curve is the weighted distribution of the whole set."),
    P("The idea is intuitive, but it has a weakness that the results make visible. The weights are "
      "not tied to what the detector can actually tell. Once a tube is added, it can move the upper "
      "part of the curve as far as its weight allows, whatever the recipe says about the main "
      "population. With only a few tubes per specimen, one or two wide tubes can shift the upper half "
      "of the answer. Section 18 shows this on specimen S15."),
    P("Method B: update only what images can reveal", "h2"),
    P("The second rule starts from what the reactor recipe already tells us. The recipe fixes the "
      "position of the main population: its median is about 0.85 times the catalyst particle size. "
      "Images cannot locate that population better than the recipe does. What images can tell us is "
      "how spread out the diameters are (a number called sigma), and whether a second, thicker group of "
      "double-walled tubes is present and how large it is."),
    P("The method therefore keeps the main median fixed and evaluates a grid of possible values: 15 "
      "values of sigma between 0.12 and 0.40, and 16 values of the second-group weight from none up to "
      "1.5 times the recipe expectation. For each grid point it asks how likely the measured diameters "
      "are under that model, weighting each tube by its confidence and applying a gentle penalty for "
      "values far from the recipe expectation. The grid points are then averaged by their probabilities. "
      "This is the standard Bayesian procedure, and the result is again a 1,000-point curve. The "
      "resulting distribution is called a posterior: what we believe after combining the prior with "
      "the evidence."),
    guide("A worked example of the posterior update", [
        "Five tubes are measured between 1.6 and 2.4 nm for a specimen whose recipe predicts a main "
        "diameter of about 1.7 nm.",
        "Grid points with a narrow spread and no second population explain those five tubes well, so "
        "the posterior moves towards a narrower distribution.",
        "In a test with exactly this input, the posterior spread fell from 0.22 to about 0.20, and the "
        "posterior median moved from 1.96 nm to 1.90 nm.",
        "The main population never moved from the recipe position, because the method does not allow it to.",
    ]),
    P("Why the second rule was expected to be safer", "h2"),
    P("Because the method separates duties, a noisy measurement can change only the spread and the "
      "second-group weight, and both are bounded. The main population stays anchored to the recipe. "
      "The cost is that the method cannot discover that the recipe is wrong about where the main "
      "population sits. If real reactor logs follow the rule less closely than the simulated ones do, "
      "Method B inherits the error, whereas Method A would at least let the data move the peak. This "
      "trade-off is revisited in Section 20."),
    P("What the distributions look like in practice", "h2"),
    P("The figure below shows the stored curves for the three evaluation specimens where the earlier "
      "imaging gained most. These curves come from the archived organiser run, which used the earlier "
      "prior, not the new recipe rule. Two features are worth learning to see. Smooth dashed curves are "
      "estimates made from the recipe alone. Solid curves that show steps are estimates that have "
      "absorbed individual measured tubes: each detection adds weight at its diameter, and the curve "
      "rises sharply there."),
    guide("How to read the distribution figure", [
        "Each panel is one specimen. The title gives its final W1 for the imaging run and for the prior.",
        "Horizontal axis: quantile, the fraction of tubes. Vertical axis: diameter in nanometres.",
        "Solid teal: the distribution after imaging. Dashed grey: the prior (recipe only).",
        "Where the solid curve lies above the dashed one, imaging moved tubes to larger diameters; "
        "where it lies below, imaging moved them to smaller ones.",
        "A lower W1 means the curve is closer to the true curve, which is not drawn in this figure.",
    ]),
]
story += fig("04_diameter_distributions_examples.png",
             "Stored distributions (diameter against quantile) after imaging (solid) and for the "
             "prior (dashed), for the three archived specimens with the largest imaging gains.",
             width_mm=150)
story += [
    P("In S15 the solid curve lies well above the dashed one across the upper half, from about 9 nm "
      "to 16 nm. Imaging found wide tubes that the recipe had placed too low, and the W1 score fell from "
      "5.74 to 3.75 nm. In S24 the same pattern is clearer at the top: by quantile 0.8 the solid curve has reached "
      "about 15 nm while the prior is still near 10.6 nm, and the score fell from 5.42 to 3.93 nm. In S9 the two curves "
      "almost coincide until the last few per cent, so the gain there is small. The stair-steps in the "
      "solid curves are the signature of individual tubes; their height depends on how much weight each "
      "tube was given, which is the subject of Method A's weakness above."),
    P("How the two rules were compared", "h2"),
    P("The comparison keeps everything else identical: the same specimens, the same random seeds, the "
      "same fields and the same stopping rule. Only the update rule changes. Each run therefore tests one "
      "question, namely whether the way measurements are folded in changes the outcome. It does, and how "
      "large and how reliable that difference is forms the subject of Sections 18 and 19."),
]

# ============================ 13. STOP ============================
story += [
    P("13 &nbsp; Step 5 \u2014 Knowing when to stop", "h1"),
    P("In this project the score charges for microscope time, so every extra frame has to earn its "
      "place. The agent therefore needs a rule for stopping. The code contains two rules. Only one of "
      "them was used in the benchmark runs, and the difference matters for how the time results should "
      "be read."),
    P("The stability rule used in every benchmark run", "h2"),
    P("The agent stops early only when three conditions hold: at least four fields have been measured, "
      "at least eight tubes have been detected in total, and the last two fields both produced tubes. It "
      "then compares the distribution before and after the most recent measurements. If the average change "
      "across the 1,000 quantiles is below 0.08 nm in each of the last two steps, the answer is treated as "
      "stable and the run ends."),
    guide("What the stability rule means in plain words", [
        "If the last two photographs did not move the answer, the next one probably will not either.",
        "The 0.08 nm threshold is an average over the whole curve. A change in one tail can be hidden by "
        "no change elsewhere.",
        "The rule looks only at the curve, not at the uncertainty around it. A stable curve is not the same "
        "as a correct one.",
        "The threshold was set when the agent was written and was not re-tuned in this project.",
    ]),
    P("The empty-survey cap: implemented, but not evaluated", "h2"),
    P("A second rule returns the prior immediately after a fixed number of consecutive surveys that nominate "
      "no targets. This is the change the review asked for. It is available as <i>--max-empty-surveys</i> and "
      "covered by unit tests with a fake microscope. It is switched off by default, however, and none of the "
      "benchmark runs in this report used it. Its effect on accuracy and on time has therefore not been "
      "measured. A feature that exists in the code is easy to mistake for a feature that was tested. This one "
      "was not."),
    P("What the stopping behaviour looked like", "h2"),
    P("Under the stability rule, the active policy used 21.0 seconds of instrument time on average, against a "
      "budget of 12 frames. The fixed policy used 36.8 seconds for the same budget, because it never surveys "
      "and each of its frames is a high-magnification field on a fixed grid. Stopping therefore saves about "
      "16 seconds per specimen, or 43%."),
    P("Not every run reaches the budget. In the three-seed run the number of recorded frames drops from 250 in "
      "the first five seconds to 93 in the window from 20 to 25 seconds. Far fewer runs were still going after "
      "20 seconds, which is the stop rule doing its job. Section 19 explains why this also makes the time curves "
      "harder to read."),
    P("Why the stopping rule matters for the claim", "h2"),
    P("The time figures in Section 18 are only meaningful if the agent really stops when it should. A policy "
      "that always used the full budget would be just as accurate on average but would make the time comparison "
      "uninformative. The stopping rule is what turns the time column into an actual saving. It is also the "
      "part of the system most sensitive to real-data noise, because it depends on how many tubes are detected, "
      "and detections are scarce (Section 15)."),
    Spacer(1, 3 * mm),
]

# ============================ 14. LENGTH ============================
story += [
    P("14 &nbsp; Measuring tube length", "h1"),
    P("The challenge asks for length as well as diameter. Length is harder. A high-magnification frame shows "
      "only a short piece of a tube wall. The earlier version of this project reported a median of about 18 nm, "
      "far below real tube lengths of hundreds of nanometres. Low-magnification survey frames show much more of "
      "each tube, so the project traces tubes there. This is an important step, but as shown below it is not yet "
      "a length estimate."),
    P("How a tube is traced in a survey frame", "h2"),
    B("Highlight thin dark strokes. A lightly blurred copy of the image is subtracted from a more blurred copy, "
      "which keeps thin features and removes slow changes in background brightness."),
    B("Set a threshold at the median plus 2.5 times the typical noise, so only clearly darker pixels remain."),
    B("Group touching pixels into connected blobs."),
    B("Discard blobs shorter than 40 nm, and blobs that are round rather than elongated. A tube is much longer "
      "than it is wide."),
    B("Measure each remaining blob along its long axis and convert pixels to nanometres using the frame's pixel size."),
    B("Mark a blob as censored if it touches the edge of the frame or the edge of the illuminated disc, because its "
      "true length is then at least what is measured."),
    guide("Censored, in one sentence", [
        "A censored length is a lower bound. A tube that leaves the frame after 300 nm is at least 300 nm long, and "
        "may be much longer.",
    ]),
    P("What the length measurements look like", "h2"),
    guide("How to read the length histogram", [
        "Horizontal axis: traced length in nanometres, from 0 to about 950 nm.",
        "Vertical axis: how many traced pieces fall into each length bin.",
        "Blue is a complete piece. Orange is a piece touching an edge (censored). The two are stacked, so "
        "the full height of a bar is the total count in that bin.",
    ]),
]
story += fig("rec_05_length.png",
             "Traced lengths from survey frames for seven training specimens (four survey fields each), "
             "split into complete pieces (blue) and censored pieces (orange).", width_mm=135)
story += [
    P("Of the 52 traced pieces, about 35 fall in the first bin, between roughly 40 and 80 nm. A few reach "
      "a couple of hundred nanometres and a handful approach 950 nm. Nine of the 52 (17%) touch an edge and "
      "are censored. The most important feature is what is thin on the chart: there are very few pieces between "
      "100 and 400 nm. Whole tubes are expected in that range, so the tracer is returning fragments of tubes, "
      "not the tubes themselves."),
    P("Checking the tracer against the true lengths", "h2"),
    table(["Specimen", "Pieces traced", "Traced median (nm)", "True median length (nm)", "True \u00f7 traced"],
          [["S3", "13", "59", "553", "9\u00d7"],
           ["S5", "2", "50", "568", "11\u00d7"],
           ["S9", "9", "54", "2,532", "47\u00d7"],
           ["S21", "20", "107", "2,626", "24\u00d7"]],
          [28, 30, 38, 46, 30]),
    Spacer(1, 3 * mm),
    P("On these four specimens the traced pieces are 9 to 47 times shorter than the tubes they come from. The "
      "most likely reason is that tubes overlap and cross in a survey frame, and the tracer breaks a tube at every "
      "crossing or faint section. That explanation is a hypothesis, not a tested result."),
    P("What this result does and does not establish", "h2"),
    P("It establishes that survey tracing picks out elongated structures, and that the censoring flag correctly "
      "identifies pieces that run off the frame. It does not establish a length estimate. Earlier wording in this "
      "project called the move from about 18 nm to about 70 nm a large improvement. That is true as a comparison "
      "between two fragment sizes, but both are far below the real lengths, so it must not be read as a length "
      "estimate. The natural next step is to join fragments that lie on the same line across overlapping frames, "
      "and to use the censoring flags to bound length from below. Section 21 lists this as future work."),
    Spacer(1, 3 * mm),
]

# ============================ 15. DETECTOR ============================
story += [
    P("15 &nbsp; The tube-finder: how many tubes it sees and how wide it measures them", "h1"),
    P("Everything the agent learns about a sample passes through the detector. If the detector misses most "
      "tubes, the posterior has little to work with. If it measures widths with a systematic error, that error "
      "goes straight into the answer. The detector's quality therefore has to be measured rather than assumed. "
      "This section describes how that was done and what it found. It is the section that explains most clearly "
      "why the imaging gains in this project are modest."),
    P("How the detector was tested", "h2"),
    P("The test copies the agent's own workflow: a low-magnification survey, then a high-magnification look at each "
      "target. It was run for ten frames on each of the 33 training specimens. Because the specimens are simulated, "
      "the true tubes in every frame are known. For each high-magnification frame, the simulator reports every tube "
      "whose area lies inside the current field of view. The field is located from the stage position and the image "
      "shift, and its size is the frame span."),
    P("Each detection is matched to the true tube of closest diameter in the same frame, provided the two diameters "
      "differ by less than 6 nm. Recall is the number of matched true tubes divided by the number of true tube "
      "instances in imaged fields. Width bias is the measured diameter minus the true outer diameter, reported as a "
      "median for each diameter range."),
    guide("Two caveats on how the test was scored", [
        "Matching uses diameter, not position. A detection could be paired with a different tube of similar width in "
        "the same frame. This makes the bias estimate less precise but does not obviously push it in one direction.",
        "A tube that appears in two overlapping frames is counted twice in the denominator but can be matched at most "
        "once per frame. Recall is therefore probably a slight underestimate of the fraction of distinct tubes found. "
        "The size of this effect was not measured.",
    ]),
    P("The numbers", "h2"),
    table(["True diameter (nm)", "Tube instances", "Matched", "Recall", "Tubes for bias", "Median bias (nm)", "Mean bias (nm)"],
          [["0 to 2", "128", "13", "10.2%", "13", "\u22120.20", "\u22120.07"],
           ["2 to 4", "200", "16", "8.0%", "16", "\u22120.51", "\u22120.40"],
           ["4 to 6", "104", "6", "5.8%", "6", "\u22120.63", "\u22120.71"],
           ["6 and above", "209", "43", "20.6%", "43", "\u22121.38", "\u22121.67"],
           ["<b>All</b>", "<b>641</b>", "<b>78</b>", "<b>12.2%</b>", "<b>78</b>", "", ""]],
          [30, 24, 20, 20, 26, 26, 26]),
    Spacer(1, 3 * mm),
    P("The detector sees roughly one tube in eight, and its width error is small for thin tubes and large for wide "
      "ones. Two questions follow: why recall and bias differ between ranges, and how far the numbers can be trusted."),
    P("Figure: recall by diameter", "h2"),
    guide("How to read the recall chart", [
        "Horizontal axis: true outer diameter, in four ranges.",
        "Vertical axis: recall, the percentage of true tubes in that range that the detector matched.",
        "Each bar is labelled with the number of true tube instances in its range. That number is the size of the "
        "evidence behind the bar.",
        "The dashed line marks the overall recall of 12.2%.",
    ]),
]
story += fig("rec_04_detector_recall.png",
             "Detector recall for each true-diameter range, from the 33 training specimens.", width_mm=125)
story += [
    P("Wide tubes (6 nm and above) are found 20.6% of the time, about twice the overall rate. Tubes between 2 and 6 nm, "
      "which make up almost half of the tube instances, are found only 6 to 8% of the time. The thinnest range, at 10.2%, is higher "
      "than the middle ranges, but it rests on only 13 matches."),
    P("Significance. Each bar carries a large uncertainty. For the overall figure, 641 tube instances give a 95% range "
      "of about plus or minus 2.5 percentage points. For the 4 to 6 nm range, with 104 instances and only 6 matches, the "
      "range is about plus or minus 4.5 points, so its 5.8% could lie anywhere from about 1% to 10%. The difference between "
      "the thinnest and middle ranges is within that uncertainty. The robust conclusions are that recall is low in every "
      "range, and that wide tubes are found more often than narrow ones."),
    guide("How to read the width-bias chart", [
        "Each orange bar is the median amount by which the detector's width differs from the truth, in nanometres. "
        "A negative value means the detector reads too small.",
        "The blue line is the fitted correction. It has the same size as each bar and the opposite sign, so adding it "
        "to a measurement cancels the bias.",
        "The bars are placed by diameter range, not on a continuous scale.",
    ]),
]
story += fig("rec_04_width_bias.png",
             "Median width bias by true-diameter range, and the fitted correction that cancels it.", width_mm=125)
story += [
    P("Bias grows steadily with diameter: \u22120.20 nm for the thinnest tubes, then \u22120.51, \u22120.63, and "
      "\u22121.38 nm for the widest. The averages are more negative still for wide tubes (\u22121.67 nm), so the effect is "
      "not caused by a few outliers. In proportion, an error of 1.4 nm on a tube 7 nm wide is about 20%, and that goes "
      "straight into the width distribution the agent reports."),
    P("Defocus and Fresnel fringes: where the outer wall really is", "h2"),
    P("A direct defocus experiment on two training specimens shows the main cause: the dark fringes the legacy detector "
      "pairs are the <i>inner</i> walls of multi-walled tubes. One suspended multi-walled tube in each of S3 (4 walls) and "
      "S2 (6 walls) was imaged at the same position at seven defocus values from \u221210 to \u2212400 nm (80 kV, "
      "Cs = 1 mm). The simulator's true atom map located the tube exactly, so each profile could be compared with the "
      "true inner and outer walls. Three readings were taken per frame: the legacy detector, the spacing between the two "
      "darkest minima, and the spacing between the outer edges of the dark bands at the steepest rise into the bright "
      "Fresnel fringe outside each wall."),
    table(["Reading (nm)", "S3: 4 walls (true inner 5.90, outer 7.89)", "S2: 6 walls (true inner 11.02, outer 14.46)"],
          [["Dark minimum to dark minimum, all 7 defocus values", "6.00\u20136.67 (tracks inner)",
            "11.06\u201312.00 (tracks inner)"],
           ["Outer edge to outer edge, all 7 defocus values", "7.83\u20138.17 (within ~0.3)",
            "13.18\u201314.59 (within ~0.3)"],
           ["Legacy detector across defocus", "6.57\u20137.38 (under-reads by 0.5\u20131.3)",
            "10.96\u201313.12 (under-reads by 1.3\u20133.5; one 23.36 reading at \u221242 nm)"]],
          [50, 61, 61]),
    Spacer(1, 2 * mm),
    B("<b>The darkest line marks the inner wall, not the outer wall.</b> Looking through a hollow tube, the beam crosses "
      "the most carbon just inside the inner wall, so that is where the image is darkest. Minimum-to-minimum spacing "
      "therefore gives roughly the inner diameter at every defocus."),
    B("<b>The outer wall sits at the outer edge of the dark band, next to the bright Fresnel fringe.</b> Edge-to-edge "
      "spacing came within about 0.3 nm of the true outer diameter in 13 of the 14 frames."),
    B("<b>Changing defocus alone does not fix the legacy detector.</b> It under-reads at every defocus, by 0.5\u20131.3 nm "
      "on S3 and 1.3\u20133.5 nm on S2, because it pairs whichever dark fringes are strongest. Strong underfocus at "
      "\u2212150 and \u2212400 nm also adds spurious detections of 1.7\u20135 nm \u2014 pairs of Fresnel fringes within "
      "one wall band mistaken for small tubes."),
    B("<b>Consequence for measurement.</b> Outer diameter must be read from the outer edge of each dark band, not the dark "
      "minimum; for few-walled tubes the two are close, but for thick tubes they differ by about the wall thickness on each "
      "side. Stay near Scherzer or mild underfocus, because strong underfocus creates extra fringes. This accounts for most "
      "of the width under-reading in the legacy calibration (up to \u22121.4 nm for wide tubes), and it changes the earlier "
      "protocol idea: centre-to-centre of the outermost dark minima measures the inner diameter of a thick multi-walled "
      "tube in projection, not the outer one."),
]
story += fig("defocus_fresnel_S2.png",
             "Training specimen S2 (6 walls, 0.235 nm per pixel). Top: the tube at four defocus values, with true outer "
             "(red) and inner (blue) walls dashed. Bottom left: brightness across the tube; the dark minima line up with "
             "the inner walls. Bottom right: legacy detector readings against defocus; the bright Fresnel fringe outside "
             "each outer wall grows with underfocus and is strongest at \u2212400 nm.", width_mm=145, wide=True)
story += [
    callout("Limits of the defocus check",
            "One tube in each of two specimens, one frame per defocus, both suspended over a hole. The search windows for "
            "the minimum and edge readings used the true radii, so those two columns show where the true walls fall in the "
            "image; they are not yet a blind measurement method. The full test across the 33 training specimens (99 frames) "
            "is the step-3 validation of the literature protocol in Section 16.", bg=AMBER, border=RUST),
    P("How the correction is used. The legacy agent applies a piecewise-linear correction with knots at 1, 3, 5 and 8 nm, "
      "stored in solution/results/width_calibration.json. The earlier single correction of about 1.6 nm was fitted only to "
      "tubes of 6 nm and above. The new correction was fitted on the same 33 training specimens used to measure the bias, so "
      "it has not yet been tested on evaluation specimens. The literature protocol in Section 16 replaces that biased "
      "measurement rule for outer diameters."),
    P("The optics view: contrast transfer and the physics benchmark", "h2"),
    P("A TEM does not record the sample exactly as it is: the objective lens maps each level of fine detail through a "
      "contrast transfer function (CTF) that depends on defocus and aberrations. With 80 kV and spherical aberration 1 mm, "
      "the sharpest focus (Scherzer defocus) is about \u221278 nm; the legacy detector's imaging shots used \u221228 to "
      "\u221265 nm, while the protocol uses extended Scherzer \u221277.5 nm. A forward model estimates how a known wall "
      "spacing appears at a given focus, giving a physics-based width correction."),
    jargon("contrast transfer function (CTF)",
           "A CTF is a curve that says how much each size of detail in the sample survives the trip through the lens, and "
           "whether it is shifted. It depends on focus, so the same tube can look a little wider or narrower purely because "
           "of how the microscope was focused. Correcting for it needs a model of the lens, not just the image."),
    P("On its own the focus correction changes the mean error by only about +0.003 nm, so it is a secondary lever. The "
      "physics layer was tested offline on archived detections: mean W1 fell from 1.500 nm for the earlier method to "
      "1.444 nm with relative CTF correction and reweighting, and to 1.449 nm with absolute CTF correction. The changes are "
      "concentrated on a few specimens (largest on S24, S15 and S9; S3 worsens by about +0.6 nm), and the paired bootstrap "
      "interval for the average change is \u22120.056 nm with a range that includes zero, so the improvement is suggestive "
      "but not established. Most of the physics-layer gain comes from reweighting each detection by how likely that tube "
      "was to be seen at all."),
]
story += fig("09_physics_benchmark.png",
             "Physics-layer offline benchmark on the archived detections. Left: mean W1 by variant on the same "
             "detections, lower is better; the first bar is the recipe alone, the second the earlier method, and the "
             "two teal bars add the physics layer. Right: the 12 specimens whose result changed, earlier method in "
             "orange against physics in teal.", width_mm=140)
story += [
    P("Why the legacy detector mattered for the whole system", "h2"),
    P("The practical conclusion for the legacy detector is direct. Recall of about 12% means that most runs see only a handful of "
      "tubes. The median live run had two detections, with a range from zero to thirteen. A posterior built from two or three "
      "measurements can do only so much, so recall is the bottleneck of the whole system. The width correction improves the "
      "accuracy of each detection, but it cannot add detections that were never made. Section 20 returns to this point."),
    Spacer(1, 3 * mm),
]

# ============================ 16. TWO DETECTORS + PROTOCOL ============================
_v, _p = pv["legacy"], pv["protocol"]
story += [
    P("16 &nbsp; Two ways to measure a diameter: our detector and the literature protocol", "h1"),
    P("The project measured diameters in two quite different ways. The reasoning behind that change is worth "
      "stating plainly, because it is the part of the work that mattered most."),
    P("The thought process", "h2"),
    P("<b>Approach 1 \u2014 read the measurement out of the image.</b> The first instinct was to treat this as an "
      "image-processing problem and nothing else. A hollow tube in projection is a pair of dark parallel lines, so: find "
      "long straight dark ridges, pair them up, fit the two strongest intensity minima with a parabola, and call the "
      "spacing the diameter. This needs no microscopy knowledge, it runs in milliseconds, and it can be tuned directly "
      "against whatever is in front of it. On the 99 validation frames it behaved well on the measures we were "
      f"watching: {_v['detections']} detections, {100*_v['match_rate']:.0f}% of them matching a real tube, the highest "
      "segment recall of anything we built."),
    P("<b>Why we stopped trusting it.</b> The diameters were wrong, and wrong in a structured way: every outer diameter "
      f"came out about {abs(_v['outer']['bias_nm']):.1f} nm too small, worse for wide tubes. The first response was a "
      "patch \u2014 a piecewise width calibration fitted on the training specimens. That is a correction without a cause, "
      "and corrections without causes do not transfer: they encode the specimens they were fitted on. So we ran the "
      "defocus experiment in Section 15 to find the cause, and the cause was unambiguous. The two strongest minima on a "
      "multi-walled tube are the <i>inner</i> walls, not the outer ones. The gap between what the detector read and what "
      "we wanted was the wall stack thickness, which depends on how many walls a tube has \u2014 a quantity we do not "
      "know in advance. No single calibration curve can fix that."),
    P("<b>Approach 2 \u2014 follow the published measurement protocol.</b> Instead of inventing a rule, we implemented "
      "the one microscopists use: image near Scherzer defocus so the wall contrast is interpretable, identify the dark "
      "wall bands, take the outer diameter at the outer edge of each band next to the bright Fresnel fringe, take the "
      "inner diameter from the minima spacing, and only accept a tube that passes quality checks (straight segment, "
      "wall spacing confirmed in the FFT, suspended over a hole rather than lying on the support film). Every step has a "
      "physical reason behind it, which is exactly the property the fitted calibration lacked."),
    P("<b>What this cost, and why we kept both.</b> The protocol is stricter, so it finds fewer tubes "
      f"({_p['matched']} matched against {_v['matched']}) and it is slightly worse on the thinnest tubes, where there is "
      "no wall stack to get wrong. We therefore kept the legacy detector available with <i>--detector legacy</i> rather "
      "than deleting it, and compared the two on the same frames instead of on separate runs \u2014 otherwise an "
      "improvement in the detector could not be told apart from luck in which tubes each run happened to find."),
    table(["", "Approach 1: our paired-fringe detector", "Approach 2: literature protocol"],
          [["Core idea", "Find dark line pairs and measure the spacing between the strongest minima",
            "Reproduce the published TEM recipe for nanotube outer diameter"],
           ["What it actually reads", "The inner walls of a multi-walled tube",
            "Outer wall edge beside the Fresnel fringe; inner walls recorded separately"],
           ["Correction needed", "Piecewise width calibration fitted on training specimens",
            "None \u2014 the rule targets the right feature"],
           ["Strength", "Highest recall; simple; no optics assumptions",
            f"Outer MAE {_p['outer']['mae_nm']:.2f} nm with bias removed; quality checks on every tube"],
           ["Weakness", f"Outer bias {_v['outer']['bias_nm']:+.2f} nm that no single curve can remove",
            "Fewer detections; needs controlled defocus; weaker below 2 nm"]],
          [26, 73, 73]),
    Spacer(1, 3 * mm),
    P("The protocol in detail", "h2"),
    P("The legacy detector's width bias has a physical cause: it picks the two strongest dark fringes, and on a "
      "multiwall tube those are the <i>inner</i> walls. The new default protocol follows the published TEM "
      "practice for measuring nanotube outer diameters."),
    B("<b>Inner diameter</b> is the centre-to-centre spacing of the two dark wall-band minima (parabolic sub-pixel fit)."),
    B("<b>Outer diameter</b> is the distance between the outer edges of those wall bands at the steepest rise into "
      "the bright Fresnel fringe outside each wall. It is stored as <i>Tube.diameter_nm</i>. The next dark minima "
      "outside are recorded separately as <i>outer_minima_diameter_nm</i>."),
    B("<b>Optics.</b> Measurement frames use extended Scherzer defocus \u221277.5 nm at 80 kV (\u221283.7 nm at 60 kV) "
      "with Cs = 1 mm, instead of the legacy \u221228/\u221242/\u221265 nm recipes. Magnification and exposure are unchanged. "
      "Optional <i>--voltage-kv 60</i> switches voltage and defocus together."),
    B("<b>Checks.</b> A straight-segment check is required by default; an FFT/autocorrelation check of the wall spacing and a "
      "frame-level suspended-over-hole background texture check are recorded as flags on every detection."),
    P("Step 3 measured the detector alone. Both detectors were run on the <b>same</b> 99 training frames (33 specimens \u00d7 3 "
      "frames, Scherzer defocus, 80 kV) and every detection was matched geometrically to a simulator truth tube."),
    table(["Metric (matched detections)", "Legacy", "Protocol"],
          [["Detections / matched", f"{_v['detections']} / {_v['matched']} ({100*_v['match_rate']:.0f}%)",
            f"{_p['detections']} / {_p['matched']} ({100*_p['match_rate']:.0f}%)"],
           ["Outer bias (nm)", f"{_v['outer']['bias_nm']:+.2f}", f"{_p['outer']['bias_nm']:+.2f}"],
           ["Outer MAE (nm)", f"{_v['outer']['mae_nm']:.2f}", f"<b>{_p['outer']['mae_nm']:.2f}</b>"],
           ["Inner bias (nm)", f"{_v['inner']['bias_nm']:+.2f}", f"{_p['inner']['bias_nm']:+.2f}"],
           ["Inner MAE (nm)", f"{_v['inner']['mae_nm']:.2f}", f"<b>{_p['inner']['mae_nm']:.2f}</b>"],
           ["Segment recall (644 truth segments in frame)", f"{100*_v['segment_recall']:.1f}%",
            f"{100*_p['segment_recall']:.1f}%"]],
          [62, 48, 48]),
    Spacer(1, 3 * mm),
    P(f"The protocol reduces outer MAE from {_v['outer']['mae_nm']:.2f} to {_p['outer']['mae_nm']:.2f} nm and inner "
      f"MAE from {_v['inner']['mae_nm']:.2f} to {_p['inner']['mae_nm']:.2f} nm. It finds slightly fewer tubes "
      f"({_p['matched']} vs {_v['matched']} matched; segment recall {100*_p['segment_recall']:.1f}% vs "
      f"{100*_v['segment_recall']:.1f}%) and is somewhat worse below 2 nm (outer MAE 0.43 vs 0.27 nm). Check pass "
      f"rates on matched protocol detections are straight 100%, FFT 90%, suspended 71%, all three 65%, mean confidence "
      f"0.94."),
    callout("Limits of the step-3 validation",
            "This is an offline detector-accuracy test, not an end-to-end scoring run: ground truth is used to choose "
            "targets and to match detections. Segment recall counts every truth segment in the frame, including ones "
            "too faint, short or overlapped to measure. The suspended-check reference is calibrated on simulator vacuum "
            "frames at 80 kV. Step 4 (Sections 18\u201319) is the end-to-end test, and it bundles the protocol detector "
            "with the Scherzer optics change against the stored legacy baseline.", bg=AMBER, border=RUST),
    Spacer(1, 3 * mm),
]

# ============================ 17. IMAGING ARTIFACTS ============================
story += [
    P("17 &nbsp; Imaging artifacts: what can go wrong in a frame", "h1"),
    P("A diameter is only as good as the frame it came from. Four things routinely corrupt that frame in a real TEM, "
      "and all four exist in the simulator. Rather than assume them, each was provoked deliberately: specimens were "
      "imaged under conditions chosen to make the artifact appear, and the detector was run on every frame so the "
      "damage could be read in nanometres instead of described in words."),
    table(["Artifact", "What you see", "What it does to a diameter"],
          [["Defocus and Fresnel fringes",
            "Extra bright and dark lines parallel to the real walls, inside and outside them",
            "Over- or under-reads, depending on which fringe pair is measured"],
           ["Beam damage and contamination",
            "Walls thin, break or brighten under dose; amorphous carbon builds up if the cold trap is off",
            "The tube itself changes during the exposure, so the answer depends on when you look"],
           ["Amorphous support film",
            "Grainy \u201csalt-and-pepper\u201d background from the carbon film under the tube",
            "Buries thin tubes entirely, so they are missing rather than mismeasured"],
           ["Projection and tilt",
            "Bundles overlap; a tilted tube drifts out of the focal plane along its length",
            "Fragmented or absent measurements, and a focus gradient along one tube"]],
          [40, 66, 66]),
    Spacer(1, 3 * mm),
    callout("How these runs were done",
            "The simulator (temtwin, Cs = 1 mm) was run on evaluation specimens S1 and S3 with a 384 \u00d7 384 detector, "
            "and apparent diameters were read by the legacy detector on every acquired frame, with truth taken from the "
            "simulator's tube list. The damage and tilt series deliberately use 200 and 300 kV, which is <i>not</i> the "
            "agent's operating point (80 kV, Scherzer defocus): the aim was to make each artifact visible, not to "
            "reproduce a scoring run. Numbers below are therefore stress-test readings."),
    P("Defocus and Fresnel fringes", "h2"),
    P("Fringe spacing and contrast follow the objective defocus, so the fringe pair a detector locks onto is not "
      "necessarily the true wall pair. The characteristic Fresnel length is 0.23, 0.39 and 0.46 nm at \u221265, "
      "\u221242 and \u221228 nm defocus \u2014 under a nanometre, but comparable with the diameter of a single-walled "
      "tube, which is why the error is fractional for thin tubes and modest for thick ones."),
    table(["Defocus (nm)", "Legacy detector reads (nm)", "True outer diameter 5.69 nm"],
          [["\u221220 to \u2212140 (six values)", "3.1 \u2013 3.8 across all six frames",
            "Under-reads by about 2 nm \u2014 it is locked onto the inner fringe pair"],
           ["+42 (overfocus)", "17.04 (confidence 0.52)",
            "Contrast inverts into one broad dark band; roughly a 3\u00d7 over-read"]],
          [40, 56, 76]),
    Spacer(1, 2 * mm),
    P("This is the same effect measured directly in Section 15 and it is why the protocol fixes the measurement "
      "defocus at extended Scherzer and reads the outer band edge rather than the minimum. Overfocus is avoided "
      "entirely: the contrast reversal there is not a small bias, it is a different measurement."),
    P("Beam damage and contamination", "h2"),
    P("Above the carbon knock-on threshold the electron beam removes atoms: walls thin, break and eventually collapse. "
      "Separately, beam-induced contamination deposits amorphous carbon on whatever is illuminated, which thickens a "
      "tube's apparent wall; a liquid-nitrogen cold trap slows this roughly tenfold."),
    table(["Series on specimen S3 (~8 nm, three-walled)", "Dose", "Detector reads", "Noise \u03c3"],
          [["300 kV, 2 s frames, 48 s total", "601 \u2192 14,412 e/\u00c5\u00b2",
            "7.92 \u2192 8.05\u20138.08 nm (about +2%)", "56.5 \u2192 62.2"],
           ["80 kV control, trap on, 96 s total", "24 \u2192 577 e/\u00c5\u00b2",
            "8.0\u20138.1 nm, no trend", "10.4 \u2192 10.9"],
           ["80 kV, trap off, 124 s total", "24 \u2192 1,129 e/\u00c5\u00b2",
            "8.02\u20138.13 nm, no measurable shift", "10.9 \u2192 55.3"]],
          [66, 38, 44, 24]),
    Spacer(1, 2 * mm),
    P("At 300 kV the walls visibly degrade over the series while the reported diameter drifts upward by about 2% and "
      "the noise grows. At 80 kV, carbon knock-on is below the simulator's threshold, so that series is a clean control: "
      "the diameter does not move over 96 s. With the cold trap off the background changes markedly but the diameter did "
      "not shift measurably within the dose we could afford \u2014 a longer run would be needed to grow a measurable "
      "carbon skin. The practical lesson is the same in all three cases: a diameter carries a timestamp. Imaging early, "
      "keeping the dose low and staying at 80 kV is what the agent already does, for sample-efficiency reasons; the "
      "damage measurements say it is also the accurate choice."),
]
story += fig("artifact_damage_series.png",
             "Specimen S3, the same ~8 nm three-walled tube under exposure. Top: 300 kV, frames 1 to 24 (2\u201348 s "
             "cumulative) \u2014 the walls thin and the noise rises. Middle: the 80 kV control with the cold trap on, "
             "stable throughout. Bottom: 80 kV with the trap off, where contamination changes the background.",
             width_mm=168, wide=True)
story += [
    P("The amorphous support film", "h2"),
    P("The tube sits on a holey carbon film, and that film scatters electrons too. The result is a grainy background "
      "whose fluctuations can be as large as the contrast of a thin tube's wall."),
    table(["Frame", "Background noise", "Wall contrast-to-noise", "Detections"],
          [["Demo micrograph: single-walled", "26.6% of background", "3.75", "4"],
           ["Demo micrograph: few-walled", "38.7%", "2.59", "1"],
           ["Demo micrograph: multi-walled", "25.9%", "3.87", "6"],
           ["Simulated ~0.9 nm single-walled tube (80 kV, 4 s)", "8.3%", "2.61", "0"],
           ["Simulated 5.7 nm multi-walled tube (200 kV, 4 s)", "5.0%", "2.58", "1"]],
          [74, 34, 34, 30]),
    Spacer(1, 2 * mm),
    P("The decisive case is the last two rows: with comparable contrast-to-noise, the 0.9 nm tube produced no detection "
      "at all while the 5.7 nm tube was found. Thin tubes are not measured badly, they are missing \u2014 which is "
      "exactly the selection effect discussed in Sections 15 and 20, and the reason "
      f"{agg['active_posterior']['zero_tube_runs']} of {agg['active_posterior']['n_runs']} protocol runs returned no "
      "tube at all. The planned fix is to weight each detection by how likely that tube was to be seen, so that faint "
      "thin tubes are not silently dropped from the distribution."),
    P("Projection and tilt", "h2"),
    P("Tubes in a bundle overlap in projection, so walls from different tubes land in the same column of the image. "
      "Tilt is worse: part of the tube leaves the focal plane, so contrast changes along its own length."),
    table(["Stage tilt", "Legacy detector output on the same tube", "Detections"],
          [["0\u00b0", "3.44, 3.70, 3.80 nm \u2014 three consistent wall segments", "3"],
           ["2.9\u00b0", "4.78, 2.38, 4.54, 2.44, 2.04, 2.40 nm \u2014 fragmented", "6"],
           ["5.7\u00b0 and 11.5\u00b0", "nothing; the tube has faded into the background", "0"]],
          [30, 112, 30]),
    Spacer(1, 2 * mm),
]
story += fig("artifact_tilt_series.png",
             "The same specimen-S1 tube at 0\u00b0, 3\u00b0, 6\u00b0 and 11\u00b0 of stage tilt (200 kV, \u221280 nm "
             "defocus). By 6\u00b0 the tube has left the focal plane and is no longer measurable.",
             width_mm=168, wide=True)
story += [
    P("A few degrees is enough to turn one clean tube into six wrong numbers, and a few more degrees is enough to lose "
      "it entirely. The agent keeps the stage level and measures only straight, well-separated segments, so tilt is not "
      "exercised in the scoring runs; the risk this measurement identifies is that a real instrument is never perfectly "
      "level, and that partially visible tubes should be down-weighted rather than treated as complete measurements."),
    callout("What the agent already does about these four artifacts",
            "Defocus is fixed at extended Scherzer for every measurement frame and the outer band edge is read instead "
            "of the minimum (Sections 15 and 16). Exposure is kept short and the default voltage is 80 kV, below the "
            "knock-on threshold, so beam damage does not accumulate. Each detection carries a confidence and the "
            "suspended-over-hole check, which is how support-film noise is kept out of the distribution. Overlapping "
            "bundles are rejected by the straight-segment check. What is <i>not</i> yet handled is the selection effect "
            "the film creates \u2014 thin tubes that are never detected \u2014 and tilt, which the runs assume away.",
            bg=AMBER, border=RUST),
    callout("Limits of this artifact study",
            "One tube per condition and one frame per setting, with apparent diameters read by the legacy detector, so "
            "the absolute values in these tables are detector outputs rather than ground truth. The knock-on and "
            "contamination series use 200\u2013300 kV and the simulator's damage model, not the 80 kV operating point. "
            "Runtime limited the total dose that could be simulated, so the contamination result is a lower bound.",
            bg=AMBER, border=RUST),
    Spacer(1, 2 * mm),
]

# ============================ 18. RESULTS ============================
story += [
    P("18 &nbsp; Results", "h1"),
    P("This section reports the results a reader needs to judge the agent. Each comparison is given with its size, its "
      "uncertainty, and what it means. Section 19 explains how the uncertainties were calculated, and Section 20 discusses "
      "what the results do not show. All values are Wasserstein-1 distances in nanometres, so lower is better. Averages are "
      "over the 25 evaluation specimens, which were not used to build the prior."),
    P("The results at a glance", "h2"),
    table(["Result", "Mean W1 (nm)", "Uncertainty", "Instrument time", "Source"],
          [["Legacy prior (old recipe)", "1.701", "single run", "0 s", "old organiser benchmark"],
           ["Legacy active imaging", "1.499", "single run", "20.9 s", "old organiser benchmark"],
           ["Legacy fixed fields", "1.697", "single run", "36.8 s", "old organiser benchmark"],
           ["Mixture prior (reactor log only)", "0.437", "95% CI 0.28 to 0.60 (3 seeds)", "0 s", "temtwin, step 4"],
           ["Protocol, active blend (CDF) update", "0.527", "95% CI 0.39 to 0.67 (3 seeds)", "21.2 s", "temtwin, step 4"],
           ["Protocol, active Bayesian update", f"<b>{agg['active_posterior']['mean_w1_nm']:.3f}</b>",
            f"95% CI {agg['active_posterior']['ci95_nm'][0]:.2f} to {agg['active_posterior']['ci95_nm'][1]:.2f} (3 seeds)",
            "21.2 s", "temtwin, step 4"],
           ["Protocol, fixed high-magnification fields", "0.748", "95% CI 0.64 to 0.88 (3 seeds)", "36.8 s", "temtwin, step 4"]],
          [54, 22, 50, 22, 24]),
    Spacer(1, 3 * mm),
    P("For reference, the same 3-seed evaluation with the <b>legacy</b> detector gave prior 0.437, CDF blend 0.470, "
      "Bayesian update 0.417, and fixed 0.437 nm. The prior is identical because it uses no images; the protocol changes "
      "all three imaging rows. The ranges in the table are wide because the specimens differ enormously from one another: "
      "a few have errors above 1 nm while most are below 0.5 nm. The table therefore cannot separate strategies on its own. "
      "The paired comparisons in the next subsections compare the same specimen under two strategies, and they carry the "
      "conclusions."),
    P("Result 1: the recipe estimate is the largest improvement", "h2"),
    guide("How to read the per-specimen chart", [
        "Horizontal axis: the 25 evaluation specimens, S1 to S25.",
        "Vertical axis: final W1 in nanometres for that specimen. Lower is better.",
        "Blue: the new recipe estimate alone. Orange: the same specimen after imaging, single seed, blend update.",
        "Red dashed line: the old recipe mean, 1.70 nm. Light blue line: the new recipe mean, 0.44 nm.",
    ]),
]
story += fig("rec_01_prior_comparison.png",
             "Final W1 for each evaluation specimen: recipe estimate (blue), after imaging (orange), with the old and new "
             "recipe means as horizontal lines.", width_mm=150)
story += [
    P("Nearly every blue bar lies below the red line. The new recipe estimate is lower than the old one on 21 of the 25 "
      "specimens. The average falls from 1.70 nm to 0.44 nm, a reduction of 74%, at zero instrument time."),
    P("The error is not spread evenly. Six specimens (S1, S3, S5, S8, S9 and S15) have recipe-only errors between 0.84 and "
      "1.32 nm, and together they account for 58% of the total error. The other nineteen specimens are mostly below 0.3 nm. "
      "The recipe rule therefore works very well for most samples and fails on a few. Those few are where any further "
      "improvement must come from, and they are also where the imaging results below are most volatile."),
    P("Significance. This is the largest and most robust effect in the project. It does not depend on imaging statistics. It "
      "compares two starting estimates made without any microscope time, on the same specimens and with the same scoring. Its "
      "main caveat is the one in Section 20: the rule that makes the estimate good is probably built into the simulator, so the "
      "size of the gain on real reactor logs is unknown."),
    P("Result 2: blending measurements into the prior still makes the estimate worse", "h2"),
    P(f"The blend update (Method A) was run on three seeds with the protocol detector. Its average error is "
      f"{agg['active_cdf']['mean_w1_nm']:.3f} nm, compared with {agg['prior']['mean_w1_nm']:.3f} nm for the recipe alone. "
      f"The paired comparison makes this precise: the blend is worse by "
      f"{pa['cdf_minus_prior']['mean_delta_nm']:+.3f} nm, with a 95% range of "
      f"{pa['cdf_minus_prior']['ci95_nm'][0]:+.3f} to {pa['cdf_minus_prior']['ci95_nm'][1]:+.3f} nm. The range lies entirely "
      f"above zero, so the harm is statistically significant. The blend is worse on "
      f"{pa['cdf_minus_prior']['worse']} specimens, better on {pa['cdf_minus_prior']['better']}, and tied on "
      f"{pa['cdf_minus_prior']['tied']}. The legacy detector gave the same direction and a smaller harm (+0.033 nm)."),
    P("The mechanism is the same as before. A few measured tubes are enough to pull the curve away from the reactor-log shape, "
      "because the blend gives each a non-trivial weight relative to a prior worth only a few pseudo-tubes. With the protocol "
      "detector the widths of the matched tubes are much more accurate, but the blend still lets a small, unevenly sampled set "
      "of tubes move the whole distribution. The per-seed blend means are 0.475, 0.520 and 0.586 nm, all above the prior."),
    P("Significance. The practical lesson is that a rule which lets measurements move the answer freely can make the answer worse, "
      "even when each individual measurement is reasonable. Imaging does not automatically help."),
    P("Result 3: with the protocol detector, the Bayesian update beats the recipe", "h2"),
    P(f"Relative to the blend, the Bayesian update lowers the error by "
      f"{abs(pa['posterior_minus_cdf']['mean_delta_nm']):.3f} nm on average, with a 95% range of "
      f"{pa['posterior_minus_cdf']['ci95_nm'][0]:.3f} to {pa['posterior_minus_cdf']['ci95_nm'][1]:.3f} nm. It is better than "
      f"the blend on {pa['posterior_minus_cdf']['better']} of the 25 specimens and worse on "
      f"{pa['posterior_minus_cdf']['worse']}. This is the clearest difference between two imaging strategies."),
    P(f"Relative to the recipe alone, the picture changed with the protocol detector. The Bayesian update averages "
      f"{agg['active_posterior']['mean_w1_nm']:.3f} nm, which is "
      f"{abs(pa['posterior_minus_prior']['mean_delta_nm']):.3f} nm below the recipe's {agg['prior']['mean_w1_nm']:.3f} nm. "
      f"The 95% range for that difference is {pa['posterior_minus_prior']['ci95_nm'][0]:.3f} to "
      f"{pa['posterior_minus_prior']['ci95_nm'][1]:.3f} nm, which lies below zero, so the improvement is statistically "
      f"significant. It is better on {pa['posterior_minus_prior']['better']} specimens, worse on "
      f"{pa['posterior_minus_prior']['worse']}, and tied on {pa['posterior_minus_prior']['tied']}. It also holds on each "
      f"seed separately (0.370, 0.420 and 0.359 nm versus 0.437)."),
    P("This corrects the earlier legacy-detector result. With the old detector, the Bayesian update averaged 0.417 nm, only "
      "0.019 nm below the recipe, with a range (\u22120.074 to +0.025 nm) that included zero. The old detector read the inner "
      "walls of multiwall tubes and under-read outer diameters by about 1.4 nm; that systematic error limited what the posterior "
      "could learn. The protocol detector cuts outer MAE from 1.47 to 0.19 nm on identical validation frames, and the Bayesian "
      "update now extracts a small, consistent improvement over the reactor-log prior."),
    P("Significance. The Bayesian update is significantly better than both the recipe alone and the blend at this sample size. "
      "The gain is modest (about 12% of the prior's mean error), and two specimens tie while eight get worse, so it is not a "
      "guarantee on every sample. More specimens would be needed to estimate the true effect size precisely."),
    P("Result 4: the fixed baseline remains weak", "h2"),
    P(f"With the protocol detector the fixed policy now finds a mean of 2.51 tubes per run (1 of 75 runs found none), so it is no "
      f"longer literally an empty grid. But its samples are poor: its average error is {agg['fixed']['mean_w1_nm']:.3f} nm, "
      f"{pa['fixed_minus_prior']['mean_delta_nm']:+.3f} nm worse than the recipe alone (95% CI "
      f"{pa['fixed_minus_prior']['ci95_nm'][0]:+.3f} to {pa['fixed_minus_prior']['ci95_nm'][1]:+.3f}). The CDF blend applied to "
      f"those fixed-field detections is what drives the error up. Under the legacy detector the fixed policy almost never detected "
      f"a tube and its mean matched the prior at 0.437 nm."),
    P("The consequence is still that a fair comparison needs a fixed strategy that also surveys and targets. The fixed grid here "
      "is not that baseline, and the active policy's advantage over it should not be over-read."),
    P("Result 5: the time trade-off", "h2"),
    P("The archived organiser run gives the clearest picture of the time trade-off, and its figures are shown below. The active curve falls "
      "from 1.70 nm to about 1.50 nm over roughly 20 seconds, in steps, and each step is a detection that moved the estimate. The fixed "
      "curve stays at 1.70 nm throughout, because it found almost nothing. Averaged over all specimens, the active policy ends at 20.9 s and "
      "the fixed policy at 36.8 s."),
    guide("How to read the time-curve chart", [
        "Horizontal axis: instrument time in seconds. Vertical axis: mean W1 over all 25 specimens.",
        "Teal: the active policy. Orange: the fixed policy. Grey: the prior, which takes no time.",
        "The curves are carried forward. A specimen that finished early keeps its last value until the end, so every point averages all 25 specimens.",
    ]),
]
story += fig("01_wasserstein_vs_time.png",
             "Archived organiser run: mean W1 against instrument time, with each specimen's last value carried forward.",
             width_mm=125)
story += [
    guide("How to read the policy summary", [
        "Left panel: mean final W1 for each policy. Lower is better. Active 1.500 nm, fixed 1.698 nm, prior 1.701 nm.",
        "Right panel: mean instrument time. Active 20.86 s, fixed 36.80 s, prior 0 s.",
        "The fixed policy is not only less accurate. It also costs 76% more time, because it images empty film.",
    ]),
]
story += fig("03_policy_summary.png",
             "Archived organiser run: accuracy (left) and cost (right) for each policy.", width_mm=125)
story += [
    P("The per-specimen view shows where the gains come from. In the figure below, S15 falls from 5.74 nm (prior) to 3.75 nm "
      "(active), S24 from 5.42 to 3.93 nm, and S9 from 6.24 to 5.85 nm. Those three specimens supply about 69% of the total gain "
      "over the prior, a figure the review also reports. Most specimens change by very little, and a few carry the average."),
    guide("How to read the per-specimen organiser chart", [
        "Horizontal axis: specimen. Vertical axis: final W1 in nanometres.",
        "Three bars per specimen: active (teal), fixed (orange) and prior (grey). Where the bars are equal, imaging changed nothing.",
    ]),
]
story += fig("02_per_specimen_w1.png",
             "Archived organiser run: final W1 for each specimen under the active, fixed and prior policies.", width_mm=150)
story += [
    P("What the results say", "h2"),
    callout("Summary of Section 18",
            "The recipe estimate is the largest single improvement, and it costs no microscope time. With the literature protocol "
            "detector, the Bayesian update now lowers the mean error significantly from 0.437 to 0.383 nm (paired \u22120.054 nm, "
            "95% CI \u22120.111 to \u22120.012 nm), while the CDF blend (+0.090 nm) and fixed imaging (+0.312 nm) are significantly "
            "worse than the recipe alone. The gain over the recipe is small: about 12% of its mean error. Section 19 explains how "
            "confident each of these statements can be.", bg=GREEN, border=TEAL),
    Spacer(1, 3 * mm),
]

# ============================ 17. SIGNIFICANCE ============================
story += [
    P("19 &nbsp; Statistical significance: how sure are we?", "h1"),
    P("A result is significant when it is unlikely to have arisen by chance. Here chance has two sources: the agent's random "
      "choices, such as where to look and what image noise it sees, and the particular set of specimens chosen for the test. "
      "This section explains how each uncertainty was calculated, which differences survive it, and what the results can and "
      "cannot claim."),
    P("The basic idea: a confidence interval", "h2"),
    P("Suppose a method has some true average error that we cannot observe. Each experiment gives an estimate that is slightly "
      "off. A 95% confidence interval is a range built so that, if the experiment were repeated many times, about 95 out of 100 "
      "such ranges would contain the true value. For a difference between two methods, the interval gives the range of plausible "
      "differences. If the interval lies entirely above zero or entirely below zero, the difference is significant at the 5% level. "
      "If it contains zero, the data cannot tell the two methods apart."),
    guide("Three rules for reading intervals", [
        "Judge a comparison by the interval of the difference, not by the two individual intervals.",
        "Two overlapping intervals do not mean the methods are equal. This matters here, as the figure below shows.",
        "A significant difference can still be small. Significance says the difference is probably real, not that it is large.",
    ]),
    P("How the intervals were calculated", "h2"),
    P("The method is called the bootstrap. There are 25 specimens, and each is run under each strategy with three seeds. To "
      "estimate uncertainty, we draw 25 specimens at random with replacement, compute the average difference for that resample, "
      "and repeat this 5,000 times. The middle 95% of those 5,000 averages is the interval."),
    P("The unit of resampling is the specimen, not the individual run. The three seeds of one specimen are not independent: they "
      "share the same geometry and the same recipe. Treating each seed as an independent sample would make the intervals look "
      "narrower than they are. An earlier version of the paired comparison did exactly that, and it has been replaced here. For the "
      "protocol run's Bayesian-minus-blend comparison the run-level interval was \u22120.202 to \u22120.088 nm; the specimen-level "
      "interval is \u22120.218 to \u22120.077 nm. The conclusion, that the difference is significant, is unchanged, but the "
      "uncertainty is larger than the run-level calculation suggests."),
    P("Figure: means with intervals, and error over time", "h2"),
    guide("How to read the two-panel figure", [
        "Left panel: the average final error for each strategy across 25 specimens and three seeds. Each black bar is the 95% range for "
        "that strategy's average. The bars compare single strategies, not differences.",
        "Right panel: mean error against instrument time for the three strategies, using the best estimate reached at each time. Each "
        "point averages every run that reached that time.",
    ]),
]
story += fig("rec_06_multiseed.png",
             "Left: mean W1 per strategy with 95% intervals (three seeds). Right: mean W1 against instrument time for the same strategies.",
             width_mm=150, wide=True)
story += [
    P("Reading the left panel. The protocol run separates the strategies clearly: the Bayesian update is lowest (0.383 nm), below the "
      "prior (0.437 nm), while the CDF blend (0.527 nm) and fixed fields (0.748 nm) are higher. The individual intervals still overlap, "
      "because specimen-to-specimen variation is large and shared across strategies; the paired comparisons below remove that shared "
      "variation and are the right test."),
    P("Reading the right panel (protocol run). The CDF blend rises from 0.438 nm in the first five seconds to 0.492 nm in the last "
      "window, so imaging makes it worse as more measurements arrive. The Bayesian curve falls from 0.428 to 0.380 nm in the 10\u201315 s "
      "window, then rises to 0.444 nm in the last window. The fixed curve rises from 0.440 to 0.692 nm."),
    P("Two cautions apply to the right panel. First, each point averages a different set of runs. The number of records falls from 250 in "
      "the first window to 94 in the last, because runs stop at different times. The final point of each curve therefore rests on the runs "
      "that lasted longest and is not directly comparable with the first. Second, the rebound of the Bayesian curve in its last window cannot "
      "be separated from this composition effect with the data available. It should not be read as the method getting worse at the end."),
    P("The paired comparisons", "h2"),
    table(["Comparison", "Mean difference (nm)", "95% range (nm)", "Better", "Worse", "Tied", "Verdict"],
          [["Blend minus recipe", f"{pa['cdf_minus_prior']['mean_delta_nm']:+.3f}",
            f"{pa['cdf_minus_prior']['ci95_nm'][0]:+.3f} to {pa['cdf_minus_prior']['ci95_nm'][1]:+.3f}",
            str(pa['cdf_minus_prior']['better']), str(pa['cdf_minus_prior']['worse']),
            str(pa['cdf_minus_prior']['tied']), "Significantly worse"],
           ["Bayesian minus recipe", f"{pa['posterior_minus_prior']['mean_delta_nm']:+.3f}",
            f"{pa['posterior_minus_prior']['ci95_nm'][0]:+.3f} to {pa['posterior_minus_prior']['ci95_nm'][1]:+.3f}",
            str(pa['posterior_minus_prior']['better']), str(pa['posterior_minus_prior']['worse']),
            str(pa['posterior_minus_prior']['tied']), "Significantly better (small)"],
           ["Bayesian minus blend", f"{pa['posterior_minus_cdf']['mean_delta_nm']:+.3f}",
            f"{pa['posterior_minus_cdf']['ci95_nm'][0]:+.3f} to {pa['posterior_minus_cdf']['ci95_nm'][1]:+.3f}",
            str(pa['posterior_minus_cdf']['better']), str(pa['posterior_minus_cdf']['worse']),
            str(pa['posterior_minus_cdf']['tied']), "Significantly better"],
           ["Fixed minus recipe", f"{pa['fixed_minus_prior']['mean_delta_nm']:+.3f}",
            f"{pa['fixed_minus_prior']['ci95_nm'][0]:+.3f} to {pa['fixed_minus_prior']['ci95_nm'][1]:+.3f}",
            str(pa['fixed_minus_prior']['better']), str(pa['fixed_minus_prior']['worse']),
            str(pa['fixed_minus_prior']['tied']), "Significantly worse"]],
          [40, 24, 36, 18, 18, 14, 36]),
    Spacer(1, 3 * mm),
    P("A negative difference means the first method has the lower error. 'Better' and 'Worse' count specimens whose average over "
      "the three seeds is lower or higher under the first method; ties occur when the two methods give the same W1 on that specimen. "
      "The table is the core of the statistical argument. The protocol detector makes the Bayesian update significantly better than "
      "the recipe alone, but the effect is small (\u22120.054 nm), while the CDF blend and fixed fields are significantly worse. Under "
      "the legacy detector the Bayesian-minus-recipe difference was \u22120.019 nm with a range of \u22120.074 to +0.025 nm, so the "
      "protocol changed that verdict from 'not distinguishable' to 'small but significant'."),
    P("How large is the effect?", "h2"),
    P("Statistical significance says a difference is probably real. It says nothing about whether the difference matters. The Bayesian-"
      "minus-recipe gap of 0.054 nm is about 12% of the prior error (0.437 nm). The Bayesian-minus-blend gap of 0.144 nm is about 38% of "
      "the Bayesian error (0.383 nm), and the blend's harm of 0.090 nm is about 21% of the prior error. The specimens' tubes range from "
      "about 1 to 8 nm, so the gain over the prior is a small fraction of a typical tube's diameter. Whether that matters depends on the "
      "tolerance a factory needs, which the challenge does not state. For quality control against a fixed specification, a 0.05 nm average "
      "gap is usually small, but it is not negligible if the specification is tight."),
    P("What the sample can and cannot resolve", "h2"),
    P("The design has three seeds and 25 specimens. The seed-to-seed spread of the Bayesian average is about 0.06 nm (0.359 to 0.420 nm), "
      "which is similar in size to the Bayesian-minus-recipe gap. That is why three seeds were used rather than one: a single seed could rank "
      "the methods differently depending on which seed was chosen. The limit is the number of specimens. With 25 specimens, a true difference "
      "smaller than about 0.03 nm cannot be reliably detected, and the observed 0.054 nm gain is only about twice that threshold."),
    P("What the evaluation establishes, and what it does not", "h2"),
    callout("Established at this sample size",
            "(1) With the protocol detector, the Bayesian update beats the recipe alone by a small but statistically significant margin. "
            "(2) The Bayesian update is significantly better than the CDF blend. (3) The CDF blend makes the estimate significantly worse than "
            "the recipe alone. (4) The fixed grid is much worse than the recipe under the protocol detector.", bg=GREEN, border=TEAL),
    callout("Not established",
            "(1) That the gain transfers to real reactor logs or real TEM data. (2) That the detector alone, without the Scherzer optics "
            "change, produces the same end-to-end gain (step 4 bundles the two). (3) That the time saving holds against a strong fixed "
            "protocol that also surveys and targets. (4) That the width correction generalises to specimens it was not fitted on, or that "
            "step 4's internal held-out W1 matches a new organiser encrypted-set score.", bg=AMBER, border=RUST),
    Spacer(1, 3 * mm),
]

# ============================ 18. DISCUSSION ============================
story += [
    P("20 &nbsp; Discussion: principles, limitations and what they mean", "h1"),
    P("The results point to three principles, and they leave several limitations that cannot be avoided. This section states both, so "
      "that the reader can judge how far each conclusion travels beyond these experiments."),
    P("Three principles the results support", "h2"),
    P("Principle 1: a free estimate that encodes physics does most of the work. The recipe rule cut the average error from 1.70 nm to "
      "0.44 nm at no microscope cost. It improved 21 of the 25 specimens, and the largest gains came where the old method was worst (Result 1)."),
    P("Principle 2: let evidence change only what it can inform. The blend, which lets a measurement move any part of the curve, is "
      "significantly worse than the recipe under both detectors. The Bayesian update fixes the main population and updates only the spread "
      "and the second-population weight. It is significantly better than the blend, and with the protocol detector it is now also "
      "significantly better than the recipe alone \u2014 by a modest 0.054 nm (Results 2 and 3)."),
    P("Principle 3: measure a tool before trusting it. The legacy detector found about one tube in eight and under-read wide tubes by up to "
      "1.9 nm. Testing it against ground truth revealed that it was locking onto the inner walls of multiwall tubes. The literature "
      "protocol fixes that width bias (outer MAE 1.47 to 0.19 nm on identical frames) and turns the Bayesian update into a small but "
      "significant gain. Measurement accuracy of the instrument matters: fixing the detector changed the end-to-end conclusion."),
    P("Limitations, stated plainly", "h2"),
    B("<b>The recipe rule may be a feature of the simulator.</b> The simulated specimens follow the 0.85 catalyst rule closely. Real reactor "
      "logs are noisier and may not follow it, so the gain on real samples is likely to be smaller. No real logs were available to check."),
    B("<b>The prior was tuned on training specimens, but the direction was chosen with evaluation results in view.</b> The mixture constants were "
      "fitted on the 33 training specimens only. Its error there, about 0.52 nm, is close to its error on the evaluation specimens, about 0.44 nm, "
      "which suggests the evaluation set was not unusually easy. The review that prompted the change had, however, seen the evaluation results."),
    B("<b>Recall is still the bottleneck.</b> The protocol detector's segment recall is 21.9% (legacy 24.1%), and 18 of 75 active runs "
      "found no tube at all. The width bias is fixed for matched detections, but the agent still measures only about 3.7 tubes per run."),
    B("<b>Step 4 bundles the detector and the optics change.</b> The protocol run uses the new detector at Scherzer defocus; the stored legacy "
      "baseline used the old detector at its original defocus. Step 3 isolates the detector on identical frames, but the end-to-end W1 gain "
      "cannot be attributed to the detector alone."),
    B("<b>The Bayesian gain is small.</b> The protocol gives a paired improvement of 0.054 nm (about 12% of the prior error) over 25 specimens "
      "and three seeds, with 8 specimens worse and 2 tied. It is statistically significant but modest, and it rests on an internal held-out W1 "
      "rather than a new organiser encrypted-set score."),
    B("<b>Length is not yet estimated.</b> Traced pieces are 9 to 47 times shorter than the true tube lengths on the four specimens checked (Section 14)."),
    B("<b>The fixed baseline is weak</b> (Result 4), so the gain over fixed imaging is a limited claim."),
    B("<b>The empty-survey cap was never tested</b> in a benchmark run (Section 13)."),
    B("<b>Only a simulator was used.</b> Real instruments add drift, contamination and beam damage that are not modelled, and the simulated camera "
      "noise may differ from a real one."),
    B("<b>Validation recall is approximate.</b> Matching uses geometry and diameter, and a tube is counted once for each frame that shows it (Section 15)."),
    P("What would change these conclusions", "h2"),
    P("The conclusions would change if real reactor logs showed the recipe rule weakening, which would shrink the prior's advantage. They would also "
      "change if a strong fixed survey protocol matched the agent's time per unit of gain, or if a detector-only run at fixed legacy defocus did not "
      "reproduce the protocol gain. The width correction was fitted for the legacy detector; its interaction with the protocol detector should be "
      "rechecked. Each of these is a specific prediction that can be checked, and the next steps in Section 21 are designed to check them."),
    Spacer(1, 3 * mm),
]

# ============================ 19. FUTURE WORK ============================
story += [
    P("21 &nbsp; Future work", "h1"),
    P("The results point clearly at where effort would pay off next, roughly in priority order:"),
    B("<b>A better tube-finder.</b> Raising segment recall above the protocol's 22% (and reducing the 24% of active runs "
      "that find no tube) would unlock far more measurements per frame and is the single highest-leverage improvement."),
    B("<b>Learn the detector and calibration from labelled simulator frames.</b> The simulator can "
      "generate images with known answers, which is ideal training data for a stronger, less "
      "biased detector."),
    B("<b>Richer length estimation.</b> Tracing overlapping and curved tubes, and modelling "
      "censoring properly, would make length estimates as trustworthy as diameters."),
    B("<b>Smarter targeting.</b> Use the current estimate to decide not just where to look but "
      "which tubes would most reduce the remaining uncertainty \u2014 full active learning."),
    B("<b>Validate on real data.</b> The ultimate test is a real TEM or an encrypted specimen set, "
      "where the recipe rule is noisier and the detector faces real-world artefacts."),
    Spacer(1, 7 * mm),
]

# ============================ 19.5 FAQ ============================
faqs = [
    ("Is this a neural network or \u2018AI\u2019 in the usual sense?",
     "No deep neural network is used. The agent is a decision-making system that combines a small, "
     "interpretable statistical model (the recipe-based prior and its Bayesian update) with "
     "classical image analysis (the wall-fringe detector). This makes every step explainable \u2014 you "
     "can see exactly why it predicts what it does \u2014 which is valuable in a scientific setting."),
    ("Why does a better starting guess matter so much? Isn't the microscope the point?",
     "The microscope is expensive, so every image you can avoid is valuable. If a free, recipe-based "
     "estimate is already very accurate, you only need images to fine-tune it. Our results show "
     "exactly this: the free estimate does most of the work, and with the literature protocol detector "
     "the Bayesian update adds a small but significant improvement. Spending less time for a better "
     "answer is precisely the challenge's goal."),
    ("If the agent never sees the true geometry, how can we say it is accurate?",
     "The simulator knows the truth and uses it only to <i>score</i> the agent after the fact, and "
     "to calibrate tools during development on the training specimens. The agent itself only ever "
     "sees images and the reactor recipe \u2014 the same information a real operator would have."),
    ("Why measure the detector's recall instead of just trusting it?",
     "Because trusting an unverified tool hides problems. Measuring recall and width against simulator "
     "truth revealed that the legacy detector found only about one tube in eight and under-read wide "
     "tubes because it locked onto inner walls. That diagnosis led to the literature protocol, which "
     "cuts outer MAE from 1.47 to 0.19 nm while still finding about one tube in five by segment recall."),
    ("Why repeat the experiment over several seeds?",
     "Randomness (where the agent looks, image noise) means one run can be lucky or unlucky. "
     "Repeating over seeds and reporting a confidence interval tells us whether a measured "
     "difference is real or just noise \u2014 which is how we could say the Bayesian update beats the "
     "simpler blend, and now also beats the recipe by a small but significant margin with the "
     "protocol detector."),
    ("Would this work on a real microscope?",
     "The method is designed to transfer, and Section 17 measures four of the effects that would get in the "
     "way \u2014 defocus fringes, beam damage, support-film noise and tilt \u2014 inside the simulator. Real "
     "instruments add more (drift, noisier recipe logs) and would reduce performance somewhat. Validating on real "
     "data or an encrypted test set is the natural next step."),
]
story += [P("22 &nbsp; Frequently asked questions", "h1")]
for q, a in faqs:
    story += [P(f"<b>Q. {q}</b>", "body"), P(f"A. {a}", "body")]

# ============================ 20. GLOSSARY ============================
glossary = [
    ("Carbon nanotube (CNT)", "A sheet of carbon rolled into a hollow cylinder, a few nm across; "
     "can be single-, double- or multi-walled."),
    ("Nanometre (nm)", "One-billionth of a metre; ~40,000 times thinner than a hair for a 2 nm tube."),
    ("Diameter distribution", "The spread of tube diameters across a sample, represented by its quantiles."),
    ("TEM", "Transmission electron microscope: images a thin sample with an electron beam to resolve atoms."),
    ("Paired wall fringe", "The two parallel dark lines of a hollow tube's walls; their spacing is the diameter."),
    ("Magnification", "Zoom level; low = wide view for finding tubes, high = fine detail for measuring."),
    ("Defocus", "How far from perfect focus the microscope is set; affects how clearly walls appear."),
    ("Prior", "A best estimate made before seeing new data \u2014 here, from the reactor recipe."),
    ("Posterior / Bayesian update", "An estimate updated by combining the prior with new measurements."),
    ("Active sensing / learning", "Choosing each next measurement to gather the most useful information."),
    ("Calibration", "Correcting a known, measured systematic error in an instrument or tool."),
    ("Recall", "The fraction of real tubes the detector actually finds."),
    ("Confidence score", "How sure the detector is that a detection is a real tube (0 to 1)."),
    ("Censored measurement", "A value known only to be 'at least X' (e.g. a tube running off the frame)."),
    ("Wasserstein-1 (W1)", "The 'earth-mover's' distance between two distributions, in nm; lower is better."),
    ("Instrument time", "Simulated microscope seconds (stage moves + exposures); the scarce scored resource."),
    ("Seed", "The starting number for a computer's random choices; changing it gives an independent repeat."),
    ("Confidence interval", "A range very likely to contain the true average; shows whether a result is real."),
    ("Digital twin / simulator", "A faithful software copy of a physical system (here, the TEM)."),
    ("Training / evaluation split", "Tune on one set of specimens, judge on a separate unseen set."),
]
story += [P("23 &nbsp; Glossary", "h1")]
for term, desc in glossary:
    story.append(Paragraph(f"<b>{term}.</b> {desc}", S["bullet"]))
story += [
    Spacer(1, 6 * mm),
    callout("One-sentence summary",
            "An autonomous agent measures carbon-nanotube diameters by first making a strong, free "
            "recipe-based estimate and then refining it with carefully-used microscope images \u2014 "
            "cutting the error by about three-quarters versus the previous approach, verified live "
            "on the organiser's simulator.", bg=AMBER, border=RUST),
]

# ============================ APPENDIX A: PER-SPECIMEN ============================
_ms_csv = DATA / "multiseed_per_specimen.csv"
_ms_rows = []
if _ms_csv.exists():
    _raw = list(csv.DictReader(_ms_csv.open()))
    _by = {}
    for _r in _raw:
        if _r["config"] in ("prior", "active_posterior"):
            _by.setdefault(_r["specimen"], {}).setdefault(_r["config"], []).append(float(_r["w1_nm"]))
    for _spec in sorted(_by, key=lambda s: int(s[1:])):
        if "prior" in _by[_spec] and "active_posterior" in _by[_spec]:
            _p = sum(_by[_spec]["prior"]) / len(_by[_spec]["prior"])
            _a = sum(_by[_spec]["active_posterior"]) / len(_by[_spec]["active_posterior"])
            _ms_rows.append({"specimen": _spec, "prior": _p, "active": _a, "gain": _a - _p})
if _ms_rows:
    story += [
        Spacer(1, 7 * mm),
        P("Appendix A &nbsp; Per-specimen results (protocol detector, 3 seeds)", "h1"),
        P("Final Wasserstein-1 distance (nm) for each of the 25 evaluation specimens, averaged over "
          "the three seeds with the literature protocol detector: the recipe-based estimate alone "
          "(prior) and after active imaging with the Bayesian update, with the gain from imaging. "
          "A negative gain means imaging helped; a positive gain means it hurt. Lower W1 is better "
          "throughout."),
    ]
    half = (len(_ms_rows) + 1) // 2
    left, right = _ms_rows[:half], _ms_rows[half:]

    def _mk(rows):
        return [[r["specimen"], f"{r['prior']:.3f}", f"{r['active']:.3f}", f"{r['gain']:+.3f}"]
                for r in rows]

    hdr = ["Specimen", "Prior", "Active", "Change"]
    t_left = table(hdr, _mk(left), [22, 20, 20, 20])
    t_right = table(hdr, _mk(right), [22, 20, 20, 20])
    side = Table([[t_left, t_right]], colWidths=[86 * mm, 86 * mm])
    side.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                              ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (0, 0), 6)]))
    story += [side, Spacer(1, 4 * mm),
              P(f"Mean over all 25 specimens: prior {agg['prior']['mean_w1_nm']:.3f} nm, "
                f"active Bayesian {agg['active_posterior']['mean_w1_nm']:.3f} nm (protocol detector, "
                f"3 seeds). The paired intervals are in Section 19.", "small")]

# ============================ build ============================
doc = ReportDoc(str(PDF), pagesize=A4,
                leftMargin=15 * mm, rightMargin=15 * mm,
                topMargin=13 * mm, bottomMargin=15 * mm,
                title="CNT 3.6 - Full Report",
                author="Autonomous TEM CNT project")
doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", PDF, f"({PDF.stat().st_size/1024:.0f} KiB)")
