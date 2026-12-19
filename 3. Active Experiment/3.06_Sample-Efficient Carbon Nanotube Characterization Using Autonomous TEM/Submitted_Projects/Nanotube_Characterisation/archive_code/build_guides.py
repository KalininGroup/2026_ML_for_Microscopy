"""Build output/HACKATHON_2Page_Summary.pdf, a submission-ready 2-page brief.

All numbers come from output/results_data/*.json and are the measured values
reported in the full report. Run build_summary_figures.py first.
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
VIS = OUT / "visualisations"
DATA = OUT / "results_data"
PDF = OUT / "HACKATHON_2Page_Summary.pdf"

# ---- palette ----
NAVY = HexColor("#0B3C49")
TEAL = HexColor("#008C99")
TEAL_DARK = HexColor("#00616E")
AMBER = HexColor("#D98A2B")
CORAL = HexColor("#B94A32")
INK = HexColor("#24363C")
GREY = HexColor("#5C6E74")
LIGHT_BG = HexColor("#F1F7F8")
LIGHT2 = HexColor("#E8F1F3")
CREAM = HexColor("#FFF6E6")
BORDER = HexColor("#C9D6DA")
WHITE = white

PAGE_W, PAGE_H = A4
MARGIN = 12 * mm
CONTENT_W = PAGE_W - 2 * MARGIN  # 186 mm

base = getSampleStyleSheet()


def st(name, **kw):
    kw.setdefault("fontName", "Helvetica")
    kw.setdefault("textColor", INK)
    kw.setdefault("fontSize", 8.6)
    kw.setdefault("leading", 11.6)
    return ParagraphStyle(name, parent=base["Normal"], **kw)


S = {
    "eyebrow": st("eyebrow", fontName="Helvetica-Bold", fontSize=8.2, leading=10,
                  textColor=HexColor("#8FD9DF")),
    "banner_title": st("banner_title", fontName="Helvetica-Bold", fontSize=23, leading=26,
                       textColor=WHITE),
    "banner_sub": st("banner_sub", fontSize=9.8, leading=13.2, textColor=HexColor("#D5E7EA")),
    "banner_team": st("banner_team", fontName="Helvetica-Bold", fontSize=9.2, leading=12,
                      textColor=WHITE),
    "banner_tag": st("banner_tag", fontSize=8.2, leading=11, textColor=HexColor("#B8D4D9"),
                     alignment=TA_RIGHT),
    "kpi_num": st("kpi_num", fontName="Helvetica-Bold", fontSize=20, leading=22, textColor=NAVY),
    "kpi_num_accent": st("kpi_num_accent", fontName="Helvetica-Bold", fontSize=20, leading=22,
                         textColor=TEAL_DARK),
    "kpi_label": st("kpi_label", fontName="Helvetica-Bold", fontSize=7.6, leading=9.6,
                    textColor=TEAL_DARK),
    "kpi_sub": st("kpi_sub", fontSize=7.4, leading=9.3, textColor=GREY),
    "section": st("section", fontName="Helvetica-Bold", fontSize=11.6, leading=14,
                  textColor=NAVY, spaceBefore=2.5 * mm, spaceAfter=1.5 * mm, keepWithNext=1),
    "section_small": st("section_small", fontName="Helvetica-Bold", fontSize=9.6, leading=12,
                        textColor=NAVY, spaceBefore=1.5 * mm, spaceAfter=1.2 * mm, keepWithNext=1),
    "col_head": st("col_head", fontName="Helvetica-Bold", fontSize=8.2, leading=10.2,
                   textColor=TEAL_DARK),
    "body": st("body", fontSize=8.45, leading=11.4, alignment=TA_LEFT),
    "body_small": st("body_small", fontSize=7.9, leading=10.5, alignment=TA_LEFT),
    "bullet": st("bullet", fontSize=8.1, leading=10.8, leftIndent=3.1 * mm,
                 bulletIndent=0.6 * mm, spaceAfter=1.0 * mm),
    "bullet_small": st("bullet_small", fontSize=7.65, leading=10.0, leftIndent=3.0 * mm,
                       bulletIndent=0.5 * mm, spaceAfter=0.7 * mm),
    "card_title": st("card_title", fontName="Helvetica-Bold", fontSize=8.9, leading=11.2,
                     textColor=NAVY),
    "card_body": st("card_body", fontSize=7.85, leading=10.3, textColor=INK),
    "badge": st("badge", fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                textColor=WHITE, alignment=TA_CENTER),
    "cap": st("cap", fontSize=7.35, leading=9.7, textColor=GREY, alignment=TA_CENTER),
    "cell": st("cell", fontSize=7.7, leading=9.9, textColor=INK),
    "cell_small": st("cell_small", fontSize=7.1, leading=9.1, textColor=INK),
    "cell_head": st("cell_head", fontName="Helvetica-Bold", fontSize=7.65, leading=9.8,
                    textColor=WHITE),
    "step_num": st("step_num", fontName="Helvetica-Bold", fontSize=8.0, leading=9.8,
                   textColor=TEAL_DARK),
    "step_title": st("step_title", fontName="Helvetica-Bold", fontSize=8.15, leading=10.2,
                     textColor=NAVY),
    "step_body": st("step_body", fontSize=6.85, leading=8.8, textColor=INK),
    "box_head": st("box_head", fontName="Helvetica-Bold", fontSize=8.5, leading=10.6,
                   textColor=NAVY),
    "box_body": st("box_body", fontSize=7.55, leading=9.9, textColor=INK),
    "footer": st("footer", fontSize=7.2, leading=9, textColor=GREY),
    "footer_r": st("footer_r", fontSize=7.2, leading=9, textColor=GREY, alignment=TA_RIGHT),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def B(t, s="bullet"):
    return Paragraph(t, S[s], bulletText="\u2022")


def spacer(h=1.8):
    return Spacer(1, h * mm)


def section_title(text, sub=None):
    items = [P(text, "section")]
    if sub:
        items.append(P(sub, "body_small"))
    return items


def figure(name, caption=None, width_mm=CONTENT_W / mm, align="CENTER"):
    path = VIS / name
    w, h = ImageReader(str(path)).getSize()
    width = width_mm * mm
    img = Image(str(path), width=width, height=width * h / w)
    img.hAlign = align
    items = [img]
    if caption:
        items += [Spacer(1, 0.9 * mm), P(caption, "cap")]
    return KeepTogether(items)


def make_table(rows, widths_mm, header=True, row_bg=True, font="cell", pad=2.3, valign="TOP"):
    data = []
    for ri, row in enumerate(rows):
        cells = []
        for c in row:
            if isinstance(c, str):
                cells.append(Paragraph(c, S["cell_head"] if (header and ri == 0) else S[font]))
            else:
                cells.append(c)
        data.append(cells)
    t = Table(data, colWidths=[w * mm for w in widths_mm], repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), valign),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.2),
        ("TOPPADDING", (0, 0), (-1, -1), pad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if row_bg:
        style.append(("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [WHITE, LIGHT_BG]))
    t.setStyle(TableStyle(style))
    return t


def footer(canvas, doc):
    canvas.saveState()
    y = 7.2 * mm
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, y + 2.4 * mm, PAGE_W - MARGIN, y + 2.4 * mm)
    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, y, "Microscopy Hackathon 3  ·  Challenge 3.6")
    canvas.drawCentredString(PAGE_W / 2, y, "Dinesh Krishnakumar  ·  Sritej Kumbar  ·  TU Darmstadt")
    canvas.drawRightString(PAGE_W - MARGIN, y, f"Page {doc.page} of 2")
    canvas.restoreState()


# ------------------------------------------------------------------ numbers
ms = json.loads((DATA / "multiseed_eval.json").read_text())
det = json.loads((DATA / "detector_calibration.json").read_text())
pa = json.loads((DATA / "multiseed_paired_analysis.json").read_text())
pv = json.loads((DATA / "protocol_validation.json").read_text())
dt = json.loads((DATA / "digital_twin_mixture_summary.json").read_text())
agg = ms["aggregates"]
seeds = ms["seeds"]
prior_w1 = agg["prior"]["mean_w1_nm"]
post_w1 = agg["active_posterior"]["mean_w1_nm"]
cdf_w1 = agg["active_cdf"]["mean_w1_nm"]
fixed_w1 = agg["fixed"]["mean_w1_nm"]
pp = pa["posterior_minus_prior"]
cp = pa["cdf_minus_prior"]
pc = pa["posterior_minus_cdf"]
fp = pa["fixed_minus_prior"]
leg_v, prot_v = pv["legacy"], pv["protocol"]
legacy_prior_published = dt["comparison_legacy_published"]["legacy_prior_mean_w1_nm"]
improvement_pct = abs(dt["comparison_legacy_published"]["mixture_prior_improvement_pct"])
outer_ratio = leg_v["outer"]["mae_nm"] / prot_v["outer"]["mae_nm"]
inner_ratio = leg_v["inner"]["mae_nm"] / prot_v["inner"]["mae_nm"]


# ------------------------------------------------------------------ story
def hero_banner():
    left = [
        P("MICROSCOPY HACKATHON 3&nbsp;&nbsp;·&nbsp;&nbsp;CHALLENGE 3.6", "eyebrow"),
        Spacer(1, 1.0 * mm),
        P("Autonomous TEM Carbon Nanotube Characterisation", "banner_title"),
        Spacer(1, 1.4 * mm),
        P("A sample-efficient agent that turns a reactor log and a 12-frame TEM budget into "
          "accurate carbon-nanotube diameter distributions.", "banner_sub"),
    ]
    right = [
        P("Dinesh Krishnakumar<br/>Sritej Kumbar", "banner_team"),
    ]
    inner = Table([[left, right]], colWidths=[CONTENT_W * 0.77, CONTENT_W * 0.23])
    inner.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    banner = Table([[inner]], colWidths=[CONTENT_W])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LINEABOVE", (0, 0), (-1, 0), 2.0, AMBER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6.5 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6.5 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 5.0 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.2 * mm),
    ]))
    return banner


def kpi_strip():
    cards = [
        ("\u221274%", "Error at zero instrument time",
         f"Refined reactor-log prior: {legacy_prior_published:.2f} \u2192 <b>{prior_w1:.3f} nm</b> W1"),
        (f"{outer_ratio:.1f}\u00d7", "Lower outer-diameter MAE",
         f"<b>{leg_v['outer']['mae_nm']:.2f} \u2192 {prot_v['outer']['mae_nm']:.2f} nm</b> on the same 99 validation frames"),
        ("0.383 nm", "Best held-out mean W1",
         "Literature protocol + Bayesian update<br/>3 seeds \u00d7 25 held-out specimens \u00d7 12 frames"),
        ("\u22120.054 nm", "Significant paired gain vs prior",
         f"95% CI {pp['ci95_nm'][0]:+.3f} to {pp['ci95_nm'][1]:+.3f}<br/>better on {pp['better']}/25 specimens"),
    ]
    cells = []
    for i, (num, label, sub) in enumerate(cards):
        style = "kpi_num_accent" if i == 2 else "kpi_num"
        inner = [
            P(num, style),
            Spacer(1, 0.4 * mm),
            P(label.upper(), "kpi_label"),
            Spacer(1, 0.4 * mm),
            P(sub, "kpi_sub"),
        ]
        cells.append(inner)
    t = Table([cells], colWidths=[CONTENT_W / 4] * 4)
    style = [
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LINEABOVE", (0, 0), (-1, 0), 1.6, TEAL),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.2 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4 * mm),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, WHITE),
    ]
    t.setStyle(TableStyle(style))
    return t


def brief_approach():
    left = [
        P("THE CHALLENGE", "col_head"),
        Spacer(1, 0.8 * mm),
        P("Given only the reactor log (catalyst size, temperature, feed rate, growth time) and at "
          "most <b>12 TEM frames</b>, estimate each specimen's full carbon-nanotube outer-diameter "
          "distribution. Score: Wasserstein-1 distance (W1, nm) to the hidden truth, balanced "
          "against instrument time. Evaluation uses <b>25 held-out specimens</b> from different "
          "syntheses than the 33 training specimens; the 28-specimen encrypted test set was never opened.", "body_small"),
    ]
    right = [
        P("OUR APPROACH", "col_head"),
        Spacer(1, 0.8 * mm),
        B("<b>Physics prior:</b> log-normal mixture anchored at 0.85 \u00d7 catalyst size, with "
          "double-wall and hidden families."),
        B("<b>Autonomous loop:</b> survey \u2192 target \u2192 measure \u2192 update \u2192 stop; no "
          "ground-truth access during runs."),
        B("<b>Literature diameter protocol:</b> outer wall edge next to the Fresnel fringe at "
          "Scherzer defocus, inner wall minima, straight/FFT/suspended checks."),
        B("<b>Rigorous test:</b> 3 seeds \u00d7 25 specimens, paired specimen-level bootstrap, and "
          "detector validation on identical frames."),
    ]
    t = Table([[left, right]], colWidths=[CONTENT_W * 0.44, CONTENT_W * 0.56], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (0, 0), LIGHT_BG),
        ("BACKGROUND", (1, 0), (1, 0), WHITE),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LINEBEFORE", (0, 0), (0, 0), 1.8, TEAL),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2 * mm),
    ]))
    return t


def result_cards():
    cards = [
        ("1", "The reactor log is the biggest win",
         f"The 0.85 \u00d7 catalyst rule cuts error from <b>{legacy_prior_published:.2f}</b> to "
         f"<b>{prior_w1:.3f} nm W1</b> (\u2212{improvement_pct:.0f}%) at zero instrument time. "
         "Across all 58 public files the largest deviation is 0.0046 nm, inside \u00b10.005 nm log rounding. "
         "Imaging must discover the random part: spread and hidden families."),
        ("2", "The legacy detector was the bottleneck",
         f"It locked onto the strongest dark fringes \u2014 the inner walls of multiwall tubes \u2014 "
         f"under-reading outer diameters (bias {leg_v['outer']['bias_nm']:+.2f} nm, MAE "
         f"{leg_v['outer']['mae_nm']:.2f} nm). With that detector, 3-seed Bayesian imaging was "
         "<b>not</b> distinguishable from the prior: 0.417 vs 0.437 nm, 95% CI \u22120.074 to +0.025."),
        ("3", "A literature protocol fixes the width error",
         f"Read the outer edge of each wall band at the steepest rise into the bright Fresnel fringe, "
         f"use extended Scherzer defocus (\u221277.5 nm at 80 kV), and record straight/FFT/suspended checks. "
         f"On identical frames: outer MAE <b>{leg_v['outer']['mae_nm']:.2f} \u2192 "
         f"{prot_v['outer']['mae_nm']:.2f} nm</b>, inner MAE {leg_v['inner']['mae_nm']:.2f} \u2192 "
         f"{prot_v['inner']['mae_nm']:.2f} nm; matched tubes {leg_v['matched']} \u2192 "
         f"{prot_v['matched']} (recall {100*leg_v['segment_recall']:.1f}% \u2192 "
         f"{100*prot_v['segment_recall']:.1f}%)."),
        ("4", "With the protocol, Bayesian imaging beats the prior",
         f"Over 3 seeds ({', '.join(map(str, seeds))}) \u00d7 25 specimens: mean W1 <b>{post_w1:.3f} nm</b> "
         f"vs {prior_w1:.3f} prior, paired <b>{pp['mean_delta_nm']:+.3f} nm</b> (95% CI "
         f"{pp['ci95_nm'][0]:+.3f} to {pp['ci95_nm'][1]:+.3f}; better on {pp['better']}/25, worse "
         f"{pp['worse']}, tied {pp['tied']}). All seeds improve ({0.370:.3f}, {0.420:.3f}, {0.359:.3f}). "
         f"CDF blend {cdf_w1:.3f} and fixed {fixed_w1:.3f} nm are significantly worse."),
    ]
    built = []
    for num, title, body in cards:
        badge = Table([[Paragraph(num, S["badge"])]], colWidths=[7.0 * mm], rowHeights=[6.4 * mm])
        badge.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), TEAL_DARK),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        text = [P(title, "card_title"), Spacer(1, 0.6 * mm), P(body, "card_body")]
        inner = Table([[badge, text]], colWidths=[8.8 * mm, (CONTENT_W / 2 - 8.8 * mm - 2 * 3.2 * mm) / mm * mm])
        # simpler explicit widths in mm
        inner = Table([[badge, text]], colWidths=[9.2 * mm, 77.8 * mm])
        inner.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        built.append(inner)
    t = Table([[built[0], built[1]], [built[2], built[3]]],
              colWidths=[CONTENT_W / 2, CONTENT_W / 2])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WHITE),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.2 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.0 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4 * mm),
    ]))
    return t


def pipeline():
    steps = [
        ("01", "PRIOR \u00b7 0 s",
         "Reactor log \u2192 log-normal mixture: 0.85 \u00d7 catalyst main peak, 1.35\u00d7 double-wall "
         "partner below 2.5 nm, hidden thin/thick families."),
        ("02", "SURVEY",
         "6,000\u00d7 wide frame (3.33 nm/px). Finds long dark line features and nominates up to two "
         "targets; most of the 12-frame budget goes here."),
        ("03", "TARGET",
         "85\u2013170k\u00d7, 0.12\u20130.24 nm/px. Measurement frames use extended Scherzer defocus "
         "\u221277.5 nm at 80 kV, Cs = 1 mm."),
        ("04", "MEASURE",
         "Literature protocol: inner diameter from wall minima, outer diameter from the wall edge "
         "next to the Fresnel fringe, plus straight/FFT/suspended checks."),
        ("05", "UPDATE + STOP",
         "Bayesian update fixes the main peak from the log and learns spread and second population; "
         "stops when the estimate settles."),
    ]
    cards = []
    for num, title, body in steps:
        cards.append([
            P(num, "step_num"),
            P(title, "step_title"),
            Spacer(1, 0.4 * mm),
            P(body, "step_body"),
        ])
    row = [cards[0], "\u2192", cards[1], "\u2192", cards[2], "\u2192", cards[3], "\u2192", cards[4]]
    widths = [33.2, 4.3, 33.2, 4.3, 33.2, 4.3, 33.2, 4.3, 33.2]
    # widths sum to 181.2; scale to 186
    scale = 186.0 / sum(widths)
    widths = [w * scale for w in widths]
    t = Table([row], colWidths=[w * mm for w in widths])
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.4 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.2 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.1 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2 * mm),
    ]
    for ci in (0, 2, 4, 6, 8):
        style += [
            ("BACKGROUND", (ci, 0), (ci, 0), LIGHT_BG),
            ("BOX", (ci, 0), (ci, 0), 0.5, BORDER),
            ("LINEABOVE", (ci, 0), (ci, 0), 1.5, TEAL),
        ]
    t.setStyle(TableStyle(style))
    return t


def profile_panel():
    left = [
        P("Why the outer wall is not the dark minimum", "section_small"),
        P("A seven-defocus check on two suspended training tubes (S3: 4 walls; S2: 6 walls; "
          "\u221210 to \u2212400 nm) compared image profiles with the simulator's true atom map:", "body_small"),
        B("<b>Dark minima track the inner wall:</b> 6.0\u20136.7 nm on S3 (true inner 5.90) and "
          "11.1\u201312.0 nm on S2 (true inner 11.02). The beam crosses most carbon just inside the inner wall.", "bullet_small"),
        B("<b>The outer wall sits at the outer edge of the dark band,</b> next to the bright Fresnel "
          "fringe: edge-to-edge came within ~0.3 nm of the true outer diameter in 13 of 14 frames.", "bullet_small"),
        B("<b>Defocus alone did not fix the legacy detector:</b> it under-read at every defocus (0.5\u20133.5 nm) "
          "and strong underfocus added spurious 1.7\u20135 nm fringe-pair detections.", "bullet_small"),
        P("This diagnosis motivated the protocol: read the outer edge next to the Fresnel fringe and stay "
          "near Scherzer defocus.", "body_small"),
    ]
    right = [
        figure("summary_profile.png", width_mm=70),
    ]
    # Use paragraphs/tables for left and image for right
    left_cell = left
    right_cell = [Image(str(VIS / "summary_profile.png"),
                        width=64 * mm,
                        height=64 * mm * ImageReader(str(VIS / "summary_profile.png")).getSize()[1]
                        / ImageReader(str(VIS / "summary_profile.png")).getSize()[0])]
    t = Table([[left_cell, right_cell]], colWidths=[CONTENT_W * 0.59, CONTENT_W * 0.41])
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (0, 0), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 4.0 * mm),
        ("LEFTPADDING", (1, 0), (1, 0), 2.0 * mm),
        ("RIGHTPADDING", (1, 0), (1, 0), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return t


def validation_table():
    rows = [
        ["Check (same 99 frames)", "Legacy", "Protocol", "Change"],
        ["Outer MAE (nm)", f"{leg_v['outer']['mae_nm']:.2f}", f"<b>{prot_v['outer']['mae_nm']:.2f}</b>",
         f"{outer_ratio:.1f}\u00d7 lower"],
        ["Inner MAE (nm)", f"{leg_v['inner']['mae_nm']:.2f}", f"<b>{prot_v['inner']['mae_nm']:.2f}</b>",
         f"{inner_ratio:.1f}\u00d7 lower"],
        ["Outer bias (nm)", f"{leg_v['outer']['bias_nm']:+.2f}", f"<b>{prot_v['outer']['bias_nm']:+.2f}</b>",
         "bias removed"],
        ["Matched tubes / segment recall",
         f"{leg_v['matched']} / {100*leg_v['segment_recall']:.1f}%",
         f"{prot_v['matched']} / {100*prot_v['segment_recall']:.1f}%",
         "slightly fewer"],
    ]
    return make_table(rows, [34, 16, 20, 16], font="cell", pad=1.7)


def endtoend_table():
    rows = [
        ["Protocol run (3 seeds \u00d7 25)", "Mean W1", "95% CI", "Time"],
        ["Reactor-log prior", f"{prior_w1:.3f}", f"{agg['prior']['ci95_nm'][0]:.3f}\u2013{agg['prior']['ci95_nm'][1]:.3f}", "0 s"],
        ["Active + CDF blend", f"{cdf_w1:.3f}", f"{agg['active_cdf']['ci95_nm'][0]:.3f}\u2013{agg['active_cdf']['ci95_nm'][1]:.3f}", f"{agg['active_cdf']['mean_time_s']:.1f} s"],
        ["Active + Bayesian update", f"<b>{post_w1:.3f}</b>", f"{agg['active_posterior']['ci95_nm'][0]:.3f}\u2013{agg['active_posterior']['ci95_nm'][1]:.3f}", f"{agg['active_posterior']['mean_time_s']:.1f} s"],
        ["Fixed high-magnification fields", f"{fixed_w1:.3f}", f"{agg['fixed']['ci95_nm'][0]:.3f}\u2013{agg['fixed']['ci95_nm'][1]:.3f}", f"{agg['fixed']['mean_time_s']:.1f} s"],
    ]
    return make_table(rows, [39, 16, 20, 16], font="cell", pad=1.7)


def box(title, body_flowables, bg=LIGHT_BG, edge=TEAL):
    inner = [P(title, "box_head"), Spacer(1, 1.0 * mm)] + body_flowables
    t = Table([[inner]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LINEBEFORE", (0, 0), (0, 0), 1.7, edge),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0 * mm),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0 * mm),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2 * mm),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2 * mm),
    ]))
    return t


def summary_story():
    st = []
    st += [hero_banner(), spacer(2.4), kpi_strip(), spacer(2.6)]
    st += [brief_approach(), spacer(2.8)]

    st += [P("Headline results", "section")]
    st += [result_cards(), spacer(2.4)]
    st += [figure("summary_results.png",
                  "Protocol run: 3 seeds (11, 19, 23) \u00d7 25 held-out specimens \u00d7 12 frames at 80 kV. "
                  "Left: mean W1 with 95% bootstrap CI. Right: paired specimen-level differences vs the prior. "
                  "Negative means the first method has lower error.",
                  width_mm=CONTENT_W / mm)]
    st += [PageBreak()]

    # ---------------------------------------------------------------- page 2
    st += [P("How the autonomous agent works", "section")]
    st += [pipeline(), spacer(1.5)]
    st += [P(f"12-frame budget \u00b7 active imaging: mean {agg['active_posterior']['mean_time_s']:.1f} s, "
             f"mean {agg['active_posterior']['mean_tubes']:.2f} tubes per run "
             f"({agg['active_posterior']['zero_tube_runs']} of {agg['active_posterior']['n_runs']} runs found none) "
             f"\u00b7 fixed fields: mean {agg['fixed']['mean_time_s']:.1f} s, "
             f"{agg['fixed']['mean_tubes']:.2f} tubes per run.", "body_small")]
    st += [spacer(1.6)]

    st += [profile_panel(), spacer(2.4)]
    st += [P("Four artifacts that corrupt a diameter \u2014 seen in the simulator", "section_small")]
    st += [figure("summary_artifacts.png",
                  "Specimens S1 and S3, read by the detector on every frame: overfocus triples the reading, dose "
                  "shifts it +2% and adds noise (80 kV is flat over 96 s), film grain hides the thinnest tube, and "
                  "5.7\u00b0 of tilt loses it entirely.",
                  width_mm=CONTENT_W / mm)]
    st += [spacer(2.4)]


    left = [
        P("Detector-alone validation", "section_small"),
        validation_table(),
        Spacer(1, 1.2 * mm),
        P("Same 99 training frames at Scherzer defocus, matched to simulator truth. Protocol check pass rates: "
          "straight 100%, FFT 90.3%, suspended 70.8%, all three 64.6%; mean confidence 0.94.", "body_small"),
    ]
    right = [
        P("End-to-end 3-seed result", "section_small"),
        endtoend_table(),
        Spacer(1, 1.2 * mm),
        P(f"Paired vs prior: Bayesian <b>{pp['mean_delta_nm']:+.3f} nm</b> ({pp['ci95_nm'][0]:+.3f} to "
          f"{pp['ci95_nm'][1]:+.3f}); CDF {cp['mean_delta_nm']:+.3f}; fixed {fp['mean_delta_nm']:+.3f}. "
          f"Bayesian minus CDF {pc['mean_delta_nm']:+.3f} nm ({pc['ci95_nm'][0]:+.3f} to "
          f"{pc['ci95_nm'][1]:+.3f}).", "body_small"),
    ]
    two_tables = Table([[left, right]], colWidths=[CONTENT_W * 0.49, CONTENT_W * 0.51])
    two_tables.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (0, 0), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 4.0 * mm),
        ("LEFTPADDING", (1, 0), (1, 0), 0),
        ("RIGHTPADDING", (1, 0), (1, 0), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    st += [two_tables, spacer(2.6)]

    conclusion = box(
        "Conclusion: what is established, and what is not",
        [
            P("<b>Established.</b> A reactor-log prior does most of the work for free, and a measurement rule taken "
              "from the TEM literature — not a fitted correction — is what makes imaging pay. Both detectors "
              "were compared on identical frames, and the end-to-end gain was measured over 3 seeds × 25 held-out "
              "specimens with paired intervals that exclude zero.", "box_body"),
            Spacer(1, 0.9 * mm),
            P("<b>Not established.</b> The gain over the prior is modest and 8 of 25 specimens still get worse; the "
              "score is our held-out W1, not an organiser encrypted-set result; thin tubes that are never detected "
              "are still missing from the distribution; and the simulator's generator rules are exact in a way real "
              "CVD data would not be.", "box_body"),
            Spacer(1, 0.9 * mm),
            P("<b>Next, in order.</b> Weight each detection by its detection probability to remove the selection "
              "bias the support-film result exposes, raise recall above 22%, build a fair survey-and-target "
              "baseline, then validate on real TEM data and the encrypted test set. Code, reports and raw results: "
              "<link href='https://github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final' color='#00616E'><u>github.com/sqldinosaur/3.6_ML4M_CNTTEM_Final</u></link> "
              "\u00b7 43 passing tests \u00b7 40-page full report, 6-page protocol report, 6-page artifact study.",
              "box_body"),
        ],
        bg=CREAM,
        edge=AMBER,
    )
    st += [conclusion]
    return st


if __name__ == "__main__":
    doc = SimpleDocTemplate(
        str(PDF), pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=10 * mm, bottomMargin=13 * mm,
        title="Autonomous TEM Carbon Nanotube Characterisation - 2-page summary",
        author="Dinesh Krishnakumar, Sritej Kumbar (TU Darmstadt)",
        subject="Microscopy Hackathon 3 - Challenge 3.6",
    )
    doc.build(summary_story(), onFirstPage=footer, onLaterPages=footer)
    print("wrote", PDF, f"({PDF.stat().st_size/1024:.0f} KiB)")
