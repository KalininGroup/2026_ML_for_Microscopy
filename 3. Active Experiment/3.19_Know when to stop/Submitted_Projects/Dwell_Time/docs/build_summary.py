from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import sys
CODE_URL = sys.argv[1] if len(sys.argv) > 1 else "[public link to be inserted]"
from reportlab.lib.fonts import addMapping
D="/usr/share/fonts/truetype/dejavu/"
for n,f in [("DV","DejaVuSans.ttf"),("DVB","DejaVuSans-Bold.ttf"),("DVI","DejaVuSans-Oblique.ttf"),("DVBI","DejaVuSans-BoldOblique.ttf")]: pdfmetrics.registerFont(TTFont(n,D+f))
addMapping("DV",0,0,"DV"); addMapping("DV",1,0,"DVB"); addMapping("DV",0,1,"DVI"); addMapping("DV",1,1,"DVBI")
ss = getSampleStyleSheet()
B = ParagraphStyle("b", parent=ss["Normal"], fontName="DV", fontSize=9.6, leading=12.2, spaceAfter=4)
H = ParagraphStyle("h", parent=B, fontName="DVB", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#1f3b63"))
T = ParagraphStyle("t", parent=B, fontName="DVB", fontSize=16, leading=19, spaceAfter=2)
S = ParagraphStyle("s", parent=B, fontName="DVI", fontSize=10.5, leading=13, textColor=colors.HexColor("#444444"))
C = ParagraphStyle("c", parent=B, fontSize=8.5, leading=10, textColor=colors.HexColor("#555555"))
TC = ParagraphStyle("tc", parent=B, fontSize=9, leading=11, spaceAfter=0)
def tbl(rows, widths):
    t = Table([[Paragraph(str(c), TC) for c in r] for r in rows], colWidths=widths)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d4")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t
st = []
st += [Paragraph("Know when to stop: dwell is the wrong knob", T),
       Paragraph("Voltage-dependent phase separability and selective area-fraction reporting in HCCI SEM", S),
       Paragraph("Alif Jawad, University of Arizona. Microscopy Hackathon 3, challenge 3.19. Code: " + CODE_URL, C), Spacer(1, 4)]
st += [Paragraph("Question", H), Paragraph(
    "When does an SEM image already give a reliable eutectic-carbide area fraction in high-chromium cast iron (HCCI), when would another "
    "observation help, and when should the workflow decline to report a number? We use the HCCI dataset of Bachmann, Stiefel and Müller "
    "(Zenodo 10.5281/zenodo.21931379): 3 specimen states, 12 regions, each registered across four SEMs at 5, 10 and 20 kV and two dwell levels, "
    "with one expert seven-class mask per region.", B)]
st += [Paragraph("Approach", H), Paragraph(
    "<b>Estimator.</b> Blur the BSE image at a physical scale (0.3 to 1.0 µm, chosen on training units), take the dark Otsu class (f2) and the darkest "
    "class of a three-class split (f3), and report f2 - β<sub>V</sub>(f2 - f3), with β<sub>V</sub> fitted per voltage on training units. "
    "<b>Selective-reporting gate.</b> Report only if the bracket f2 - f3 is at most 10 pp (twice the 5 pp tolerance) and the value lies in 10 to 70%; "
    "otherwise report \"not determinable\". The bracket is an empirical sensitivity indicator, not a calibrated interval: the reference lay inside it "
    "for only 18 of 34 development units at 20 kV. <b>Evaluation.</b> Official replay: specimen held out. Development (103 units on three SEMs): "
    "specimen and instrument held out together. A fourth SEM was a frozen lockbox, opened once; later results on it are labelled post-lockbox. "
    "Every unit is scored as correct acceptance, wrong stop (accepted, more than 5 pp off), or justified or unnecessary abstention.", B)]
st += [Paragraph("Results", H)]
st += [tbl([["Official 10 kV replay (12 regions)", "Correct", "Wrong / accepted", "Withheld", "Full MAE (pp)", "Accepted MAE (pp)", "Cost"],
            ["Starter best (training mean)", "n/a", "all accepted", "0", "14.26", "14.26", "1x"],
            ["Ours: cheap image, accept all", "8", "4/12", "0", "4.76", "4.76", "1x"],
            ["Ours: cheap image + gate", "6", "1/7", "5", "4.76", "2.49", "1x"],
            ["Ours: gate, then high dwell if rejected", "7", "1/8", "4", "3.81", "2.24", "12.7x"],
            ["Ours: high dwell (round-1 estimator), accept all", "8", "4/12", "0", "3.12", "3.12", "27.7x"]],
           [2.1*inch, 0.68*inch, 0.95*inch, 0.75*inch, 0.75*inch, 0.85*inch, 0.6*inch]), Spacer(1, 5)]
st += [tbl([["Expanded: start at 20 kV (34 units, doubly held out)", "Correct", "Wrong / accepted", "Withheld", "Full MAE", "Accepted MAE", "Cost"],
            ["Cheap image, accept all", "26", "8/34", "0", "3.43", "3.43", "1x"],
            ["Cheap image + gate", "19", "1/20", "14", "3.43", "2.25", "1x"],
            ["High dwell, accept all", "24", "10/34", "0", "3.81", "3.81", "21x"],
            ["Comparator using specimen labels: withhold as-cast only", "21", "1/22", "12", "", "", "1x"]],
           [2.1*inch, 0.68*inch, 0.95*inch, 0.75*inch, 0.75*inch, 0.85*inch, 0.6*inch]), Spacer(1, 4)]
st += [Paragraph(
    "<b>What the gate does.</b> It cuts wrong stops at minimal cost, but withholds accurate measurements too. At 20 kV its benefit comes entirely from withholding "
    "the as-cast specimen (7 of 12 inaccurate, 5 accurate), and a rule using specimen labels does as well; it shows no discrimination within that specimen. "
    "On the official 10 kV replay the gate beats that specimen rule (1 wrong of 7 accepted against 3 of 8). With 12 regions, a random subset of 7 would contain "
    "at most one wrong stop with exact probability 0.15, so the official improvement is suggestive, not significant.", B)]
st += [Paragraph("Physics: voltage, not dwell", H), Paragraph(
    "In paired comparisons on the same region and instrument (two-class Otsu, 0.45 µm), moving from 5 to 20 kV improved error by a median 15.7 pp "
    "(26 of 32 pairs improved, 1 worsened); low to high dwell changed it by -0.3 to +0.6 pp at every voltage. Carbide and retained austenite "
    "separate by 0.5, 2.3 and 3.0 SD at 5, 10 and 20 kV (histogram overlap 0.58, 0.16, 0.13); the trend holds on raw grey levels and after eroding phase "
    "boundaries. A seven-class audit of the two-class mask shows which phases inflate the carbide area: fresh martensite in the as-cast state, retained "
    "austenite in the quenched state, and missed carbide at 5 kV, where a 4.6 pp net error hides 39% pixel disagreement. This is consistent with the "
    "steel BSE literature on voltage-dependent Z and channeling contrast; the microscopic cause is not isolated here.", B)]
st += [KeepTogether([Image("../figures/fig4_error_budget.png", width=7.1*inch, height=7.1*inch*4.3/12),
        Paragraph("Phase-resolved error budget of the two-class mask on the cheap image, three development microscopes. 'net' is the signed fraction error.", C)])]
st += [KeepTogether([Image("../figures/fig5_four_outcomes.png", width=6.4*inch, height=6.4*inch*4.2/10), Paragraph("Four-outcome reliability on the official replay and the 20 kV development set. Counts are regions or acquisition units.", C)])]
st += [Paragraph("Tested and rejected", H), Paragraph(
    "Learned risk models (AUC 0.39 to 0.71 under specimen and instrument hold-out: they learn the wrong direction when the failing specimen is held out); "
    "texture-based high-dwell estimators that did not transfer across specimens; dwell upgrades at 20 kV (1 of 14 rejected measurements rescued); "
    "second-detector agreement (SE or InLens agreed with BSE on the same phase confusion, raising wrong stops from 7/43 to 15/56); two alternative "
    "gate rules proposed by an independent audit (no better).", B)]
st += [Paragraph("Practical recommendation and limits", H), Paragraph(
    "For these HCCI specimens and this estimator: image at 20 kV, take one short-dwell image, and report it only if the gate passes. This trades correct "
    "coverage (19 of 34 against 26 of 34) for fewer wrong stops (1 of 20 against 8 of 34). The evidence comes from repeated acquisitions of three specimens; "
    "the gate is empirical, its 20 kV benefit rests on one specimen state, and both the gate and the 5 kV conclusion need validation on fresh specimens "
    "and an untouched instrument. Selective prediction, cost-aware acquisition and voltage-dependent BSE contrast are established; our contribution is the "
    "paired, multi-instrument, phase-resolved audit and the acquisition recommendation it supports. <b>Disclosure:</b> work began on December 14, after the challenges were released and a few hours before "
    "the opening session. Claude and ChatGPT were used as AI coding and writing assistants.", B)]
doc = SimpleDocTemplate("project_summary.pdf", pagesize=letter, leftMargin=0.65*inch, rightMargin=0.65*inch,
                        topMargin=0.55*inch, bottomMargin=0.55*inch, title="Know when to stop: dwell is the wrong knob", author="Alif Jawad")
doc.build(st)
