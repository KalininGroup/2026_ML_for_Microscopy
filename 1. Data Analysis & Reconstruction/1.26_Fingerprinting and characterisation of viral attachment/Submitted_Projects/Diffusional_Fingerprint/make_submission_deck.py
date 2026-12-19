"""Build the submission deck from the eight F1-F8 submission figures.

One slide per section of the narrative:

    1  title
    2  the problem: tracks as random walks, four motion types   (F1)
    3  the two-handed fingerprint: 15 descriptors               (F2)
    4  the noise problem: days, not viruses                     (F3)
    5  why and how the windows                                  (F4)
    6  same-day, well-to-well virus comparison                  (F5)
    7  time evolution inside a window: landing vs resident      (F6)
    8  dropping the residents                                   (F7)
    9  what survived                                            (F8)
   10  outlook

    python make_submission_deck.py      -> out/SARS2_fingerprinting_submission.pptx
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DECK = OUT / "SARS2_fingerprinting_submission.pptx"

SLIDE_W = Emu(12191695)
SLIDE_H = Emu(6858000)

FONT = "Arial"
BLUE = RGBColor(0x1B, 0x13, 0xBF)
RED = RGBColor(0xC0, 0x1C, 0x38)
GREEN = RGBColor(0x00, 0xB0, 0x50)
GREY = RGBColor(0x66, 0x66, 0x66)
INK = RGBColor(0x19, 0x19, 0x19)

MARGIN = Emu(566928)
BODY_W = Emu(11057839)


def _tb(slide, left, top, width, height, text, size, *, bold=False,
        color=INK, align=PP_ALIGN.LEFT, space_after=4, italic=False):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return box


def header(slide, eyebrow, title, accent=BLUE):
    _tb(slide, MARGIN, Emu(310896), BODY_W, Emu(274320), eyebrow.upper(), 11.5,
        bold=True, color=GREY)
    _tb(slide, MARGIN, Emu(566928), BODY_W, Emu(658368), title, 30,
        bold=True, color=accent)
    bar = slide.shapes.add_shape(1, MARGIN, Emu(1298448), Emu(1371600), Emu(38100))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    bar.shadow.inherit = False


def source(slide, text):
    _tb(slide, MARGIN, Emu(6144768), BODY_W, Emu(384048), text, 10.5, color=GREY)


def picture(slide, name, top, max_h, max_w=BODY_W):
    """Place out/<name> centred, scaled to fit the given box."""
    path = OUT / name
    w_px, h_px = Image.open(path).size
    scale = min(max_w / w_px, max_h / h_px)
    w, h = int(w_px * scale), int(h_px * scale)
    left = int((SLIDE_W - w) / 2)
    slide.shapes.add_picture(str(path), left, top, w, h)
    return top + h


def takeaway(slide, top, text, accent=BLUE, height=Emu(900000)):
    """The coloured-rule conclusion block under a figure."""
    rule = slide.shapes.add_shape(1, MARGIN, top, Emu(38100), height)
    rule.fill.solid()
    rule.fill.fore_color.rgb = accent
    rule.line.fill.background()
    rule.shadow.inherit = False
    _tb(slide, MARGIN + Emu(200000), top, BODY_W - Emu(200000), height,
        text, 13.5)


def bullets(slide, left, top, width, items, size=13, gap=7):
    text = "\n".join(items)
    return _tb(slide, left, top, width, Emu(2800000), text, size,
               space_after=gap)


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


# ---------------------------------------------------------------------------

def build() -> Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # --- 1  title ----------------------------------------------------------
    s = blank(prs)
    band = s.shapes.add_shape(1, 0, 0, Emu(201168), SLIDE_H)
    band.fill.solid()
    band.fill.fore_color.rgb = BLUE
    band.line.fill.background()
    band.shadow.inherit = False
    _tb(s, Emu(914400), Emu(1920240), Emu(10424160), Emu(2194560),
        "Trajectory fingerprinting of\nSARS-CoV-2 surface dynamics", 40,
        bold=True, color=BLUE, space_after=2)
    _tb(s, Emu(914400), Emu(3400000), Emu(10424160), Emu(700000),
        "Can a virion's walk on the cell surface identify the virus?", 18,
        color=INK)
    _tb(s, Emu(914400), Emu(5120640), Emu(10424160), Emu(914400),
        "Hackathon submission \u00b7 December 2026\n"
        "Bally lab single-particle-tracking dataset \u00b7 "
        "3 imaging days \u00b7 23 wells \u00b7 275 movies \u00b7 26.7 M localisations",
        12.5, color=GREY)

    # --- 2  the problem ----------------------------------------------------
    s = blank(prs)
    header(s, "The problem", "A virion's walk is a random walk \u2014 of four kinds")
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(500000),
        "A virus particle landing on a cell surface does not travel in a straight line. "
        "It diffuses, gets held, breaks free, occasionally gets carried. DC-MSS cuts every "
        "trajectory into segments of four motion states, so a track becomes a sequence of "
        "behaviours rather than a single speed.", 13.5)
    picture(s, "F1_motion_types.png", Emu(2050000), Emu(2850000))
    takeaway(s, Emu(5120000),
             "The fingerprinting question: does the mixture of these four states differ "
             "between SARS-CoV-2 Wuhan, Omicron BA.1 and HCoV-NL63 \u2014 enough to tell them apart "
             "from motion alone? The bars already look similar; the rest of this deck asks "
             "whether the small differences in them are real.",
             height=Emu(880000))
    source(s, "Source \u00b7 out/F1_motion_types.png \u00b7 DC-MSS segmentation, W = 40")

    # --- 3  the two-handed fingerprint -------------------------------------
    s = blank(prs)
    header(s, "The fingerprint", "Fifteen descriptors, measured two independent ways")
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(620000),
        "A well's fingerprint is 15 numbers per track, averaged over the well. Nine come from "
        "the raw coordinates alone \u2014 among them the one-frame MSD (how far a particle moves per "
        "frame), the radius of gyration (how large a region it explores), \u03b1 (whether that "
        "exploration is confined, free or directed) and the localisation noise \u03c3. Six come from the "
        "DC-MSS state sequence: the four time fractions, the switching rate and the fraction of "
        "tracks that visit more than one state. The two hands share no intermediate step, so a "
        "fault in the segmentation cannot manufacture the coordinate numbers.", 13)
    picture(s, "F2_fingerprint_panel.png", Emu(2500000), Emu(2550000))
    takeaway(s, Emu(5150000),
             "A well is one chamber of a 96-well plate: one monolayer, inoculated once, an "
             "independent sample \u2014 the unit of replication, not the track and not the movie. "
             "There are 23. The 15 descriptors are not 15 independent measurements: they collapse "
             "into roughly three to four effective dimensions.",
             height=Emu(830000))
    source(s, "Source \u00b7 out/F2_fingerprint_panel.png \u00b7 spotfp.py (coordinates) \u00b7 sarsfp.py (states)")

    # --- 4  the noise problem ----------------------------------------------
    s = blank(prs)
    header(s, "The noise problem", "The imaging day is louder than the virus", RED)
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(450000),
        "Project every well onto the first two principal components of its own fingerprint space. "
        "If the fingerprint read the virus, wells would group by symbol. They group by colour.", 13.5)
    picture(s, "F3_day_effect.png", Emu(1980000), Emu(2950000))
    takeaway(s, Emu(5080000),
             "All 15 descriptors move more between imaging days than two replicate wells of the "
             "same condition differ within a day \u2014 several of them three-fold more. PC1 alone, 76 % "
             "of the variance, is essentially the day. No descriptor is safe to compare across days, "
             "which rules out every between-day virus comparison in the dataset.",
             accent=RED, height=Emu(880000))
    source(s, "Source \u00b7 out/F3_day_effect.png \u00b7 out/descriptor_reproducibility.csv")

    # --- 5  the windows ----------------------------------------------------
    s = blank(prs)
    header(s, "The fix, part one", "Every track is cut to the same length")
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(620000),
        "An immobile particle stays in the field of view and keeps its track; a mobile one leaves. "
        "So track length is itself a motion signal \u2014 and it differs several-fold between conditions. "
        "Comparing raw per-well averages largely compares track lengths. The window W fixes this by "
        "construction: every track is truncated to its first W localisations before anything is "
        "computed, and tracks shorter than W are dropped. Each descriptor is then recomputed at eight "
        "values of W, so no conclusion rests on one arbitrary choice.", 13)
    picture(s, "F4_windows.png", Emu(2520000), Emu(2500000))
    takeaway(s, Emu(5130000),
             "The window is squeezed from both ends. Below W \u2248 30 a whole track falls inside one "
             "DC-MSS segment and the transition descriptors are undefined; above W \u2248 80 so few tracks "
             "survive that the well estimate destabilises and the retained set is itself condition-"
             "dependent. W = 15\u201380 is the usable band, and W = 40 sits inside it.",
             height=Emu(850000))
    source(s, "Source \u00b7 out/F4_windows.png \u00b7 out/window_retention.csv \u00b7 window_scan.py")

    # --- 6  the virus comparison -------------------------------------------
    s = blank(prs)
    header(s, "The virus comparison", "Large on one day, gone on the next", RED)
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(450000),
        "Both Calu-3 days carry the same two contrasts in replicate wells, so each can be measured "
        "within its own day and the day effect never enters. A real virus difference must then appear "
        "with the same sign on both days, at every window inside the usable band.", 13.5)
    picture(s, "F5_virus_vs_replicate.png", Emu(1980000), Emu(2900000))
    takeaway(s, Emu(5030000),
             "73 % of the measured effects change sign between the two days, and only three of thirty "
             "descriptor-contrast pairs keep their sign across the whole window scan. Effects of four "
             "to seven well-SD appear on one day and reverse on the next \u2014 they are large, and they "
             "are not reproducible.",
             accent=RED, height=Emu(900000))
    source(s, "Source \u00b7 out/F5_virus_vs_replicate.png \u00b7 out/landing_scan.csv \u00b7 out/window_verdict.csv")

    # --- 7  time evolution inside the window -------------------------------
    s = blank(prs)
    header(s, "Inside the window", "Particles we saw land settle; residents never moved")
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(500000),
        "Since every track is cut to a fixed window, the window's position in time can be used as a "
        "measurement. Tracking the single-frame step size from the moment a particle appears splits "
        "the population cleanly in two: particles whose arrival was recorded, and residents \u2014 already "
        "present in frame 0, arrival never seen.", 13)
    picture(s, "F6_settling.png", Emu(2220000), Emu(2730000))
    takeaway(s, Emu(5050000),
             "Landing particles slow by roughly a third over the first few frames and settle with "
             "\u03c4 \u2248 150\u2013300 ms \u2014 in every virus preparation, on both Calu-3 days and on LLC-MK2, so it is "
             "arrival physics, not a virus difference. The residents are the control: they show no "
             "decay at all, and sit an order of magnitude lower. They were never moving.",
             height=Emu(880000))
    source(s, "Source \u00b7 out/F6_settling.png \u00b7 window_position.py \u00b7 settle_time.py")

    # --- 8  dropping the residents -----------------------------------------
    s = blank(prs)
    header(s, "The fix, part two", "Drop the residents \u2014 they are noise with a bias", GREEN)
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(450000),
        "A resident's single-frame MSD sits at this dataset's own localisation-noise floor: its "
        "motion is unresolved, not slow. Keeping residents mixes a near-immobile population into "
        "every well mean \u2014 and they are not spread evenly across conditions.", 13.5)
    picture(s, "F7_drop_residents.png", Emu(1980000), Emu(2900000))
    takeaway(s, Emu(5030000),
             "Wuhan wells carry 1.5\u20132\u00d7 the resident share of Omicron wells, so the contamination "
             "itself looks like a virus effect. Restricting to landing particles costs 13 % of tracks "
             "and removes that bias \u2014 it sharpens the surviving comparisons without repairing the "
             "design: the day effect is untouched.",
             accent=GREEN, height=Emu(900000))
    source(s, "Source \u00b7 out/F7_drop_residents.png \u00b7 out/landing_verdict.csv \u00b7 landing_scan.py")

    # --- 9  what survived ---------------------------------------------------
    s = blank(prs)
    header(s, "What survived", "One descriptor clears every test")
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(450000),
        "The bar: same sign on both imaging days, above one well-to-well SD, at every window in the "
        "usable band, landing tracks only. Across 45 descriptor-contrast pairs it is cleared once.", 13)
    picture(s, "F8_scoreboard.png", Emu(1930000), Emu(2950000))
    takeaway(s, Emu(5030000),
             "Omicron BA.1 explores a smaller region than Wuhan on Calu-3 \u2014 log Rg, \u22122.8 well SD. "
             "log MSD(1) survives too but tracks the frame interval almost one-for-one, and the "
             "frame interval is confounded with condition on both days; Rg is far less sensitive to "
             "it. Recovered, not rescued: one lead out of fifteen descriptors.",
             height=Emu(900000))
    source(s, "Source \u00b7 out/F8_scoreboard.png \u00b7 out/dt_confound.csv \u00b7 out/landing_verdict.csv")

    # --- 10  outlook --------------------------------------------------------
    s = blank(prs)
    header(s, "Outlook", "What it takes to actually answer the question")
    _tb(s, MARGIN, Emu(1430000), BODY_W, Emu(400000),
        "Nothing in the analysis can undo a design in which the loudest variable is the calendar. "
        "Five changes, in order of what they buy:", 13.5)

    items = [
        ("1", "Image the variants in the same session",
         "One labelling batch, identical laser settings, both viruses on the same plate. The day "
         "effect currently exceeds every virus effect."),
        ("2", "Fix the frame interval across conditions",
         "It currently differs between Omicron and Wuhan wells in the same direction on both days, "
         "which is exactly what the surviving descriptors respond to."),
        ("3", "Record arrivals, and report noise per movie",
         "Start acquisition before inoculation so no track is a resident, and set the immobile "
         "threshold per movie instead of globally."),
        ("4", "Add a real positive control",
         "NL63 \u00b1 UV is a control for the procedure, not a sensitivity bound \u2014 UV targets the genome, "
         "not spike. Use a perturbation known to move attachment, such as heparinase."),
        ("5", "Then test the fingerprint on more particles per well",
         "With the confounders removed, the remaining limit is the 23-well sample. The descriptors "
         "collapse to 3\u20134 dimensions, so a classifier needs replicate wells, not more tracks."),
    ]
    top = 1950000
    for num, head, body in items:
        n = _tb(s, MARGIN, Emu(top), Emu(400000), Emu(400000), num, 20,
                bold=True, color=BLUE)
        _tb(s, MARGIN + Emu(430000), Emu(top), Emu(10400000), Emu(300000),
            head, 14.5, bold=True)
        _tb(s, MARGIN + Emu(430000), Emu(top + 265000), Emu(10400000),
            Emu(400000), body, 12, color=GREY)
        top += 800000

    source(s, "Source \u00b7 out/REPORT.md \u00b7 out/EXECUTIVE_SUMMARY.md")

    prs.save(DECK)
    return DECK


if __name__ == "__main__":
    path = build()
    print("wrote", path)
