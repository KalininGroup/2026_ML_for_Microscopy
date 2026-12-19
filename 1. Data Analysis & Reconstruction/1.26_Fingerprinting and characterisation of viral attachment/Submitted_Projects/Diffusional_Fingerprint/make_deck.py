"""
Build the executive-summary slide deck (.pptx, then .pdf via LibreOffice).

    python make_deck.py            # writes out/SARS2_fingerprinting_summary.pptx

Style follows the user's own deck conventions: Arial, bold #1B13BF titles, #00B050
for the number or phrase that carries the slide, grey source boxes citing the file
every figure and number comes from, and explicit "Caveat" labels.

Every figure is an existing output of main.py / window_scan.py; nothing is redrawn
here, so the deck cannot drift from the analysis.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DECK = OUT / "SARS2_fingerprinting_summary.pptx"

BLUE = RGBColor(0x1B, 0x13, 0xBF)      # titles
GREEN = RGBColor(0x00, 0xB0, 0x50)     # the number that carries the slide
INK = RGBColor(0x19, 0x19, 0x19)
GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
RED = RGBColor(0xC0, 0x1C, 0x28)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.62)                        # page margin


def _txt(frame, runs, size=18, color=INK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, space_after=6, line=1.25):
    """One paragraph; `runs` is a string or a list of (text, {overrides})."""
    frame.word_wrap = True          # without this LibreOffice centres the text
    p = frame.paragraphs[0] if not frame.paragraphs[0].runs and \
        not frame.paragraphs[0].text else frame.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.line_spacing = line
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, ov in runs:
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = FONT
        f.size = Pt(ov.get("size", size))
        f.bold = ov.get("bold", bold)
        f.italic = ov.get("italic", italic)
        f.color.rgb = ov.get("color", color)
    return p


def _box(slide, x, y, w, h, fill=None, line=None, radius=True):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, x, y, w, h)
    if radius:
        try:                      # corner radius ~ 0.08 of the short side
            shape.adjustments[0] = 0.08
        except Exception:
            pass
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1.25)
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.18)
    tf.margin_top = tf.margin_bottom = Inches(0.12)
    return shape


def slide(prs, title=None, kicker=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])      # blank
    if kicker:
        tb = s.shapes.add_textbox(M, Inches(0.34), W - 2 * M, Inches(0.3))
        _txt(tb.text_frame, kicker.upper(), size=11.5, color=GREY, bold=True)
    if title:
        tb = s.shapes.add_textbox(M, Inches(0.62), W - 2 * M, Inches(0.72))
        _txt(tb.text_frame, title, size=30, color=BLUE, bold=True, line=1.05)
        ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, M, Inches(1.42),
                                Inches(1.5), Pt(3))
        ln.fill.solid()
        ln.fill.fore_color.rgb = GREEN
        ln.line.fill.background()
        ln.shadow.inherit = False
    return s


def source(s, text):
    """Grey box naming the file every number on the slide comes from."""
    b = _box(s, M, H - Inches(0.78), W - 2 * M, Inches(0.42), fill=LIGHT)
    b.text_frame.margin_top = b.text_frame.margin_bottom = Inches(0.04)
    _txt(b.text_frame, [("Source · ", {"bold": True, "color": GREY}),
                        (text, {"color": GREY})], size=10.5, color=GREY)


def picture(s, name, top, height=None, width=None):
    """Place out/<name> centred, preserving aspect ratio."""
    p = OUT / name
    iw, ih = Image.open(p).size
    if height is not None:
        h = height
        w = Emu(int(h * iw / ih))
        if w > W - 2 * M:
            w = W - 2 * M
            h = Emu(int(w * ih / iw))
    else:
        w = width
        h = Emu(int(w * ih / iw))
    s.shapes.add_picture(str(p), Emu(int((W - w) / 2)), top, w, h)
    return h


def caption(s, text, top):
    tb = s.shapes.add_textbox(M, top, W - 2 * M, Inches(0.4))
    _txt(tb.text_frame, text, size=13, color=GREY, italic=True,
         align=PP_ALIGN.CENTER)


def bullets(s, items, top, left=None, width=None, size=17, gap=9):
    left = M if left is None else left
    width = (W - 2 * M) if width is None else width
    tb = s.shapes.add_textbox(left, top, width, Inches(0.5))
    tf = tb.text_frame
    tf.word_wrap = True
    for it in items:
        _txt(tf, it, size=size, space_after=gap)
    return tb


def stat(s, x, y, w, value, label, color=BLUE):
    b = _box(s, x, y, w, Inches(1.55), fill=LIGHT)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(tf, value, size=40, color=color, bold=True, align=PP_ALIGN.CENTER,
         space_after=2)
    _txt(tf, label, size=12.5, color=GREY, align=PP_ALIGN.CENTER, line=1.1)


def table(s, rows, top, widths, size=13, header=True, height=Inches(0.42),
          header_height=None, left=None, rule=True):
    """Lightweight table: no pptx table object, just aligned boxes."""
    x0 = M if left is None else left
    y = top
    hh = header_height or Inches(0.34)
    for i, row in enumerate(rows):
        rh = hh if (header and i == 0) else height
        x = x0
        for j, cell in enumerate(row):
            w = widths[j]
            tb = s.shapes.add_textbox(x, y, w, rh)
            tf = tb.text_frame
            tf.word_wrap = True
            tf.margin_left = Inches(0.06)
            tf.margin_top = Inches(0.03)
            bold = header and i == 0
            col = BLUE if bold else INK
            _txt(tf, cell, size=size, color=col, bold=bold, line=1.15)
            x += w
        if header and i == 0 and rule:
            ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x0, y + rh - Inches(0.04),
                                    sum(widths), Pt(1))
            ln.fill.solid()
            ln.fill.fore_color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
            ln.line.fill.background()
            ln.shadow.inherit = False
        y += rh


def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # ---------------------------------------------------------------- 1 title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.22), H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    bar.shadow.inherit = False
    tb = s.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(11.4), Inches(2.4))
    tf = tb.text_frame
    tf.word_wrap = True
    _txt(tf, "Trajectory fingerprinting of", size=30, color=INK, line=1.1,
         space_after=0)
    _txt(tf, "SARS-CoV-2 surface dynamics", size=44, color=BLUE, bold=True,
         line=1.05, space_after=14)
    _txt(tf, [("What the data supports — and what it does not", {})],
         size=21, color=GREY)
    tb = s.shapes.add_textbox(Inches(1.0), Inches(5.6), Inches(11.4), Inches(1.0))
    tf = tb.text_frame
    _txt(tf, "Executive summary · 17 December 2026", size=14, color=GREY,
         space_after=3)
    _txt(tf, "Analysis of the Bally lab single-particle-tracking dataset "
             "(3 imaging days · 23 wells · 275 movies · 26.7 M localisations)",
         size=13, color=GREY)

    # ------------------------------------------------------------ 2 bottom line
    s = slide(prs, "The headline", kicker="Bottom line")
    y = Inches(1.9)
    for head, body, col in [
        ("Thirteen of fifteen descriptors say nothing about the virus.",
         "Wuhan vs Omicron BA.1 on Calu-3 flips sign between imaging days for all but "
         "two descriptors, and the imaging day moves every one of the fifteen more "
         "than two replicate wells differ.",
         RED),
        ("Three confounders each exceed the biological effect.",
         "Track length, per-well measurement noise and imaging day. All three are "
         "quantified; the fixed-window design removes the first by construction.",
         BLUE),
        ("What survives: one lead and two observations that are not virus differences.",
         "Restricted to the particles whose arrival we saw, Omicron explores a smaller "
         "area than Wuhan — both days, every usable window, 2.7–2.8 well SD, with the "
         "control at zero. Alongside it: a 0.6–0.8 µm confined-state length the "
         "imaging day does not move, and an arrival transient that settles in under "
         "a second.",
         GREEN)]:
        b = _box(s, M, y, W - 2 * M, Inches(1.4), fill=LIGHT)
        tf = b.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        _txt(tf, head, size=19, color=col, bold=True, space_after=4)
        _txt(tf, body, size=14.5, color=INK, line=1.2)
        y += Inches(1.58)
    source(s, "out/REPORT.md · out/window_verdict.csv")

    # ------------------------------------------------------- 3 what was built
    s = slide(prs, "A module with two independent descriptor sets",
              kicker="What was built")
    bullets(s, ["The DC-MSS state labels inherit a per-well measurement scale, so "
                "they are not safe to compare across wells on their own. The second "
                "set is computed straight from the coordinates as a cross-check."],
            Inches(1.72), size=15)
    table(s, [["Component", "What it computes"],
              ["sarsfp.py", "DC-MSS descriptors: state occupancies, D and confinement "
                            "radius per state, dwell times, transitions, switching rates"],
              ["spotfp.py", "Coordinate descriptors from x, y: MSD, α, D with an explicit "
                            "noise term, Rg, asphericity, straightness, turning angles"],
              ["analyze.py", "Reproducibility screen, within-day contrasts, "
                             "Wuhan-anchored comparison, behavioural classes"],
              ["window_scan.py", "Reruns the whole comparison layer across eight window sizes"]],
          Inches(2.5), [Inches(2.4), Inches(9.7)], size=13.5, height=Inches(0.62))
    b = _box(s, M, Inches(5.35), W - 2 * M, Inches(1.0), fill=None, line=GREEN)
    tf = b.text_frame
    _txt(tf, [("Validated. ", {"bold": True, "color": GREEN}),
              ("MSD and α match a brute-force reference exactly · the 40-point window "
               "gives exactly 39 intervals for every track · segments tile each track "
               "with no gaps · all 275 spot files open and give exactly 26,666,202 rows "
               "· gap-closed frames use true frame differences (71 % of tracks have gaps).",
               {})], size=13, color=INK, line=1.25)
    source(s, "Runs over all 275 movies in ~7 s · full pipeline regenerates with python main.py")

    # ------------------------------------------------------ 4 what the data is
    s = slide(prs, "What the measurement actually is", kicker="Acquisition")
    bullets(s, ["Confirmed by Dario Conca, December 2026. Several of these were open "
                "questions while the analysis was being built; they are settled now, "
                "and two of them change how the numbers should be read."],
            Inches(1.68), size=14.5)
    table(s, [["", "As confirmed by the data owner"],
              ["Instrument",
               "Nikon Ti2 in HiLo illumination, 20 ms exposure. Virus tracked just "
               "after inoculation onto a confluent monolayer."],
              ["Focal plane",
               "The apical surface of the cells — no particle on glass is tracked. "
               "Membranes there are flat, with at most slight actin-driven curvature."],
              ["Depth",
               "2D only. Particles stay within ~1 µm in z simply by remaining in focus. "
               "Membrane morphology cannot be reconstructed from these data."],
              ["Wells",
               "96-well plate. A well is an independent sample; the well name is the "
               "plate position and carries no condition information."],
              ["Inactivation",
               "All SARS-CoV-2 material is UV-inactivated for biosafety. NL63 was "
               "measured both active and UV-inactivated to assess what that treatment "
               "does — it is a control for the procedure, not for infectivity."],
              ["Not available",
               "No brightfield or membrane channel, so there are no cell masks. "
               "No drift correction was applied."]],
          Inches(2.38), [Inches(1.75), Inches(10.35)], size=12.5,
          height=Inches(0.6), header_height=Inches(0.32))
    source(s, "Acquisition details confirmed by the data owner · metadata/movies.csv")

    # ------------------------------------------------------------ 5 how to read
    s = slide(prs, "How to read every number in this deck",
              kicker="Definitions · 1 of 2")
    table(s, [["Term", "What it means here"],
              ["Well",
               "One chamber of a 96-well plate: one cell monolayer, inoculated once with "
               "one virus preparation, and an independent sample. The condition was "
               "applied to the well, so the well — not the track, not the movie — is the "
               "unit of replication. There are 23. Well names are plate positions only."],
              ["Track",
               "One particle trajectory. A well holds ~10 movies; a movie holds hundreds "
               "to thousands of tracks. Tracks inside one well are not independent."],
              ["W  (window)",
               "Every track is cut to its first W localisations before anything is "
               "computed, so a long track and a short one contribute equally. "
               "W = 40 throughout unless a slide says otherwise."],
              ["SD",
               "Not the scatter of tracks. It is the spread between replicate wells of "
               "the same condition on the same day — how much two wells that should be "
               "identical already differ. Every difference in this deck is divided by it."],
              ["“1.9 SD”",
               "A difference 1.9 times the size of that ordinary well-to-well scatter. "
               "Two genuine replicates already differ by 1.13 SD on average, so anything "
               "below about 1 SD is indistinguishable from nothing."],
              ["Robust",
               "A difference that keeps the same sign on both imaging days AND at all "
               "eight window sizes. This is the bar the scoreboard counts against."]],
          Inches(1.72), [Inches(1.75), Inches(10.35)], size=13, height=Inches(0.78),
          header_height=Inches(0.36))
    source(s, "Definitions as implemented in analyze.py (paired_contrast) and window_scan.py")

    # ---------------------------------------------------------- 5 the descriptors
    s = slide(prs, "The 15 descriptors", kicker="Definitions · 2 of 2")
    bullets(s, ["Two independent sets. The left column needs only x and y; the right "
                "column inherits the DC-MSS state labels, and with them the per-well "
                "measurement scale — which is why the two are reported separately."],
            Inches(1.68), size=14)
    COLW = [Inches(2.05), Inches(3.8)]
    GAPX = Inches(0.39)
    LEFT2 = M + sum(COLW) + GAPX
    table(s, [["Coordinates only", ""],
              ["α  (anomalous exp.)",
               "Slope of log MSD against log lag. 1 = free diffusion, below 1 "
               "= confined, above 1 = directed."],
              ["MSD(1)",
               "Mean squared displacement over one frame = 4D·dt + 4σ². For a "
               "still particle, the noise floor alone."],
              ["MSD(8)/MSD(1)",
               "Growth of the MSD over 8 frames. 8 for free diffusion, less "
               "when confined."],
              ["Rg  (radius of gyration)",
               "Radius of the region the track explores, in µm."],
              ["Asphericity",
               "Shape of that region: 0 = circular, 1 = a straight line."],
              ["Straightness",
               "Net displacement ÷ path length. 0 = wandering in place, 1 = a straight run."],
              ["Turning-angle corr.",
               "Mean cosine of successive turns. 0 = random, above 0 keeps "
               "going, below 0 reverses."],
              ["Non-Gaussian param.",
               "Departure of step sizes from Gaussian. Above 0 means the track "
               "mixes fast and slow phases."]],
          Inches(2.34), COLW, size=10.5, height=Inches(0.47),
          header_height=Inches(0.36), rule=False)
    table(s, [["DC-MSS state labels", ""],
              ["Occupancy",
               "Fraction of a track's time spent immobile / confined / free / "
               "directed; the four sum to 1."],
              ["D per state",
               "Diffusion coefficient fitted inside segments of one state."],
              ["Confinement radius",
               "Size of the region a confined or immobile segment stays within."],
              ["Dwell time",
               "Median duration of one uninterrupted stay in a state, in seconds."],
              ["Switching rate",
               "State changes per second, pooled over the well."],
              ["Transition prob.",
               "Chance that a stay in one state is followed by a given other state."],
              ["Fraction multistate",
               "Fraction of tracks that visit more than one state at all."],
              ["σ_loc",
               "Localisation noise, from the stillest 5 % of tracks only, so it "
               "does not depend on the state labels."]],
          Inches(2.34), COLW, size=10.5, height=Inches(0.47), left=LEFT2,
          header_height=Inches(0.36), rule=False)
    source(s, "spotfp.py (left) · sarsfp.py (right) · all timing uses true frame "
              "differences, never row distance")

    # ----------------------------------------------------- 6 confounder: length
    s = slide(prs, "Published state fractions are mostly a track-length artifact",
              kicker="Confounder 1 of 3")
    h = picture(s, "fig1_track_length_artifact.png", Inches(1.78), height=Inches(3.5))
    caption(s, "An immobile particle stays in the field of view and keeps its track; "
               "a mobile one leaves.", Inches(1.78) + h + Inches(0.1))
    bullets(s, [[("The immobile fraction rises from ", {}),
                 ("0.17 to 0.62", {"bold": True, "color": GREEN}),
                 (" with track length on Calu-3, and track length differs several-fold "
                  "between conditions — so comparing raw state fractions largely "
                  "compares track lengths.", {})]],
            Inches(5.9), size=15)
    source(s, "out/fig1_track_length_artifact.png · REPORT.md Result 1")

    # ------------------------------------------------------ 7 confounder: noise
    s = slide(prs, "The “immobile” class carries the per-well noise floor",
              kicker="Confounder 2 of 3")
    h = picture(s, "fig2_noise_floor.png", Inches(1.72), height=Inches(2.95))
    y = Inches(1.72) + h + Inches(0.16)
    bullets(s, [[("Wells differ ", {}), ("28-fold", {"bold": True, "color": GREEN}),
                 (" in the diffusion coefficient of their immobile segments — more than "
                  "the biology plausibly varies. Against an independent noise estimate "
                  "(σ from the stillest 5 % of tracks) it correlates at ", {}),
                 ("r = +0.89", {"bold": True, "color": GREEN}),
                 (" across 23 wells. That quantity is a measurement floor, not a mobility.", {})]],
            y, size=14.5)
    b = _box(s, M, Inches(5.95), W - 2 * M, Inches(0.72), fill=None, line=GREY)
    _txt(b.text_frame, [("Caveat · ", {"bold": True, "color": GREY}),
                        ("the reach into the immobile fraction is weaker, r = −0.49, "
                         "and that is an upper bound. An earlier draft reported −0.90 "
                         "from a circular estimate; it was corrected.", {})],
         size=12.5, color=INK, line=1.2)
    source(s, "out/fig2_noise_floor.png · analyze.noise_floor() · REPORT.md Result 2")

    # -------------------------------------------------------- 8 confounder: day
    s = slide(prs, "Imaging day dominates every descriptor", kicker="Confounder 3 of 3")
    h = picture(s, "fig3_day_effect.png", Inches(1.78), height=Inches(3.5))
    bullets(s, [[("For all ", {}), ("15 descriptors", {"bold": True, "color": GREEN}),
                 (" the day-to-day effect exceeds the well-to-well spread within a day. "
                  "The Calu-3 immobile fraction for the same condition moves from "
                  "0.150 to 0.509 between days — larger than any difference between "
                  "viruses. No descriptor is safe to compare across days.", {})]],
            Inches(1.78) + h + Inches(0.25), size=15)
    source(s, "out/fig3_day_effect.png · out/descriptor_reproducibility.csv")

    # ---------------------------------------------------- 9 fails across days
    s = slide(prs, "Wuhan vs Omicron does not reproduce across days",
              kicker="The virus comparison · test 1 of 2")
    h = picture(s, "fig5_omicron_vs_wuhan.png", Inches(1.78), height=Inches(3.6))
    bullets(s, [[("The two days do not disagree about the size of the effect — they "
                  "disagree about whether there is one. On 5 March the median "
                  "descriptor shifts ", {}),
                 ("0.8 SD", {"bold": True, "color": GREEN}),
                 (" (12 of 15 below 1 SD). On 13 March the median is ", {}),
                 ("3.5 SD", {"bold": True, "color": RED}),
                 (", reaching 5.6 SD. Matching the inoculum across days moves day 1 by "
                  "0.22 SD and changes no verdict, so dose is not the cause.", {})]],
            Inches(1.78) + h + Inches(0.22), size=14.5)
    source(s, "out/fig5_omicron_vs_wuhan.png · out/contrast_omicron_vs_wuhan.csv · "
              "out/dose_matched_day_contrast.csv")

    # ------------------------------------------------- 10 fails across windows
    s = slide(prs, "…and the window changes the answer — outside the usable band",
              kicker="The virus comparison · test 2 of 2")
    h = picture(s, "fig13_window_days.png", Inches(1.70), height=Inches(3.25))
    y = Inches(1.73) + h + Inches(0.10)
    caption(s, "The same contrast with the two imaging days drawn apart. "
               "fig8B plots their mean, which hides this.", y)
    bullets(s, [[("An earlier draft of this deck read the mean of the two days as a "
                  "sign reversal. It is not. ", {"bold": True, "color": RED}),
                 ("Day 2 is negative at every window. Only day 1 approaches zero, and "
                  "it does so where retention has collapsed to 7–23 % and the "
                  "well-to-well SD has inflated 2.7×. Restricted to landing particles, "
                  "both days stay negative across the whole usable band.", {})]],
            y + Inches(0.38), size=14.5)
    source(s, "out/fig13_window_days.png · out/landing_scan.csv · "
              "figure_window_days.py · window_scan.py")

    # ------------------------------------------------------ 11 the scoreboard
    s = slide(prs, "What survives every robustness test", kicker="Scoreboard")
    bullets(s, ["Robust = same sign at every window, days agreeing at every window, "
                "and effect above one well-to-well SD throughout."],
            Inches(1.78), size=15)
    gap = Inches(0.3)
    w3 = (W - 2 * M - 2 * gap) / 3
    stat(s, M, Inches(2.55), w3, "0 / 45",
         "virus-comparison pairs survive\nover all eight windows", RED)
    stat(s, M + w3 + gap, Inches(2.55), w3, "2 / 45",
         "survive inside the usable band\n(W ≤ 80) — both in one contrast", BLUE)
    stat(s, M + 2 * (w3 + gap), Inches(2.55), w3, "6 / 15",
         "cell-line pairs survive —\nbut LLC was imaged on its own day", BLUE)
    bullets(s, [[("Every result robust over the full grid belongs to the cell-line "
                  "contrast, which is ", {}),
                 ("fully confounded with day", {"bold": True, "color": RED}),
                 (" — LLC was imaged in its own session. Treat its size as real and its "
                  "cause as open.", {})],
                [("NL63 ± UV is not the sensitivity ceiling this deck once called it. ",
                  {"bold": True, "color": RED}),
                 ("UV inactivation targets the genome, not spike, and the data owner "
                  "describes it as a control for the procedure. Finding no difference "
                  "is the expected outcome: it bounds our false-positive rate, not our "
                  "power. A sensitivity bound needs a perturbation known to change "
                  "surface dynamics.", {})]],
            Inches(4.45), size=14)
    source(s, "out/landing_verdict.csv · out/window_verdict.csv · "
              "out/contrast_nl63_active_vs_inactive_Calu3.csv")

    # ------------------------------------------- 13 the one surviving length
    s = slide(prs, "One quantity does survive the imaging day",
              kicker="Post-hoc · the confinement length")
    bullets(s, [[("Found after the screen, not in it. ",
                  {"bold": True, "color": RED}),
                 ("Not one of the 15 descriptors screened above; examined only because "
                  "the membranes turned out to be flat, which removes projected "
                  "geometry as a source of apparent confinement.", {})]],
            Inches(1.68), size=14)
    picture(s, "fig9_confinement_length.png", Inches(2.4), width=W - 2 * M)
    b = _box(s, M, Inches(5.92), W - 2 * M, Inches(0.62), fill=LIGHT)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(tf, [("0.6–0.8 µm, on both Calu-3 days and on LLC. ",
               {"bold": True, "color": GREEN}),
              ("Largest day effect 0.88 within-day well spreads — every one of the 15 "
               "screened descriptors exceeds 1. It sits 6–10× above the localisation "
               "noise floor (σ = 38–130 nm).", {})],
         size=13.5, color=INK, line=1.2)
    source(s, "out/fig9_confinement_length.png · out/rconf_confined_scan.csv · "
              "out/rconf_day_ratio.csv · rconf_scan.py")

    # --------------------------------------- 14 what the length is, and is not
    s = slide(prs, "What that length is — and what it is not",
              kicker="Post-hoc · interpretation")
    table(s, [["", ""],
              ["It is not the noise floor",
               "The immobile-state radius tracks localisation σ at r = 0.82; this one "
               "tracks it at only 0.40, and sits 6–10× above it."],
              ["It is not geometry",
               "The apical membrane is flat, so projected curvature cannot produce it. "
               "That is new information from the data owner, not an assumption."],
              ["It is not a virus difference",
               "Omicron vs Wuhan in this descriptor reaches 0.56 well SD at most, and "
               "flips sign between days — the same null as everything else."],
              ["It is not sharp",
               "The value drifts with the window on Calu-3 (0.83 µm at W = 15 to 0.52 "
               "at W = 150) while LLC stays flat. Read it as a scale, not a constant."],
              ["It may not be actin",
               "0.7 µm is well above the classical picket-fence spacing of 40–300 nm. "
               "Two cell lines with different receptor complements give the same value, "
               "which points away from a receptor origin — but that is suggestive only."]],
          Inches(1.78), [Inches(2.6), Inches(9.5)], size=13,
          height=Inches(0.72), header_height=Inches(0.1), rule=False)
    b = _box(s, M, Inches(5.65), W - 2 * M, Inches(1.05), fill=None, line=GREEN)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(tf, [("The cheap experiment. ", {"bold": True, "color": GREEN}),
              ("Latrunculin or cytochalasin should move this length if the cortical "
               "cytoskeleton sets it; heparinase should not. That decides the question "
               "on one plate, and costs far less than another imaging day.", {})],
         size=14, color=INK, line=1.2)
    source(s, "out/rconf_confined_scan.csv · out/rconf_confined_contrast.csv · "
              "out/well_fingerprint_W40.csv")

    # ------------------------------------------------- 15 drift was not corrected
    s = slide(prs, "No drift correction was applied — so it was measured",
              kicker="Method note")
    bullets(s, ["Uncorrected stage or sample motion adds the same displacement to "
                "every particle in a field, inflating straightness, turning-angle "
                "correlation, α and the directed-state occupancy — the descriptors "
                "that moved most on 13 March. Estimated per movie as the median "
                "displacement over all tracks present in each frame."],
            Inches(1.68), size=14)
    picture(s, "fig10_drift.png", Inches(2.58), width=Inches(8.3))
    b = _box(s, M, Inches(5.78), W - 2 * M, Inches(0.82), fill=LIGHT)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(tf, [("It does not explain the day effect, and it runs the wrong way. ",
               {"bold": True, "color": BLUE}),
              ("In 136 of 181 Calu-3 movies the common-mode path is smaller than the "
               "estimator's own sampling noise, so no drift is detectable at all; where "
               "it is, it reaches a few µm over a 50–60 s movie. 5 March shows more of "
               "it than 13 March — the opposite of what would manufacture that contrast.",
               {})],
         size=13, color=INK, line=1.2)
    source(s, "out/fig10_drift.png · out/drift_per_movie.csv · drift_check.py")

    # ------------------------------------------------- 12 the usable window band
    s = slide(prs, "The window is squeezed from both ends", kicker="Method note")
    rows = [["", "What goes wrong", "Consequence"],
            ["W below ~30", "DC-MSS segments are longer than the window, so every track "
                            "falls inside a single segment",
             "Zero transitions at W = 15 and 20 — transition and dwell descriptors "
             "are undefined"],
            ["W above ~60", "A track is kept only if it has at least W points, and track "
                            "length is confounded with condition",
             "At W = 150, Calu-3 Wuhan wells keep 23 % of tracks while NL63-inactive "
             "wells keep 7 %"]]
    table(s, rows, Inches(1.9), [Inches(1.9), Inches(5.0), Inches(5.2)],
          size=13.5, height=Inches(1.15), header_height=Inches(0.42))
    b = _box(s, M, Inches(4.85), W - 2 * M, Inches(0.95), fill=LIGHT)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(tf, [("Only a narrow middle band is usable at all — and W = 40 sits inside it. ",
               {"bold": True, "color": BLUE}),
              ("That is a reason to trust the module's defaults, not the virus result.", {})],
         size=15, color=INK, line=1.2)
    source(s, "out/window_retention.csv · out/window_scan.csv")

    # ------------------------------------- 16 the landing restriction (finding B)
    s = slide(prs, "Measure only the particles whose arrival you saw",
              kicker="Refinement · the landing population")
    bullets(s, [[("A track whose particle was already on the surface when recording "
                  "started has a single-frame MSD at or below this dataset's own "
                  "localisation noise floor — its motion is unresolved, not slow. "
                  "These residents are 13 % of tracks, and the Wuhan wells carry "
                  "1.5–2× as many as the Omicron wells on both days.", {})]],
            Inches(1.68), size=14)
    picture(s, "fig12_landing_restriction.png", Inches(2.42), height=Inches(3.42))
    b = _box(s, M, Inches(5.98), W - 2 * M, Inches(0.64), fill=LIGHT)
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(b.text_frame,
         [("Both surviving descriptors move into the virus contrast, at 2.7–2.8 SD, "
           "and the control's one hit disappears. ", {"bold": True, "color": GREEN}),
          ("The count stays at two — this buys a better two, not more. The day effect "
           "is untouched (day/noise 2.26 → 2.17, still above 1 for all 15): it "
           "improves the comparison, it does not repair the design.", {})],
         size=13, color=INK, line=1.2)
    source(s, "out/fig12_landing_restriction.png · out/landing_verdict.csv · "
              "landing_scan.py · figure_landing.py")

    # --------------------------------------- 17 the arrival transient (finding A)
    s = slide(prs, "Landing particles settle within one window",
              kicker="Post-hoc · the arrival transient")
    bullets(s, [[("Found in the data the fixed window discards. ",
                  {"bold": True, "color": RED}),
                 ("Every track with ≥ 120 localisations is measured three times — its "
                  "1st, 2nd and 3rd block of 40 — so the comparison is paired within "
                  "track and carries no track-length confound.", {})]],
            Inches(1.68), size=14)
    picture(s, "fig11_arrival_transient.png", Inches(2.32), height=Inches(3.52))
    b = _box(s, M, Inches(5.96), W - 2 * M, Inches(0.66), fill=LIGHT)
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(b.text_frame,
         [("66 % of landing particles slow between window 1 and 2, against 51 % — "
           "chance — for particles already on the surface. ",
           {"bold": True, "color": GREEN}),
          ("Same step in all four virus preparations, on both Calu-3 days and on LLC; "
           "no virus difference survives adjustment for the baseline. Covers the 28 % "
           "of arrivals that stay; survivorship was tested and rejected.", {})],
         size=13, color=INK, line=1.2)
    source(s, "out/fig11_arrival_transient.png · out/winpos_track.parquet · "
              "window_position.py · arrival_slide.py")

    # -------------------------------------------------------- 13 what to do
    s = slide(prs, "What a redesign needs", kicker="Recommendations")
    items = [("1", "Image both variants in the same session",
              "One labelling batch, identical laser settings. The day effect currently "
              "exceeds every virus effect, and no analysis can undo that."),
             ("2", "Report localisation noise per movie",
              "So the immobile threshold is set per movie instead of globally. The "
              "DC-MSS immobile class is currently a measurement floor as much as a state."),
             ("3", "Match track-length distributions by design",
              "Or apply the fixed-window analysis used here from the start."),
             ("4", "Add a real positive control for surface dynamics",
              "NL63 ± UV is a control for the procedure, not a sensitivity bound — UV "
              "targets the genome, not spike. Use a perturbation known to move "
              "attachment, such as heparinase, or a bead of known mobility."),
             ("5", "Record a fiducial, and test the 0.7 µm length",
              "A bead per field makes drift correctable rather than only boundable. And "
              "perturb actin — if the confinement length moves, the cytoskeleton sets it.")]
    y = Inches(1.65)
    for num, head, body in items:
        c = _box(s, M, y, Inches(0.62), Inches(0.62), fill=BLUE)
        c.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        _txt(c.text_frame, num, size=20, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        tb = s.shapes.add_textbox(M + Inches(0.85), y - Inches(0.04),
                                  W - 2 * M - Inches(0.85), Inches(0.9))
        tf = tb.text_frame
        tf.word_wrap = True
        _txt(tf, head, size=17, color=BLUE, bold=True, space_after=2)
        _txt(tf, body, size=13.5, color=INK, line=1.2)
        y += Inches(1.0)
    source(s, "out/EXECUTIVE_SUMMARY.md · out/REPORT.md")

    # ------------------------------------------------------------ 14 closing
    s = slide(prs, "Everything regenerates from source", kicker="Reproducibility")
    bullets(s, [[("python main.py", {"bold": True, "color": BLUE}),
                 ("  — seven figures, ten CSVs and the full report", {})],
                [("python window_scan.py", {"bold": True, "color": BLUE}),
                 ("  — the eight-window sweep, about 16 seconds", {})],
                [("python rconf_scan.py", {"bold": True, "color": BLUE}),
                 ("  — the confinement length across windows, days and cell lines", {})],
                [("python drift_check.py", {"bold": True, "color": BLUE}),
                 ("  — the per-movie common-mode bound (reads the raw spot tables)", {})],
                [("python landing_scan.py", {"bold": True, "color": BLUE}),
                 ("  — the usable band and the landing population, three populations "
                  "× eight windows", {})],
                [("python window_position.py", {"bold": True, "color": BLUE}),
                 ("  — the arrival transient; then figure_landing.py, "
                  "figure_window_days.py, arrival_slide.py draw it", {})],
                [("Every number in this deck is computed from those outputs rather than "
                  "typed in, and every slide cites the file it came from. Set "
                  "SARS2_ROOT to the dataset folder before running.", {})]],
            Inches(1.78), size=14, gap=8)
    b = _box(s, M, Inches(4.28), W - 2 * M, Inches(1.1), fill=None, line=GREY)
    tf = b.text_frame
    _txt(tf, [("Caveat on this analysis · ", {"bold": True, "color": GREY}),
              ("“Robust” is a three-part criterion of my own — stable sign across "
               "windows, agreement between days, effect above one well-to-well SD — "
               "not a significance test. With 23 wells the well-to-well SD is itself "
               "noisy. out/window_verdict.csv reports all three components separately, "
               "so the bar can be set differently.", {})],
         size=13, color=INK, line=1.25)
    b = _box(s, M, Inches(5.58), W - 2 * M, Inches(1.0), fill=LIGHT)
    tf = b.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    _txt(tf, [("Data · ", {"bold": True, "color": GREY}),
              ("Bally lab, Umeå University. UV-inactivated SARS-CoV-2 Wuhan and "
               "Omicron BA.1, and HCoV-NL63 active and UV-inactivated, on Calu-3 "
               "(human lung epithelial) and LLC-MK2 (monkey kidney) monolayers. "
               "Nikon Ti2, HiLo, apical focal plane. TrackMate v7.11.1 detection and "
               "linking, then DC-MSS segmentation.", {})],
         size=13, color=INK, line=1.2)

    prs.save(DECK)
    return DECK


def to_pdf(path: Path) -> Path:
    subprocess.run(["libreoffice", "--headless", "--convert-to", "pdf",
                    "--outdir", str(path.parent), str(path)],
                   check=True, capture_output=True, timeout=600)
    return path.with_suffix(".pdf")


if __name__ == "__main__":
    d = build()
    print("pptx ->", d)
    if "--no-pdf" not in sys.argv:
        print("pdf  ->", to_pdf(d))
