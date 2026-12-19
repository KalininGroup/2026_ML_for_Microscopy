"""Fill the three slides whose figures were removed by hand.

Slide 3 - the 15 descriptors, as two lists
Slide 5 - what the fixed window does, as prose
Slide 6 - how the within-day comparison is set up, as prose

Operates on out/SARS2_fingerprinting_submission.pptx in place.
A backup must already exist (out/..._BACKUP.pptx).

    python patch_deck.py
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
DECK = HERE / "out" / "SARS2_fingerprinting_submission.pptx"

FONT = "Arial"
BLUE = RGBColor(0x1B, 0x13, 0xBF)
RED = RGBColor(0xC0, 0x1C, 0x38)
GREY = RGBColor(0x66, 0x66, 0x66)
INK = RGBColor(0x19, 0x19, 0x19)
IN = 914400


def find(slide, startswith):
    """The one text shape whose text starts with this string."""
    hits = [sh for sh in slide.shapes
            if sh.has_text_frame and sh.text_frame.text.strip().startswith(startswith)]
    if len(hits) != 1:
        raise LookupError(f"{startswith!r} matched {len(hits)} shapes")
    return hits[0]


def retext(shape, lines, size, *, bold=False, color=INK, space_after=3,
           keep_size=False):
    """Replace a shape's text, one paragraph per line."""
    tf = shape.text_frame
    tf.word_wrap = True
    tf.clear()
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        if not keep_size:
            r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color


def blocks(slide, left, top, width, items, head_size=13, body_size=11.5):
    """A column of (heading, body) pairs in one textbox."""
    box = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(int(2.9 * IN)))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    first = True
    for head, body in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_before = Pt(0 if first else 9)
        p.space_after = Pt(2)
        r = p.add_run()
        r.text = head
        r.font.name, r.font.size, r.font.bold = FONT, Pt(head_size), True
        r.font.color.rgb = BLUE

        p = tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = body
        r.font.name, r.font.size, r.font.bold = FONT, Pt(body_size), False
        r.font.color.rgb = INK
    return box


def main() -> None:
    prs = Presentation(DECK)
    s3, s5, s6 = [list(prs.slides)[i] for i in (2, 4, 5)]

    # ---------------- slide 3 -------------------------------------------
    # typo in the two column headers, keeping the 24 pt the user chose
    for old, new in (("Nine Discriptors from Coordinates Alone",
                      "Nine Descriptors from Coordinates Alone"),
                     ("Six Discriptors from the Measured State Sequence",
                      "Six Descriptors from the Measured State Sequence")):
        retext(find(s3, old), [new], None, keep_size=True)

    # intro no longer needs to name examples - the lists do that now
    retext(find(s3, "A well's fingerprint"), [
        "A well's fingerprint is 15 numbers per track, averaged over the well. Nine are "
        "computed straight from the x\u2013y coordinates. Six are read off the DC-MSS "
        "motion-state sequence. The two hands share no intermediate step, so a fault in "
        "the segmentation cannot manufacture the coordinate numbers."], 13)

    left = find(s3, "For Example:")
    left.left, left.top = Emu(int(0.72 * IN)), Emu(int(3.30 * IN))
    left.width, left.height = Emu(int(5.70 * IN)), Emu(int(2.10 * IN))
    retext(left, [
        "log MSD, 1 frame \u2014 how far a particle moves in one frame",
        "log radius of gyration \u2014 how large a region the track explores",
        "\u03b1 (anomalous exponent) \u2014 1 = free, below = confined, above = directed",
        "MSD(8) / MSD(1) \u2014 how fast that exploration grows over 8 frames",
        "asphericity \u2014 shape of the region: 0 = circular, 1 = a straight line",
        "straightness \u2014 net displacement \u00f7 path length",
        "turning-angle correlation \u2014 does it keep going, or reverse?",
        "non-Gaussian parameter \u2014 does the track mix fast and slow phases?",
        "localisation noise \u03c3 \u2014 the measurement floor, from the stillest 5 % of tracks",
    ], 11.5, space_after=2)

    right = find(s3, "Get other discriptors here")
    right.left, right.top = Emu(int(6.92 * IN)), Emu(int(3.30 * IN))
    right.width, right.height = Emu(int(5.70 * IN)), Emu(int(2.10 * IN))
    retext(right, [
        "time fraction immobile",
        "time fraction confined",
        "time fraction free",
        "time fraction directed",
        "            \u2514 the four sum to 1",
        "state-switching rate \u2014 state changes per second",
        "fraction multi-state \u2014 share of tracks visiting more than one state",
    ], 11.5, space_after=4)

    retext(find(s3, "Source \u00b7 out/F2"),
           ["Source \u00b7 spotfp.py (coordinates) \u00b7 sarsfp.py (states) \u00b7 "
            "out/well_fingerprint_W40.csv"], 10.5, color=GREY)

    # ---------------- slide 5 -------------------------------------------
    blocks(s5, int(0.62 * IN), int(2.62 * IN), int(5.80 * IN), [
        ("The problem",
         "Track length is not neutral. An immobile particle stays in frame and keeps a "
         "long track; a mobile one leaves. Track length then differs several-fold "
         "between conditions \u2014 so comparing per-well averages partly compares how long "
         "the tracks happened to be."),
        ("What the window does",
         "Every track is truncated to its first W localisations, and tracks shorter than "
         "W are dropped. Length is now identical by construction, and can no longer "
         "carry a signal."),
    ])
    blocks(s5, int(6.80 * IN), int(2.62 * IN), int(5.80 * IN), [
        ("Why it is not free",
         "The same tracks give a different answer at every W. On one fixed set of 19,706 "
         "tracks, the radius of gyration rises by 0.13 log units from W = 15 to W = 150, "
         "and \u03b1 falls by 0.06. Longer windows also cost tracks: 63 % survive at "
         "W = 40, only 17 % at W = 150."),
        ("So we never pick one W",
         "Everything is recomputed at eight values \u2014 15, 20, 30, 40, 60, 80, 100 and "
         "150. A result counts only if it holds across all of them."),
    ])
    retext(find(s5, "Source \u00b7 out/F4"),
           ["Source \u00b7 out/window_retention.csv \u00b7 out/window_scan.csv \u00b7 "
            "window_scan.py \u00b7 build_windows.py"], 10.5, color=GREY)

    # ---------------- slide 6 -------------------------------------------
    blocks(s6, int(0.62 * IN), int(2.40 * IN), int(5.80 * IN), [
        ("The design that makes this fair",
         "Both Calu-3 days carry the same two contrasts in replicate wells. So each "
         "contrast can be measured twice \u2014 once inside each day, never across them \u2014 "
         "and the imaging day never enters the comparison. Two independent answers to "
         "the same question."),
        ("The test",
         "A real virus difference must point the same way both times. If the two days "
         "disagree about the direction, there is nothing there to measure."),
    ])
    blocks(s6, int(6.80 * IN), int(2.40 * IN), int(5.80 * IN), [
        ("The two contrasts",
         "Omicron BA.1 vs Wuhan, on Calu-3. And NL63 active vs UV-inactivated, which is "
         "a control for the inactivation procedure rather than a second virus pair."),
        ("What gets counted",
         "15 descriptors \u00d7 2 contrasts = 30 pairs. Each one is measured on both days "
         "and at every window inside the usable band, so a pair has to survive roughly "
         "a dozen separate chances to change its mind."),
    ])
    retext(find(s6, "Source \u00b7 out/F5"),
           ["Source \u00b7 out/landing_scan.csv \u00b7 out/window_verdict.csv \u00b7 "
            "analyze.py \u00b7 window_scan.py"], 10.5, color=GREY)

    prs.save(DECK)
    print("patched", DECK.name)


if __name__ == "__main__":
    main()
