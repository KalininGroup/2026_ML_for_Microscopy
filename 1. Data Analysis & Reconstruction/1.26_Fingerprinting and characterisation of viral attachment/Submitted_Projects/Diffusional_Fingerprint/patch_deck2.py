"""Second pass: strip the text-only slides back, and swap in the new
four-panel residents figure on slide 8.

    slide 3  - 3 example descriptors per column instead of all 15
    slide 5  - three short statements instead of two prose columns
    slide 6  - three short statements instead of two prose columns
    slide 8  - out/F7_residents_v2.png, enlarged; prose reduced to one line

    python patch_deck2.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DECK = OUT / "SARS2_fingerprinting_submission.pptx"

FONT = "Arial"
BLUE = RGBColor(0x1B, 0x13, 0xBF)
GREY = RGBColor(0x66, 0x66, 0x66)
INK = RGBColor(0x19, 0x19, 0x19)
IN = 914400
SLIDE_W = 13.3333


def find(slide, startswith):
    hits = [sh for sh in slide.shapes
            if sh.has_text_frame and sh.text_frame.text.strip().startswith(startswith)]
    if len(hits) != 1:
        raise LookupError(f"{startswith!r} matched {len(hits)}")
    return hits[0]


def drop(shape):
    shape._element.getparent().remove(shape._element)


def retext(shape, lines, size, *, bold=False, color=INK, space_after=3):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.clear()
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size, r.font.bold = FONT, Pt(size), bold
        r.font.color.rgb = color


def statement(slide, left, top, width, head, sub,
              head_size=17, sub_size=12):
    box = slide.shapes.add_textbox(Emu(int(left * IN)), Emu(int(top * IN)),
                                   Emu(int(width * IN)), Emu(int(1.9 * IN)))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.space_after = Pt(6)
    r = p.add_run()
    r.text = head
    r.font.name, r.font.size, r.font.bold = FONT, Pt(head_size), True
    r.font.color.rgb = BLUE
    p = tf.add_paragraph()
    r = p.add_run()
    r.text = sub
    r.font.name, r.font.size, r.font.bold = FONT, Pt(sub_size), False
    r.font.color.rgb = INK
    return box


COLS = [(0.62, 3.70), (4.95, 3.70), (9.28, 3.70)]


def main() -> None:
    prs = Presentation(DECK)
    s3, s5, s6, s8 = [list(prs.slides)[i] for i in (2, 4, 5, 7)]

    # ---------------- slide 3 : examples only ---------------------------
    retext(find(s3, "A well's fingerprint"), [
        "15 numbers per track, by two routes that never share a step."], 14)

    retext(find(s3, "log MSD, 1 frame"), [
        "radius of gyration \u2014 how large a region it explores",
        "\u03b1 \u2014 confined, free, or directed",
        "straightness \u2014 net displacement \u00f7 path length",
    ], 14, space_after=10)
    more = s3.shapes.add_textbox(Emu(int(0.72 * IN)), Emu(int(4.75 * IN)),
                                 Emu(int(5.70 * IN)), Emu(int(0.4 * IN)))
    retext(more, ["\u2026 and six more"], 12, color=GREY)

    retext(find(s3, "time fraction immobile"), [
        "time fraction immobile / confined / free / directed",
        "switching rate \u2014 state changes per second",
        "fraction multi-state \u2014 tracks that visit more than one",
    ], 14, space_after=10)
    more2 = s3.shapes.add_textbox(Emu(int(6.92 * IN)), Emu(int(4.75 * IN)),
                                  Emu(int(5.70 * IN)), Emu(int(0.4 * IN)))
    retext(more2, ["\u2026 and the other three"], 12, color=GREY)

    retext(find(s3, "A well is one chamber"), [
        "A well \u2014 one chamber, one monolayer, one independent sample \u2014 is the unit "
        "of replication. There are 23."], 13.5, bold=True)

    # ---------------- slide 5 : three statements ------------------------
    retext(find(s5, "Before a single descriptor"),
           ["Why every track is cut to the same number of localisations."], 14)
    drop(find(s5, "The problem"))
    drop(find(s5, "Why it is not free"))
    for (l, w), (head, sub) in zip(COLS, [
        ("Length is a signal",
         "Immobile particles keep long tracks. Mobile ones leave the frame."),
        ("So we cut every track",
         "To its first W localisations. Anything shorter is dropped."),
        ("The cut moves the answer",
         "So we test eight lengths, 15 to 150, and keep only what holds at all of them."),
    ]):
        statement(s5, l, 2.90, w, head, sub)
    retext(find(s5, "The window is squeezed"),
           ["Usable band: W = 15 to 80. Below it the state descriptors are undefined; "
            "above it too few tracks survive. W = 40 sits inside."], 13.5, bold=True)

    # ---------------- slide 6 : three statements ------------------------
    retext(find(s6, "The imaging day ruled out"),
           ["Each day on its own already contains everything the comparison needs."], 14)
    drop(find(s6, "The design that makes this fair"))
    drop(find(s6, "The two contrasts"))
    for (l, w), (head, sub) in zip(COLS, [
        ("Compare within one day",
         "Both Calu-3 days carry the same contrasts in replicate wells."),
        ("30 pairs, measured twice",
         "15 descriptors \u00d7 2 contrasts, on each day, at every window."),
        ("73 % flip sign",
         "Large on one day, gone on the next."),
    ]):
        statement(s6, l, 2.70, w, head, sub)
    retext(find(s6, "73 % of the measured effects"),
           ["Only 3 of the 30 pairs keep their sign everywhere. Size is not evidence "
            "here."], 13.5, bold=True)

    # ---------------- slide 8 : new figure ------------------------------
    retext(find(s8, "A resident's single-frame MSD"),
           ["Residents are already on the surface at frame 0 \u2014 unresolved, not slow. "
            "And they are not spread evenly across conditions."], 13)
    # the figure is self-labelling, so the conclusion block gives up its space
    drop(find(s8, "Wuhan wells carry"))
    for sh in list(s8.shapes):                       # its accent rule
        if sh.shape_type == 1 and abs(sh.top / IN - 5.50) < 0.01:
            drop(sh)
    for sh in list(s8.shapes):
        if sh.shape_type == 13:
            drop(sh)
    img = OUT / "F7_residents_v2.png"
    w_px, h_px = Image.open(img).size
    top, max_h = 2.05, 4.45
    h = max_h
    w = h * w_px / h_px
    s8.shapes.add_picture(str(img), Emu(int((SLIDE_W - w) / 2 * IN)),
                          Emu(int(top * IN)), Emu(int(w * IN)), Emu(int(h * IN)))
    retext(find(s8, "Source \u00b7 out/F7"),
           ["Source \u00b7 out/F7_residents_v2.png \u00b7 out/landing_verdict.csv \u00b7 "
            "landing_scan.py"], 10.5, color=GREY)

    prs.save(DECK)
    print(f"patched - figure placed {w:.2f} x {h:.2f} in")


if __name__ == "__main__":
    main()
