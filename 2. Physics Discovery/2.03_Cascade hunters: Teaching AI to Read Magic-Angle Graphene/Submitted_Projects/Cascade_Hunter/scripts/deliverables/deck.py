"""Cascade Hunter pitch deck (16:9, six slides, speaker notes = the two-minute script)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LOGO = DOCS / "SAAR_Lab_Logo.png"
REPO = "github.com/SAAR-Lab/cascade-hunters"

FONT = "Inter"
NAVY = "0B1F3A"
NAVY2 = "132C52"
INK = "1B2B40"
MUTED = "5B6B7F"
LINE = "D9E2EC"
PALE = "F4F7FB"
BLUE = "1F7AE0"
CYAN = "3BC9DB"
GREEN = "2F9E44"
ORANGE = "E8590C"
VIOLET = "6741D9"
WHITE = "FFFFFF"
N = 6

NOTES = [
    "At about 1.1 degrees, two graphene sheets produce a striking sequence of spectral jumps called a cascade. "
    "Physicists can simulate cascades, but nobody knows which simulation matches which real sample. "
    "Cascade Hunter answers that from the microscope map alone.",
    "Each map hides three numbers: twist angle, screening and tunnelling ratio. Between theory and measurement the "
    "microscope distorts everything: gate calibration, broadening, tip gating and noise. So we treat every map as "
    "the output of a known simulator, not as a label for a black-box classifier.",
    "Cascade Hunter proposes candidates with a gate-map table search over all 86 theory nodes. For each one it "
    "re-renders the noise-free current and fits the instrument, including a scale for every gate column. "
    "Calibrated probabilities then pick the answer with the best expected near-hit score. Blocking checks run first: "
    "our operator matches the official generator to 3 times 10 to the minus 14.",
    "On the 60 official development maps we score 0.975 weighted near-hit, against 0.833 for the baseline. Easy and "
    "medium are perfect; hard is 95 percent near and 90 percent exact. The truth has the lowest misfit on 59 of 60 "
    "maps. All 240 hidden maps are predicted with uncertainties.",
    "The same engine fits real STM maps blind. On the Wong 2020 device it finds theta 1.08 degrees against 1.06 "
    "measured, with epsilon 4 and tunnelling ratio 0.7 at both resolutions; on the same device at 0.2 kelvin epsilon and the ratio are the same and theta moves to 1.00.",
    "We also measured our limits. At the assumed QMC parameters the fast IPT solver narrows the pinned windows by 40 percent "
    "against QMC. On QMC-made maps we get the tunnelling ratio right every time, but epsilon comes out three units "
    "too high, and the misfit flags it. Everything is reproducible from the public repository. Thank you.",
]


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def rect(slide, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None, lw=0.75):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
    else:
        s.line.fill.background()
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    style = s._element.find(qn("p:style"))  # theme style adds a shadow in LibreOffice
    if style is not None:
        s._element.remove(style)
    return s


def text(slide, x, y, w, h, runs, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.1, space_after=0):
    """runs: a string, or a list of paragraphs; each paragraph a string or a list of (text, {overrides})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        for seg in (para if isinstance(para, list) else [(para, {})]):
            t, o = seg if isinstance(seg, tuple) else (seg, {})
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", FONT)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def picture(slide, path, x, y, w=None, h=None):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def aspect(path) -> float:
    with Image.open(path) as im:
        return im.height / im.width


def chrome(slide, i, kicker, title):
    """Light content slide: kicker, title, accent rule, footer."""
    rect(slide, 0, 0, 13.333, 7.5, fill=WHITE)
    rect(slide, 0, 0, 0.12, 7.5, fill=BLUE)
    text(slide, 0.6, 0.38, 9, 0.3, kicker.upper(), size=11, color=BLUE, bold=True)
    text(slide, 0.6, 0.66, 11.2, 0.7, title, size=30, color=NAVY, bold=True)
    picture(slide, LOGO, 12.28, 0.34, w=0.62)
    rect(slide, 0.6, 7.02, 12.13, 0.012, fill=LINE)
    text(slide, 0.6, 7.1, 8, 0.25, [[("Cascade Hunter", {"bold": True, "color": NAVY}),
                                     ("  ·  SAAR Lab  ·  MIC Hackathon 3, Dec 2026", {})]], size=9.5, color=MUTED)
    text(slide, 11.73, 7.1, 1.0, 0.25, f"{i:02d} / {N:02d}", size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)


def card(slide, x, y, w, h, accent, title, body, title_size=14, body_size=12.5, fill=PALE):
    rect(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(slide, x, y + 0.18, 0.07, h - 0.36, fill=accent)
    text(slide, x + 0.3, y + 0.2, w - 0.5, 0.4, title, size=title_size, color=accent, bold=True)
    text(slide, x + 0.3, y + 0.62, w - 0.5, h - 0.75, body, size=body_size, color=INK, spacing=1.12,
         space_after=4)


# ------------------------------------------------------------------ slides
def s1_title(prs, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, 13.333, 7.5, fill=NAVY)
    # hero image, right, framed
    hx, hy, hs = 7.55, 0.85, 5.3
    rect(s, hx - 0.08, hy - 0.08, hs + 0.16, hs + 0.16, fill=NAVY2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.03)
    picture(s, figs["hero"], hx, hy, w=hs, h=hs)
    text(s, hx, hy + hs + 0.2, hs, 0.3, "Real STM map, Wong 2020: dI/dV against bias and gate", size=10,
         color="8FA3BF", align=PP_ALIGN.CENTER)
    picture(s, LOGO, 0.75, 0.6, w=0.95)
    text(s, 1.9, 0.78, 5, 0.6, [[("SAAR Lab", {"bold": True, "color": WHITE, "size": 14})],
                                [("SYNTHI AI Advanced Research Lab", {"color": "8FA3BF", "size": 10.5})]])
    text(s, 0.75, 2.05, 6.5, 0.3, "MIC HACKATHON 3  ·  CHALLENGE 2.3  ·  CASCADE HUNTERS", size=11.5, color=CYAN,
         bold=True)
    text(s, 0.75, 2.4, 6.6, 1.0, "Cascade Hunter", size=50, color=WHITE, bold=True)
    text(s, 0.75, 3.45, 6.4, 1.0, "Reading the physics behind magic-angle graphene spectra, by re-rendering them",
         size=19, color="C9D6E8", spacing=1.15)
    kpis = [("0.975", "dev near-hit score", "baseline 0.833"), ("240", "hidden maps", "predicted with σ"),
            ("1.08°", "blind twist fit", "1.06° measured")]
    for k, (big, l1, l2) in enumerate(kpis):
        x = 0.75 + k * 2.2
        rect(s, x, 4.95, 2.0, 1.45, fill=NAVY2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
        text(s, x + 0.2, 5.07, 1.7, 0.6, big, size=27, color=CYAN, bold=True)
        text(s, x + 0.2, 5.67, 1.7, 0.6, [[(l1, {"color": WHITE, "bold": True})], [(l2, {"color": "8FA3BF"})]],
             size=10.5)
    text(s, 0.75, 6.85, 6.5, 0.3, REPO, size=11, color="8FA3BF")


def s2_problem(prs, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 2, "The inverse problem", "Which theory made this map?")
    text(s, 0.6, 1.42, 11.6, 0.5,
         [[("Every cascade hides three numbers: ", {}), ("twist angle θ, screening ε, tunnelling ratio w₀/w₁.",
                                                       {"bold": True, "color": NAVY})]], size=16, color=INK)
    w = 10.9
    picture(s, figs["story"], (13.333 - w) / 2, 1.95, w=w)
    h = w * aspect(figs["story"])
    y = 1.95 + h + 0.15
    w = 12.13
    caps = [(VIOLET, "Theory", "86 IPT cascades on a grid: θ\u00a01.00\u20111.10°, ε\u00a04\u201110, w₀/w₁\u00a00.7\u20110.9."),
            (ORANGE, "The microscope", "Unknown gate calibration, broadening, tip gating, transmission, noise."),
            (BLUE, "Real samples", "Five published experiments. Nobody knows which theory point they are.")]
    cw = (w - 0.4) / 3
    for k, (c, t, b) in enumerate(caps):
        card(s, 0.6 + k * (cw + 0.2), y, cw, 7.02 - y - 0.2, c, t, b, body_size=12.5)


def s3_method(prs, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 3, "Our approach", "Reproduce, then rank")
    text(s, 0.6, 1.42, 11.6, 0.4, [[("We do not guess the cascade: ", {}), ("we re-render it, and keep the candidate "
         "that reproduces the measurement.", {"bold": True, "color": NAVY})]], size=16)
    fig = figs["pipeline_body"]
    w = 12.13
    h = w * aspect(fig)
    picture(s, fig, 0.6, 1.95 + (5.0 - h) / 2, w=w)


def s4_results(prs, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 4, "Task 2 · identify (scored)", "0.975 on the official development maps")
    # KPI card
    rect(s, 0.6, 1.6, 3.6, 5.15, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    text(s, 0.9, 1.9, 3.0, 0.3, "WEIGHTED NEAR-HIT", size=11, color=CYAN, bold=True)
    text(s, 0.9, 2.25, 3.2, 1.1, "0.975", size=60, color=WHITE, bold=True)
    text(s, 0.9, 3.35, 3.0, 0.4, "60 dev maps, official scorer", size=12, color="C9D6E8")
    rect(s, 0.9, 3.95, 3.0, 0.012, fill="2F4A72")
    text(s, 0.9, 4.15, 3.0, 0.3, "STARTER-KIT BASELINE", size=11, color="8FA3BF", bold=True)
    text(s, 0.9, 4.45, 3.0, 0.7, "0.833", size=34, color="8FA3BF", bold=True)
    text(s, 0.9, 5.4, 3.0, 1.1, "Scored 1 : 2 : 3 for easy : medium : hard. The 240-map test score is not "
                                "public yet, so we claim none.", size=10.5, color="8FA3BF", spacing=1.15)
    # bars
    x0, bx, bw = 4.65, 6.05, 2.85
    text(s, x0, 1.6, 5, 0.3, "HIT RATE BY DIFFICULTY", size=11, color=MUTED, bold=True)
    leg = [(BLUE, "near hit"), ("9EC5F4", "exact hit")]
    for k, (c, t) in enumerate(leg):
        rect(s, x0 + 2.9 + k * 1.25, 1.66, 0.18, 0.18, fill=c)
        text(s, x0 + 3.15 + k * 1.25, 1.6, 1.0, 0.3, t, size=10.5, color=MUTED)
    rows = [("Easy", 1.00, 1.00), ("Medium", 1.00, 1.00), ("Hard", 0.95, 0.90)]
    for k, (lab, near, exact) in enumerate(rows):
        y = 2.2 + k * 1.05
        text(s, x0, y + 0.08, 1.3, 0.4, lab, size=15, color=NAVY, bold=True)
        for j, (v, c) in enumerate(((near, BLUE), (exact, "9EC5F4"))):
            yy = y + j * 0.36
            rect(s, bx, yy, bw, 0.28, fill="EDF2F8")
            rect(s, bx, yy, bw * v, 0.28, fill=c)
            text(s, bx + bw + 0.12, yy - 0.02, 0.8, 0.3, f"{v:.0%}", size=12, color=NAVY, bold=(j == 0))
    # proof points
    px, pw = 4.65, 4.95
    pts = [("59 / 60", "dev maps where the true cascade has the lowest misfit (margin ≥ ×3.1)"),
           ("3 × 10⁻¹⁴", "difference between our operator and the official generator (gate G1)"),
           ("1 miss", "an optimisation stall, not ambiguity: a rescue step now fixes it")]
    for k, (big, small) in enumerate(pts):
        y = 5.4 + k * 0.5
        text(s, px, y, pw, 0.45, [[(big + "  ", {"bold": True, "color": BLUE, "size": 14}), (small, {})]],
             size=11.5, color=INK)
    card(s, 9.85, 1.6, 2.88, 5.15, GREEN, "Submitted",
         ["240 hidden maps predicted with θ, ε, w₀/w₁ and σ.", "",
          "submissions/hunter_test.csv", "",
          "Rebuilt end to end by GitHub Actions: 15 shards, ~1 h."], body_size=12)


def s5_real(prs, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 5, "Task 3 · real samples, fitted blind", "Same engine, real STM maps")
    img = figs["wong"]
    w = 8.15
    picture(s, img, 0.6, 1.45, w=w)
    h = w * aspect(img)
    text(s, 0.6, 1.45 + h + 0.05, w, 0.3, "Wong 2020, fig. 1c (6 K): data, best IPT node, residual", size=10,
         color=MUTED)
    # table
    ty = 1.45 + h + 0.45
    cols = [("Map", 3.15), ("T", 0.75), ("θ  /  ε  /  w₀/w₁", 2.4), ("measured θ", 1.85)]
    data = [("Wong 2020, low res", "6 K", "1.08 / 4 / 0.7", "1.06°", True),
            ("Wong 2020, high res", "6 K", "1.08 / 4 / 0.7", "1.06°", True),
            ("Oh 2021 Dev. B (same device)", "0.2 K", "1.00 / 4 / 0.7", "1.06°", True),
            ("Oh 2021 Dev. A (strained)", "0.2 K", "1.10 / 5 / 0.8", "1.13°", False)]
    x = 0.6
    rh = 0.36
    rect(s, 0.6, ty, w, rh, fill=NAVY)
    for (c, cw) in cols:
        text(s, x + 0.12, ty + 0.07, cw, rh, c, size=11, color=WHITE, bold=True)
        x += cw
    for r, row in enumerate(data):
        y = ty + rh * (r + 1)
        rect(s, 0.6, y, w, rh, fill=PALE if r % 2 == 0 else WHITE)
        x = 0.6
        for k, (c, cw) in enumerate(cols):
            text(s, x + 0.12, y + 0.07, cw, rh, row[k], size=11.5,
                 color=(NAVY if (k == 2 and row[4]) else INK), bold=(k == 2 and row[4]))
            x += cw
    cx, cw2 = 9.05, 3.68
    card(s, cx, 1.45, cw2, 1.7, BLUE, "Consistent device",
         "ε = 4 and w₀/w₁ = 0.7 on all three maps of the Wong device, at 6 K and at 0.2 K.", body_size=12)
    card(s, cx, 3.3, cw2, 1.7, GREEN, "Twist to about ±0.04°",
         "Blind θ = 1.08° at 6 K for 1.06° measured, read only after the fit; 1.00° on the same device at 0.2 K.", body_size=12)
    card(s, cx, 5.15, cw2, 1.65, ORANGE, "Where it breaks",
         "Electron side and charge neutrality: the grid lacks the dip at the Fermi level seen in the data.", body_size=12)


def s6_limits(prs, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 6, "Honest limits", "We measured the theory's bias, and our own")
    cw, ch_, y = 3.93, 3.05, 1.6
    items = [
        (VIOLET, "IPT vs QMC, same assumed point",
         [[("40 % ", {"bold": True, "color": VIOLET, "size": 22}), ("narrower pinned windows", {})], "",
          "We ran the fast IPT solver at the assumed point of the QMC reference: total window width 1.55 vs 2.60. "
          "A fitted ε is biased upward."]),
        (ORANGE, "Blind test on QMC maps",
         [[("+3 ", {"bold": True, "color": ORANGE, "size": 22}), ("on ε   ", {}),
           ("8/8 ", {"bold": True, "color": GREEN, "size": 22}), ("w₀/w₁", {})], "",
          "Decision 1.02 / 9 / 0.8 for an assumed QMC point 1.05 / 6 / 0.8. Misfits 1000× higher than on-grid "
          "maps flag the mismatch."]),
        (BLUE, "Missing physics, narrowed",
         ["Excluded by direct test: feedback, tip band bending, strain ≤ 0.15 %, temperature, f-f hopping.", "",
          "Left: band asymmetry beyond THF (untested), an ordered state (K-IVC gap at 0.2 K), or a local tip / AA-site effect."]),
    ]
    for k, (c, t, b) in enumerate(items):
        card(s, 0.6 + k * (cw + 0.17), y, cw, ch_, c, t, b, body_size=12.5)
    # closing band
    by = 4.95
    rect(s, 0.6, by, 12.13, 1.8, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(s, 0.95, by + 0.25, 8.4, 0.5, "Open, reproducible, end to end", size=19, color=WHITE, bold=True)
    text(s, 0.95, by + 0.75, 8.6, 0.35, REPO, size=14, color=CYAN, bold=True)
    text(s, 0.95, by + 1.13, 8.6, 0.35, 'pip install -e ".[hunt]"  &&  bash scripts/run_all.sh', size=12,
         color="C9D6E8", )
    text(s, 9.3, by + 0.3, 3.2, 1.1, "Thank you", size=30, color=WHITE, bold=True, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE)


def build(out: Path, figs: dict) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
    for f in (s1_title, s2_problem, s3_method, s4_results, s5_real, s6_limits):
        f(prs, figs)
    for slide, note in zip(prs.slides, NOTES):
        slide.notes_slide.notes_text_frame.text = note
    prs.core_properties.title = "Cascade Hunter"
    prs.core_properties.author = "SAAR Lab"
    prs.save(out)
    return out
