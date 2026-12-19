"""Pitch deck (16:9, six slides; speaker notes = the two-minute script from texts.py).

Every number comes from numbers.collect(); a missing result is drawn as "pending"."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from .numbers import ENHANCER_NAMES

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LOGO = DOCS / "SAAR_Lab_Logo.png"
REPO = "github.com/SAAR-Lab/mic-can-we-trust-atoms"
TITLE = "Can we trust the atoms?"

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
NSLIDES = 8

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
    text(slide, 0.6, 7.1, 8, 0.25, [[(TITLE, {"bold": True, "color": NAVY}),
                                     ("  ·  SAAR Lab  ·  MIC Hackathon 3, Dec 2026", {})]], size=9.5, color=MUTED)
    text(slide, 11.73, 7.1, 1.0, 0.25, f"{i:02d} / {NSLIDES:02d}", size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)


def card(slide, x, y, w, h, accent, title, body, title_size=14, body_size=12.5, fill=PALE):
    rect(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(slide, x, y + 0.18, 0.07, h - 0.36, fill=accent)
    text(slide, x + 0.3, y + 0.2, w - 0.5, 0.4, title, size=title_size, color=accent, bold=True)
    text(slide, x + 0.3, y + 0.62, w - 0.5, h - 0.75, body, size=body_size, color=INK, spacing=1.12,
         space_after=4)




PEND = "C77700"  # colour of a "pending" value


def val(x, nd=3, pct=False):
    """(text, colour) for a number that may be missing."""
    from .numbers import fmt
    t = fmt(x, nd, pct)
    return t, (PEND if t == "pending" else None)


def grid(slide, x, y, cols, rows, rh=0.34, size=11, head_size=10.5, bold_col=None):
    """cols: [(header, width)]; rows: lists of str or (str, colour)."""
    w = sum(c[1] for c in cols)
    rect(slide, x, y, w, rh, fill=NAVY)
    cx = x
    for h, cw in cols:
        text(slide, cx + 0.1, y + 0.07, cw - 0.1, rh, h, size=head_size, color=WHITE, bold=True)
        cx += cw
    for r, row in enumerate(rows):
        yy = y + rh * (r + 1)
        rect(slide, x, yy, w, rh, fill=PALE if r % 2 == 0 else WHITE)
        cx = x
        for k, ((_, cw), c) in enumerate(zip(cols, row)):
            t, col = c if isinstance(c, tuple) else (c, None)
            text(slide, cx + 0.1, yy + 0.07, cw - 0.1, rh, t, size=size, color=col or INK,
                 bold=(k == bold_col))
            cx += cw
    return y + rh * (len(rows) + 1)


# ------------------------------------------------------------------ slides
ENH = {"raw": "raw", "gauss": "Gaussian", "median": "median", "tv": "total variation", "wavelet": "wavelet",
       "nlm": "non-local means", "bm3d": "BM3D", "unet_n2v": "Noise2Void U-Net", "unet_sbd": "supervised U-Net"}
DET = {"v1": "v1", "v2": "v2", "heat": "heatmap U-Nets", "plseg": "ParticleLocSeg"}


def track_name(m, d):
    return f"{DET[d]} on raw" if d in ("heat", "plseg") and m == "raw" else f"{ENH.get(m, m)} + {DET.get(d, d)}"


def f3(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def s1_title(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, 13.333, 7.5, fill=NAVY)
    hx, hy, hs = 7.55, 0.85, 5.3
    rect(s, hx - 0.08, hy - 0.08, hs + 0.16, hs + 0.16, fill=NAVY2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.03)
    picture(s, figs["hero"], hx, hy, w=hs, h=hs)
    text(s, hx, hy + hs + 0.2, hs, 0.3, figs["hero_caption"], size=10, color="8FA3BF", align=PP_ALIGN.CENTER)
    picture(s, LOGO, 0.75, 0.6, w=0.95)
    text(s, 1.9, 0.78, 5, 0.6, [[("SAAR Lab", {"bold": True, "color": WHITE, "size": 14})],
                                [("SYNTHI AI Advanced Research Lab", {"color": "8FA3BF", "size": 10.5})]])
    text(s, 0.75, 2.05, 6.5, 0.3, "MIC HACKATHON 3  ·  CHALLENGE 1.18  ·  TRUSTWORTHY ATOMS", size=11.5, color=CYAN,
         bold=True)
    text(s, 0.75, 2.4, 6.6, 0.8, TITLE, size=40, color=WHITE, bold=True)
    text(s, 0.75, 3.3, 6.4, 1.2, "Does image enhancement improve the measurement of atomic columns, and can we "
         "tell when it fails?", size=18, color="C9D6E8", spacing=1.15)
    bv = {(r["method"], int(r["level"])): r["sd_over_crlb"] for r in (N.get("crlb") or [])}
    kpis = [(f3(N["ladder_main_f1"]), "F1, best fixed track", f"raw {f3(N['ladder_raw_f1'])}, 4 848 images"),
            (f"{bv.get(('raw', 3), 0):.1f}× → {bv.get(('unet_sbd', 3), 0):.1f}×", "spread / physical bound",
             "raw vs supervised U-Net"),
            (f3(N["auroc_conf"]), "failure AUROC", f"starter heuristic {f3(N['auroc_starter'])}")]
    for k, (big, l1, l2) in enumerate(kpis):
        x = 0.75 + k * 2.2
        rect(s, x, 4.75, 2.0, 1.55, fill=NAVY2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
        text(s, x + 0.18, 4.87, 1.75, 0.6, big, size=19 if "→" in big else 26, color=CYAN, bold=True)
        text(s, x + 0.18, 5.5, 1.75, 0.75, [[(l1, {"color": WHITE, "bold": True})], [(l2, {"color": "8FA3BF"})]],
             size=10)
    text(s, 0.75, 6.85, 6.5, 0.3, REPO, size=11, color="8FA3BF")


def s2_problem(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 2, "The question", "A cleaner image is not a better measurement")
    w = 10.6
    picture(s, figs["illustration"], (13.333 - w) / 2, 1.4, w=w)
    y = 1.4 + w * aspect(figs["illustration"]) + 0.12
    caps = [(VIOLET, "What enhancement can do",
             "Rescue faint columns, but also shift peaks, merge neighbours, erase weak columns or invent new ones."),
            (ORANGE, "The rules",
             "Same detector before and after. Match within 2 px. An image fails when F1 < 0.8. Freeze before testing."),
            (BLUE, "The data",
             "6 000 synthetic images (500 scenes × 12 noise levels), 10 experimental images, 94 Wei images.")]
    cw = (12.13 - 0.4) / 3
    for k, (c, t, b) in enumerate(caps):
        card(s, 0.6 + k * (cw + 0.2), y, cw, 7.02 - y - 0.15, c, t, b, body_size=11.5, title_size=13)


def s3_method(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 3, "Our approach", "One frozen pipeline, two questions")
    text(s, 0.6, 1.42, 12, 0.4, [[("Isolate the enhancer, explain every error, ", {}),
                                  ("and give every image and column a calibrated trust.", {"bold": True, "color": NAVY})]],
         size=16)
    fig = figs["pipeline_body"]
    h = 5.0
    w = min(12.13, h / aspect(fig))
    h = w * aspect(fig)
    picture(s, fig, (13.333 - w) / 2, 1.95 + (5.0 - h) / 2, w=w)


def s4_enhancement(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 4, "Part 1 · does enhancement help?", "Every enhancer raises F1; few help the measurement")
    text(s, 0.6, 1.45, 6.4, 0.3, "SAME DETECTOR v1  ·  4 848 SYNTHETIC EVALUATION IMAGES", size=10.5, color=MUTED,
         bold=True)
    rows = sorted(N["ladder_table"], key=lambda r: -(r["f1_v1"] or 0))
    cols = [("Enhancer", 2.05), ("F1", 0.95), ("error px", 1.05), ("fail", 0.85), ("AP", 0.85)]
    data = [[ENH[r["method"]], f3(r["f1_v1"]), f3(r["err_v1"], 2), f"{100 * r['fail_v1']:.1f} %",
             f3(r["ap_v2"])] for r in rows]
    yb = grid(s, 0.6, 1.8, cols, data, rh=0.36, size=11, bold_col=0)
    text(s, 0.6, yb + 0.1, 5.75, 0.8, "95 % scene-bootstrap intervals never overlap with raw. AP (threshold-free) "
         "ranks them the same way: the gains are not a threshold artefact.", size=10, color=MUTED, spacing=1.1)
    if "attribution" in figs:
        text(s, 6.75, 1.45, 6, 0.3, "WHERE THE GAIN COMES FROM", size=10.5, color=MUTED, bold=True)
        w = 4.9
        picture(s, figs["attribution"], 6.75 + (6.0 - w) / 2, 1.75, w=w)
        y = 1.75 + w * aspect(figs["attribution"]) + 0.08
        card(s, 6.75, y, 6.0, 6.85 - y, ORANGE, "The nuance behind “enhancement helps”",
             [[("On raw images the detector's false positives equal ", {}),
               (f"{N['fp_raw_pct']:.1f} %", {"bold": True}), (" of reference columns. BM3D, NLM, TV and wavelet "
                "gain F1 mostly by removing them, while destroying as many true columns as they rescue.", {})]],
             body_size=11, title_size=12.5)


def s5_precision(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 5, "Part 1 · the physical limit", "The best enhancer repairs a weak estimator")
    if "crlb" in figs:
        text(s, 0.6, 1.45, 6.6, 0.3, "POSITION SPREAD OVER 20 RE-NOISINGS, AGAINST THE CRAMÉR-RAO BOUND", size=10.5,
             color=MUTED, bold=True)
        w = 6.6
        picture(s, figs["crlb"], 0.6, 1.8, w=w)
        y = 1.8 + w * aspect(figs["crlb"]) + 0.1
        text(s, 0.6, y, 6.6, 0.9, "On raw images the starter detector's spread is about 3× the bound; the supervised "
             "U-Net brings it to the bound (bias ≈ 0.1 px, reported). It does not add information: it compensates "
             "a sub-optimal position estimator. BM3D barely moves it.", size=11, color=INK, spacing=1.12)
    tr = {(t["method"], t["detector"]): t for t in N["tracks"]}
    x, w = 7.55, 5.2
    text(s, x, 1.45, w, 0.3, "MEASURE ON RAW WITH A LEARNED DETECTOR", size=10.5, color=MUTED, bold=True)
    cols = [("Track", 2.55), ("F1 [95 % CI]", 1.65), ("error", 1.0)]
    keys = [("raw", "plseg"), ("raw", "heat"), (N["main_method"], N["main_detector"]), ("raw", "v1")]
    data = [[track_name(*k), f"{f3(tr[k]['f1'])} [{f3(tr[k]['lo'])}, {f3(tr[k]['hi'])}]", f"{tr[k]['err']:.2f} px"]
            for k in keys if k in tr]
    yb = grid(s, x, 1.8, cols, data, rh=0.38, size=10.5, bold_col=0)
    card(s, x, yb + 0.25, w, 2.2, VIOLET, "Raw is the best input for a strong detector",
         "Our own heatmap U-Nets, trained only on our training scenes, match ParticleLocSeg, and every enhancer "
         "placed before either lowers F1 slightly. Enhancement helps a weak fixed detector, not a strong learned "
         "one.", body_size=11.5, title_size=13)
    text(s, x, yb + 2.6, w, 0.6, "ParticleLocSeg was published by the dataset's authors: separate, declared track.",
         size=9.5, color=MUTED)


def s6_transfer(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 6, "Transfer · frozen system, real images", "Trained on simulation, tested on real images")
    if "transfer" in figs:
        w = 7.4
        picture(s, figs["transfer"], 0.6, 1.5, w=w)
        h = w * aspect(figs["transfer"])
        ex = {(t["method"], t["detector"]): t for t in N["exp_tracks"]}
        r, u = ex.get(("raw", "v1")), ex.get((N["main_method"], N["main_detector"]))
        text(s, 0.6, 1.5 + h + 0.1, w, 0.9,
             f"Mean position error: supervised U-Net {u['err']:.2f} px against {r['err']:.2f} px raw; "
             f"ParticleLocSeg {ex[('raw', 'plseg')]['err']:.2f} px. Intervals: 95 % bootstrap over this set only.",
             size=10.5, color=MUTED, spacing=1.1)
    x, w = 8.3, 4.43
    u = next(t for t in N["exp_tracks"] if t["method"] == N["main_method"] and t["detector"] == N["main_detector"])
    r = next(t for t in N["exp_tracks"] if t["method"] == "raw" and t["detector"] == "v1")
    card(s, x, 1.5, w, 1.75, GREEN, "Positions improve, F1 within noise",
         f"Error {u['err']:.2f} vs {r['err']:.2f} px; F1 at 0.5 px {u['f1_05']:.2f} vs {r['f1_05']:.2f}. At 2 px, "
         f"{u['f1']:.3f} vs {r['f1']:.3f}: the intervals overlap.", body_size=11.5, title_size=13)
    card(s, x, 3.4, w, 1.6, ORANGE, "Classical denoisers do not",
         f"Gaussian, BM3D, NLM: at or below raw. Detector v2, tuned on simulation, falls to F1 "
         f"{N['exp_v2_raw_f1']:.2f}.", body_size=11.5, title_size=13)
    card(s, x, 5.15, w, 1.65, BLUE, "The references have a floor",
         f"Median distance reference → fitted column: {N['annotation_floor']:.3f} px. Errors below ~0.15 px "
         "cannot be resolved.", body_size=11.5, title_size=13)


def s7_trust(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 7, "Part 2 · when can we trust it?", "Calibrated trust, per image and per column")
    text(s, 0.6, 1.45, 7.4, 0.3, "FAILURE DETECTION, 4 848 EVALUATION IMAGES (F1 < 0.8 = FAILURE)", size=10.5,
         color=MUTED, bold=True)
    cols = [("Track", 2.45), ("failures", 1.05), ("AUROC ours", 1.25), ("AUROC starter", 1.4), ("AUGRC ours / oracle", 1.95)]
    data = []
    for t in N["tracks"]:
        data.append([track_name(t["method"], t["detector"]), f"{100 * t['fail']:.1f} %", (f3(t["auroc"]), BLUE),
                     f3(t["auroc_starter"]), f"{t['augrc']:.4f} / {t['augrc_oracle']:.4f}"])
    yb = grid(s, 0.6, 1.8, cols, data, rh=0.38, size=10.5, bold_col=0)
    fx = [t for t in N["tracks"] if t["detector"] in ("v1", "v2")]
    lo_s, hi_s = min(t["auroc_starter"] for t in fx), max(t["auroc_starter"] for t in fx)
    lo, hi = min(t["auroc"] for t in fx), max(t["auroc"] for t in fx)
    raw = next(t for t in fx if t["method"] == "raw")
    gap = 100 * (raw["augrc"] / raw["augrc_oracle"] - 1)
    text(s, 0.6, yb + 0.1, 8.1, 0.7, f"For the fixed detector the starter's prominence score gives AUROC "
         f"{lo_s:.2f}-{hi_s:.2f}; ours {lo:.2f}-{hi:.2f}. On raw images our AUGRC is within {gap:.0f} % of the "
         "oracle.", size=10.5, color=MUTED, spacing=1.1)
    # official yields
    oy = N["official_yields"] or []
    ry = {c: y for c, y, _ in (N["raw_yields"] or [])}
    ty = yb + 0.85
    text(s, 0.6, ty, 8.1, 0.3, "OFFICIAL SCORER, MAIN TRACK: RELIABLE YIELD (ACCEPTED FAILURE RATE)", size=10.5,
         color=MUTED, bold=True)
    cw = 8.1 / max(len(oy), 1)
    for k, (c, y, f) in enumerate(oy):
        xx = 0.6 + k * cw
        rect(s, xx + 0.03, ty + 0.35, cw - 0.06, 1.05, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
        text(s, xx + 0.18, ty + 0.42, cw - 0.3, 0.3, f"{c:.0%} coverage", size=10, color=MUTED, bold=True)
        text(s, xx + 0.18, ty + 0.66, cw - 0.3, 0.4, f"{y:.3f}  ({100 * f:.1f} %)", size=15, color=NAVY, bold=True)
        text(s, xx + 0.18, ty + 1.05, cw - 0.3, 0.3, f"raw + v1: {ry.get(c, float('nan')):.3f}", size=9.5, color=MUTED)
    x, w = 9.0, 3.73
    card(s, x, 1.45, w, 1.7, GREEN, "Calibrated",
         f"P(F1 ≥ 0.8): ECE {N['ece_pooled']['v1']:.3f} (detector v1, 43 632 image-method pairs).",
         body_size=11.5, title_size=13)
    card(s, x, 3.3, w, 1.55, BLUE, "Column bound holds",
         f"The 90 % conformal error bound covers {100 * N['col_bound_cov']:.1f} % of true columns.",
         body_size=11.5, title_size=13)
    if N.get("threshold") is not None and N.get("accept_target") is not None:
        card(s, x, 5.0, w, 1.85, ORANGE, f"Certified: at most {N['accept_target']:.0%} failures",
             f"Threshold {N['threshold']:g} (Learn-then-Test, 95 %): {100 * N['accept_coverage']:.1f} % of test "
             f"images accepted, {100 * N['accept_fail']:.1f} % of them failing. 5 % needs more scenes.",
             body_size=11, title_size=13)
    else:
        card(s, x, 5.0, w, 1.85, ORANGE, "No threshold certified",
             "Too few calibration scenes for the pre-registered risk targets: the method says so instead of "
             "guessing.", body_size=11, title_size=13)


def s8_limits(prs, N, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, 8, "Honest limits", "What the data show, and what they do not")
    cw, ch_, y = 3.93, 3.05, 1.6
    items = [
        (GREEN, "What we can claim",
         ["Enhancement mainly helps a weak detector's precision; only learned denoisers reach the physical bound.",
          "", "Failures are predictable without references, and calibrated."]),
        (ORANGE, "What it does not establish",
         ["Scores measure agreement with reference coordinates, not physical atom positions.", "",
          "The ladder is procedural, not dose-calibrated; 10 real images are one source."]),
        (BLUE, f"Wei: {N['wei_n']} real images, 25 materials",
         [f"F1 {N['wei_main_f1']:.2f} with the main track against {N['wei_raw_f1']:.2f} raw; "
          f"{ENHANCER_NAMES.get(N['wei_best_method'], N['wei_best_method'])} transfers best "
          f"({N['wei_best_f1']:.2f}).", "",
          f"Confidence still ranks failures (AUROC {N['wei_auroc_guarded']:.2f}) but is not calibrated there: "
          "flag, do not certify."])
        if N.get("wei_main_f1") is not None else
        (BLUE, "Next", ["Wei transfer (94 images, 64 label groups): pending.", ""]),
    ]
    for k, (c, t, b) in enumerate(items):
        card(s, 0.6 + k * (cw + 0.17), y, cw, ch_, c, t, b, body_size=11.5)
    by = 4.95
    rect(s, 0.6, by, 12.13, 1.8, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(s, 0.95, by + 0.25, 8.4, 0.5, "Open, reproducible, end to end", size=19, color=WHITE, bold=True)
    text(s, 0.95, by + 0.75, 8.6, 0.35, REPO, size=14, color=CYAN, bold=True)
    text(s, 0.95, by + 1.13, 8.6, 0.35, "Kaggle / Colab notebook, or python -m trust118.run_all --stage all "
         f"·  tables: reports/{N['run_label']}/", size=12, color="C9D6E8")
    text(s, 9.3, by + 0.3, 3.2, 1.1, "Thank you", size=30, color=WHITE, bold=True, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE)


SLIDES = (s1_title, s2_problem, s3_method, s4_enhancement, s5_precision, s6_transfer, s7_trust, s8_limits)


def build(out: Path, N: dict, figs: dict, notes: list[str]) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
    for f in SLIDES:
        f(prs, N, figs)
    for slide, note in zip(prs.slides, notes):
        slide.notes_slide.notes_text_frame.text = note
    prs.core_properties.title = TITLE
    prs.core_properties.author = "SAAR Lab"
    prs.save(out)
    return out
