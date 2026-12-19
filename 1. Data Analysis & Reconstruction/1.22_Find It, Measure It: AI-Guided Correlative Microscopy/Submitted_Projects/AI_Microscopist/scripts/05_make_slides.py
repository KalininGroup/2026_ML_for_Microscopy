"""Build the 6-slide submission deck from one layout spec.

Outputs (deliverables/):
  Find_It_Measure_It_Slides.pptx   python-pptx, 16:9, native text and tables
  Find_It_Measure_It_Slides.pdf    matplotlib render of the same layout spec
  preview/slide_N.png              per-slide previews for visual inspection

Both renderers use the same geometry (inches on a 13.333 x 7.5 canvas) and the same font (Arial).
Text is word-wrapped with measured Arial metrics; the script raises if any text block, table cell or
element overlaps another or leaves its box, so a passing run means no overlaps by construction.
No API key or network needed. Figures come from outputs/figures (run 04_make_figures.py first).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["text.parse_math"] = False
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "deliverables"
W, H = 13.333, 7.5
NAVY, INK, GREY, ACCENT, ZEBRA, CALLOUT = "#12233d", "#111111", "#555555", "#b8621b", "#eaf0f7", "#fff4e6"
LINE = 1.2            # line height as a multiple of font size (both renderers)

ARIAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
ARIAL_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
for f in (ARIAL, ARIAL_B):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
FONT = "Arial" if Path(ARIAL).exists() else "DejaVu Sans"


# ----------------------------------------------------------------------------- content
def load_numbers():
    s = json.loads((FIG / "summary.json").read_text())
    ev = json.loads((ROOT / "outputs" / "evaluation" / "find_it_results.json").read_text())
    return s, ev


def B(level, head, body=""):
    return (level, head, body)


def slides_spec():
    s, ev = load_numbers()
    rows_topo = [["sample", "registered", "R² vs AFM", "RMSE (nm)", "noise (nm)", "agent cost"]]
    for k, name in (("brass", "brass"), ("polymer", "polymer"), ("nb3sn_wire", "Nb3Sn wire")):
        r = s[k]
        f = lambda v, fmt: (fmt.format(v) if isinstance(v, (int, float)) else "n/a")
        reg = r["registration"]
        ok = sum(1 for v in reg.values() if v.get("accepted"))
        bva = r.get("bsd_vs_afm") or {}
        h = bva.get("bsd_height_vs_afm") or {} if bva.get("available") else {}
        rows_topo.append([name, f"{ok}/{len(reg)}", f(h.get("r2"), "{:.2f}"), f(h.get("rmse_nm"), "{:.1f}"),
                          f(bva.get("afm_noise_floor_trace_vs_retrace_nm") if h else None, "{:.1f}"),
                          f((r.get("agent") or {}).get("cost_usd"), "${:.2f}")])

    return [
        # 1 ------------------------------------------------------------------ problem
        dict(title="Find It, Measure It: an AI microscopist for correlative SEM · BSD · EDS · AFM",
             items=[
                 ("text", 0.45, 1.15, 5.15, 5.6, [
                     B(0, "The gap: ", "a FusionScope-type instrument puts SE, 4-quadrant BSD, EDS and AFM/FIRE "
                                       "on one stage, but where to spend slow high-resolution scans is still "
                                       "chosen by eye."),
                     B(0, "The ambiguity: ", "bright or dark BSD can be relief or composition. High/low-Z "
                                             "boundaries tilt the quadrant signals just like a slope does."),
                     B(0, "The registration problem: ", "channels arrive in different frames and pixel sizes; "
                                                        "stage coordinates are off by 10 µm (brass AFM) to "
                                                        "19 µm (Nb3Sn AFM20)."),
                     B(0, "Our approach: ", "a deterministic engine registers everything and separates "
                                            "topography from composition with stated uncertainty; a Claude "
                                            "agent then proposes the next measurement: where, which modality, "
                                            "what field of view, and why."),
                     B(0, "Data: ", "Cu-Zn brass, PS/LDPE polymer, Nb3Sn wire (open-format exports only)."),
                 ], 16),
                 ("img", 5.9, 1.05, 7.0, 5.75, "brass_1_registered_panel.png",
                  "Brass: SE, BSD, EDS and AFM registered into one µm frame"),
             ]),
        # 2 ------------------------------------------------------------------ engine
        dict(title="Correlative engine: shared µm coordinates, BSD height, contrast attribution",
             items=[
                 ("text", 0.45, 1.1, 5.0, 5.9, [
                     B(0, "Shared coordinates: ", "JSON sidecars give world-µm frames; masked FFT "
                                                  "cross-correlation refines them (coarse→fine, scale sweep, "
                                                  "sub-pixel peak, tile-based σ)."),
                     B(0, "Four acceptance gates: ", "z ≥ 6, NCC ≥ 0.12, peak ratio ≥ 1.05, method agreement. "
                                                     "If any fails, nominal coordinates are kept with "
                                                     "σ = 10 µm instead of a wrong alignment."),
                     B(0, "BSD → height: ", "quadrant asymmetry → slopes → integrated height. Brass: R² 0.90 "
                                            "vs AFM, RMSE 11.9 nm ≈ AFM trace/retrace noise (10.9 nm)."),
                     B(0, "Composition: ", "BSD sum minus its topography-predictable part, cross-checked "
                                           "with EDS; per-pixel label composition / topography / mixed."),
                     B(0, "Leakage audit (brass): ", "composition↔slope r = 0.53 overall but 0.19 in the "
                                                     "matrix; the pit walls carry the rest."),
                     B(0, "Output: ", "ROIs with uncertainty components; priority = interest × uncertainty."),
                 ], 14),
                 ("img", 5.75, 1.05, 3.5, 2.3, "brass_2_bsd_vs_afm_residual.png", "Brass: BSD height vs AFM"),
                 ("img", 9.45, 1.05, 3.5, 2.3, "polymer_2_bsd_vs_afm_residual.png", "Polymer: BSD height vs AFM"),
                 ("table", 5.75, 3.95, 7.2, [0.34, 0.14, 0.52], [
                     ["registration", "peak z", "result"],
                     ["brass AFM → SEM", "20.8", "accepted, σ 0.10 µm"],
                     ["polymer AFM, FIRE → BSD", "> 20", "accepted"],
                     ["Nb3Sn EDS → SE", "31.8", "accepted"],
                     ["Nb3Sn AFM20 → SE", "11.3", "accepted, σ 0.11 µm (19 µm stage offset)"],
                     ["Nb3Sn AFM60 → SE", "≤ 5.4", "rejected → nominal, σ 10 µm"],
                     ["polymer EDS → SE", "4.9", "rejected → nominal, σ 10 µm"],
                 ], 12),
             ]),
        # 3 ------------------------------------------------------------------ agent
        dict(title="Claude agent loop: five tools, closed loop enforced in code",
             items=[
                 ("text", 0.45, 1.05, 6.1, 2.2, [
                     B(0, "Loop: ", "channels → survey image → BSD-vs-AFM residuals + uncertainty map → "
                                    "ROI crops with EDS spectra → validated, ranked plan."),
                     B(0, "Validator: ", "rejects plans until residuals and ≥ 2 crops are done; checks field "
                                         "bounds, modality FOV and that evidence names are real channels."),
                     B(0, "API: ", "Opus 5.5, adaptive thinking, strict tools, streaming, prompt caching "
                                   "(> 99.9 % of input cached), refusal fallback."),
                 ], 13),
                 ("text", 6.85, 1.05, 6.05, 2.2, [
                     B(0, "Brass: ", "the pit, where BSD misreads relief by up to +99 nm; the BSD-dark pit "
                                     "floor; a +60 nm bump that BSD smooths away."),
                     B(0, "Polymer: ", "FIRE where BSD topography fails (RMSE 4.2× noise)."),
                     B(0, "Nb3Sn: ", "AFM re-scan to fix the unregistrable AFM60; EDS inside the AFM20."),
                     B(0, "Cost: ", "$0.52–0.62 per sample on Opus, 6–8 turns, about 2–3 min."),
                 ], 13),
                 ("img", 0.45, 3.4, 6.1, 3.68, "brass_3_agent_boxes.png", "Brass plan (main field + survey)"),
                 ("img", 6.85, 3.4, 6.05, 3.68, "nb3sn_wire_3_agent_boxes.png", "Nb3Sn wire plan (60 µm field + ring)"),
             ]),
        # 4 ------------------------------------------------------------------ task 3
        dict(title="Task 3: natural-language steering (--query) on brass",
             items=[
                 ("img", 0.45, 1.0, 7.95, 4.45, "brass_5_task3_query.png",
                  "Default plan (left) vs query-steered plan (right) on the EDS phase map"),
                 ("callout", 0.45, 5.75, 7.95, 0.95, [
                     B(0, "Query: ", "\"Find Cu-rich regions with notable surface relief and recommend where to "
                                     "measure roughness\""),
                     B(0, "Run: ", "claude-opus-5-5, 7 turns, $0.58, plan accepted with 0 warnings. "
                                   "--query is refused together with --blind."),
                 ], 12),
                 ("text", 8.7, 1.05, 4.2, 1.2, [
                     B(0, "Cu-rich: ", "Zn-rich mask ≈ 0 or Zn fraction ≤ ~0.34, Cu z > 0."),
                     B(0, "Relief: ", "> 21.7 nm (2× AFM noise floor)."),
                 ], 13),
                 ("table", 8.7, 2.25, 4.2, [0.08, 0.27, 0.43, 0.22], [
                     ["#", "modality", "target", "Zn-rich"],
                     ["1", "AFM 20 nm", "pit (ROI 23)", "0.20"],
                     ["2", "AFM 6 nm", "+59.5 nm bump", "0.01"],
                     ["3", "AFM 20 nm", "Cu/Zn Rq strip", "0.45*"],
                     ["4", "EDS SI", "ROI 5: particle?", "0.19"],
                     ["5", "EDS SI", "survey-field pit", "n/a"],
                 ], 12),
                 ("text", 8.7, 4.4, 4.2, 2.6, [
                     B(0, "Changed: ", "ROI 9 went from FIRE to 6 nm AFM (rank 3 → 2); pit-floor EDS dropped; "
                                       "*a strip deliberately straddles both phases for roughness."),
                     B(0, "Unchanged: ", "the locations; the pit, ROI 9 and ROI 5 were already the strongest anomalies."),
                     B(0, "Limit stated: ", "Cu vs Zn Rq 13.1 vs 9.9 nm is below the 10.9 nm noise floor."),
                 ], 12),
             ]),
        # 5 ------------------------------------------------------------------ results
        dict(title="Quantitative results",
             items=[
                 ("label", 0.45, 1.0, 6.6, "Registration and BSD topography (v2 runs)"),
                 ("table", 0.45, 1.35, 6.6, None, rows_topo, 12),
                 ("label", 0.45, 3.0, 6.6, "Blind Find-It, Nb3Sn (hidden AFM20; GT = its registered frame)"),
                 ("table", 0.45, 3.35, 6.6, [0.52, 0.2, 0.28], [
                     ["method", "IoU with GT", "defect enrichment"],
                     ["random box (expectation)", "0.163", "0.99"],
                     ["uniform 3×3 grid", "0.093", "1.00"],
                     ["SE-variance heuristic", "0.165", "1.04"],
                     ["engine only (ROI priority)", "0.013", "0.96"],
                     ["engine + agent, run 1", "0.025", "0.92"],
                     ["engine + agent, run 2", "0.081", "0.89"],
                     ["agent mean (2 leak-free runs)", "0.053", "0.90"],
                     ["reference: the GT box itself", "1.000", "0.90"],
                 ], 12),
                 ("img", 7.35, 1.0, 5.55, 2.75, "nb3sn_wire_4_blind_find_it.png",
                  "Blind boxes vs the hidden scan (Nb3Sn)"),
                 ("text", 7.35, 3.95, 5.55, 3.0, [
                     B(0, "Negative result: ", "the operator scanned a clean interior bundle (defect "
                                               "enrichment 0.90); agent and engine chase the Ta-spot/crack "
                                               "cluster (centre spread 2.7 µm across runs)."),
                     B(0, "Lesson: ", "a fair benchmark needs an independently measured target, not where "
                                      "an operator happened to scan."),
                     B(0, "Disclosure: ", "the first blind run leaked that an AFM20 exists via a note; it is "
                                          "excluded and leak checks are now case-insensitive."),
                     B(0, "Brass phases: ", "after topography correction BSD does not see α/β (r = 0.02 vs EDS "
                                            "Zn fraction), so the agent sends EDS/FIRE there."),
                 ], 13),
             ]),
        # 6 ------------------------------------------------------------------ failure modes
        dict(title="Failure modes and next steps",
             items=[
                 ("label", 0.45, 1.0, 6.1, "Where it fails (and what we do about it)"),
                 ("text", 0.45, 1.4, 6.1, 5.55, [
                     B(0, "Scan drift and scale: ", "translation + scale cannot register the Nb3Sn AFM60 "
                                                    "(1.5–2× feature-scale mismatch). It stays nominal "
                                                    "(σ = 10 µm) and that σ propagates into every plan."),
                     B(0, "BSD shadowing: ", "steep pit walls (≈ 370 nm, 35° tip) mix shadowing, tip "
                                             "convolution and Z asymmetry; labelled \"mixed\", not "
                                             "over-interpreted."),
                     B(0, "Unaligned edges: ", "BSD-only regions outside the AFM footprint get predicted "
                                               "uncertainty only; resampled edges have partial coverage."),
                     B(0, "Weak signals: ", "polymer EDS is unregistrable (z 4.9); stored wire and polymer EDS "
                                            "maps are normalised intensities, not counts."),
                     B(0, "Agent variance: ", "plans differ between runs; two blind repeats are too few to "
                                              "estimate the spread."),
                 ], 15),
                 ("label", 6.85, 1.0, 6.05, "Next steps"),
                 ("text", 6.85, 1.4, 6.05, 1.6, [
                     B(0, "Registration: ", "drift-aware affine / non-linear scanner model."),
                     B(0, "Benchmark: ", "ground truth from independently confirmed defects; more repeats."),
                     B(0, "Live loop: ", "the agent triggers acquisitions via the instrument API and re-plans."),
                 ], 14),
                 ("label", 6.85, 3.15, 6.05, "Agent runs (saved; readable without an API key)"),
                 ("table", 6.85, 3.5, 6.05, [0.52, 0.16, 0.32], [
                     ["run (claude-opus-5-5)", "turns", "cost (USD)"],
                     ["brass", "6", "0.53"],
                     ["polymer", "8", "0.62"],
                     ["Nb3Sn wire", "8", "0.52"],
                     ["Nb3Sn blind, runs 1 / 2", "8 / 6", "0.47 / 0.34"],
                     ["brass Task 3 query", "7", "0.58"],
                 ], 12),
                 ("text", 6.85, 5.7, 6.05, 1.25, [
                     B(0, "Reproducible: ", "29 offline unit tests pass; every trace, plan, overlay and "
                                            "report is in outputs/agent_runs/."),
                 ], 14),
             ]),
    ]


# ----------------------------------------------------------------------------- layout (shared)
class Measurer:
    def __init__(self):
        self.fig = plt.figure(figsize=(W, H), dpi=100)
        self.r = self.fig.canvas.get_renderer()
        self.cache = {}

    def width(self, s, pt, bold=False):
        key = (s, pt, bold)
        if key not in self.cache:
            prop = font_manager.FontProperties(family=FONT, size=pt, weight="bold" if bold else "normal")
            w, _, _ = self.r.get_text_width_height_descent(s, prop, ismath=False)
            self.cache[key] = w / self.fig.dpi
        return self.cache[key]


M = None
BULLET_INDENT = 0.22  # in


def wrap_runs(head, body, pt, width):
    """Greedy word wrap of a bold head + regular body into lines of (text, bold) runs."""
    words = [(w, True) for w in head.split(" ") if w] + [(w, False) for w in body.split(" ") if w]
    lines, cur, cur_w = [], [], 0.0
    space = M.width(" ", pt)
    for w, b in words:
        ww = M.width(w, pt, b)
        add = ww + (space if cur else 0)
        if cur and cur_w + add > width:
            lines.append(cur)
            cur, cur_w = [], 0.0
            add = ww
        cur.append((w, b))
        cur_w += add
    if cur:
        lines.append(cur)
    out = []
    for ln in lines:  # merge consecutive words with same style into runs
        runs = []
        for w, b in ln:
            if runs and runs[-1][1] == b:
                runs[-1] = (runs[-1][0] + " " + w, b)
            else:
                if runs:
                    runs[-1] = (runs[-1][0] + " ", runs[-1][1])
                runs.append((w, b))
        out.append(runs)
    return out


def layout_text(bullets, pt, w, h, bullet=True):
    gap = pt * 0.55 / 72
    lh = pt * LINE / 72
    ind = BULLET_INDENT if bullet else 0.0
    blocks, total = [], 0.0
    for lvl, head, body in bullets:
        lines = wrap_runs(head, body, pt, w - ind - 0.02)
        blocks.append(lines)
        total += len(lines) * lh
    total += gap * (len(bullets) - 1)
    return blocks, total, lh, gap, ind


def fit_image(path, x, y, w, h, cap_h=0.26):
    iw, ih = Image.open(path).size
    avail_h = h - cap_h
    s = min(w / iw, avail_h / ih)
    fw, fh = iw * s, ih * s
    return x + (w - fw) / 2, y, fw, fh


def table_geom(colfr, rows, pt, w):
    rh = pt * 2.0 / 72
    if colfr is None:  # auto: max needed width per column, slack shared equally
        need = [max(M.width(str(r[c]), pt, bold=(i == 0)) + 0.16 for i, r in enumerate(rows))
                for c in range(len(rows[0]))]
        slack = (w - sum(need)) / len(need)
        colfr = [(n + slack) / w for n in need]
    cols = [w * c for c in colfr]
    for r_i, row in enumerate(rows):
        for c_i, cell in enumerate(row):
            need = M.width(str(cell), pt, bold=(r_i == 0)) + 0.16
            if need > cols[c_i]:
                raise ValueError(f"table cell too wide: {cell!r} needs {need:.2f} in, has {cols[c_i]:.2f}")
    return cols, rh


def resolve(slide):
    """Turn spec items into concrete boxes; check bounds and overlaps."""
    boxes, out = [], []
    for it in slide["items"]:
        kind = it[0]
        if kind in ("text", "callout"):
            _, x, y, w, h, bullets, pt = it
            pad = 0.12 if kind == "callout" else 0.0
            blocks, total, lh, gap, ind = layout_text(bullets, pt, w - 2 * pad, h, bullet=(kind == "text"))
            if total + 2 * pad > h + 1e-6:
                raise ValueError(f"text overflows on '{slide['title']}': {total + 2*pad:.2f} > {h:.2f} in "
                                 f"(first item {bullets[0][1]!r})")
            out.append(dict(kind=kind, x=x, y=y, w=w, h=h, pt=pt, blocks=blocks, lh=lh, gap=gap, ind=ind,
                            pad=pad, bullets=bullets))
            boxes.append((x, y, w, total + 2 * pad if kind == "text" else h))
        elif kind == "img":
            _, x, y, w, h, name, cap = it
            fx, fy, fw, fh = fit_image(FIG / name, x, y, w, h)
            out.append(dict(kind="img", x=fx, y=fy, w=fw, h=fh, path=FIG / name, cap=cap, cx=x, cw=w))
            boxes.append((min(fx, x), fy, max(fw, w), fh + 0.26))
        elif kind == "table":
            _, x, y, w, colfr, rows, pt = it
            cols, rh = table_geom(colfr, rows, pt, w)
            out.append(dict(kind="table", x=x, y=y, w=w, cols=cols, rh=rh, rows=rows, pt=pt))
            boxes.append((x, y, w, rh * len(rows)))
        elif kind == "label":
            _, x, y, w, text = it
            out.append(dict(kind="label", x=x, y=y, w=w, text=text, pt=15))
            if M.width(text, 15, True) > w:
                raise ValueError(f"label too wide: {text}")
            boxes.append((x, y, w, 15 * LINE / 72))
    for (x, y, w, h) in boxes:
        if x < 0.3 or x + w > W - 0.3 + 1e-6 or y < 0.95 or y + h > H - 0.42 + 1e-6:
            raise ValueError(f"element out of safe area on '{slide['title']}': {(x, y, w, h)}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] < b[0] + b[2] - 1e-6 and b[0] < a[0] + a[2] - 1e-6 and \
               a[1] < b[1] + b[3] - 1e-6 and b[1] < a[1] + a[3] - 1e-6:
                raise ValueError(f"overlap on '{slide['title']}': {a} vs {b}")
    return out


# ----------------------------------------------------------------------------- matplotlib renderer
def mpl_slide(n, total, slide, els):
    fig = plt.figure(figsize=(W, H), dpi=100)
    fig.patch.set_facecolor("white")
    X = lambda x: x / W
    Y = lambda y: 1 - y / H
    fig.add_artist(Rectangle((0, Y(0.82)), 1, 0.82 / H, transform=fig.transFigure, color=NAVY, zorder=0))
    fig.text(X(0.45), Y(0.41), slide["title"], color="white", fontsize=24, fontweight="bold",
             family=FONT, va="center")
    fig.text(X(0.45), Y(H - 0.2), "Challenge 1.22 · Find It, Measure It", color=GREY, fontsize=10,
             family=FONT, va="center")
    fig.text(X(W - 0.45), Y(H - 0.2), f"{n} / {total}", color=GREY, fontsize=10, family=FONT,
             va="center", ha="right")
    for e in els:
        k = e["kind"]
        if k in ("text", "callout"):
            if k == "callout":
                fig.add_artist(Rectangle((X(e["x"]), Y(e["y"] + e["h"])), e["w"] / W, e["h"] / H,
                                         transform=fig.transFigure, facecolor=CALLOUT, edgecolor=ACCENT,
                                         linewidth=1.2))
            y = e["y"] + e["pad"]
            for bi, lines in enumerate(e["blocks"]):
                if k == "text":
                    fig.text(X(e["x"]), Y(y), "•", color=ACCENT, fontsize=e["pt"], family=FONT, va="top",
                             fontweight="bold")
                for ln in lines:
                    xx = e["x"] + e["pad"] + e["ind"]
                    for txt, bold in ln:
                        fig.text(X(xx), Y(y), txt, color=NAVY if bold else INK, fontsize=e["pt"], family=FONT,
                                 va="top", fontweight="bold" if bold else "normal")
                        xx += M.width(txt, e["pt"], bold)
                    y += e["lh"]
                y += e["gap"]
        elif k == "img":
            ax = fig.add_axes([X(e["x"]), Y(e["y"] + e["h"]), e["w"] / W, e["h"] / H])
            ax.imshow(Image.open(e["path"]).convert("RGB"), interpolation="lanczos")
            ax.set_axis_off()
            fig.text(X(e["cx"] + e["cw"] / 2), Y(e["y"] + e["h"] + 0.05), e["cap"], color=GREY, fontsize=11,
                     family=FONT, va="top", ha="center", style="italic")
        elif k == "table":
            y = e["y"]
            for r_i, row in enumerate(e["rows"]):
                fill = NAVY if r_i == 0 else (ZEBRA if r_i % 2 == 0 else "white")
                fig.add_artist(Rectangle((X(e["x"]), Y(y + e["rh"])), e["w"] / W, e["rh"] / H,
                                         transform=fig.transFigure, facecolor=fill, edgecolor="#c5cfdb",
                                         linewidth=0.6))
                xx = e["x"]
                for c_i, cell in enumerate(row):
                    fig.text(X(xx + 0.08), Y(y + e["rh"] / 2), str(cell), fontsize=e["pt"], family=FONT,
                             va="center", color="white" if r_i == 0 else INK,
                             fontweight="bold" if r_i == 0 else "normal")
                    xx += e["cols"][c_i]
                y += e["rh"]
        elif k == "label":
            fig.text(X(e["x"]), Y(e["y"]), e["text"], color=ACCENT, fontsize=e["pt"], family=FONT,
                     fontweight="bold", va="top")
    return fig


# ----------------------------------------------------------------------------- pptx renderer
def rgb(h):
    return RGBColor.from_string(h.lstrip("#"))


def _bullet_ppr(p, ind_in, bullet):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(ind_in))))
    pPr.set("indent", str(-int(Inches(ind_in)) if bullet else 0))
    for tag in ("a:buNone", "a:buChar", "a:buClr", "a:buFont"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    if bullet:
        clr = pPr.makeelement(qn("a:buClr"), {})
        srgb = clr.makeelement(qn("a:srgbClr"), {"val": ACCENT.lstrip("#")})
        clr.append(srgb)
        pPr.append(clr)
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    else:
        pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def _textbox(sl, x, y, w, h):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return tb, tf


def _run(p, text, pt, color, bold=False, italic=False):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(pt)
    r.font.name = "Arial"
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = rgb(color)
    return r


def pptx_deck(spec, all_els, path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    blank = prs.slide_layouts[6]
    for n, (slide, els) in enumerate(zip(spec, all_els), 1):
        sl = prs.slides.add_slide(blank)
        bar = sl.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.82))
        bar.fill.solid(); bar.fill.fore_color.rgb = rgb(NAVY); bar.line.fill.background()
        _, tf = _textbox(sl, 0.45, 0.06, W - 0.9, 0.7)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        _run(tf.paragraphs[0], slide["title"], 24, "#ffffff", bold=True)
        _, tf = _textbox(sl, 0.45, H - 0.32, 6, 0.25)
        _run(tf.paragraphs[0], "Challenge 1.22 · Find It, Measure It", 10, GREY)
        _, tf = _textbox(sl, W - 1.45, H - 0.32, 1.0, 0.25)
        tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
        _run(tf.paragraphs[0], f"{n} / {len(spec)}", 10, GREY)
        for e in els:
            k = e["kind"]
            if k in ("text", "callout"):
                tb, tf = _textbox(sl, e["x"], e["y"], e["w"], e["h"])
                if k == "callout":
                    tb.fill.solid(); tb.fill.fore_color.rgb = rgb(CALLOUT)
                    tb.line.color.rgb = rgb(ACCENT); tb.line.width = Pt(1.2)
                    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
                        setattr(tf, side, Inches(e["pad"]))
                for i, (lvl, head, body) in enumerate(e["bullets"]):
                    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                    _bullet_ppr(p, e["ind"], k == "text")
                    p.line_spacing = Pt(e["pt"] * LINE)
                    p.space_after = Pt(e["pt"] * 0.55)
                    _run(p, head, e["pt"], NAVY, bold=True)
                    _run(p, body, e["pt"], INK)
            elif k == "img":
                sl.shapes.add_picture(str(e["path"]), Inches(e["x"]), Inches(e["y"]), Inches(e["w"]),
                                      Inches(e["h"]))
                _, tf = _textbox(sl, e["cx"], e["y"] + e["h"] + 0.04, e["cw"], 0.24)
                tf.paragraphs[0].alignment = PP_ALIGN.CENTER
                _run(tf.paragraphs[0], e["cap"], 11, GREY, italic=True)
            elif k == "table":
                nr, nc = len(e["rows"]), len(e["cols"])
                gt = sl.shapes.add_table(nr, nc, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]),
                                         Inches(e["rh"] * nr)).table
                gt.first_row = True
                for c_i, cw in enumerate(e["cols"]):
                    gt.columns[c_i].width = Inches(cw)
                for r_i, row in enumerate(e["rows"]):
                    gt.rows[r_i].height = Inches(e["rh"])
                    for c_i, cell in enumerate(row):
                        c = gt.cell(r_i, c_i)
                        c.margin_left = c.margin_right = Inches(0.08)
                        c.margin_top = c.margin_bottom = Inches(0.02)
                        c.vertical_anchor = MSO_ANCHOR.MIDDLE
                        c.fill.solid()
                        c.fill.fore_color.rgb = rgb(NAVY if r_i == 0 else (ZEBRA if r_i % 2 == 0 else "#ffffff"))
                        tf = c.text_frame
                        tf.paragraphs[0].text = ""
                        _run(tf.paragraphs[0], str(cell), e["pt"], "#ffffff" if r_i == 0 else INK,
                             bold=(r_i == 0))
            elif k == "label":
                _, tf = _textbox(sl, e["x"], e["y"], e["w"], 0.3)
                _run(tf.paragraphs[0], e["text"], e["pt"], ACCENT, bold=True)
    prs.save(path)


# ----------------------------------------------------------------------------- main
def main():
    global M
    M = Measurer()
    OUT.mkdir(exist_ok=True)
    (OUT / "preview").mkdir(exist_ok=True)
    spec = slides_spec()
    all_els = [resolve(s) for s in spec]
    pdf_path = OUT / "Find_It_Measure_It_Slides.pdf"
    with PdfPages(pdf_path) as pdf:
        for n, (s, els) in enumerate(zip(spec, all_els), 1):
            fig = mpl_slide(n, len(spec), s, els)
            pdf.savefig(fig, dpi=200)
            fig.savefig(OUT / "preview" / f"slide_{n}.png", dpi=110)
            plt.close(fig)
    pptx_path = OUT / "Find_It_Measure_It_Slides.pptx"
    pptx_deck(spec, all_els, pptx_path)
    for p in (pdf_path, pptx_path):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e6:.1f} MB")
    print(f"{len(spec)} slides, layout checks passed (no overflow, no overlaps)")


if __name__ == "__main__":
    main()
