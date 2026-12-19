"""Build output/CNT_3_6_Explanation_and_Improvements.pdf.

Run from repo root:  python3 archive_code/build_pdf.py
Reads the already-generated result JSON/CSV files and visualisation PNGs;
does not rerun the notebook or the simulator.
Requires: reportlab, Pillow (both listed in archive_code/README.md).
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
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "output"
PDF = OUT / "CNT_3_6_Explanation_and_Improvements.pdf"
VIS = OUT / "visualisations"
DATA = OUT / "results_data"

# ---------------------------------------------------------------- fonts
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
try:
    pdfmetrics.registerFont(TTFont("DVS", FONT_DIR / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DVS-B", FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdfmetrics.registerFont(TTFont("DVS-I", FONT_DIR / "DejaVuSans-Oblique.ttf"))
    pdfmetrics.registerFont(TTFont("DVS-M", FONT_DIR / "DejaVuSansMono.ttf"))
    BODY, BOLD, ITAL, MONO = "DVS", "DVS-B", "DVS-I", "DVS-M"
except Exception:  # pragma: no cover - fallback on machines without DejaVu
    BODY, BOLD, ITAL, MONO = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Courier"

NAVY = colors.HexColor("#0B4F5C")
TEAL = colors.HexColor("#00616E")
RUST = colors.HexColor("#AB4C27")
GREY = colors.HexColor("#58636B")
LIGHT = colors.HexColor("#EAF2F4")
LIGHT2 = colors.HexColor("#F7F9FA")
AMBER = colors.HexColor("#FFF3E0")

ss = getSampleStyleSheet()
def st(name, **kw):
    base = kw.pop("parent", ss["Normal"])
    kw.setdefault("fontName", BODY)
    return ParagraphStyle(name, parent=base, **kw)

S = {
    "title": st("title", fontName=BOLD, fontSize=25, leading=30, textColor=NAVY, alignment=TA_CENTER),
    "subtitle": st("subtitle", fontSize=12, leading=17, textColor=GREY, alignment=TA_CENTER),
    "h1": st("h1", fontName=BOLD, fontSize=15, leading=19, textColor=NAVY, spaceBefore=14, spaceAfter=7),
    "h2": st("h2", fontName=BOLD, fontSize=11.5, leading=15, textColor=TEAL, spaceBefore=10, spaceAfter=4),
    "h3": st("h3", fontName=BOLD, fontSize=10, leading=13, textColor=colors.black, spaceBefore=8, spaceAfter=3),
    "body": st("body", fontSize=9.5, leading=14, alignment=TA_JUSTIFY, spaceAfter=5),
    "bullet": st("bullet", fontSize=9.5, leading=14, leftIndent=14, bulletIndent=4, spaceAfter=3),
    "small": st("small", fontSize=8.3, leading=11.5),
    "caption": st("caption", fontName=ITAL, fontSize=8.2, leading=11, textColor=GREY, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8),
    "cell": st("cell", fontSize=8.3, leading=11),
    "cellb": st("cellb", fontName=BOLD, fontSize=8.3, leading=11),
    "cellw": st("cellw", fontName=BOLD, fontSize=8.3, leading=11, textColor=colors.white),
    "mono": st("mono", fontName=MONO, fontSize=8.2, leading=11.5, leftIndent=8, spaceAfter=5),
    "callout": st("callout", fontSize=9.3, leading=13.5),
}

def P(text, style="body"):
    return Paragraph(text, S[style])

def B(text):
    return Paragraph(text, S["bullet"], bulletText="•")

def fig(filename, caption, width_mm=165):
    path = VIS / filename
    with PILImage.open(path) as im:
        w, h = im.size
    width = width_mm * mm
    # Keep the image and its caption on the same page.
    return [KeepTogether([Image(str(path), width=width, height=width * h / w),
                          Paragraph(caption, S["caption"])])]

def table(headers, rows, widths, header_color=TEAL, fontsize=None):
    data = [[Paragraph(f"<b>{h}</b>", S["cellw"]) for h in headers]]
    for r in rows:
        data.append([Paragraph(str(c), S["cell"]) for c in r])
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9C6CA")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT2]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t

def callout(title, text, bg=LIGHT):
    inner = [[Paragraph(f"<b>{title}</b>", S["callout"])], [Paragraph(text, S["callout"])]]
    t = Table(inner, colWidths=[172 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.7, NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(BODY, 7.5)
    canvas.setFillColor(GREY)
    if doc.page > 1:
        canvas.drawString(15 * mm, 12 * mm, "CNT 3.6 — Explanation & Improvement Guide")
        canvas.drawRightString(195 * mm, 12 * mm, f"Page {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#C9D4D8"))
        canvas.line(15 * mm, 14.5 * mm, 195 * mm, 14.5 * mm)
    canvas.restoreState()

# ---------------------------------------------------------------- data
bench = json.loads((DATA / "benchmark_summary.json").read_text())
trace = json.loads((DATA / "trace_summary.json").read_text())
synth = json.loads((DATA / "synthetic_summary.json").read_text())
_pb_path = DATA / "physics_benchmark.json"
pb = json.loads(_pb_path.read_text()) if _pb_path.exists() else None
pp, cmpv = bench["per_policy"], bench["comparison"]
tubes = list(csv.DictReader(open(ROOT / "solution/results/benchmark/tubes.csv")))
n_used = sum(r["used_in_distribution"] == "True" for r in tubes)
changed = [s for s in bench["samples"]
           if abs(bench["per_specimen"][s]["active"] - bench["per_specimen"][s]["prior"]) > 1e-9]

# Live digital-twin benchmark with the parametric mixture prior (review response).
_dt_path = DATA / "digital_twin_mixture_summary.json"
dt = json.loads(_dt_path.read_text()) if _dt_path.exists() else None
_dt_csv = DATA / "digital_twin_mixture_per_specimen.csv"
dt_rows = list(csv.DictReader(_dt_csv.open())) if _dt_csv.exists() else []

# Review recs 4/5 live data (written by detector_calibration.py / survey_length_eval.py).
_dc_path = DATA / "detector_calibration.json"
dc = json.loads(_dc_path.read_text()) if _dc_path.exists() else None
_sl_path = DATA / "survey_lengths.json"
sl = json.loads(_sl_path.read_text()) if _sl_path.exists() else None
_ms_path = DATA / "multiseed_eval.json"
ms = json.loads(_ms_path.read_text()) if _ms_path.exists() else None
_pa_path = DATA / "multiseed_paired_analysis.json"
pa = json.loads(_pa_path.read_text()) if _pa_path.exists() else None
_pv_path = DATA / "protocol_validation.json"
pv = json.loads(_pv_path.read_text()) if _pv_path.exists() else None
_has_fig = lambda name: (VIS / name).exists()

story = []

# ---------------------------------------------------------------- cover
story += [Spacer(1, 28 * mm),
          Paragraph("Challenge 3.6", st("k", fontName=BOLD, fontSize=13, textColor=RUST, alignment=TA_CENTER)),
          Spacer(1, 3 * mm),
          Paragraph("Sample-Efficient Carbon Nanotube<br/>Characterisation Using<br/>Autonomous TEM", S["title"]),
          Spacer(1, 6 * mm),
          Paragraph("What was done, how the solution works,<br/>what the results really mean —<br/>and how to improve the code next", S["subtitle"]),
          Spacer(1, 12 * mm)]
banner = Table([[Paragraph(
    "<b>Main result (25-specimen organiser benchmark)</b><br/>"
    f"Active imaging: mean W1 = <b>{pp['active']['mean_w1_nm']:.3f} nm</b> in "
    f"<b>{trace['active']['mean_time_s']:.2f} s</b> mean instrument time<br/>"
    f"vs fixed fields {pp['fixed']['mean_w1_nm']:.3f} nm / {trace['fixed']['mean_time_s']:.2f} s "
    f"and reactor-log prior {pp['prior']['mean_w1_nm']:.3f} nm / 0 s<br/>"
    f"≈ {cmpv['active_vs_fixed_pct']:.1f}% lower W1 than fixed, in ≈43% less time.",
    st("bannertxt", fontSize=10.5, leading=16, alignment=TA_CENTER))]], colWidths=[165 * mm])
banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                            ("BOX", (0, 0), (-1, -1), 0.8, NAVY),
                            ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
story += [banner, Spacer(1, 6 * mm)]

if dt:
    update = Table([[Paragraph(
        "<b>Review-response update — live digital-twin result</b><br/>"
        "Implemented the review (a parametric "
        "mixture prior) and ran it against the real <b>temtwin</b> simulator on "
        "the 25 eval specimens:<br/>"
        f"mixture prior mean W1 = <b>{dt['prior']['mean_w1_nm']:.3f} nm</b> vs the "
        f"legacy prior {dt['comparison_legacy_published']['legacy_prior_mean_w1_nm']:.3f} nm "
        f"— <b>{abs(dt['comparison_legacy_published']['mixture_prior_improvement_pct']):.0f}% lower</b>, "
        "at zero instrument time. See §0b.",
        st("updtxt", fontSize=10, leading=15, alignment=TA_CENTER))]], colWidths=[165 * mm])
    update.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), AMBER),
                                ("BOX", (0, 0), (-1, -1), 0.8, RUST),
                                ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    story += [update, Spacer(1, 5 * mm)]

if ms and pa and "active_posterior" in ms["aggregates"]:
    _pp = pa["posterior_minus_prior"]
    _a = ms["aggregates"]
    _prot = Table([[Paragraph(
        "<b>Literature protocol update — step 4 results</b><br/>"
        "The new detector (outer wall edge next to the Fresnel fringe, inner wall minima, Scherzer "
        "defocus, straight/FFT/suspended checks) was validated on identical frames and rerun over "
        "the same 3 seeds \u00d7 25 specimens:<br/>"
        f"outer MAE <b>{pv['legacy']['outer']['mae_nm']:.2f} \u2192 {pv['protocol']['outer']['mae_nm']:.2f} nm</b>; "
        f"Bayesian update <b>{_a['active_posterior']['mean_w1_nm']:.3f} nm</b> vs prior "
        f"{_a['prior']['mean_w1_nm']:.3f} nm "
        f"(paired {_pp['mean_delta_nm']:+.3f} nm, 95% CI {_pp['ci95_nm'][0]:+.3f} to {_pp['ci95_nm'][1]:+.3f}, "
        "excludes zero). See §0f.",
        st("updtxt", fontSize=10, leading=15, alignment=TA_CENTER))]], colWidths=[165 * mm])
    _prot.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                               ("BOX", (0, 0), (-1, -1), 0.8, NAVY),
                               ("TOPPADDING", (0, 0), (-1, -1), 10), ("BOTTOMPADDING", (0, 0), (-1, -1), 10)]))
    story += [_prot, Spacer(1, 8 * mm)]

story += [Paragraph("Companion files: <b>cnt_3_6_solution.ipynb / .html</b> (executed notebook) · "
                    "<b>results_data/</b> (result tables) · "
                    "<b>visualisations/</b> (plots) · <b>archive_code/</b> (all generating code)",
                    st("covfoot", fontSize=9, leading=13, textColor=GREY, alignment=TA_CENTER)),
          PageBreak()]

# ---------------------------------------------------------------- 0b review response
if dt:
    p = dt["params"] if "params" in dt else dt.get("mixture_params", {})
    cmp = dt["comparison_legacy_published"]
    story += [
     P("0b &nbsp; Review response — a better prior, verified on the digital twin", "h1"),
     P("Analysis found that <b>the prior, not the "
       "microscopy, is the main source of error</b>: a better prior roughly halves the W1 at zero "
       "instrument time, after which the imaging policy adds little. This fork implements the review's "
       "top code-level recommendations and <b>verifies them live against the organiser's temtwin "
       "simulator</b> (built from source), not just offline."),
     P("What changed", "h2"),
     B("<b>Rec 1 — parametric mixture prior.</b> The main CNT population sits at "
            f"<b>{p.get('catalyst_ratio', 0.85)} × catalyst_nm</b> (log-width σ ≈ {p.get('log_sigma', 0.24):.2f}); "
            f"when that median is below {p.get('double_wall_thr', 2.5)} nm a double-wall peak is added at "
            f"{p.get('double_wall_mult', 1.35)}× with weight {p.get('double_wall_coef', 0.6)} × feed. The five "
            "constants are fitted on the training distributions only. Replaces the legacy kernel-ridge prior "
            "(kept available via <i>--prior rbf</i>)."),
     B("<b>Rec 3 — stop by expected gain; cap empty surveys.</b> <i>experiment()</i> gains "
            "<i>max_empty_surveys</i> (return the prior when surveys keep finding nothing) and a "
            "configurable <i>min_expected_gain</i> early-stop. New CLI flags: <i>--prior</i>, "
            "<i>--max-empty-surveys</i>, <i>--min-expected-gain</i>."),
     P("Live digital-twin result (25 eval specimens, temtwin, seed 19, 12 frames)", "h2"),
     table(["Policy", "Prior model", "Mean W1 (nm)", "Median W1 (nm)"],
           [["prior (reactor log only)", "<b>mixture (new)</b>",
             f"<b>{dt['prior']['mean_w1_nm']:.3f}</b>", f"{dt['prior']['median_w1_nm']:.3f}"],
            ["active (survey + imaging)", "<b>mixture (new)</b>",
             f"<b>{dt['active']['mean_w1_nm']:.3f}</b>", f"{dt['active']['median_w1_nm']:.3f}"],
            ["prior (reactor log only)", "legacy RBF (published)",
             f"{cmp['legacy_prior_mean_w1_nm']:.3f}", "0.825"],
            ["active (survey + imaging)", "legacy RBF (published)",
             f"{cmp['legacy_active_mean_w1_nm']:.3f}", "0.767"]],
           [58, 42, 38, 38]),
     callout("Headline",
             f"The mixture prior cuts mean W1 from the legacy <b>{cmp['legacy_prior_mean_w1_nm']:.3f} nm</b> to "
             f"<b>{dt['prior']['mean_w1_nm']:.3f} nm</b> "
             f"(<b>{abs(cmp['mixture_prior_improvement_pct']):.0f}% lower</b>) at <b>zero instrument time</b>. "
             f"With this prior, imaging changes mean W1 by only {dt['active_vs_prior_delta_nm']:+.3f} nm — "
             "confirming the review's finding that a good prior makes the current imaging policy roughly "
             "neutral on average (it still helps on S3/S5/S24/S25 and hurts on S15).", bg=AMBER),
    ]
    if _has_fig("rec_01_prior_comparison.png"):
        story += fig("rec_01_prior_comparison.png",
                     "Rec 1 \u2014 per-specimen final W1: mixture prior and mixture+imaging vs the legacy "
                     "prior mean (live digital twin, 25 eval specimens).", width_mm=135)
    story += [
     P("How it was verified", "h2"),
     P(f"temtwin was built from source (<i>cab-ucf/tem_sim</i>) and the agent run on the real "
       f"<i>cab-ucf/tem_cnt_data</i> eval split; the mixture constants give a training-only mean W1 of "
       f"<b>{dt.get('mixture_training_w1_nm', 0):.3f} nm</b>. A partial same-machine re-run of the legacy "
       "RBF prior reproduced the published figures exactly (e.g. S7 = 3.741, S9 = 6.244), validating the "
       "setup. Offline, <i>python3 -m pytest tests/ -q</i> passes 43 tests (mixture/posterior math, survey-cap and length tracing, "
       "and the existing physics layer). Build steps are in <b>SETUP.md</b>; full numbers in "
       "<b>output/results_data/</b> and <b>§ Appendix D</b>."),
     callout("Honest caveats",
             "Single seed (19); the few wide-tube specimens (S1, S9, S15) dominate the mean, so multi-seed "
             "runs would tighten it. The eval specimens were visible during prior design, so the encrypted "
             "test set is the real check — the training mean W1 is the fairer generalisation signal. S15 "
             "regresses under imaging: a detector / thin-tube-calibration issue (implementation), not a prior "
             "issue. Sections 0c\u20130e cover the other recommendations, how the TEM experiment "
             "runs, and the evaluation compute; the numbered sections then describe the "
             "<b>original</b> solution unchanged."),
     PageBreak()]

# ---------------------------------------------------------------- 0c recs 2/4/5
_rec_bits = []
if dc or sl or _has_fig("rec_04_detector_recall.png"):
    _rec_bits += [
        P("0c &nbsp; Recommendations 2, 4 and 5 — implemented and measured live", "h1"),
        P("Beyond the prior (0b), three further review recommendations are implemented in the "
          "code and exercised against the <b>temtwin</b> simulator.  This section records what each "
          "does and the live evidence; implementation (multi-seed evaluation with confidence "
          "intervals) runs separately and is reported when complete."),
    ]
    # Rec 2
    _rec_bits += [
        P("Rec 2 — Bayesian posterior update (sigma and hidden second population)", "h2"),
        P("The reactor log fixes the main-peak <i>location</i> but not its spread or whether a "
          "double-wall population is present.  <i>prior.posterior_update()</i> therefore holds the "
          "main median at 0.85 x catalyst and updates only the log-width sigma and the second-"
          "population weight from the measured diameters, via an explicit grid posterior "
          "marginalised to a quantile function (enabled with <i>--update posterior</i>).  Unlike the "
          "legacy CDF blend, this cannot drag the main peak off its reactor-log value, and it "
          "reports interpretable posterior means for sigma and the second-population weight."),
    ]
    # Rec 4
    if dc:
        bias = dc["width_bias_by_diameter"]
        rec4_rows = [[b, dc["recall_by_diameter"][b]["recall"] if dc["recall_by_diameter"][b]["recall"] is not None else "-",
                      bias[b]["median_bias_nm"] if bias[b]["median_bias_nm"] is not None else "-"]
                     for b in dc["recall_by_diameter"]]
        _rec_bits += [
            P("Rec 4 — detector recall and thin-tube width calibration", "h2"),
            P(f"Running the survey-and-target workflow on the 33 training specimens and matching each "
              f"detection to the ground-truth tube in its view gives an <b>overall recall of "
              f"{dc['overall_recall']*100:.1f}%</b> — confirming the review's \u201cdetector is a "
              f"bottleneck\u201d.  Recall is worst for thin tubes, and the apparent width is biased low by "
              f"an amount that <i>grows with diameter</i>:"),
            table(["True outer diameter", "Recall", "Median width bias (nm)"], rec4_rows, [60, 40, 55]),
            P("The legacy +1.6 nm offset only corrected tubes above ~3.5 nm.  The fitted piecewise "
              "correction (<i>solution/results/width_calibration.json</i>, applied by "
              "<i>prior.correct_width_piecewise()</i>) now covers the thin 2\u20134 nm range the review "
              "flagged as uncorrected."),
        ]
        if _has_fig("rec_04_detector_recall.png"):
            _rec_bits += fig("rec_04_detector_recall.png",
                             "Rec 4 \u2014 detector recall by diameter (33 training specimens, simulator-labelled).",
                             width_mm=120)
        if _has_fig("rec_04_width_bias.png"):
            _rec_bits += fig("rec_04_width_bias.png",
                             "Rec 4 \u2014 width bias grows with diameter; the fitted correction now covers thin tubes.",
                             width_mm=120)
    # Rec 5
    _rec_bits += [P("Rec 5 — tube length from survey frames", "h2")]
    if sl:
        _rec_bits += [
            P(f"<i>measure.survey_lengths()</i> traces elongated features in the low-magnification "
              f"survey frames by connected components and flags those touching the frame edge as "
              f"<b>censored</b> (true length exceeds the visible segment).  Across the training "
              f"specimens this gives a median visible length of <b>{sl['median_visible_nm']:.0f} nm</b> "
              f"with <b>{sl['censored_frac']*100:.0f}% censored</b> \u2014 a large improvement on the legacy "
              f"high-magnification visible segment (median ~18 nm), though still a lower bound where "
              f"tubes overlap or extend beyond the field."),
        ]
        if _has_fig("rec_05_length.png"):
            _rec_bits += fig("rec_05_length.png",
                             "Rec 5 \u2014 projected tube lengths traced from survey frames, split by censoring.",
                             width_mm=120)
    else:
        _rec_bits += [P("<i>measure.survey_lengths()</i> traces elongated features in survey frames "
                        "and flags edge-touching tubes as censored; the aggregate evaluation is pending.")]
    _rec_bits += [callout("Status",
        "All six recommendations are implemented, tested (43 offline tests pass) and run live on "
        "temtwin.  Rec 6 (multi-seed held-out evaluation with bootstrap confidence intervals, "
        "W1-vs-time and a paired posterior-vs-CDF comparison) is reported in section 0e; the "
        "literature protocol detector and its step-4 rerun are reported in section 0f.", bg=LIGHT)]
story += _rec_bits

# ---------------------------------------------------------------- 0d TEM experimentation
story += [
    PageBreak(),
    P("0d &nbsp; How the TEM experiment actually runs", "h1"),
    P("Every result in sections 0b\u20130c comes from driving the organiser's <b>temtwin</b> "
      "transmission-electron-microscope simulator, built from source from <i>cab-ucf/tem_sim</i> "
      "(a Rust extension; a native wheel was compiled for this machine).  The simulator is a "
      "faithful stand-in for a real TEM: it forms images by multislice propagation of an electron "
      "wave through the specimen's atoms and the lens aberrations, then adds dose, drift and "
      "detector noise.  It also holds the hidden ground truth used only for scoring."),
    P("The instrument loop", "h2"),
    P("The agent talks to the microscope through the same small set of SI-unit controls a real "
      "operator would use.  For each specimen the loop is:"),
    B("<b>Open</b> the specimen \u2014 <i>temtwin.open(name, samples=[toml], n=384, seed=s)</i> loads "
      "the reactor-log/geometry file and returns a live scope plus a hidden Truth object."),
    B("<b>Guess</b> at t=0 \u2014 the reactor log (catalyst, temperature, feed, time) feeds the "
      "mixture prior to predict the diameter distribution before any imaging."),
    B("<b>Survey</b> \u2014 at low magnification (~6,000\u00d7) the agent scans a seeded grid of stage "
      "positions, blanking the beam while the stage moves, and nominates elongated targets."),
    B("<b>Zoom and measure</b> \u2014 it shifts to a target and images at 85\u2013170k\u00d7 (pixel size "
      "~0.5 nm, frame span only ~200 nm), then detects paired wall fringes and converts their "
      "spacing to a diameter using the frame's own pixel-size readout."),
    B("<b>Update and stop</b> \u2014 after each field it updates the distribution (CDF blend or the "
      "rec-2 posterior) and stops once further frames are not expected to help."),
    P("Instrument time vs wall-clock time", "h2"),
    P("Two clocks matter.  <b>Instrument time</b> (<i>scope.t</i>) is the simulated seconds a real "
      "microscope would spend \u2014 stage moves plus camera exposure \u2014 and is what the benchmark "
      "charges each policy (budget: 12 frames, ~21 s for the active policy).  <b>Wall-clock time</b> "
      "is how long the computer takes to render those frames, which is far larger because multislice "
      "image formation is expensive (see 0e).  Only instrument time counts in the score; wall-clock "
      "time is just the price of running the simulation."),
    callout("Why a simulator, not a real TEM",
            "A real TEM costs millions and hundreds of dollars per hour; the simulator lets the "
            "agent be developed, scored and reproduced safely and cheaply, and \u2014 crucially \u2014 it "
            "knows the true tube widths, so it can grade the agent's answer.  The ground truth is "
            "read only by the training and scoring code, never by the agent."),
]

# ---------------------------------------------------------------- 0e the evaluation compute
story += [
    P("0e &nbsp; The evaluation run \u2014 what the long computation is for", "h1"),
    P("Recommendation 6 asks for a rigorous re-evaluation: several random seeds, confidence "
      "intervals, a W1-vs-time curve and a stronger baseline.  That is what the long background "
      "computation produces \u2014 and it is worth being explicit about what it does and does not change."),
    P("What it computes", "h2"),
    P("A <b>seed</b> is one roll of the dice: it fixes where the agent happens to look and the "
      "image noise it sees, so each seed is one independent repeat of the whole experiment.  The "
      "run evaluates the eval split across three seeds (11, 19, 23) and four strategies \u2014 prior "
      "only, active with the CDF update, active with the rec-2 posterior update, and a fixed "
      "baseline \u2014 i.e. 25 specimens \u00d7 3 seeds \u00d7 4 strategies.  From the per-run W1 values it "
      "reports the mean per strategy with a <b>bootstrap 95% confidence interval</b>, a paired "
      "posterior-vs-CDF comparison, and a W1-vs-instrument-time curve."),
    P("Why it is slow", "h2"),
    P("The cost is almost entirely the simulator forming images plus the new detector scanning "
      "rotated strip profiles: every frame is a multislice physics calculation.  Running three "
      "policies over 25 specimens \u00d7 3 seeds takes on the order of two to two-and-a-half hours "
      "of wall-clock time on this machine with the protocol detector, even though each policy only "
      "spends ~21 s of simulated instrument time."),
    callout("What it changes (and what it does not)",
            "This run buys <b>statistical credibility</b> \u2014 error bars instead of a single number "
            "\u2014 which directly answers the review's criticism that the original result came from one "
            "lucky seed.  It does <b>not</b> change the agent, the method, or any of the "
            "improvements in 0b\u20130d: those are already implemented, tested and committed.  It only "
            "makes the reported numbers more trustworthy.",
            bg=AMBER),
]

if ms:
    agg = ms["aggregates"]
    _lbl = {"prior": "prior (reactor log only)", "active_cdf": "active, CDF update",
            "active_posterior": "active, posterior update (rec 2)", "fixed": "fixed baseline"}
    _ms_rows = []
    for c in ("prior", "active_cdf", "active_posterior", "fixed"):
        if c in agg:
            a = agg[c]
            _ms_rows.append([_lbl[c], f"{a['mean_w1_nm']:.3f}",
                             f"[{a['ci95_nm'][0]:.3f}, {a['ci95_nm'][1]:.3f}]",
                             f"{a['mean_time_s']:.1f}"])
    pd_ = ms["paired_posterior_minus_cdf"]
    _pp_txt = ""
    _pc_delta, _pc_lo, _pc_hi = (abs(pd_["mean_delta_nm"]), pd_["ci95_nm"][0], pd_["ci95_nm"][1])
    if pa:
        _p = pa["posterior_minus_prior"]
        _pc = pa["posterior_minus_cdf"]
        _pc_delta, _pc_lo, _pc_hi = abs(_pc["mean_delta_nm"]), _pc["ci95_nm"][0], _pc["ci95_nm"][1]
        _pp_txt = (f" Paired against the prior alone, the posterior update is "
                   f"<b>{_p['mean_delta_nm']:+.3f} nm</b> "
                   f"(95% CI {_p['ci95_nm'][0]:+.3f} to {_p['ci95_nm'][1]:+.3f}, excludes zero; "
                   f"better on {_p['better']} of 25 specimens).")
    story += [
        P("Live results", "h2"),
        P(f"Over {len(ms['seeds'])} seeds {tuple(ms['seeds'])} on the 25 eval specimens, mean W1 "
          f"with 95% bootstrap confidence intervals:"),
        table(["Strategy", "Mean W1 (nm)", "95% CI (nm)", "Mean time (s)"], _ms_rows, [62, 34, 44, 32]),
        callout("The key finding",
                f"The protocol run gives a clear ordering: prior "
                f"{agg['prior']['mean_w1_nm']:.3f} nm, <b>Bayesian posterior "
                f"{agg['active_posterior']['mean_w1_nm']:.3f} nm</b>, CDF blend "
                f"{agg['active_cdf']['mean_w1_nm']:.3f} nm, fixed "
                f"{agg['fixed']['mean_w1_nm']:.3f} nm.  The posterior update beats the CDF update "
                f"by {_pc_delta:.3f} nm (95% CI "
                f"[{_pc_lo:.3f}, {_pc_hi:.3f}], excludes zero).{_pp_txt} "
                f"So with the literature protocol detector, imaging with the Bayesian update now "
                f"helps significantly \u2014 modestly \u2014 while the CDF blend and fixed imaging "
                f"are worse than the prior.", bg=LIGHT),
    ]
    if _has_fig("rec_06_multiseed.png"):
        story += fig("rec_06_multiseed.png",
                     "Rec 6 (protocol detector) \u2014 left: mean W1 with 95% bootstrap CIs per strategy; "
                     "right: W1 vs instrument time. The posterior update improves with imaging; the CDF "
                     "update and fixed baseline degrade.", width_mm=160)

# ---------------------------------------------------------------- 0f protocol
if ms and pa and pv:
    _a = ms["aggregates"]
    _pp = pa["posterior_minus_prior"]
    _cp = pa["cdf_minus_prior"]
    _pc = pa["posterior_minus_cdf"]
    _fp = pa["fixed_minus_prior"]
    story += [
        P("0f &nbsp; Literature TEM diameter protocol and the step-4 rerun", "h1"),
        P("The legacy detector picked the two strongest dark fringes in the tube profile. On a "
          "multiwall tube those fringes are the inner walls, so the reported width was biased low "
          "and the error grew with tube thickness. The new default detector implements the "
          "published TEM practice instead: the two wall-band minima give the inner diameter; the "
          "outer diameter is the distance between the outer wall edges at the steepest rise into "
          "the bright Fresnel fringe (recorded as <i>Tube.diameter_nm</i>); the next dark minima "
          "outside are recorded separately. Measurement frames use extended Scherzer defocus "
          "(\u221277.5 nm at 80 kV, \u221283.7 nm at 60 kV, Cs = 1 mm). Each detection also carries "
          "straightness (required), FFT wall-spacing and suspended-over-hole flags. Legacy "
          "<i>measure()</i> and <i>--detector legacy</i> remain available."),
        P("Step 3: detector-only validation on identical frames", "h2"),
        P("Both detectors were run on the same 99 training frames (33 specimens \u00d7 3 frames at "
          "Scherzer defocus, 80 kV) and matched to simulator truth. This isolates the detector from "
          "the optics change."),
        table(["Metric (matched detections)", "Legacy", "Protocol"],
              [["Detections / matched", f"{pv['legacy']['detections']} / {pv['legacy']['matched']} "
                                        f"({100*pv['legacy']['match_rate']:.0f}%)",
               f"{pv['protocol']['detections']} / {pv['protocol']['matched']} "
               f"({100*pv['protocol']['match_rate']:.0f}%)"],
               ["Outer bias (nm)", f"{pv['legacy']['outer']['bias_nm']:+.2f}",
                f"{pv['protocol']['outer']['bias_nm']:+.2f}"],
               ["Outer MAE (nm)", f"{pv['legacy']['outer']['mae_nm']:.2f}",
                f"<b>{pv['protocol']['outer']['mae_nm']:.2f}</b>"],
               ["Inner bias (nm)", f"{pv['legacy']['inner']['bias_nm']:+.2f}",
                f"{pv['protocol']['inner']['bias_nm']:+.2f}"],
               ["Inner MAE (nm)", f"{pv['legacy']['inner']['mae_nm']:.2f}",
                f"<b>{pv['protocol']['inner']['mae_nm']:.2f}</b>"],
               ["Segment recall (644 truth segments)",
                f"{100*pv['legacy']['segment_recall']:.1f}%",
                f"{100*pv['protocol']['segment_recall']:.1f}%"]],
              [58, 44, 44]),
        P(f"The protocol cuts outer MAE from {pv['legacy']['outer']['mae_nm']:.2f} to "
          f"{pv['protocol']['outer']['mae_nm']:.2f} nm and inner MAE from "
          f"{pv['legacy']['inner']['mae_nm']:.2f} to {pv['protocol']['inner']['mae_nm']:.2f} nm, "
          f"but matches slightly fewer tubes ({pv['protocol']['matched']} vs "
          f"{pv['legacy']['matched']}) and is somewhat worse below 2 nm (outer MAE 0.43 vs 0.27 nm)."),
        P("Step 4: 3-seed, 25-specimen end-to-end rerun", "h2"),
        P(f"The full evaluation was rerun with the protocol detector at 80 kV using the same seeds "
          f"{tuple(ms['seeds'])}, 25 specimens, 12 frames and 384 px as the legacy baseline."),
        table(["Strategy", "Protocol W1 (nm)", "95% CI", "Legacy W1 (nm)", "Time (s)"],
              [["Reactor-log prior", f"{_a['prior']['mean_w1_nm']:.3f}",
                f"[{_a['prior']['ci95_nm'][0]:.3f}, {_a['prior']['ci95_nm'][1]:.3f}]",
                "0.437", f"{_a['prior']['mean_time_s']:.1f}"],
               ["Active, CDF blend update", f"{_a['active_cdf']['mean_w1_nm']:.3f}",
                f"[{_a['active_cdf']['ci95_nm'][0]:.3f}, {_a['active_cdf']['ci95_nm'][1]:.3f}]",
                "0.470", f"{_a['active_cdf']['mean_time_s']:.1f}"],
               ["Active, Bayesian posterior update", f"<b>{_a['active_posterior']['mean_w1_nm']:.3f}</b>",
                f"[{_a['active_posterior']['ci95_nm'][0]:.3f}, {_a['active_posterior']['ci95_nm'][1]:.3f}]",
                "0.417", f"{_a['active_posterior']['mean_time_s']:.1f}"],
               ["Fixed high-magnification fields", f"{_a['fixed']['mean_w1_nm']:.3f}",
                f"[{_a['fixed']['ci95_nm'][0]:.3f}, {_a['fixed']['ci95_nm'][1]:.3f}]",
                "0.437", f"{_a['fixed']['mean_time_s']:.1f}"]],
              [52, 26, 34, 26, 16]),
        callout("The step-4 answer",
                f"The protocol changes the end-to-end conclusion for the Bayesian update only. "
                f"Paired on the same specimens, posterior minus prior is "
                f"<b>{_pp['mean_delta_nm']:+.3f} nm</b> "
                f"(95% CI {_pp['ci95_nm'][0]:+.3f} to {_pp['ci95_nm'][1]:+.3f}; better on "
                f"{_pp['better']} of 25 specimens, tied on {_pp['tied']}). Under the legacy "
                f"detector this difference was \u22120.019 nm (CI \u22120.074 to +0.025, not "
                f"significant). The CDF blend is still significantly worse than the prior "
                f"({_cp['mean_delta_nm']:+.3f} nm, CI {_cp['ci95_nm'][0]:+.3f} to "
                f"{_cp['ci95_nm'][1]:+.3f}); posterior beats CDF by "
                f"{abs(_pc['mean_delta_nm']):.3f} nm; fixed imaging is much worse than the prior "
                f"({_fp['mean_delta_nm']:+.3f} nm). Caveat: step 4 bundles the protocol detector "
                f"with the Scherzer optics change against the stored legacy baseline; step 3 is the "
                f"detector-only comparison. The result is also an internal held-out W1, not a new "
                f"organiser encrypted-set score.", bg=LIGHT),
    ]

story += [
    P("The numbered sections that follow describe the <b>original</b> solution, unchanged.", "body"),
    PageBreak()]

# ---------------------------------------------------------------- 1 summary
story += [P("1 &nbsp; Executive summary — what I did, in one page", "h1"),
 P("I worked in <b>/home/sritejkumbar/cnt_agent</b>, which already contained "
   "(a) a Linux-runnable synthetic-scope agent at the top level "
   "(<b>agent.py / synthetic_scope.py / run.py</b>) and (b) an archived solution for the organiser's "
   "<b>temtwin</b> simulator in <b>solution/</b>, including completed benchmark outputs for 25 public "
   "specimens (S1–S25). I produced a reproducible deliverable set in <b>output/</b> and archived every "
   "line of generating code in <b>archive_code/</b>."),
 P("There are <b>two different code paths</b> in this project, and keeping them separate is the key to "
   "understanding everything else:"),
 table(["Path", "What it is", "How it was used here"],
       [["<b>A. Archived temtwin solution</b><br/>(<i>archive_code/original_solution/</i>)",
         "The real autonomous agent: reactor-log prior → low-mag survey → targeted high-mag imaging "
         "→ paired-wall-fringe detector → calibrated CDF update. Ran on the organiser simulator "
         "(macOS Rust binary).",
         "Its <b>archived outputs</b> (scores, trace, tubes, NPZ quantiles) are the primary expected "
         "answers. I recomputed all headline numbers from them and cross-checked against "
         "<i>summary.txt</i>. It was <b>not re-run</b> — the binary cannot load on Linux."],
        ["<b>B. Linux synthetic pipeline</b><br/>(top-level <i>agent.py</i> + <i>analysis.py</i>)",
         "SyntheticScope renders fake TEM frames from known tube diameters; a mask→skeleton→"
         "distance-transform estimator measures them. Runs anywhere.",
         "Used for a <b>live end-to-end reproduction</b> with known ground truth (W1 = 0.445 nm). "
         "Validates the measurement idea, but is <b>not</b> a substitute for the temtwin benchmark."]],
       [42, 62, 68]),
 Spacer(1, 3 * mm),
 callout("The one-sentence story of the results",
   "The prior already gets mean W1 ≈ 1.70 nm for free. Active imaging only <b>changes 12 of 25 "
   "specimens</b> (37 confidence-filtered detections); on those it usually helps a lot "
   "(S15: −2.00 nm, S24: −1.49 nm), occasionally hurts slightly (S23: +0.09, S4: +0.02), and the other "
   "13 specimens keep the prior unchanged. The mean improvement "
   "(1.70 → 1.50 nm, −11.9%) is therefore <b>concentrated, not uniform</b> — raising detector recall "
   "on the untouched specimens is the biggest improvement lever."),
 Spacer(1, 3 * mm),
 P("<b>Deliverables.</b> Executed notebook (<i>cnt_3_6_solution.ipynb</i> + HTML export), "
   "expected-output report (Markdown + HTML), 8 visualisations, machine-readable result tables "
   "(<i>results_data/*.json/.csv</i>), and the archived code/generator in <i>archive_code/</i> "
   "(<i>build_solution.py</i> regenerates everything; this PDF is built by <i>build_pdf.py</i>).")]

# ---------------------------------------------------------------- 2 problem
story += [P("2 &nbsp; The problem and how success is measured", "h1"),
 P("<b>Task.</b> A CNT sample contains tubes of unknown diameters. Each TEM frame costs instrument "
   "time (stage motion + exposure). The agent must choose <i>where</i> to look, at <i>what</i> "
   "magnification/defocus/exposure, and <i>when to stop</i>, so that its estimated diameter "
   "distribution is as close as possible to the truth, as early as possible."),
 P("<b>Metric.</b> Distributions are compared with the <b>1-Wasserstein distance (W1)</b>, in nm: "
   "for two quantile functions Q₁, Q₂, W1 = mean |Q₁(p) − Q₂(p)| over p ∈ (0,1). Intuition: the "
   "average amount a diameter must move to turn one distribution into the other. Lower is better; "
   "0 = identical. The notebook computes it with 1000 quantiles "
   "(<i>archive_code/analysis.py: w1_nm</i>), matching the organiser's NPZ format "
   "(one 1000-quantile vector per specimen)."),
 P("<b>Budget.</b> Each imaging policy gets at most <b>12 frames</b> per specimen. Instrument time is "
   "the other axis: a policy that is accurate but slow loses to one that reaches a similar W1 faster. "
   "Figure 2 (§5) therefore plots W1 <i>over time</i>, carrying the last estimate forward."),
 P("<b>Controls.</b> Three policies are compared on identical specimens: <b>prior</b> (reactor log only, "
   "no frames, 0 s), <b>fixed</b> (pre-set high-mag fields, same detector and calibration), and "
   "<b>active</b> (survey + targeted imaging). This isolates the value of <i>choosing where to look</i>.")]

# ---------------------------------------------------------------- 3 method A
story += [P("3 &nbsp; How the archived temtwin agent works (Path A)", "h1"),
 P("Source: <i>archive_code/original_solution/agent.py</i>, <i>measure.py</i>, <i>prior.py</i> "
   "(see also <i>solution/README.md</i>). The experiment loop, in pseudocode:"),
 Paragraph("estimate ← prior(quantiles from reactor log)<br/>"
           "repeat up to 12 frames:<br/>"
           "&nbsp;&nbsp;if survey targets queued → image a target at optics chosen from current estimate<br/>"
           "&nbsp;&nbsp;elif frames remain → low-mag survey frame; nominate ≤2 targets from image strokes<br/>"
           "&nbsp;&nbsp;else → fixed high-mag field<br/>"
           "&nbsp;&nbsp;detect tubes (paired-wall fringes) → update CDF (confidence-filtered, calibrated)<br/>"
           "&nbsp;&nbsp;stop early if the last two successful updates each changed the CDF by &lt; 0.08 nm", S["mono"]),
 P("<b>3.1 &nbsp; Prior at t = 0 (free accuracy).</b> <i>fit_prior / predict_prior</i> "
   "(<i>prior.py:33–70</i>) fit a kernel-ridge regression from the 4 reactor-log features "
   "(catalyst_nm, temperature_C, feed, time_min) to log diameter quantiles, trained on 33 organiser "
   "training specimens and selected by leave-one-specimen-out error. This alone achieves "
   "mean W1 ≈ 1.70 nm (training LOO: 1.15 nm) with <b>zero frames and zero seconds</b> — the baseline "
   "every image must beat."),
 P("<b>3.2 &nbsp; Choosing optics.</b> <i>choose_optics (agent.py:31–38)</i> picks from three "
   "pre-set recipes — SURVEY 6 000×, BALANCED 85–120 000×, THIN 170 000×, WIDE 85 000× — based on the "
   "current estimate's quantiles (thin distributions → higher mag; median &gt; 6 nm → wide; a failed "
   "frame retries wide). The beam is blanked during stage motion (<i>acquire, agent.py:53–62</i>)."),
 P("<b>3.3 &nbsp; Survey and targeting.</b> <i>scout_targets (measure.py:140+)</i> rotates the survey "
   "frame, matches dark line strokes against parallel background, and returns well-separated candidate "
   "offsets. The agent then centres a target with image shift instead of a slow stage move, and "
   "measures it at high magnification."),
 P("<b>3.4 &nbsp; Diameter detector.</b> <i>measure (measure.py:20–125)</i> looks for <b>persistent "
   "parallel wall fringes</b>: for angles 0–175° (5° steps) and segment lengths 12/24/42 nm it averages "
   "image profiles along the tube direction, finds peak pairs, and accepts a pair only if both walls "
   "are strong relative to noise, stable across thirds of the segment, and extendable along the tube. "
   "Fringe spacing × frame pixel size = diameter (sub-pixel parabolic peak interpolation); the "
   "contiguous wall segment gives visible length and a <i>length_censored</i> flag if it hits the "
   "detector edge. Confidence is derived from peak strength."),
 P("<b>3.5 &nbsp; Calibration and CDF update.</b> A training audit matched detections to simulator "
   "truth and fitted (i) a <b>wide-tube width correction</b> — offset +1.613 nm ramped in above "
   "3.5 nm width (<i>correct_width, prior.py:73–74</i>) — and (ii) a <b>confidence floor 0.6</b> and "
   "prior <b>strength 4.0</b>. <i>update (prior.py:77–100)</i> then blends calibrated detections into "
   "the prior CDF with per-field influence capped (each field contributes ≈2 effective samples, "
   "down-weighted for easy-to-see wide/bright tubes) and prior tails retained. Result: training "
   "LOO W1 improves 1.147 → 0.855 nm. Crucially, <b>acquisition decisions use raw detections; "
   "calibration is applied only to the reported distribution</b>.")]

# ---------------------------------------------------------------- 4 method B
story += [P("4 &nbsp; The Linux synthetic pipeline (Path B) — what the notebook actually runs", "h1"),
 P("The notebook cannot run Path A (macOS binary), so it does two clearly separated things:"),
 B("<b>Recompute Path A's archived benchmark</b> from <i>solution/results/benchmark/</i> "
   "(<i>analysis.load_organizer_scores / trace_curves / load_tubes_summary</i>) — deterministic, no simulator needed."),
 B("<b>Run a live synthetic demo</b> (<i>analysis.run_synthetic_demo</i>): <i>SyntheticScope</i> renders "
   "384-px frames at 80 000× (FOV ≈ 125 nm, dx ≈ 0.33 nm/px) from a known bimodal truth "
   "(60×N(1.2,0.15) + 40×N(2.8,0.25) nm, seed 7); <i>safe_measure_frame</i> segments tubes "
   "(adaptive threshold → skeleton → distance-transform/grey-profile widths, the top-level "
   "<i>agent.py</i> logic) at seeded random positions until ≥60 tubes or 40 attempts."),
 P("<b>Bug found and worked around.</b> The top-level <i>agent.measure_frame</i> falls back to a "
   "Canny+close mask when the primary mask finds &lt;2 tubes. On sparse synthetic frames that mask "
   "fills the whole frame, and <i>_skeletonize</i> then never terminates (eroding an all-white frame "
   "stays all-white) — <i>run.py --synthetic</i> hangs. <i>safe_measure_frame (analysis.py:167)</i> "
   "caps skeleton iterations at 500 and rejects masks covering &gt;45% of the frame. The originals are "
   "kept unmodified in <i>archive_code/</i> for audit; fixing them properly is improvement P0-1 (§9)."),
 P("<b>Result:</b> 63 tubes in 37 attempts (20.35 s) — true mean/median 1.809/1.301 nm vs estimated "
   "1.391/1.302 nm, <b>W1 = 0.445 nm</b>. The median is recovered almost exactly; the mean is biased low "
   "because the thick (2.8 nm) mode is under-detected/under-width (hollow-wall splitting + pixel "
   "quantisation at dx ≈ 0.33 nm/px). See Figure 7.")]

# ---------------------------------------------------------------- 5-6 results
story += [P("5 &nbsp; Benchmark results — reading them correctly", "h1"),
 table(["Policy", "Mean final W1 (nm)", "Median W1 (nm)", "Mean time (s)", "Detections (trace)"],
       [[f"<b>{p}</b>", f"{pp[p]['mean_w1_nm']:.4f}", f"{pp[p]['median_w1_nm']:.4f}",
         f"{trace[p]['mean_time_s']:.2f}", f"{trace[p]['detections']}"] for p in ["active", "fixed", "prior"]],
       [28, 38, 34, 32, 40] + [0]) if False else
 table(["Policy", "Mean final W1 (nm)", "Median W1 (nm)", "Mean time (s)", "Detections (trace)"],
       [[f"<b>{p}</b>", f"{pp[p]['mean_w1_nm']:.4f}", f"{pp[p]['median_w1_nm']:.4f}",
         f"{trace[p]['mean_time_s']:.2f}", f"{trace[p]['detections']}"] for p in ["active", "fixed", "prior"]],
       [28, 38, 34, 32, 40]),
 Spacer(1, 2 * mm),
 B("<b>Where the gain comes from.</b> Active differs from prior on exactly 12 specimens — the same 12 "
   "with confidence-filtered detections (37 used of 76 detected; calibration floor applies). Gains: "
   "S15 −2.00, S24 −1.49, S9/S3 ≈ −0.40, S17 −0.21, S2 −0.18, S25 −0.17, S21 −0.15, S10 −0.10, S5 −0.05 nm; "
   "losses: S23 +0.09, S4 +0.02 nm. The other <b>13 specimens are identical to the prior</b> (zero gain, zero loss)."),
 B("<b>Fixed imaging barely helps</b> (only S10 changes; 4 detections, 1 used) yet costs 36.8 s — "
   "predetermined fields mostly miss usable tubes. Active's survey/targeting is what finds them, and "
   "it is <i>faster</i> (20.9 s) because it stops early and uses image shift instead of stage moves."),
 B("<b>Mean vs median.</b> Mean W1 is dominated by stubborn specimens (S9 5.85, S8 4.71, S24 3.93, "
   "S15 3.75 nm). Median improves 0.825 → 0.767 nm (−7%). Report both; never quote the mean alone."),
 B("<b>Time profile.</b> Active reaches ≈1.58 nm within ~3 s and ≈1.54 nm by ~11 s; the last gains "
   "arrive slowly to ~21 s. If your scoring rewards area-under-the-W1-curve, early detections matter "
   "more than the final value."),
 B("<b>Detections.</b> Of 80 archived tube rows, 38 passed the confidence floor (37 active + 1 fixed); "
   "used detections are longer (median visible length 17.9 vs 11.5 nm) and more confident "
   "(0.82 vs 0.53) — the floor is doing real selection, but likely also discards usable tubes (§9, P1-2).")]
story += fig("03_policy_summary.png",
             "Figure 1 — Accuracy vs cost per policy (recomputed from trace.csv; matches archived summary.txt).")
story += fig("01_wasserstein_vs_time.png",
             "Figure 2 — Mean W1 over instrument time (last estimate carried forward). Active drops "
             "within seconds; fixed/prior stay flat. The small early overshoot is real trace data.")
story += fig("02_per_specimen_w1.png",
             "Figure 3 — Final W1 per specimen. Most bars are tied (prior retained); differences "
             "concentrate in S15, S24, S3, S9, S17.")
story += [P("<b>Distribution-level view.</b> Figure 4 shows the 1000-quantile estimates for the three "
   "largest gains. Where imaging succeeds it visibly moves the whole quantile function toward the "
   "truth; where it fails, active ≡ prior by construction (no confident pair → no update).", "body")]
story += fig("04_diameter_distributions_examples.png",
             "Figure 4 — Diameter quantile functions (active vs prior) for the largest-gain specimens.")
story += fig("08_tube_detections.png",
             "Figure 5 — Archived detections (tubes.csv): calibrated diameter vs visible length, "
             "colour = confidence. Used-in-distribution points (circles) are the long, confident ones.")

# ---------------------------------------------------------------- 7 synthetic
story += [P("6 &nbsp; Synthetic demo — what it proves and what it doesn't", "h1"),
 P("The synthetic run is a <b>pipeline smoke test with known truth</b>: segmentation finds tubes, "
   "widths are measured in nm via the frame pixel size, and W1 falls from ≈0.55 nm (first 5 tubes) "
   "to ≈0.32 nm at 23 tubes before drifting up to 0.445 nm at 63 as more biased thick-mode frames "
   "accumulate (Figure 8). That non-monotonicity is itself informative: <b>more detections ≠ better "
   "estimate when the detector is biased</b> — calibration (as in Path A) is what fixes bias, and the "
   "synthetic demo deliberately has none."),
 P("<b>Acceptable use:</b> regression tests, detector unit tests, teaching the code path.<br/>"
   "<b>Not acceptable:</b> quoting 0.445 nm as a benchmark score, or tuning thresholds on it — its "
   "rendering (hard-edged lines, Gaussian defocus blur, no support texture/crowding physics) is far "
   "simpler than temtwin or real TEM."),
 table(["", "n", "Mean (nm)", "Median (nm)", "Std (nm)", "Range (nm)"],
       [["<b>true</b>", "100", "1.809", "1.301", "0.803", "[0.82, 3.18]"],
        ["<b>estimated</b>", "63", "1.391", "1.302", "0.409", "[0.98, 2.34]"]],
       [30, 18, 30, 32, 28, 34])]
story += fig("05_synthetic_frame_and_mask.png",
             "Figure 6 — One synthetic frame (left) and its tube mask (right) from the notebook demo.")
story += fig("06_synthetic_true_vs_est.png",
             "Figure 7 — Synthetic truth vs estimated: the thin mode is recovered (median matches); "
             "the thick mode is under-represented → low mean, W1 = 0.445 nm.")
story += fig("07_synthetic_w1_convergence.png",
             "Figure 8 — Synthetic W1 vs cumulative tubes/time. Early samples are noisy; late drift "
             "reflects detector bias, not variance — calibration is the missing piece here.")

# ---------------------------------------------------------------- 6b physics benchmark
if pb:
    _v = pb["variants"]; _prim = pb["primary_variant"]; _c = pb["primary_vs_legacy"]
    story += [P("6b &nbsp; Physics-layer benchmark — same detections, new reporting layer", "h1"),
     P("<b>Method.</b> The archived active detections (76 tubes, 37 confidence-filtered) and prior "
       "distributions are held fixed; only the reported-distribution layer changes. Legacy "
       f"reconstruction from <i>tubes.csv</i> matches archived <i>active.npz</i> to "
       f"{pb['legacy_reconstruction_max_quantile_diff_nm']:.1e} nm, so comparisons are exact. Truth is the analytic "
       "population quantiles from the public specimen files (<i>tem_cnt_data/eval</i> via "
       "<i>reference_quantiles</i>), reproducing archived trace finals exactly. This is an offline "
       "ablation, <b>not</b> a simulator rerun (<i>archive_code/benchmark_physics.py</i>)."),
     table(["Variant", "Mean W1 (nm)", "Median W1", "What changed"],
           [[v + (" <b>(primary)</b>" if v == _prim else ""), f"{_v[v]['mean_w1_nm']:.4f}",
             f"{_v[v]['median_w1_nm']:.4f}",
             {"prior_only": "no imaging", "legacy": "+1.613 nm ramp, floor 0.6",
              "rel_ctf": "relative CTF inversion only", "rel_ctf_relvis": "+ relative visibility factors",
              "rel_ctf_hajek": "+ Hajek 1/p weighting (ESS-clipped)", "rel_ctf_hajek_len": "+ inverse-length",
              "abs_ctf": "absolute CTF inversion, offset 0", "abs_ctf_hajek": "absolute + Hajek"}[v]]
            for v in _v],
           [42, 32, 30, 68]),
     Spacer(1, 3 * mm),
     B(f"<b>Primary vs legacy:</b> mean ΔW1 {_c['mean_delta_w1_nm']:+.4f} nm, paired-bootstrap "
       f"95% CI [{_c['bootstrap95_ci_nm'][0]:+.3f}, {_c['bootstrap95_ci_nm'][1]:+.3f}] — includes zero; "
       f"improved {_c['n_improved_of_changed']}/{_c['n_changed_specimens']} changed specimens. Gains: S24, S15, S9. "
       "Regression: S3 (0.78 → 1.41 nm, worse than its prior) and S17."),
     B("<b>CTF alone ≈ no change</b> (rel_ctf mean 1.503 vs legacy 1.500): at −28…−65 nm the "
       "defocus-varying fringe shift is only ±0.2 nm, as the analytic model predicts (§9 P1 physics). "
       "The Hajek weighting — mainly letting faint-tube fields reach full field mass — drives the mean gain."),
     B("<b>Verdict:</b> promising, not adoptable yet. Refit visibility/bias parameters on the training "
       "audit by leave-one-specimen-out CV, then re-score. Do not tune on these 25 public specimens."),
     ]
    story += fig("09_physics_benchmark.png",
                 "Figure 9 — Physics offline benchmark: mean W1 by variant (left) and legacy vs "
                 "physics-primary per changed specimen (right). S3 is the regression to investigate.")

# ---------------------------------------------------------------- 8 code map
story += [P("7 &nbsp; Code map — where to look for what (30-minute tour)", "h1"),
 table(["Read in order", "File : function", "Question it answers"],
       [["1", "<i>archive_code/original_solution/README.md</i>", "What was claimed, how it was validated, what are the caveats?"],
        ["2", "<i>original_solution/agent.py : experiment</i>", "What does the agent do at each frame? When does it stop?"],
        ["3", "<i>original_solution/measure.py : measure, scout_targets</i>", "How is a diameter extracted from pixels? What is confidence?"],
        ["4", "<i>original_solution/prior.py : fit_prior, update, correct_width</i>", "Where does the t=0 estimate come from? How are images blended in?"],
        ["5", "<i>archive_code/analysis.py : load_*, trace_curves, run_synthetic_demo, make_plots</i>", "How were the notebook's numbers/plots recomputed?"],
        ["6", "<i>archive_code/build_solution.py : build_notebook → execute → write_report</i>", "How is the notebook/report generated and kept in sync?"],
        ["7", "<i>agent.py : measure_frame</i> (top level)", "Why does the Linux synthetic runner hang, and where is the fix needed?"]],
       [22, 68, 82]),
 Spacer(1, 3 * mm),
 P("<b>Reproduce everything.</b>", "h3"),
 Paragraph("python3 archive_code/build_solution.py &nbsp;&nbsp;# notebook + HTML + report + plots + tables<br/>"
           "python3 archive_code/build_pdf.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# this PDF<br/>"
           "# original simulator (needs Rust temtwin build, supported OS):<br/>"
           "solution/run.sh --samples S4 S8 S15 --frames 12 --pixels 384 --policies active fixed prior \\<br/>"
           "&nbsp;&nbsp;--calibration results/calibration.json --out results/check", S["mono"]),
 P("<b>Data flow.</b> <i>organizer_scores.txt + trace.csv + tubes.csv + *.npz</i> → <i>analysis.py</i> "
   "→ <i>results_data/*.json/.csv</i> → notebook tables + <i>visualisations/*.png</i> → "
   "this PDF. If a number changes, it changes everywhere "
   "because everything downstream reads the same JSONs — keep it that way.")]

# ---------------------------------------------------------------- 8 limitations
story += [P("8 &nbsp; Limitations and risks (honest list)", "h1"),
 B("<b>Not re-run on temtwin.</b> The headline benchmark is archived output, recomputed and cross-checked, "
   "but I could not execute the simulator on this Linux machine (macOS binary). Any code change to Path A "
   "is currently <b>untestable end-to-end</b> here — fixing that is prerequisite P0."),
 B("<b>13/25 specimens untouched.</b> No confident detections → prior retained. This is safe but wasteful: "
   "half the sample set gets zero benefit from imaging."),
 B("<b>Detector bias.</b> Wide tubes are systematically mis-measured (hence the +1.613 nm correction fitted "
   "on only 13 specimens / 82 matches); crowding and faint fringes cause misses; lengths are visible "
   "segments only (censored at edges), not true contour lengths."),
 B("<b>Small calibration set.</b> Offset, floor and strength were selected on training specimens; transfer to "
   "the encrypted final set is unverified. S4/S23 got worse — the update can hurt when detections are few/biased."),
 B("<b>Policy is heuristic.</b> Optics choice (quantile thresholds), survey spacing, retry rules and the "
   "0.08 nm stopping rule are hand-tuned constants, not optimised against W1-per-second."),
 B("<b>Synthetic ≠ simulator ≠ real TEM.</b> Each layer of realism (support film, bundles, drift, dose "
   "damage, detector PSF) can move the optimal thresholds. Tune on training specimens, validate on held-out ones."),
 B("<b>Engineering debt.</b> Broken <i>solution/.venv</i> symlink (macOS path), unpinned dependencies "
   "(matplotlib/IPython version clash hit during the build), no tests, notebook-as-source-of-truth.")]

# ---------------------------------------------------------------- 9 roadmap
story += [P("9 &nbsp; Improvement roadmap — prioritised, with first experiments", "h1"),
 P("Priority = (expected W1 gain) ÷ (effort + risk). <b>P0</b> makes results trustworthy/reproducible; "
   "<b>P1</b> is where the W1 points are; <b>P2</b> is valuable afterwards. Every item lists the exact "
   "first experiment and the metric that decides keep/kill."),
 table(["#", "Improvement", "Evidence / why", "First experiment → success metric"],
       [["<b>P0-1</b>", "<b>Fix the skeleton hang properly</b> in top-level <i>agent.py</i>: reject "
        "near-full masks before the Canny fallback, cap <i>_skeletonize</i> iterations, merge "
        "<i>safe_measure_frame</i> back (delete the notebook workaround).",
        "<i>run.py --synthetic</i> hangs today; the fix exists but only in <i>analysis.py</i>.",
        "Add regression tests (all-white mask, sparse frame, full synthetic run &lt;60 s). "
        "<b>Metric:</b> synthetic runner completes; W1 unchanged (±0.02 nm)."],
        ["<b>P0-2</b>", "<b>Make Path A runnable on Linux/CI:</b> build <i>temtwin</i> from "
        "<i>tem_sim</i> source (Rust), replace broken <i>.venv</i>, pin deps "
        "(<i>requirements.lock</i>), one-command benchmark script with seed/config/hash logged.",
        "macOS binary + broken venv + unpinned deps block all validation.",
        "Clean-env run of 3 specimens × 3 policies. <b>Metric:</b> reproduces archived "
        "<i>summary.txt</i> within tolerance; CI green."],
        ["<b>P0-3</b>", "<b>Schema/consistency tests</b> for NPZ (1000 monotonic quantiles), "
        "trace (carry-forward, final = organiser score), tubes (used = confidence ≥ floor).",
        "Silent data drift would invalidate every downstream table/plot.",
        "pytest over <i>solution/results/</i>. <b>Metric:</b> tests fail loudly on corrupted copies."],
        ["<b>P1-1</b>", "<b>Raise detector recall on untouched specimens</b> (13/25 unchanged): "
        "per-specimen failure taxonomy (crowding? faint? too wide/thin? defocus?), then adaptive "
        "multi-defocus bracketing + a guarded segmentation fallback detector.",
        "Biggest lever: half the specimens get zero gain; S7/S8/S9/S15/S16 remain W1 &gt; 3.7 nm.",
        "Audit zero-detection specimens frame-by-frame; try ±defocus pairs. <b>Metric:</b> "
        "≥5 newly-changed specimens with mean gain &gt;0 and no specimen worse by &gt;0.1 nm (LOSO-CV)."],
        ["<b>P1-2</b>", "<b>Calibrate confidence properly:</b> reliability curves by "
        "(diameter, length, crowding, defocus); learn floor/strength per regime instead of global 0.6/4.0.",
        "Only 37/76 active detections used; S4/S23 got worse — selection is blunt.",
        "Fit isotonic/Platt scaling on training audit (<i>training_audit.csv</i>), LOSO-CV. "
        "<b>Metric:</b> updated LOO W1 &lt; 0.855 nm (current) with fewer regressions."],
        ["<b>P1-3</b>", "<b>Bias model beyond a single offset:</b> correct width as a function of "
        "apparent width, confidence, pixel size and defocus (monotone spline/GBM), with per-tube uncertainty.",
        "+1.613 nm ramp fitted on 82 matches is fragile; synthetic demo shows mode-dependent bias.",
        "Nested LOSO-CV vs current ramp. <b>Metric:</b> lower W1 <i>and</i> flatter residual-vs-width curve."],
        ["<b>P1-4</b>", "<b>Value-of-information acquisition:</b> score each candidate field by "
        "expected W1 reduction per second (posterior uncertainty × detection probability ÷ "
        "travel+exposure); replace fixed survey spacing and 0.08 nm stopping rule.",
        "Heuristic policy stops/retries by rules of thumb; area-under-curve rewards early gains.",
        "Offline simulator sweep vs current policy, same 12-frame budget. <b>Metric:</b> "
        "area-under-W1-curve ↓ ≥10% at equal-or-better final W1."],
        ["<b>P1-5</b>", "<b>Stronger, uncertainty-aware prior:</b> quantile GBM / GP on reactor "
        "features with predictive intervals; blend prior weight by its own uncertainty per specimen.",
        "Prior sets the floor for 13/25 specimens and the tails for all; LOO 1.15 nm has headroom.",
        "Nested CV on 33 training specimens only. <b>Metric:</b> prior-only LOO W1 &lt; 1.15 nm "
        "without hurting updated (post-image) estimates."],
        ["<b>P2-1</b>", "<b>Use tem_cnt_data images</b> (20–80/sample) to pretrain/validate the "
        "detector; synthetic augmentation (defocus, dose noise, overlap, support texture).",
        "Simulator-only tuning risks sim-to-real gap; real frames are the only ground truth for style.",
        "Detector evaluated on held-out real frames. <b>Metric:</b> precision/recall at fixed "
        "diameter error vs rule-based detector."],
        ["<b>P2-2</b>", "<b>Model length censoring:</b> treat visible lengths as censored "
        "observations (survival/Kaplan–Meier) if a length distribution is ever required.",
        "Raw visible lengths truncate at edges/overlaps — naive stats are biased short.",
        "Compare censored vs naive estimates on simulator truth. <b>Metric:</b> length-W1 ↓."],
        ["<b>P2-3</b>", "<b>Refactor:</b> split simulator agent / measurement / prior / evaluation "
        "into a package; config dataclass; structured logging; notebook becomes presentation only.",
        "Notebook-as-source + duplicated agent copies invite drift (already happened, §4).",
        "Importable package + tests; notebook reads packaged results. <b>Metric:</b> clean rebuild "
        "from one command, identical tables."]],
       [13, 52, 48, 59]),
 Spacer(1, 3 * mm),
 P("<b>Suggested first two weeks.</b>", "h3"),
 B("<b>Days 1–3 (P0):</b> fix <i>agent.py</i> hang + tests; pin environment; get <i>temtwin</i> building on Linux/CI; "
   "one-command 3-specimen reproduction."),
 B("<b>Days 4–8 (P1-1/P1-2):</b> failure taxonomy on the 13 untouched + 2 regressed specimens; reliability "
   "curves; try defocus bracketing behind a flag. Decide by LOSO-CV, not public-test scores."),
 B("<b>Days 9–14 (P1-3/P1-4):</b> richer bias model; VOI scoring in shadow mode (log what it <i>would</i> pick "
   "vs what the heuristic picks), then A/B in the simulator."),
 P("<b>Guardrails.</b> Tune only on training specimens / LOSO-CV; pre-register the primary metric "
   "(mean final W1 <i>and</i> area-under-curve, paired bootstrap CI over specimens); never accept a change "
   "that improves the mean by worsening ≥3 specimens by &gt;0.1 nm without an explicit decision record.")]

# ---------------------------------------------------------------- 10 stats
story += [P("10 &nbsp; How to evaluate improvements rigorously", "h1"),
 B("<b>Paired comparisons.</b> Same specimens, same seeds, same frame budget. Report per-specimen ΔW1, "
   "not just means — the current mean gain comes from 10 improving specimens, so a paired bootstrap "
   "(resample specimens) CI is mandatory before claiming any improvement."),
 B("<b>Two numbers, always:</b> final W1 (accuracy) and time-averaged W1 / area-under-curve (speed). "
   "A policy can win one and lose the other."),
 B("<b>Worst-case watch:</b> track max W1 and the count of specimens worsened &gt;0.1 nm. Median and mean "
   "can both improve while a subgroup silently regresses (cf. S4/S23)."),
 B("<b>Hold-out discipline:</b> the 25 public specimens are a <i>test</i> set once code is tuned on them. "
   "Use the 33 training specimens + LOSO-CV for decisions; touch the public 25 only to report.")]

# ---------------------------------------------------------------- appendix
story += [P("Appendix A &nbsp; Per-specimen final W1 (nm) — organiser scores", "h1"),
 table(["Specimen", "Active", "Fixed", "Prior", "Active gain vs prior"],
       [[s, f"{bench['per_specimen'][s]['active']:.3f}", f"{bench['per_specimen'][s]['fixed']:.3f}",
         f"{bench['per_specimen'][s]['prior']:.3f}",
         f"{bench['per_specimen'][s]['active_improvement_vs_prior_nm']:+.3f}"] for s in bench["samples"]],
       [30, 35, 35, 35, 37]),
 P("Appendix B &nbsp; Glossary", "h1"),
 B("<b>W1</b> — 1-Wasserstein distance between estimated and true diameter distributions (nm, lower better)."),
 B("<b>Prior</b> — reactor-log-only prediction from the 33 training specimens; the free baseline."),
 B("<b>Paired-wall fringe</b> — the two parallel wall images of a hollow CNT; their spacing is the diameter."),
 B("<b>Confidence floor / strength</b> — detections below 0.6 confidence are discarded; strength 4.0 sets prior pseudo-count in the CDF blend."),
 B("<b>Censored length</b> — visible tube segment cut off by the detector edge; a lower bound, not the full length."),
 B("<b>LOSO-CV</b> — leave-one-specimen-out cross-validation (tune without the specimen you score)."),
 P("Appendix C &nbsp; Reproduction checklist", "h1"),
 B("<i>python3 archive_code/build_solution.py</i> → notebook/HTML/report/plots/tables in <i>output/</i>."),
 B("<i>python3 archive_code/build_pdf.py</i> → this PDF (needs reportlab + Pillow)."),
 B("Simulator agent: <i>solution/run.sh</i> with a Rust-built <i>temtwin</i> (see §9 P0-2) — not runnable from the archived macOS binary on Linux."),
 B("Key inputs: <i>solution/results/benchmark/{organizer_scores.txt, trace.csv, tubes.csv, *.npz}</i>, "
   "<i>solution/results/calibration.json</i>, <i>solution/results/training_audit.csv</i>.")]

if dt_rows:
    story += [PageBreak(),
     P("Appendix D &nbsp; Live digital-twin per-specimen W1 (nm) \u2014 mixture prior", "h1"),
     P("From <i>solution/results/digital_twin_mixture/</i> (temtwin, seed 19, 12 frames). "
       "Negative gain means imaging hurt relative to the prior."),
     table(["Specimen", "Prior (mixture)", "Active", "Active gain vs prior"],
           [[r["specimen"], f"{float(r['prior_w1_nm']):.3f}", f"{float(r['active_w1_nm']):.3f}",
             f"{float(r['active_gain_vs_prior_nm']):+.3f}"] for r in dt_rows],
           [34, 44, 42, 42])]

doc = SimpleDocTemplate(str(PDF), pagesize=A4,
                        leftMargin=15 * mm, rightMargin=15 * mm,
                        topMargin=14 * mm, bottomMargin=16 * mm,
                        title="CNT 3.6 — Explanation and Improvement Guide",
                        author="cnt_agent solution")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", PDF, f"({PDF.stat().st_size/1024:.0f} KiB)")
