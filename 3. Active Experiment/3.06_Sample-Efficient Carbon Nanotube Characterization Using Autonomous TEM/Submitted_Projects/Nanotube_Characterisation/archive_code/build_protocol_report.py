"""Build the standalone TEM diameter protocol + validation report PDF.

Reads output/results_data/protocol_validation.{json,csv} (written by
solution/validate_protocol.py) and multiseed_eval.json +
multiseed_paired_analysis.json for the step-4 rerun, and renders a six-page
report to ~/Downloads/TEM_Diameter_Protocol_Report.pdf and
output/TEM_Diameter_Protocol_Report.pdf.
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

REPO = Path(__file__).resolve().parents[1]
PREVIEW = REPO / "output" / "report_pages"
OUT = Path.home() / "Downloads" / "TEM_Diameter_Protocol_Report.pdf"
OUT_REPO = REPO / "output" / "TEM_Diameter_Protocol_Report.pdf"
DATA = json.loads((REPO / "output/results_data/protocol_validation.json").read_text())
ROWS = list(csv.DictReader((REPO / "output/results_data/protocol_validation.csv").open()))
MS = json.loads((REPO / "output/results_data/multiseed_eval.json").read_text())
PA = json.loads((REPO / "output/results_data/multiseed_paired_analysis.json").read_text())

INK = "#1b1b1b"
BLUE = "#1f4e79"
RED = "#b4342b"
GREY = "#6f6f6f"
GREEN = "#2e6e45"

BODY = 8.7
LEFT = 0.075
TOP = 0.906
BOTTOM = 0.058

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": BODY, "axes.edgecolor": "#555555",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": "#444444",
    "ytick.color": "#444444", "axes.titlesize": 9.3, "axes.titleweight": "bold",
    "figure.dpi": 200,
})

_page_no = [1]


def lh(size=BODY):
    return size / 72.0 * 1.63 / 11.69


def num(row, key):
    v = row[key]
    return float(v) if v not in ("", None) else None


def matched(detector):
    return [r for r in ROWS if r["detector"] == detector and r["matched"] == "True"]


def new_page(title, subtitle=None, title2=None):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(LEFT, 0.966, title, fontsize=15.0, fontweight="bold", color=BLUE, va="top")
    rule = 0.9385
    if title2:
        fig.text(LEFT, 0.9435, title2, fontsize=15.0, fontweight="bold", color=BLUE,
                 va="top")
        rule = 0.9165
    if subtitle:
        fig.text(LEFT, rule + 0.0045, subtitle, fontsize=8.7, color=GREY, va="top")
        rule -= 0.0165
    fig.add_artist(plt.Line2D([LEFT, 0.925], [rule, rule], color=BLUE, lw=1.1))
    return fig, rule - 0.022


def text(fig, y, content, size=BODY, color=INK, gap=0.013, indent=0.0, mono=False):
    n = content.count("\n") + 1
    fig.text(LEFT + indent, y, content, fontsize=size, color=color, va="top", ha="left",
             linespacing=1.63,
             family="DejaVu Sans Mono" if mono else "DejaVu Sans")
    return y - n * lh(size) - gap


def heading(fig, y, content):
    fig.text(LEFT, y, content, fontsize=10.3, fontweight="bold", color=BLUE, va="top")
    return y - 0.0225


def caption(fig, y, content, gap=0.016):
    return text(fig, y, content, size=7.8, color=GREY, gap=gap)


def panel(fig, y, height, left=0.105, width=0.80, gap=0.018):
    ax = fig.add_axes([left, y - height, width, height])
    return ax, y - height - gap


def finish(fig, pdf):
    fig.text(0.925, 0.032, f"{_page_no[0]}", fontsize=8, color=GREY, ha="right")
    fig.text(LEFT, 0.032, "TEM nanotube diameter protocol — validation report",
             fontsize=7.3, color=GREY)
    pdf.savefig(fig)
    _page_no[0] += 1
    plt.close(fig)


def wall_profile():
    x = np.arange(-6, 6, 0.02)
    inner_r, outer_r = 2.0, 2.34
    walls = sum(np.exp(-0.5 * ((np.abs(x) - r) / 0.13) ** 2) for r in (inner_r, outer_r))
    fringe = np.exp(-0.5 * ((np.abs(x) - 2.95) / 0.22) ** 2)
    far = np.exp(-0.5 * ((np.abs(x) - 3.7) / 0.30) ** 2)
    core = 0.30 * np.exp(-0.5 * (x / 1.3) ** 2)
    rng = np.random.default_rng(5)
    return (x, 1.0 - 0.55 * walls + 0.26 * fringe - 0.10 * far + 0.05 * core
            + rng.normal(0, 0.006, x.size), inner_r, outer_r)


PREVIEW.mkdir(exist_ok=True)
pdf = PdfPages(OUT)

# =================================================================== PAGE 1
fig, y = new_page("Measuring nanotube diameters the way",
                  "What changed, why it was wrong before, and how well it now works",
                  title2="the TEM literature does")

y = heading(fig, y, "The problem in one sentence")
y = text(fig, y,
         "Our old detector reported a single number per nanotube, and on every tube with more than one\n"
         "wall that number was the inner diameter, not the outer diameter the task asks for.", gap=0.019)

y = heading(fig, y, "Why that happened")
y = text(fig, y,
         "A multi-wall nanotube seen edge-on in a TEM looks like a set of parallel dark lines: one line for\n"
         "each wall on each side of the tube. The innermost walls sit over the hollow core, so they have the\n"
         "cleanest background and give the strongest, sharpest dark lines. The old detector picked the two\n"
         "strongest dark lines and measured between them — exactly the innermost pair. The thicker the tube,\n"
         "the more walls sit outside that pair, and the more the reported diameter undershoots.", gap=0.020)

ax, y = panel(fig, y, 0.178, left=0.105, width=0.80, gap=0.030)
x, sig, inner_r, outer_r = wall_profile()
ax.plot(x, sig, color=INK, lw=1.2)
for r, c in ((inner_r, RED), (outer_r, BLUE)):
    for s in (-1, 1):
        ax.axvline(s * r, color=c, lw=0.9, ls="--", alpha=0.8)
ax.annotate("", xy=(-inner_r, 0.33), xytext=(inner_r, 0.33),
            arrowprops=dict(arrowstyle="<->", color=RED, lw=1.4))
ax.text(0, 0.365, "INNER diameter\n(two innermost dark walls)", color=RED, ha="center",
        fontsize=7.8, fontweight="bold")
ax.annotate("", xy=(-outer_r - 0.30, 0.70), xytext=(outer_r + 0.30, 0.70),
            arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.4))
ax.text(0, 0.735, "OUTER diameter\n(outer edge of the outermost wall)",
        color=BLUE, ha="center", fontsize=7.8, fontweight="bold")
ax.annotate("bright Fresnel fringe", xy=(2.95, 1.17), xytext=(4.5, 1.30),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0),
            color=GREEN, fontsize=7.4, ha="center")
ax.annotate("outermost dark minima\n(recorded separately)", xy=(-3.7, 0.915),
            xytext=(-4.4, 0.50), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0),
            color=GREY, fontsize=7.0, ha="center")
ax.set_xlabel("position across the tube (nm)", fontsize=8.0)
ax.set_ylabel("brightness", fontsize=8.0)
ax.set_title("What the protocol reads off a line scan across a double-wall tube")
ax.set_ylim(0.20, 1.47)
ax.set_yticks([])
ax.tick_params(labelsize=7.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

y = caption(fig, y, "Simulated line scan: dark walls point downward, and the bright fringe just outside "
                    "the tube marks where the outer wall ends.", gap=0.020)

y = heading(fig, y, "What the new protocol measures")
y = text(fig, y,
         "•  INNER diameter — the centre-to-centre distance between the two innermost dark wall lines.\n"
         "•  OUTER diameter — the distance between the outer edges of the outermost wall lines, taken\n"
         "    where brightness climbs most steeply into the bright Fresnel fringe outside the tube.\n"
         "•  Outermost dark minima — the next dark features beyond the fringe, recorded as a separate\n"
         "    number, so they can be inspected but never silently inflate the diameter.", gap=0.013,
         indent=0.012)
y = text(fig, y,
         "The agent now reports the outer diameter as the tube diameter and carries the inner diameter\n"
         "alongside it. The old detector was not deleted: it is still available with --detector legacy.",
         gap=0.021)

y = heading(fig, y, "Step 0: do we even know where a pixel sits on the specimen?")
y = text(fig, y,
         "•  One pixel spans 20 µm divided by the magnification: 0.200 nm at 100k, 0.118 nm at 170k,\n"
         "    3.33 nm on the 6k survey image.\n"
         "•  The centre of the frame sits at stage position + drift + image shift. The image shift is\n"
         "    already in metres and simply adds on. There is no image rotation to correct.\n"
         "•  A pixel at (row, column) sits at x = centre_x + (col − (n−1)/2) · pixel and\n"
         "    y = centre_y + (row − (n−1)/2) · pixel, with the row counting in the +y direction.",
         gap=0.013, indent=0.012)
y = text(fig, y,
         "Checked against known tube positions, this lands 0.00–0.18 nm from the true tube centre line.\n"
         "With the row direction flipped it lands 7–10 nm away, which confirms the sign. A diameter\n"
         "measured in pixels is therefore safe to convert to nanometres — the ruler is correct.")

finish(fig, pdf)

# =================================================================== PAGE 2
fig, y = new_page("The four protocol ingredients",
                  "A physically justified focus setting, and three checks every detection must survive")

y = heading(fig, y, "1 · Scherzer focus, not an arbitrary defocus")
y = text(fig, y,
         "A TEM image depends strongly on how far from exact focus you are. Too far underfocus and every\n"
         "edge grows a bright halo that makes tubes look wider than they are. The old agent used fixed,\n"
         "hand-chosen defocus values (−28, −42 and −65 nm) with no physical justification.", gap=0.012)
y = text(fig, y,
         "The protocol uses the standard extended Scherzer defocus — the focus setting where the microscope\n"
         "transfers the widest band of spatial detail with a consistent sign, and the conventional choice\n"
         "for reading structure directly off an image:", gap=0.012)
y = text(fig, y, "        defocus  =  −1.2 · √( Cs · λ )", size=9.5, color=BLUE, gap=0.013)
y = text(fig, y,
         "With Cs = 1 mm this gives −77.5 nm at 80 kV and −83.7 nm at 60 kV. The agent computes it from\n"
         "the voltage rather than hard-coding it, so --voltage-kv 60 moves the microscope to 60 kV and\n"
         "re-derives the focus in the same step. 60 kV is offered because it reduces knock-on damage to\n"
         "thin-walled tubes.", gap=0.026)

y = heading(fig, y, "2 · Straight-segment check")
y = text(fig, y,
         "A diameter is only meaningful on a piece of tube that runs straight and lies flat across the\n"
         "beam. A bend, a crossing, or a bundle edge all produce a wall spacing that is not the diameter.",
         gap=0.012)
y = text(fig, y,
         "The check: the detected segment is cut into three blocks along its length and each block is\n"
         "measured again on its own, using the full-segment wall positions as a starting guess. The tube is\n"
         "accepted only if the inner diameter, the outer diameter and the position of the tube centre all\n"
         "repeat in every block. On synthetic test tubes a straight tube passes, and a tube bent by about\n"
         "1 nm over its length is rejected.", gap=0.026)

y = heading(fig, y, "3 · Suspended-over-hole check")
y = text(fig, y,
         "A tube lying on the amorphous carbon support film is measured through a layer of random speckle,\n"
         "which blurs its edges. A tube suspended over a hole in the film is seen against clean vacuum,\n"
         "which is the condition the literature calls for.", gap=0.012)
y = text(fig, y,
         "The check: the detected tubes are geometrically masked out of the frame, and the leftover\n"
         "background is scored for the kind of correlated speckle amorphous carbon produces (roughly\n"
         "0.5–1.4 per nm), normalised against reference frames taken over genuine vacuum. Background over\n"
         "a hole scores near zero; background over film scores clearly higher and the tube is flagged as\n"
         "not suspended. Masking matters: on one test frame the unmasked score was 0.057 and the masked\n"
         "score 0.009, because the tube's own contrast leaks into the background if you forget to remove\n"
         "it.", gap=0.026)

y = heading(fig, y, "4 · FFT cross-check")
y = text(fig, y,
         "An independent second opinion on the same measurement. The wall-to-wall repeat distance is\n"
         "re-derived from the autocorrelation of the line scan — a frequency-domain reading that does not\n"
         "depend on finding individual peaks — and compared with the directly measured spacing. If the two\n"
         "disagree, fft_ok is set to False. This catches periodic background or interference patterns\n"
         "being mistaken for walls.")

finish(fig, pdf)

# =================================================================== PAGE 3
fig, y = new_page("What this changed in the code",
                  "New functions, new switches, new tests — and how to run them")

y = heading(fig, y, "Added to measure.py")
y = text(fig, y,
         "•  measure_profile() — reads both diameters from one line scan across the tube, plus the\n"
         "    outermost dark minima and the FFT cross-check.\n"
         "•  measure_protocol() — the full detector: finds candidate tubes at every angle, measures them\n"
         "    with measure_profile(), and applies the straightness, suspended and FFT checks.\n"
         "•  background_texture_score() and is_suspended() — the hole-versus-film background test.\n"
         "•  Seven new fields on every detection: inner diameter, outermost minima, FFT diameter,\n"
         "    background score, and the straight / suspended / fft_ok flags.", gap=0.022, indent=0.012)

y = heading(fig, y, "Added to agent.py")
y = text(fig, y,
         "•  Scherzer optics presets derived from the voltage and Cs instead of hard-coded defocus values.\n"
         "•  --detector protocol | legacy — choose the new protocol (default) or the old detector.\n"
         "•  --voltage-kv 80 | 60 — the voltage is now actually sent to the microscope and the focus is\n"
         "    re-derived to match.\n"
         "•  The new measurement fields are written into the output CSV.", gap=0.022, indent=0.012)

y = heading(fig, y, "How the checks are used")
y = text(fig, y,
         "Straightness is required by default: a detection that fails it is discarded. The suspended and\n"
         "FFT results are recorded on every detection and can be made mandatory with require_suspended and\n"
         "require_fft, so a run can be made strict without changing the detector. Keeping them as flags\n"
         "rather than hard filters means a field that happens to sit on support film still yields a\n"
         "measurement, clearly labelled.", gap=0.022)

y = heading(fig, y, "Tests")
y = text(fig, y,
         "tests/test_protocol.py adds 11 unit tests covering the two-diameter line-scan reading, close-set\n"
         "walls on thin tubes, the FFT failure case, rejection of blank, bent and broken tubes, the\n"
         "background texture score with and without masking, the Scherzer optics at 80 and 60 kV, the\n"
         "voltage reaching the microscope, and the geometric matching used in validation. The old\n"
         "detector's original tests are untouched. The full suite is 43 tests, all passing.", gap=0.022)

y = heading(fig, y, "Running it")
code = ("cd solution\n"
        "python3 -m pytest ../tests -q             # 43 tests\n"
        "python3 validate_protocol.py --frames 3   # the results on page 4")
fig.text(LEFT + 0.008, y - 0.004, code, fontsize=8.1, family="DejaVu Sans Mono",
         va="top", color=INK,
         bbox=dict(facecolor="#f3f4f6", edgecolor="#dddddd", pad=7))
y = y - 3 * lh(8.1) - 0.032

y = text(fig, y,
         f"The validation run takes about {DATA['wall_seconds']/60:.0f} minutes and writes\n"
         "protocol_validation.json and protocol_validation.csv into output/results_data/. The CSV holds\n"
         "one row per detection, with both measured diameters, both true diameters, both errors, and all\n"
         "three check flags, so every number in this report can be traced back to the individual tubes\n"
         "behind it.", gap=0.020)
y = text(fig, y,
         "To compare the two detectors in a normal agent run, use --detector protocol (the default) or\n"
         "--detector legacy, and --voltage-kv 80 or 60.")

finish(fig, pdf)

# =================================================================== PAGE 4
fig, y = new_page("Validation: old detector versus new",
                  f"All 33 training specimens · {DATA['n_frames']} frames · Scherzer focus "
                  f"({DATA['defocus_nm']:.1f} nm) · {DATA['voltage_kv']:.0f} kV")

y = heading(fig, y, "How the test was run")
y = text(fig, y,
         "Each training specimen was opened in the simulator, a wide survey frame located the tubes, and\n"
         "three high-magnification frames were taken at Scherzer focus. Both detectors were then run on the\n"
         "very same camera frames, so nothing differs except the measurement method. Every detection was\n"
         "matched to a ground-truth nanotube and compared against its true outer and true inner diameter.",
         gap=0.019)

lg, pr = DATA["legacy"], DATA["protocol"]
ax, y = panel(fig, y, 0.130, left=LEFT, width=0.85, gap=0.008)
ax.axis("off")
rows = [
    ["", "Old detector", "New protocol"],
    ["Detections (matched to a real tube)",
     f"{lg['detections']}  ({lg['matched']}, {lg['match_rate']*100:.0f}%)",
     f"{pr['detections']}  ({pr['matched']}, {pr['match_rate']*100:.0f}%)"],
    ["vs true OUTER — average error", f"{lg['outer']['bias_nm']:+.2f} nm",
     f"{pr['outer']['bias_nm']:+.2f} nm"],
    ["vs true OUTER — typical error size", f"{lg['outer']['mae_nm']:.2f} nm",
     f"{pr['outer']['mae_nm']:.2f} nm"],
    ["vs true INNER — average error", f"{lg['inner']['bias_nm']:+.2f} nm",
     f"{pr['inner']['bias_nm']:+.2f} nm"],
    ["vs true INNER — typical error size", f"{lg['inner']['mae_nm']:.2f} nm",
     f"{pr['inner']['mae_nm']:.2f} nm"],
]
table = ax.table(cellText=rows, cellLoc="center", loc="center",
                 colWidths=[0.48, 0.26, 0.26])
table.auto_set_font_size(False)
table.set_fontsize(8.4)
table.scale(1, 1.40)
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor("#cfcfcf")
    cell.set_linewidth(0.6)
    if r == 0:
        cell.set_facecolor(BLUE)
        cell.set_text_props(color="white", fontweight="bold")
    elif c == 0:
        cell.set_text_props(ha="left", color=INK)
        cell.PAD = 0.035
        cell.set_facecolor("#f5f6f8")
    elif r in (2, 3):
        cell.set_text_props(fontweight="bold", color=RED if c == 1 else GREEN)

y = caption(fig, y,
            "\"Average error\" is the bias — whether the detector reads systematically high or low. "
            "\"Typical error size\"\nis the mean absolute error, ignoring sign.", gap=0.014)

lgm, prm = matched("legacy"), matched("protocol")
lim = 26
y_top = y
for i, (rows_, name, colour) in enumerate(((lgm, "Old detector", RED),
                                           (prm, "New protocol", GREEN))):
    ax = fig.add_axes([0.125 + i * 0.425, y_top - 0.020 - 0.175, 0.300, 0.175])
    tx = np.array([num(r, "true_outer_nm") for r in rows_])
    my = np.array([num(r, "measured_nm") for r in rows_])
    ax.plot([0, lim], [0, lim], color="#999999", lw=1.0, ls="--", zorder=1)
    ax.scatter(tx, my, s=11, color=colour, alpha=0.58, linewidths=0, zorder=2)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("true OUTER diameter (nm)", fontsize=7.9)
    if i == 0:
        ax.set_ylabel("measured diameter (nm)", fontsize=7.9)
    ax.set_title(name, color=colour, fontsize=9.0)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(0.96, 0.06, "dashed line = perfect", transform=ax.transAxes,
            fontsize=6.8, color=GREY, ha="right")
y = y_top - 0.020 - 0.175 - 0.044

y = caption(fig, y,
            "Each dot is one measured tube. The old detector's dots fall below the perfect line and drift "
            "further below\nas tubes get thicker — it is tracking the inner diameter. The protocol's dots "
            "sit on the line.", gap=0.018)

y = heading(fig, y, "Broken down by tube size")
bins = list(DATA["legacy_by_outer_diameter"].keys())
labels = ["0–2 nm", "2–4 nm", "4–6 nm", "6 nm and above"]
lg_mae = [DATA["legacy_by_outer_diameter"][b]["outer"]["mae_nm"] for b in bins]
pr_mae = [DATA["protocol_by_outer_diameter"][b]["outer"]["mae_nm"] for b in bins]
lg_n = [DATA["legacy_by_outer_diameter"][b]["n"] for b in bins]
pr_n = [DATA["protocol_by_outer_diameter"][b]["n"] for b in bins]

ax, y = panel(fig, y, 0.125, left=0.135, width=0.76, gap=0.048)
idx = np.arange(len(bins))
ax.bar(idx - 0.19, lg_mae, 0.36, color=RED, label="Old detector", alpha=0.88)
ax.bar(idx + 0.19, pr_mae, 0.36, color=GREEN, label="New protocol", alpha=0.88)
for k, (a, b) in enumerate(zip(lg_mae, pr_mae)):
    ax.text(k - 0.19, a + 0.04, f"{a:.2f}", ha="center", fontsize=7.2, color=RED)
    ax.text(k + 0.19, b + 0.04, f"{b:.2f}", ha="center", fontsize=7.2, color=GREEN)
ax.set_xticks(idx)
ax.set_xticklabels([f"{l}\n(n = {a} / {b})" for l, a, b in zip(labels, lg_n, pr_n)],
                   fontsize=7.4)
ax.set_ylabel("typical error vs true\nOUTER diameter (nm)", fontsize=7.7)
ax.set_ylim(0, max(lg_mae) * 1.26)
ax.tick_params(axis="y", labelsize=7.4)
ax.legend(frameon=False, fontsize=7.7, loc="upper left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

y = text(fig, y,
         "The improvement grows with tube thickness, exactly as the explanation predicts: on tubes of 6 nm\n"
         "and above the old detector is off by 1.86 nm and the protocol by 0.15 nm. Below 2 nm the old\n"
         "detector is slightly better (0.27 nm against 0.43 nm) — on a single-wall tube the outer and inner\n"
         "diameters are the same thing, and the protocol's outer-edge search adds roughly 0.4 nm when the\n"
         "two walls are only one or two pixels apart.", size=8.4)

finish(fig, pdf)

# =================================================================== PAGE 5
fig, y = new_page("Check results, limitations, and summary",
                  "What the numbers do and do not establish")

checks = DATA["protocol_checks_matched"]
y = heading(fig, y, "How often each check passed")
ax, y = panel(fig, y, 0.130, left=0.125, width=0.55, gap=0.048)
names = ["Straight\nsegment", "FFT\ncross-check", "Suspended\nover hole", "All three\ntogether"]
keys = ["straight", "fft_ok", "suspended", "all_three"]
vals = [checks[k]["rate"] * 100 for k in keys]
cols = [GREEN, GREEN, "#c08a2e", BLUE]
bars = ax.bar(names, vals, color=cols, alpha=0.88, width=0.56)
for b, v, k in zip(bars, vals, keys):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.5,
            f"{v:.0f}%  ({checks[k]['passed']}/{checks[k]['n']})",
            ha="center", fontsize=7.0, color=INK)
ax.set_ylim(0, 126)
ax.set_ylabel("of matched detections", fontsize=7.7)
ax.set_yticks([0, 50, 100])
ax.tick_params(labelsize=7.4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.text(0.715, y + 0.130 + 0.048 - 0.004, f"Mean confidence\n{checks['confidence']['mean']:.2f}",
         fontsize=9.4, color=BLUE, fontweight="bold", va="top")

y = text(fig, y,
         "Every accepted detection is straight, because straightness is a hard requirement. The FFT second\n"
         "opinion agrees 90% of the time. The suspended flag passes on 71% — not a failure of the check,\n"
         "but a fact about the training specimens: many of their tubes genuinely lie on the support film\n"
         "rather than spanning a hole. 65% of detections satisfy all three checks at once.", gap=0.024)

y = heading(fig, y, "What this validation does not prove")
y = text(fig, y,
         "•  It is an offline accuracy test of the measurement. Ground truth was used to choose which\n"
         "    tubes to photograph and to match each detection to a real tube; it answers \"when we\n"
         "    measure a tube, how right are we?\". The end-to-end step-4 rerun is on the next page.",
         gap=0.010, indent=0.012)
y = text(fig, y,
         "•  Segment recall was 0.24 for the old detector and 0.22 for the new one, over 644 ground-truth\n"
         "    tube segments inside the frames. That is not a 22% hit rate on measurable tubes — it counts\n"
         "    every segment in the field, including ones too faint, too short, or too overlapped with\n"
         "    neighbours to measure at all. The two detectors are close, so the protocol's extra checks\n"
         "    are not costing a meaningful number of detections.", gap=0.010, indent=0.012)
y = text(fig, y,
         "•  The old detector was run at Scherzer focus, not its native defocus. The earlier defocus\n"
         "    sweep shows this is not the main cause: at every focus from −10 to −150 nm it read 6.6–7.4 nm\n"
         "    on a 7.9/5.9 nm tube and 11.0–13.1 nm on a 14.5/11.0 nm tube — the inner diameter each time.",
         gap=0.010, indent=0.012)
y = text(fig, y,
         "•  The suspended check's reference numbers were calibrated on simulator vacuum frames at 80 kV\n"
         "    and three magnifications. They would need re-measuring on a real microscope, and at 60 kV.",
         gap=0.010, indent=0.012)
y = text(fig, y,
         "•  Below 2 nm the protocol is slightly worse than the old detector on outer diameter (0.43 nm\n"
         "    against 0.27 nm). Only 13 such tubes were matched, so this is a small sample, but the\n"
         "    mechanism is understood and it is a real limitation rather than noise.", gap=0.010,
         indent=0.012)
y = text(fig, y,
         "•  These are simulator results. Nothing here has been confirmed on a real instrument.",
         gap=0.026, indent=0.012)

y = heading(fig, y, "Summary")
y = text(fig, y,
         "The old detector was not broken — it was measuring the wrong thing, consistently and for an\n"
         "understandable reason. On the same images, reading the outer wall edge instead of the innermost\n"
         "wall pair moves the average error against the true outer diameter from −1.44 nm to +0.13 nm, and\n"
         "the typical error from 1.47 nm to 0.19 nm, while also delivering the inner diameter to within\n"
         "0.22 nm. The focus setting is now derived from physics rather than chosen by hand, and every\n"
         "measurement carries three quality flags that say whether the tube was straight, whether a second\n"
         "method agreed, and whether the tube was suspended over vacuum.")

finish(fig, pdf)

# =================================================================== PAGE 6
_agg = MS["aggregates"]
_pp = PA["posterior_minus_prior"]
_cp = PA["cdf_minus_prior"]
_pc = PA["posterior_minus_cdf"]
_fp = PA["fixed_minus_prior"]
fig, y = new_page(
    "Step 4: does the protocol improve",
    subtitle="3 seeds (11, 19, 23) × 25 held-out specimens × 12 frames, 80 kV; "
             "paired bootstrap over the 25 specimens",
    title2="the end-to-end W1 score?")
y = text(fig, y,
         "Step 3 showed that the protocol measures matched tubes far more accurately. Step 4 reran the\n"
         "full held-out evaluation with the protocol detector (and its Scherzer optics) using the same\n"
         "seeds, 25 evaluation specimens, 12-frame budget and 384 px frames as the legacy baseline.")
y = heading(fig, y, "Mean final W1 by strategy (nm)")
_leg = {"prior": 0.437, "active_cdf": 0.470, "active_posterior": 0.417, "fixed": 0.437}
_rows = [
    ("Reactor-log prior", "prior"),
    ("Active, CDF blend update", "active_cdf"),
    ("Active, Bayesian update", "active_posterior"),
    ("Fixed high-magnification fields", "fixed"),
]
_lines = [f"{'Strategy':34}{'Protocol':>10}{'95% CI':>18}{'Legacy':>9}{'Time':>7}"]
for _name, _key in _rows:
    _a = _agg[_key]
    _ci = f"{_a['ci95_nm'][0]:.3f}-{_a['ci95_nm'][1]:.3f}"
    _lines.append(f"{_name:34}{_a['mean_w1_nm']:>10.3f}{_ci:>18}"
                  f"{_leg[_key]:>9.3f}{_a['mean_time_s']:>6.1f}s")
y = text(fig, y, "\n".join(_lines), size=8.0, mono=True, gap=0.015)
y = text(fig, y,
         f"Paired differences on the same specimens and seeds (negative = first method better):\n"
         f"  Bayesian − prior:  {_pp['mean_delta_nm']:+.3f} nm (95% CI {_pp['ci95_nm'][0]:+.3f} to "
         f"{_pp['ci95_nm'][1]:+.3f}); better on {_pp['better']}/25, worse {_pp['worse']}, tied {_pp['tied']}.\n"
         f"  CDF − prior:       {_cp['mean_delta_nm']:+.3f} nm (95% CI {_cp['ci95_nm'][0]:+.3f} to "
         f"{_cp['ci95_nm'][1]:+.3f}); significantly worse.\n"
         f"  Bayesian − CDF:    {_pc['mean_delta_nm']:+.3f} nm (95% CI {_pc['ci95_nm'][0]:+.3f} to "
         f"{_pc['ci95_nm'][1]:+.3f}); significantly better.\n"
         f"  Fixed − prior:     {_fp['mean_delta_nm']:+.3f} nm (95% CI {_fp['ci95_nm'][0]:+.3f} to "
         f"{_fp['ci95_nm'][1]:+.3f}); significantly worse.", size=8.0, gap=0.015)
y = heading(fig, y, "How many tubes are still found?")
y = text(fig, y,
         f"Active imaging found a mean of {_agg['active_posterior']['mean_tubes']:.2f} tubes per run; "
         f"{_agg['active_posterior']['zero_tube_runs']} of {_agg['active_posterior']['n_runs']} active runs\n"
         f"found none. Fixed fields found {_agg['fixed']['mean_tubes']:.2f} tubes per run "
         f"({_agg['fixed']['zero_tube_runs']} of {_agg['fixed']['n_runs']} runs found none).\n"
         "Step-3 validation matched 144 protocol detections versus 158 for the legacy detector\n"
         "(segment recall 0.219 vs 0.241), so the extra checks cost slightly fewer detections.",
         size=8.0, gap=0.015)
y = heading(fig, y, "The answer")
y = text(fig, y,
         "Yes — the protocol reduces width error substantially (outer MAE 1.47 → 0.19 nm, inner\n"
         "MAE 0.59 → 0.22 nm on identical frames), while still finding 144 instead of 158 matched\n"
         "tubes in validation. End to end, that changes the verdict for the Bayesian update only:\n"
         f"it now sits {abs(_pp['mean_delta_nm']):.3f} nm below the prior (95% CI {_pp['ci95_nm'][0]:+.3f} to "
         f"{_pp['ci95_nm'][1]:+.3f}), whereas the legacy\n"
         "detector gave −0.019 nm (CI −0.074 to +0.025, not significant). The CDF blend and fixed\n"
         "imaging remain significantly worse than the prior. The gain is modest (~12% of prior error).",
         size=8.0, gap=0.012)
y = text(fig, y,
         "Caveats: step 4 bundles the protocol (new detector + Scherzer defocus) against the stored\n"
         "legacy baseline (old detector + old defocus); step 3 isolates the detector alone. This is an\n"
         "internal held-out W1, not a new organiser encrypted-set score. 24% of active runs find no tube.",
         size=7.6, color=GREY, gap=0.008)
finish(fig, pdf)

pdf.close()
shutil.copyfile(OUT, OUT_REPO)
print("wrote", OUT, OUT.stat().st_size, "bytes; copied to", OUT_REPO)
