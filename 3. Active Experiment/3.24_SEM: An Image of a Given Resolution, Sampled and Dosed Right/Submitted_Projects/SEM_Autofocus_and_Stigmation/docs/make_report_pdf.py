"""Build MIC-challenge-3-24_Report.pdf (two A4 pages) with Matplotlib."""
from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / "mpl"))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.font_manager import fontManager
from sem_s1.report import load, stats, HELD_OUT
sys.path.insert(0, str(ROOT / "docs" / "figures"))
import numpy as np
import make_schematic as ms
CAP = ms.load_cap()
RUST = "#AF481D"


def schematic_png():
    """Schematic rendered at 400 dpi on the page background (white), same colours and font."""
    out = ROOT / "runs" / "report" / "schematic_400.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ms.THEMES["light"]["bg"] = "#FFFFFF"
    fig = ms.draw("light", None, CAP)
    fig.savefig(out, dpi=400, facecolor="#FFFFFF")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out

FIG = ROOT / "docs" / "figures"
W, H = 595.2, 841.92
INK, NAVY, STEEL = "#102941", "#091A2C", "#415D72"
TEAL, MINT = "#006E69", "#65E3D0"
LINE, PALE, GREEN, WHITE = "#C7D6DF", "#F0F5F7", "#E1F4F0", "#FFFFFF"
FONT = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
mpl.rcParams.update({"font.family": FONT, "pdf.fonttype": 42, "axes.unicode_minus": True,
                     "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
                     "mathtext.bf": FONT + ":bold", "mathtext.sf": FONT})
METADATA = {"Title": "Perturb · Fit · Correct · Expose | SEM setup | Challenge 3.24", "CreationDate": None, "ModDate": None}
S = 1 if FONT == "Lato" else .91


class Page:
    def __init__(self):
        self.fig = Figure(figsize=(W / 72, H / 72), facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.axis("off")

    def box(self, x, y, w, h, color, edge="none", lw=.65):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, lw=lw))

    def text(self, x, y, s, size=9.5, c=INK, bold=False, align="left"):
        self.ax.text(x, y, s, color=c, fontsize=size * S, va="center", ha=align,
                     weight="bold" if bold else "normal", zorder=8)

    def path(self, pts, c=STEEL, lw=1.2):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, c=c, lw=lw, solid_capstyle="round", zorder=3)

    def image(self, file, x, y, w):
        img = imread(file)
        h = w * img.shape[0] / img.shape[1]
        self.ax.imshow(img, extent=[x, x + w, y + h, y], interpolation="none", zorder=1.5)
        self.ax.set_aspect("auto")
        self.ax.set_xlim(0, W); self.ax.set_ylim(H, 0)
        return h

    def header(self, group, title, caption):
        self.box(0, 0, W, 104, NAVY)
        self.text(33, 23, "CHALLENGE  3.24      /      GEMINISEM 500 DIGITAL TWIN", 10.1, MINT, True)
        self.text(562, 23, group, 10.1, MINT, True, "right")
        self.text(32, 58, title, 26.5, WHITE, True)
        self.text(33, 86, caption, 11, "#DDEAF1")

    def footer(self, content, tag):
        self.path([(33, 806), (562, 806)], LINE, .75)
        self.text(33, 821, content, 8.6, STEEL)
        self.text(562, 821, tag, 9.2, TEAL, True, "right")

    def rows(self, y, key, lines, kx=98, size=9.4, step=13.2):
        self.text(33, y, key, 10, TEAL, True)
        for i, l in enumerate(lines):
            self.text(kx, y + i * step, l, size)
        return y + len(lines) * step


def section(p, y, title, note=""):
    p.text(33, y, title, 15, INK, True)
    p.text(562, y, note, 9.0, TEAL, True, "right")


def table(p, top, labels, xs, rows, height=18, highlight=(), size=9.4):
    p.box(33, top, 529, height, NAVY)
    for j, row in enumerate([labels] + rows):
        y = top + j * height
        focus = j > 0 and j - 1 in highlight
        if j:
            p.box(33, y, 529, height, GREEN if focus else PALE if j % 2 else WHITE)
        for k, (x, cell) in enumerate(zip(xs, row)):
            p.text(x, y + height / 2, cell, 8.8 if not j else size, WHITE if not j else TEAL if focus else INK,
                   not j or focus or k == 0, "left" if k == 0 else "right")
    return top + (len(rows) + 1) * height


def page1():
    p = Page()
    p.header("SEM     /     AUTOFOCUS · DOSE", "Perturb · Fit · Correct · Expose",
             "Model-based SEM setup in ~1 s of simulated instrument time (solver rose_adaptive).")
    y = p.rows(121, "Problem", [
        "Each run starts out of focus and astigmatic. One final image must resolve d_target (S1-a: 2 nm at 15 kV,",
        "S1-b: 4 nm at 5 kV, S1-c: 10 nm at 15 kV) with 2–3 pixels per d_target and contrast-to-noise ratio CNR ≥ 5, in as little",
        "instrument time t as possible (score 1/(1 + t/60)). Focus is set via the working distance (WD); electrons per pixel =",
        "probe current × dwell time. Test bed: digital twin of a GeminiSEM 500 via its SmartSEM interface."])
    y = p.rows(y + 6, "Approach", [
        "No searching: change the instrument by small known amounts and fit physical models to the response.",
        "SEM imaging is incoherent, so the optical transfer function (OTF) is the Fourier transform of the probe",
        "profile. A spectral OTF fit on power spectra returns focus and astigmatism corrections directly; the",
        "Rose criterion sets the dose, with an adaptive safety check (hence rose_adaptive)."])
    h = p.image(schematic_png(), 33, y + 2, 529)
    y = y + h + 22
    section(p, y, "Method", "KNOWN PERTURBATIONS    /    NO TRAINING DATA")
    y += 20
    y = p.rows(y, "Perturb", [
        "Through-focus pairs at known working-distance offsets ΔWD = ±6 µm (coarse), then ±0.6 µm (fine).",
        "Comparing them separates beam blur from specimen structure (phase diversity). Four images, six when",
        "the guard fires (30 % of runs)."], kx=92)
    y = p.rows(y + 4, "Fit", [
        "Per-direction power spectra of both images, fitted with the OTF of a physical probe model:"], kx=92)
    p.ax.text(300, y + 7, r"$|H(k,\varphi)|^{2} \;=\; [\,\mathrm{jinc}(2\pi\, k\, \alpha\, \rho(\varphi))\;"
              r"\exp(-2\pi^{2} s_{0}^{2} k^{2})]^{2}$", fontsize=10.5, ha="center", va="center", color=INK)
    y = p.rows(y + 24, "", [
        r"$k$ spatial frequency · $\alpha$ convergence semi-angle · $\rho(\varphi)$ effective defocus in direction $\varphi$ (defocus $z$,",
        r"two-fold astigmatism A1) · $s_0$ fixed residual blur · jinc: OTF of a uniform defocus disc. The specimen pattern",
        r"is common to both images and drops out. Output: focus error $z_0$, astigmatism ($A1_x$, $A1_y$), uncertainties."], kx=92)
    y = p.rows(y + 4, "Guard", [
        "Coarse/fine disagree (> 0.45 µm), |A1| > 0.70 µm or high uncertainty: one extra pair, joint refit."], kx=92)
    y = p.rows(y + 4, "Sample", [
        "Pixel size d_target/2.4 via magnification at fixed pixel count, inside the allowed d_target/3 to d_target/2."], kx=92)
    y = p.rows(y + 4, "Configure", [
        "All instrument numbers in one YAML profile, each task in one task file. sem_s1.calibrate measures α and",
        "the stigmator matrix with the same perturbations (on the twin: α within 2.2 %)."], kx=92)
    p.footer("Rose, J. Opt. Soc. Am. 38, 196 (1948)     /     Goldstein et al., SEM threshold-current equation", "01   /   02")
    return p


def tile(p, x, y, side, im, title, bar=None, cmap="gray"):
    lo, hi = np.percentile(im, [1, 99.5])
    p.ax.imshow(im, cmap=cmap, vmin=lo, vmax=hi, extent=[x, x + side, y + side, y], interpolation="none", zorder=1.5)
    p.ax.set_aspect("auto"); p.ax.set_xlim(0, W); p.ax.set_ylim(H, 0)
    p.ax.add_patch(Rectangle((x, y), side, 16, fc=NAVY, alpha=.8, zorder=2))
    p.text(x + 5, y + 8, title, 8.4, WHITE, True)
    if bar:
        nm, px = bar
        L = side * nm / px / im.shape[1]
        p.ax.add_patch(Rectangle((x, y + side - 17), side, 17, fc=NAVY, alpha=.8, zorder=2))
        p.path([(x + 6, y + side - 8.5), (x + 6 + L, y + side - 8.5)], WHITE, 1.8)
        p.text(x + 11 + L, y + side - 8.5, "%g nm" % nm, 8.4, WHITE, True)


def strip(p, y):
    fr, mag = CAP["frames"], CAP["mag"]
    side, gap = (529 - 4 * 7) / 5, 7
    sq = lambda im: im[(im.shape[0] - min(im.shape)) // 2:][:min(im.shape), (im.shape[1] - min(im.shape)) // 2:][:, :min(im.shape)]
    dz = (CAP["wd"][:4] - CAP["fit"][0]) * 1e6
    px = [ms.px_nm(m, 512) for m in mag[:4]]
    pf = ms.px_nm(mag[4], CAP["final"].shape[1])
    items = [(sq(fr[2]), ("ΔWD %+.1f µm" % dz[2]).replace("-", "−"), (300, px[2]), "gray"),
             (ms.spectrum(fr[2]), ("Spectrum, %+.1f µm" % dz[2]).replace("-", "−"), None, "magma"),
             (sq(fr[3]), ("ΔWD %+.1f µm" % dz[3]).replace("-", "−"), (300, px[3]), "gray"),
             (ms.spectrum(fr[3]), ("Spectrum, %+.1f µm" % dz[3]).replace("-", "−"), None, "magma"),
             (sq(CAP["final"]), "Final image", (100, pf), "gray")]
    for i, (im, t, bar, cm) in enumerate(items):
        tile(p, 33 + i * (side + gap), y, side, im, t, bar, cm)
    sc = str(CAP["score"]); 
    y += side + 11
    p.text(33, y, "Fine through-focus pair   /   astigmatism makes the power spectra anisotropic", 9.2, TEAL, True)
    p.text(33 + 4 * (side + gap), y, "%.2f nm per pixel" % pf, 9.2, TEAL, True)
    p.text(33, y + 13, "%s · seed %d  ·  %.0f nm per pixel  ·  the OTF fit uses both spectra" % (CAP["task"], CAP["seed"], px[2]), 8.8, STEEL)
    p.text(33 + 4 * (side + gap), y + 13, "S1-a target 2 nm", 8.8, STEEL)
    return y + 34


def time_plot(p, y, h):
    ax = p.fig.add_axes([60 / W, 1 - (y + h) / H, 480 / W, h / H])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=STEEL, labelsize=8.4, pad=3)
    ax.grid(axis="y", color=LINE, lw=.6)
    t = np.linspace(0.85, 3.0, 100)
    from collections import Counter
    ax.plot(t, 1 / (1 + t / 60), color=LINE, lw=1, zorder=1)
    for f, lab, c in [("rose_adaptive_twin", "A: twin", TEAL), ("rose_adaptive_real", "B: real-tool currents", RUST)]:
        R = [r for r in load(ROOT / "results" / (f + ".csv")) if r["seed"] >= HELD_OUT]
        n = Counter((round(r["time_s"], 3), round(r["score"], 5)) for r in R)
        ax.scatter([k[0] for k in n], [k[1] for k in n], s=[6 + 2.2 * v for v in n.values()], color=c, alpha=.8, lw=0,
                   label=lab + " (area = runs)", zorder=2)
    ax.set_xlim(0.85, 3.0)
    ax.set_xlabel("Instrument time per run (s)", color=INK, fontsize=8.8)
    ax.set_ylabel("Score", color=INK, fontsize=8.8)
    lg = ax.legend(frameon=False, fontsize=8.6, loc="upper right", labelcolor=INK)
    for hd in lg.legend_handles:
        hd.set_sizes([30])


def page2():
    p = Page()
    p.header("HELD-OUT SEEDS     /     70–199", "Correct, expose, benchmark",
             "Profile A: twin limits, for score. Profile B: real-tool currents, twin optics.")
    y = p.rows(121, "Correct", [
        "Focus: set the working distance to the fitted z₀. Astigmatism: one stigmator step from a calibrated",
        r"response matrix. After a current change: predicted refocus $\Delta z = f\,C_s\,(\alpha_1^2 - \alpha_2^2)$, $f = 1/2$ ($C_s$ spherical",
        "aberration; f = 0 gives the same worst case, f = 1 a worse one)."])
    y = p.rows(y + 4, "Expose", [
        r"Shot noise: $n$ electrons per pixel have standard deviation $√n$. Rose: $\mathrm{CNR} = C√(\varepsilon n) = K√n \geq 5$, $\varepsilon$ detector",
        r"efficiency, $K = C√\varepsilon$ fitted once per task on the twin, $I_p$ probe current, $n = I_p\, t_\mathrm{dwell}/e$. Plan $n = (5 \times 1.2/K)^2$",
        "(20 % margin); fastest scan whose current stays within limits; set current, check readback."])
    y = p.rows(y + 4, "Profiles", [
        "A, twin: up to 30 nA (our cap; the twin allows more). B, real-tool currents, twin optics: 8.67 nA (15 kV),",
        "5.06 nA (5 kV), the real GeminiSEM 500 default; one stigmation verification pair; optics calibrated",
        "on twin images, probe size from the twin."])
    y = strip(p, y + 8)
    section(p, y, "Benchmark scores", f"SEEDS {HELD_OUT}–199  ·  130 × 3 TASKS")
    rows, hl = [], []
    for i, (f, label, first) in enumerate([("analytical_rose", "analytical_rose, first*", 0),
                                           ("rose_speed", "rose_speed, fixed table", HELD_OUT),
                                           ("rose_adaptive_twin", "A: rose_adaptive, twin", HELD_OUT),
                                           ("rose_adaptive_real", "B: rose_adaptive, real-tool currents", HELD_OUT)]):
        R = [r for r in load(ROOT / "results" / (f + ".csv")) if r["seed"] >= first]
        s = stats(R)
        cur = [r["current_nA"] for r in R if r.get("current_nA") is not None]
        ip = f"{min(cur):.1f}–{max(cur):.1f}" if cur else "—"
        rows.append([label, f"{s['passed']}/{s['n']}", f"{s['score']:.4f}", f"{s['time']:.2f}", f"{s['frames']:.1f}",
                     f"{s['worst_res']:.2f}", f"{s['worst_cnr']:.2f}", ip])
        if f.startswith("rose_adaptive"):
            hl.append(i)
    y = table(p, y + 13, ["Controller", "Pass", "Score", "Time (s)", "Images", "d50/target", "Min CNR", "I_p (nA)"],
              [42, 244, 292, 340, 384, 460, 503, 552], rows, highlight=hl)
    for k, l in enumerate([
            "* Seeds 0–49 (tuning), not held-out. d50: probe diameter holding 50 % of the current, as scored (twin, not image).",
            "Every run passes (130/130 per task, 95 % lower bound 97.1 %). rose_adaptive is the submission: its current follows",
            "from Rose, so the same code runs under B. Tuning seeds 0–69; rose_speed had already run on 70–199.",
            "Ablations (tuning seeds): no guard, 2/70 S1-a fail; refocus f = 1: worst S1-a 1.84 nm vs 1.62 nm."]):
        p.text(33, y + 10 + k * 12.5, l, 8.6, STEEL if k == 0 else INK)
    y += 66
    section(p, y, "Limits and outlook", "SIMULATED TIMING")
    y = p.rows(y + 20, "Limits", [
        "Simulated only; official scorer on the challenge harness (option B). Twin time: 0.05 s per WD move, 0.2 s per",
        "current change, no latency or settling. A uses up to 30 nA, above the real tool's 8.67 / 5.06 nA. d50 and CNR",
        "come from the twin, not measured on the image. Fit and twin share a probe-model family. Fit error underestimated",
        "1.4–2.5×. B not blind (verification pair added after two held-out S1-a failures). Not modelled: hysteresis,",
        "charging, contamination, beam shift after a current change."],
        size=9.0, step=12.2)
    y = p.rows(y + 3, "Next", [
        "Full probe model; K measured in situ; hysteresis-safe focusing, settle times; frozen config on seeds 200–399,",
        "then the real GeminiSEM. Other tools: copy the profile, run sem_s1.calibrate; other vendors: four-call adapter."],
        size=9.0, step=12.2)
    p.text(33, y + 8, "Score vs instrument time", 10, TEAL, True)
    p.text(562, y + 8, "HELD-OUT 70–199  ·  ALL 3 TASKS  ·  GREY: 1/(1 + t/60)", 8.6, STEEL, True, "right")
    time_plot(p, y + 20, 765 - y - 20 - 18)
    p.footer("Rose (1948) · Goldstein et al. · Code, README and 2-min video in the submission archive", "02   /   02")
    return p


def build():
    pages = [page1(), page2()]
    with PdfPages(ROOT / "MIC-challenge-3-24_Report.pdf", metadata=METADATA) as pdf:
        for pg in pages:
            pdf.savefig(pg.fig, dpi=400)


if __name__ == "__main__":
    build()
