"""Build the ~2-minute narrated video from captured run data, results/*.csv and the narration in script.py.

    python docs/video/capture.py CAP.npz                 # scored run: frames, spectra, likelihoods, call log
    python docs/video/live.py CAP.npz LIVE.npz             # operator-screen frames after each decision (display only)
    python docs/video/make_video.py voice OUTDIR          # narration.txt -> Kokoro af_heart, one WAV per scene
    python docs/video/make_video.py build CAP.npz LIVE.npz OUTDIR OUT.mp4   # also writes OUT.srt
    python docs/video/make_video.py srt SCENES.json OUT.srt

Scene length = narration length + pauses; the voice track is mixed in without re-encoding the video.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch          # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from script import SCENES                                               # noqa: E402
from sem_s1.report import HELD_OUT, load, stats                         # noqa: E402

BG, PANEL, FG, ACC, MUTED = "#0f1722", "#162232", "#f2f4f7", "#f0a43a", "#9aa7b8"
GREEN, ORANGE, BLUE, RED = "#65E3D0", "#f0a43a", "#6fa3e0", "#e07a6f"
BAND = "#0a2a3f"   # navy header band
from matplotlib.font_manager import fontManager as _fm  # noqa: E402
FONT = "Lato" if any(f.name == "Lato" for f in _fm.ttflist) else "DejaVu Sans"
W, H, DPI = 19.2, 10.8, 100
LEAD, TAIL = 0.35, 0.5                      # s of silence before / after each narration clip
HOLD = {"perturb": 1.0, "fit": 1.5, "focus": 1.0, "stig": 1.2, "expose": 0.8}   # s extra on live scenes
plt.rcParams.update({"font.family": FONT, "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})


# ---------------------------------------------------------------- helpers
def slide(title, step=None):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    fig.patches.append(plt.Rectangle((0, 0.9), 1, 0.1, transform=fig.transFigure, color=BAND, zorder=-1))
    fig.patches.append(plt.Rectangle((0, 0.9), 1, 0.004, transform=fig.transFigure, color=GREEN, zorder=-1))
    fig.text(0.04, 0.935, "CHALLENGE 3.24 · SEM RESOLUTION, SAMPLING AND DOSE",
             fontsize=19, color=MUTED, weight="bold")
    if step:
        names = ["PERTURB", "FIT", "CORRECT", "EXPOSE"]
        for x, n in zip((0.60, 0.69, 0.745, 0.835), names):
            fig.text(x, 0.935, n, fontsize=20, weight="bold", color=ACC if n == step else "#4a6378")
    fig.text(0.04, 0.85, title, fontsize=40, weight="bold")
    return fig


def bullets(fig, items, x=0.05, y=0.72, dy=0.075, size=26, color=FG):
    for i, t in enumerate(items):
        fig.text(x, y - i * dy, "•  " + t, fontsize=size, va="top", color=color)


def kv(fig, rows, x=0.05, y=0.72, dy=0.075, size=26, kw=0.11):
    """Keyword/value rows: teal keyword left, text right, thin rule between."""
    for i, (k, v) in enumerate(rows):
        yy = y - i * dy
        fig.text(x, yy, k, fontsize=size, color=GREEN, weight="bold", va="center")
        fig.text(x + kw, yy, v, fontsize=size, color=FG, va="center")
        if i < len(rows) - 1:
            fig.add_artist(plt.Line2D([x, 0.95], [yy - dy / 2] * 2, color="#2a3a4c", lw=1))


def panel(fig, x, y, w, h, ec):
    fig.patches.append(FancyBboxPatch((x, y), w, h, transform=fig.transFigure, boxstyle="round,pad=0.008",
                                      fc=PANEL, ec=ec, lw=3))


def gray(ax, im, title, px_nm=None, bar_nm=None, bar_fs=18, tag=None):
    """Micrograph with a scale bar of bar_nm (pixel size px_nm); `tag` is printed in the top-left corner."""
    im = np.asarray(im, float)
    lo, hi = np.percentile(im, [1, 99.5])
    ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(title, color=FG, fontsize=22, pad=10)
    ax.set_xticks([]); ax.set_yticks([])
    if px_nm and bar_nm:
        h, w = im.shape
        L = bar_nm / px_nm
        pad = max(0.03 * w, (0.16 * w - L) / 2)
        x0, y0 = w - L - pad - 0.03 * w, h - 0.07 * h
        ax.add_patch(plt.Rectangle((x0 - pad, y0 - 0.11 * h), L + 2 * pad, 0.15 * h, fc="black", alpha=0.6))
        ax.plot([x0, x0 + L], [y0, y0], color="white", lw=6, solid_capstyle="butt")
        lab = "%g µm" % (bar_nm / 1000) if bar_nm >= 1000 else "%g nm" % bar_nm
        ax.text(x0 + L / 2, y0 - 0.035 * h, lab, color="white", fontsize=bar_fs, ha="center", va="bottom", weight="bold")
    if tag:
        h, w = im.shape
        ax.text(0.03 * w, 0.05 * h, tag, color="white", fontsize=bar_fs, ha="left", va="top",
                bbox=dict(fc="black", alpha=0.6, lw=0, pad=2))


def spectrum(im, half=128):
    """Log power spectrum (Hann window, smoothed), central half×half region: shows the probe's OTF envelope."""
    from scipy.ndimage import gaussian_filter
    im = np.asarray(im, float)
    h, w = im.shape
    F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * np.outer(np.hanning(h), np.hanning(w))))) ** 2
    L = gaussian_filter(np.log(F + 1e-9), 3)[h // 2 - half:h // 2 + half, w // 2 - half:w // 2 + half]
    return np.clip((L - np.percentile(L, 40)) / (np.percentile(L, 99.8) - np.percentile(L, 40)), 0, 1)


def long_axis(S):
    """Angle (rad, image coordinates) of the long axis of a spectrum, from its intensity-weighted second moments."""
    h, w = S.shape
    y, x = np.mgrid[:h, :w]
    m = np.where(S > 0.35, S, 0)
    x, y = x - w / 2, y - h / 2
    cxx, cyy, cxy = (m * x * x).sum(), (m * y * y).sum(), (m * x * y).sum()
    return 0.5 * math.atan2(2 * cxy, cxx - cyy)


def held(name):
    f = ROOT / "results" / ("%s.csv" % name)
    if not f.is_file():
        return None
    rows = load(f)
    return stats(rows if name == "analytical_rose" else [r for r in rows if r["seed"] >= HELD_OUT])


def numbers():
    out = {}
    for key, name in (("twin", "rose_adaptive_twin"), ("real", "rose_adaptive_real")):
        st = held(name)
        out[key + "_pass"] = ("all %d pass" % st["n"]) if st["passed"] == st["n"] else "%d of %d pass" % (st["passed"], st["n"])
        out[key + "_score"] = "%.3f" % st["score"]
        out[key + "_time"] = "%.2f" % st["time"]
    return out


def check_layout(fig, name):
    """Warn on text outside the frame or overlapping another text / axes."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = [t for t in fig.texts if t.get_text().strip()]
    boxes = [t.get_window_extent(r) for t in texts]
    bad = []
    for t, b in zip(texts, boxes):
        if b.x0 < fb.x0 + 5 or b.x1 > fb.x1 - 5 or b.y0 < fb.y0 + 5 or b.y1 > fb.y1 - 5:
            bad.append("outside: %r" % t.get_text()[:40])
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                bad.append("overlap: %r / %r" % (texts[i].get_text()[:30], texts[j].get_text()[:30]))
        for ax in fig.axes:
            if ax.get_visible() and boxes[i].overlaps(ax.get_tightbbox(r)):
                bad.append("on axes: %r" % texts[i].get_text()[:40])
    for b in bad:
        print("  [%s] %s" % (name, b))
    return not bad


# ---------------------------------------------------------------- scenes
def fmt_value(name, v):
    """SmartSEM value in microscope units."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    units = {"AP_WD": (1e3, "%.4f mm"), "AP_MAG": (1, "%.0f ×"), "AP_IPROBE": (1e9, "%.2f nA"),
             "AP_TWIN_ALPHA": (1e3, "%.2f mrad"), "AP_TWIN_CS": (1e3, "%.2f mm"), "AP_PROBE_SIZE": (1e9, "%.2f nm"),
             "AP_STIG_X": (1, "%+.2f %%"), "AP_STIG_Y": (1, "%+.2f %%")}
    k, f = units.get(name, (1, "%g"))
    return f % (x * k)


def call_log_lines(cap):
    """The run's SmartSEM calls as text lines: clock, call, value in microscope units."""
    out, store = [], ""
    for e in json.loads(str(cap["log"])):
        name, call = e["arg"], e["call"]
        if call == "Set" and name == "DP_IMAGE_STORE":
            store = e["value"].replace(" ", "")
        if call == "Get":
            txt = "Get     %-14s -> %s" % (name, fmt_value(name, e["out"]))
        elif call == "Set":
            txt = "Set     %-14s =  %s" % (name, store if name == "DP_IMAGE_STORE" else fmt_value(name, e["value"]))
        elif call == "Execute":
            txt = "Execute %s" % name
        else:
            txt = "Grab    -> image %s" % store
        twin_only = name in ("AP_TWIN_ALPHA", "AP_TWIN_CS", "AP_PROBE_SIZE")
        out.append("%6.3f s  %s%s" % (e["t"], txt, "   (twin-only readback, profile A)" if twin_only else ""))
    return out



# ---------------------------------------------------------------- live microscope screen
FPS_ANIM = 15
DWELL = {1: 112, 2: 216}                        # ns, scan rates used in the run


def norm(im, shape=(768, 1024)):
    """Display-normalised frame (1-99.5 percentile), upsampled to the screen size."""
    im = np.asarray(im, float)
    lo, hi = np.percentile(im, [1, 99.5])
    im = np.clip((im - lo) / (hi - lo), 0, 1)
    fy, fx = shape[0] // im.shape[0], shape[1] // im.shape[1]
    return np.kron(im, np.ones((fy, fx))) if fy > 1 else im


class Screen:
    """Operator screen: live image with raster scan (left), settings and decisions (right)."""
    FIELDS = [("working distance", "wd"), ("pixel size", "px"), ("stigmator X / Y", "stig"),
              ("probe current", "ip"), ("scan rate", "rate"), ("instrument clock", "clock")]

    def __init__(self, title, step, state, log, image, overlay):
        self.fig = slide(title, step)
        self.ax = self.fig.add_axes([0.03, 0.075, 0.56, 0.56 * 0.75 * W / H])
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for sp in self.ax.spines.values():
            sp.set_color(MUTED)
        self.im = self.ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        self.scan = self.ax.axhline(0, color=ACC, lw=2, visible=False)
        self.ax.set_xlim(-0.5, 1023.5); self.ax.set_ylim(767.5, -0.5)
        self.overlay = self.ax.text(18, 40, overlay, color="white", fontsize=17, va="top",
                                    bbox=dict(fc="black", alpha=0.6, ec="none", pad=6))
        self.bar = self.ax.plot([0, 0], [735, 735], color="white", lw=7, solid_capstyle="butt")[0]
        self.barlab = self.ax.text(0, 712, "", color="white", fontsize=17, ha="center", weight="bold",
                                   bbox=dict(fc="black", alpha=0.6, ec="none", pad=3))
        self.fig.text(0.625, 0.80, "SETTINGS", fontsize=21, color=MUTED, weight="bold")
        self.vals = {}
        for i, (lab, key) in enumerate(self.FIELDS):
            y = 0.75 - i * 0.052
            self.fig.text(0.625, y, lab, fontsize=22, color=MUTED)
            self.vals[key] = self.fig.text(0.765, y, "", fontsize=21, family="DejaVu Sans Mono")
        self.fig.text(0.625, 0.39, "DECISIONS", fontsize=21, color=MUTED, weight="bold")
        self.logtext = [self.fig.text(0.625, 0.345 - i * 0.05, "", fontsize=21) for i in range(6)]
        self.state, self.log = dict(state), list(log)
        self.update(set())

    def update(self, changed, clock=None):
        s = self.state
        txt = dict(wd="%.4f mm (start %+.2f µm)" % (s["wd"] * 1e3, (s["wd"] - s["wd0"]) * 1e6),
                   px="%.2f nm · %s" % (s["px"], s["store"]),
                   stig="%+.2f / %+.2f %%" % (s["sx"], s["sy"]), ip="%.2f nA" % s["ip"],
                   rate="%d (dwell %d ns)" % (s["rate"], DWELL[s["rate"]]),
                   clock="%.3f s" % (s["clock"] if clock is None else clock))
        for k, t in self.vals.items():
            t.set_text(txt[k])
            t.set_color(ACC if k in changed else FG)
        for i, t in enumerate(self.logtext):
            line = self.log[i] if i < len(self.log) else ""
            t.set_text(line)
            t.set_color(ACC if i == len(self.log) - 1 else FG)
        bar_nm = {0.83: 100, 3.0: 300, 20.0: 2000}.get(round(s["px"], 2), 100)
        L = bar_nm / (s["px"] * (512 / 1024 if s["store"] == "512×384" else 1))   # display px are 1024 wide
        x1 = 1024 - 40
        self.bar.set_data([x1 - L, x1], [735, 735])
        self.barlab.set_position((x1 - L / 2, 712))
        self.barlab.set_text("%g µm" % (bar_nm / 1000) if bar_nm >= 1000 else "%d nm" % bar_nm)


def render_live(screen, events, dur, outdir, extra=None):
    """Render one live scene at FPS_ANIM. events: dicts with t (s), and optionally img, scan (s), state, log,
    overlay, clock_to. extra(screen, t) may draw scene-specific artists."""
    outdir.mkdir(parents=True, exist_ok=True)
    shown = screen.im.get_array().copy()
    n = int(round(dur * FPS_ANIM))
    active, prev, done = None, shown, -1
    changed = set()
    for f in range(n):
        t = f / FPS_ANIM
        while done + 1 < len(events) and events[done + 1]["t"] <= t:
            done += 1
            e = events[done]
            if "state" in e:
                changed = set(e["state"]) | ({"wd"} if "wd" in e["state"] else set())
                changed = {"stig" if k in ("sx", "sy") else k for k in changed}
                c0 = screen.state["clock"]
                screen.state.update(e["state"])
                e["_c0"] = c0
            if "log" in e:
                screen.log.append(e["log"])
            if "overlay" in e:
                screen.overlay.set_text(e["overlay"])
            if "img" in e:
                prev = shown if active is None else active["img"]
                active = e
        clock = None
        if done >= 0 and "clock_to" in events[done]:
            e = events[done]
            frac = min(1.0, (t - e["t"]) / max(e.get("scan", 0.6), 0.3))
            clock = e["_c0"] + (e["clock_to"] - e["_c0"]) * frac
            if frac >= 1:
                screen.state["clock"] = e["clock_to"]
        if active is not None:
            frac = min(1.0, (t - active["t"]) / active["scan"])
            r = int(round(frac * 768))
            shown = prev.copy()
            shown[:r] = active["img"][:r]
            screen.im.set_data(shown)
            screen.scan.set_ydata([r, r])
            screen.scan.set_visible(frac < 1)
        screen.update(changed, clock)
        if extra:
            extra(screen, t)
        screen.fig.savefig(outdir / ("%05d.png" % f), dpi=DPI, facecolor=BG)
    plt.close(screen.fig)


def run_facts(cap, live):
    log = json.loads(str(cap["log"]))
    info = eval(str(cap["info"]), {"np": np})
    sc = eval(str(cap["score"]), {"np": np})
    states = json.loads(str(live["states"]))
    grabs = [e for e in log if e["call"] == "Grab"]
    wds = [float(e["value"]) for e in log if e["call"] == "Set" and e["arg"] == "AP_WD"]
    return dict(log=log, info=info, score=sc, states=states, grabs=grabs, wds=wds, wd0=float(live["wd0"]),
                i0=float(live["i0"]) * 1e9, focus=float(cap["fit"][0]))


def live_scenes(cap, live):
    """The live-screen scenes: {key: (screen factory, events(dur), extra)}."""
    F = run_facts(cap, live)
    lf = [norm(im) for im in live["frames"]]
    cf = [norm(im) for im in cap["frames"]] + [norm(cap["final"])]
    base = dict(wd0=F["wd0"], wd=F["wd0"], px=0.83, store="1024×768", sx=0.0, sy=0.0, ip=F["i0"], rate=2, clock=0.0)
    g = [e["t"] for e in F["grabs"]]
    focus_um = (F["focus"] - F["wd0"]) * 1e6
    a1 = math.hypot(*F["info"]["A_est_um"])
    sig = F["info"]["sigma_focus_um"] * 1e3
    stig = F["info"]["stig"]
    sc = F["score"]
    P = {}

    def perturb_events(d):
        ev = [dict(t=0.0, overlay="LIVE VIEW · start: focus and astigmatism unknown")]
        lab = ["ΔWD −6 µm", "ΔWD +6 µm", "ΔWD −0.6 µm", "ΔWD +0.6 µm"]
        for k in range(4):
            px, ofs = (20.0, -1) if k < 2 else (3.0, -1)
            ev.append(dict(t=(0.10 + 0.21 * k) * d, img=cf[k], scan=min(1.6, 0.18 * d),
                           state=dict(wd=F["wds"][k], px=px, store="512×384", rate=1), clock_to=g[k],
                           log="PERTURB  %s → image" % lab[k],
                           overlay="FOCUS FRAME %d/4 · %s · %.0f nm/px" % (k + 1, lab[k], px)))
        return ev
    P["perturb"] = (lambda: Screen("1 · Perturb: through-focus pairs, known ΔWD", "PERTURB", base, [], lf[0],
                                   "LIVE VIEW · start"), perturb_events, None)

    def fit_extra_factory():
        state = {}

        def extra(screen, t):
            if "ax" not in state and t >= state.get("t0", 0):
                screen.im.set_data(screen.im.get_array() * 0.25)
                axs = []
                for j, (fr, lab) in enumerate(((cap["frames"][2], "ΔWD −0.6 µm"), (cap["frames"][3], "ΔWD +0.6 µm"))):
                    ax = screen.fig.add_axes([0.05 + j * 0.27, 0.25, 0.24, 0.32], facecolor=BG)
                    Sp = spectrum(fr)
                    ax.imshow(Sp, cmap="magma")
                    th, r0 = long_axis(Sp), 0.45 * Sp.shape[0]
                    c0 = Sp.shape[0] / 2
                    ax.plot([c0 - r0 * math.cos(th), c0 + r0 * math.cos(th)],
                            [c0 - r0 * math.sin(th), c0 + r0 * math.sin(th)], "--", color=GREEN, lw=3)
                    ax.set_xlim(0, Sp.shape[1] - 1); ax.set_ylim(Sp.shape[0] - 1, 0)
                    ax.set_xticks([]); ax.set_yticks([])
                    ax.set_title("power spectrum · " + lab, fontsize=19, color=FG, pad=8)
                    axs.append(ax)
                screen.fig.text(0.05, 0.19, "long axis turns between −ΔWD and +ΔWD → two-fold astigmatism",
                                fontsize=19, color=GREEN)
                screen.fig.text(0.05, 0.145, "OTF fit to both → focus %+.2f µm · A1 %.2f µm · σ %.0f nm" % (
                    focus_um, a1, sig), fontsize=19, color=ACC)
                ax = axs[0]
                state["ax"] = ax
        return extra, state

    def fit_events(d):
        return [dict(t=0.15 * d, log="FIT  OTF: focus %+.2f µm · A1 %.2f µm · σ %.0f nm" % (focus_um, a1, sig),
                     overlay="COMPUTER · OTF model fitted to 4 frames")]

    def fit_factory():
        scr = Screen("2 · Fit: OTF model on the power spectra", "FIT", dict(base, wd=F["wds"][3], px=3.0, store="512×384",
                                                                  rate=1, clock=g[3]),
                     ["PERTURB  coarse pair ±6 µm", "PERTURB  fine pair ±0.6 µm"], cf[3], "FOCUS FRAME 4/4")
        return scr
    ex, st = fit_extra_factory()
    st["t0"] = 0.0
    P["fit"] = (fit_factory, fit_events, ex)

    hist = ["PERTURB  4 frames at known ΔWD", "FIT  focus %+.2f µm · A1 %.2f µm" % (focus_um, a1)]

    def focus_events(d):
        return [dict(t=0.12 * d, img=lf[1], scan=min(2.5, 0.45 * d),
                     state=dict(wd=F["focus"], px=0.83, store="1024×768", rate=2), clock_to=g[3] + 0.05,
                     log="CORRECT  working distance → fitted focus",
                     overlay="LIVE VIEW (display only) · focus set · astigmatism left")]
    P["focus"] = (lambda: Screen("3 · Correct: working distance to focus", "CORRECT",
                                 dict(base, wd=F["wds"][3], px=3.0, store="512×384", rate=1, clock=g[3]),
                                 hist, cf[3], "FOCUS FRAME 4/4"), focus_events, None)

    def stig_events(d):
        return [dict(t=0.12 * d, img=lf[2], scan=min(2.5, 0.5 * d), state=dict(sx=stig[0], sy=stig[1]),
                     clock_to=g[3] + 0.15, log="CORRECT  stigmator X %+.2f %%, Y %+.2f %%" % tuple(stig),
                     overlay="LIVE VIEW (display only) · stigmator set")]
    P["stig"] = (lambda: Screen("4 · Correct: one stigmator step", "CORRECT",
                                dict(base, wd=F["focus"], clock=g[3] + 0.05),
                                hist + ["CORRECT  working distance → fitted focus"], lf[1],
                                "LIVE VIEW · focus set"), stig_events, None)

    def expose_events(d):
        return [dict(t=0.08 * d, state=dict(ip=F["info"]["current_nA"], wd=F["info"]["wd"]), clock_to=g[3] + 0.35,
                     log="EXPOSE  I_p %.1f nA (Rose) · scan rate 2" % F["info"]["current_nA"],
                     overlay="EXPOSE · probe current set for CNR ≥ 5"),
                dict(t=0.2 * d, img=cf[4], scan=0.55 * d, state=dict(), clock_to=g[4],
                     overlay="FINAL IMAGE · 1024×768 · 0.83 nm/px · scan rate 2"),
                dict(t=0.8 * d, log="RESULT  probe %.2f nm (≤ 2) · CNR %.1f · score %.3f" % (
                    sc["resolution_nm"], sc["cnr"], sc["score"]))]
    P["expose"] = (lambda: Screen("5 · Expose: Rose-criterion dose", "EXPOSE",
                                  dict(base, wd=F["focus"], sx=stig[0], sy=stig[1], clock=g[3] + 0.15),
                                  hist + ["CORRECT  working distance → fitted focus",
                                          "CORRECT  stigmator X %+.2f %%, Y %+.2f %%" % tuple(stig)], lf[2],
                                  "LIVE VIEW · stigmator set"), expose_events, None)
    return P


# ---------------------------------------------------------------- schematic of the approach
sys.path.insert(0, str(ROOT / "docs" / "figures"))
from make_schematic import draw as draw_schematic                       # noqa: E402


def schematic(cap, active=None):
    """Same figure as the report (docs/figures/make_schematic.py), dark theme; `active` stage highlighted."""
    src = draw_schematic("dark", active.lower() if active else None, cap)
    src.canvas.draw()
    rgb = np.asarray(src.canvas.buffer_rgba())[..., :3]
    plt.close(src)
    titles = {None: "Principle: perturb, fit, correct, expose", "PERTURB": "Perturb: known focus steps",
              "FIT": "Fit: optical model on the spectra", "CORRECT": "Correct: focus and stigmator",
              "EXPOSE": "Expose: Rose-criterion dose", "PROFILES": "Profiles: one YAML per instrument"}
    fig = slide(titles[active], active if active in ("PERTURB", "FIT", "CORRECT", "EXPOSE") else None)
    ax = fig.add_axes([0.02, 0.01, 0.96, 0.80])
    ax.imshow(rgb, interpolation="lanczos")
    ax.set_axis_off()
    return fig


# ---------------------------------------------------------------- static slides
def static_slides(cap, live):
    S = {}
    F = run_facts(cap, live)
    fig = slide("")
    fig.text(0.06, 0.62, "Perturb · Fit · Expose", fontsize=80, weight="bold")
    fig.text(0.06, 0.52, "Scanning electron microscope (SEM): focus, stigmation, dose", fontsize=38, color=ACC)
    fig.text(0.06, 0.44, "One simulated second · known perturbations · physical models · Rose criterion", fontsize=28)
    fig.text(0.06, 0.22, "Challenge 3.24 · SEM resolution, sampling and dose · GeminiSEM 500 digital twin",
             fontsize=22, color=MUTED)
    S["title"] = fig

    fig = slide("The problem: unknown focus → one sharp frame")
    a1 = math.hypot(*F["info"]["A_est_um"])
    gray(fig.add_axes([0.04, 0.27, 0.42, 0.52]), live["frames"][0],
         "start: %.1f µm defocus, %.2f µm astigmatism" % ((F["focus"] - F["wd0"]) * 1e6, a1), 0.83, 100)
    gray(fig.add_axes([0.54, 0.27, 0.42, 0.52]), cap["final"],
         "goal: final image (S1-a, target 2 nm)", 0.83, 100)
    kv(fig, [("Tasks", "2 nm at 15 kV · 4 nm at 5 kV · 10 nm at 15 kV (Au on C, GeminiSEM 500 twin)"),
             ("Pass", "resolution ≤ target · pixel target/3…target/2 · contrast-to-noise ratio (CNR) ≥ 5"),
             ("Score", "1/(1 + t/60): every second of instrument time t counts")], y=0.19, dy=0.062, size=24)
    S["task"] = fig

    for key, active in (("schem_principle", None), ("schem_perturb", "PERTURB"), ("schem_fit", "FIT"),
                        ("schem_correct", "CORRECT"), ("schem_expose", "EXPOSE"), ("schem_profiles", "PROFILES")):
        S[key] = schematic(cap, active)

    fig = slide("Next steps")
    kv(fig, [("Probe model", "full probe model: source, chromatic and diffraction terms"),
             ("Contrast", "in-situ contrast K from the focus pairs, final CNR check"),
             ("Real tool", "sequencing: settle times, hysteresis-safe focusing, beam re-centring"),
             ("Validation", "on the real GeminiSEM 500"),
             ("New instrument", "one configuration profile + sem_s1.calibrate (same perturbations)")],
       y=0.74, dy=0.1, size=28, kw=0.24)
    fig.text(0.05, 0.1, "Code, README, per-run results and MIC-challenge-3-24_Report.pdf: in the submission archive",
             fontsize=22, color=MUTED)
    S["outlook"] = fig
    return S


def narration_lines():
    f = numbers()
    return [t.format(**f) for _, t in SCENES]


def voice(outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(narration_lines()) + "\n"
    (outdir / "narration.txt").write_text(text)
    speak = os.environ.get("SEM_S1_TTS")
    if not speak:
        sys.exit("voice: set SEM_S1_TTS to a TTS command that reads text on stdin and writes one WAV per line into the given directory")
    subprocess.run([speak, str(outdir / "wav")], input=text.encode(), check=True)


def wav_read(p):
    with wave.open(str(p)) as w:
        return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)


def build(cap_path, live_path, voice_dir, out_path, fps=30):
    voice_dir = Path(voice_dir)
    if (voice_dir / "narration.txt").read_text().splitlines() != narration_lines():
        sys.exit("narration.txt is stale: run `make_video.py voice %s` first" % voice_dir)
    cap, live = np.load(cap_path), np.load(live_path)
    slides, anim = static_slides(cap, live), live_scenes(cap, live)
    work = Path(out_path).with_suffix(".work")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    track, clips, scenes = [], [], []
    for i, (key, text) in enumerate(zip([k for k, _ in SCENES], narration_lines())):
        sr, a = wav_read(voice_dir / "wav" / ("%02d.wav" % (i + 1)))
        dur = round((LEAD + len(a) / sr + TAIL + HOLD.get(key, 0)) * fps) / fps
        pad = np.zeros(int(round(dur * sr)) - len(a), np.int16)
        lead = int(LEAD * sr)
        track.append(np.concatenate([pad[:lead], a, pad[lead:]]))
        clip = work / ("%02d.mp4" % i)
        vf = "scale=1920:1080,format=yuv420p,fade=t=in:st=0:d=0.3,fade=t=out:st=%.3f:d=0.3" % (dur - 0.3)
        if key in anim:
            factory, events, extra = anim[key]
            frames = work / ("%02d_%s" % (i, key))
            render_live(factory(), events(dur), dur, frames, extra)
            shutil.copy(frames / ("%05d.png" % (int(round(dur * FPS_ANIM)) - 1)), work / ("%02d_%s.png" % (i, key)))
            src = ["-framerate", str(FPS_ANIM), "-i", str(frames / "%05d.png")]
        else:
            fig = slides[key]
            check_layout(fig, key)
            png = work / ("%02d_%s.png" % (i, key))
            fig.savefig(png, dpi=DPI * W / fig.get_figwidth(), facecolor=fig.get_facecolor())
            plt.close(fig)
            src = ["-loop", "1", "-framerate", str(fps), "-i", str(png)]
        subprocess.run(["ffmpeg", "-v", "error", "-y"] + src + ["-t", "%.4f" % dur, "-vf", vf, "-r", str(fps),
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", str(clip)], check=True)
        clips.append(clip)
        scenes.append({"scene": i + 1, "key": key, "start_s": round(sum(s["dur_s"] for s in scenes), 3),
                       "dur_s": dur, "narration_s": round(len(a) / sr, 3), "narration": text})
    (work / "list.txt").write_text("".join("file '%s'\n" % c.name for c in clips))
    silent = work / "video.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"),
                    "-c", "copy", str(silent)], check=True)
    with wave.open(str(work / "voice.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(np.concatenate(track).tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(work / "voice.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                    "-shortest", "-movflags", "+faststart", str(out_path)], check=True)
    (HERE / "call_log.txt").write_text("S1-a seed 0, twin profile: every SmartSEM call, instrument clock\n"
                                       + "\n".join(call_log_lines(cap)) + "\n")
    (voice_dir / "scenes.json").write_text(json.dumps(scenes, indent=1, ensure_ascii=False))
    Path(out_path).with_suffix(".srt").write_text(srt(scenes))
    print("%s: %.1f s, %d scenes" % (out_path, sum(s["dur_s"] for s in scenes), len(scenes)))


def _cues(text, width=42, lines=2):
    """Split narration into subtitle cues of at most `lines` lines of `width` characters."""
    import re
    import textwrap
    cues, cur = [], ""
    for sent in re.split(r"(?<=[.;!?])\s+", text.strip()):
        both = (cur + " " + sent).strip()
        if len(textwrap.wrap(both, width, break_on_hyphens=False)) <= lines:      # short sentences share one cue
            cur = both
            continue
        if cur:
            cues.append(cur)
        wrapped = textwrap.wrap(sent, width, break_on_hyphens=False)
        parts = [" ".join(wrapped[j:j + lines]) for j in range(0, len(wrapped), lines)]
        cues += parts[:-1]
        cur = parts[-1]
    cues.append(cur)
    return ["\n".join(textwrap.wrap(c, width, break_on_hyphens=False)) for c in cues]


def srt(scenes):
    """SubRip subtitles: each scene's narration spread over its spoken interval, timed by character count."""
    def ts(t):
        ms = int(round(t * 1000))
        return "%02d:%02d:%02d,%03d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)
    out, n = [], 0
    for sc in scenes:
        cues = _cues(sc["narration"])
        t, total = sc["start_s"] + LEAD, sum(len(c) for c in cues)
        for c in cues:
            dt = sc["narration_s"] * len(c) / total
            n += 1
            out.append("%d\n%s --> %s\n%s\n" % (n, ts(t), ts(t + dt), c))
            t += dt
    return "\n".join(out)


def micrographs(cap_path, out_png):
    """README figure: through-focus pairs and final image of one run, with scale bars (light theme)."""
    cap = np.load(cap_path)
    with plt.rc_context({"text.color": "black"}):
        fig = plt.figure(figsize=(15, 3.5), facecolor="white")
        fr = list(cap["frames"]) + [cap["final"]]
        mags = list(cap["mag"][:4]) + [cap["mag"][-1]]
        titles = ["ΔWD −6 µm", "ΔWD +6 µm", "ΔWD −0.6 µm", "ΔWD +0.6 µm", "final image (%s)" % str(cap["task"])]
        for i, (im, mag, t) in enumerate(zip(fr, mags, titles)):
            ax = fig.add_axes([0.005 + i * 0.199, 0.02, 0.19, 0.74])
            px = 1.0034e9 / (mag * im.shape[1])
            bar = 2000 if px > 10 else (300 if px > 2 else 200)
            gray(ax, im, "%s · %.1f nm/px" % (t, px), px, bar, 10, tag="simulated (digital twin)")
            ax.title.set_color("black"); ax.title.set_fontsize(13)
        fig.text(0.005, 0.92, "PERTURB: focus pairs (512×384, scan rate 1)", fontsize=14, weight="bold", color="#3b6ea8")
        fig.text(0.80, 0.92, "EXPOSE: 1024×768", fontsize=14, weight="bold", color="#3b6ea8")
        fig.savefig(out_png, dpi=130, facecolor="white")


def fine_pair(cap_path, out_png):
    """Report figure: fine through-focus pair, their power spectra (long axis dashed) and the final image."""
    cap = np.load(cap_path)
    with plt.rc_context({"text.color": "black"}):
        fig = plt.figure(figsize=(15, 3.6), facecolor="white")
        mags = list(cap["mag"])
        panels = [("img", cap["frames"][2], mags[2], "ΔWD −0.6 µm"), ("spec", cap["frames"][2], None, "power spectrum, −0.6 µm"),
                  ("img", cap["frames"][3], mags[3], "ΔWD +0.6 µm"), ("spec", cap["frames"][3], None, "power spectrum, +0.6 µm"),
                  ("img", cap["final"], mags[-1], "final image, S1-a")]
        for i, (kind, im, mag, t) in enumerate(panels):
            ax = fig.add_axes([0.005 + i * 0.199, 0.02, 0.19, 0.80])
            if kind == "img":
                px = 1.0034e9 / (mag * im.shape[1])
                gray(ax, im, "%s · %.2g nm/px" % (t, px), px, 300 if px > 2 else 100, 10, tag="simulated (digital twin)")
            else:
                Sp = spectrum(im)
                ax.imshow(Sp, cmap="magma")
                th, r0, c0 = long_axis(Sp), 0.45 * Sp.shape[0], Sp.shape[0] / 2
                ax.plot([c0 - r0 * math.cos(th), c0 + r0 * math.cos(th)], [c0 - r0 * math.sin(th), c0 + r0 * math.sin(th)],
                        "--", color="#5fbf86", lw=2)
                ax.set_xlim(0, Sp.shape[1] - 1); ax.set_ylim(Sp.shape[0] - 1, 0)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=13)
            ax.title.set_color("black"); ax.title.set_fontsize(13)
        fig.savefig(out_png, dpi=150, facecolor="white", bbox_inches="tight")


if __name__ == "__main__":
    if sys.argv[1] == "voice":
        voice(sys.argv[2])
    elif sys.argv[1] == "build":
        build(*sys.argv[2:6])
    elif sys.argv[1] == "micrographs":
        micrographs(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "fine_pair":
        fine_pair(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "srt":                # scenes.json (from build) -> OUT.srt
        Path(sys.argv[3]).write_text(srt(json.loads(Path(sys.argv[2]).read_text())))
    elif sys.argv[1] == "lines":
        print(*narration_lines(), sep="\n")
