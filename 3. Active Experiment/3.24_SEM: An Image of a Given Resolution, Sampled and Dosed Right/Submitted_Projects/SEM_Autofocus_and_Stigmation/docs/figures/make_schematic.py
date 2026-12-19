"""Approach schematic (Perturb · Fit · Correct · Expose) for the report (light) and the video (dark).

    python docs/figures/make_schematic.py [CAP.npz]

draw(theme, active, cap) returns a 16:9 figure (10 x 5.625 in). `active` is None or one of
perturb/fit/correct/expose/profiles; the other stages are dimmed. Panels use one recorded run
(docs/video/capture.py CAP.npz); scale bars come from the pixel size reference_width / AP_MAG / width.
Writes runs/schematic_compare/new_report.png (light, dpi 170) and new_video_<stage>.png (1920x1080).
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
from matplotlib.font_manager import fontManager                          # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch           # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sem_s1.common import REF_WIDTH_M                                    # noqa: E402
from sem_s1.report import HELD_OUT, load, stats                          # noqa: E402

FONT = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
THEMES = {
    "light": dict(bg="#FFFFFF", panel="#EDF3F6", ink="#102941", muted="#415D72", line="#C7D6DF",
                  teal="#006E69", rust="#AF481D", dim="#C2CDD5", hi="#AF481D"),
    "dark": dict(bg="#0f1722", panel="#162232", ink="#f2f4f7", muted="#9aa7b8", line="#3a4757",
                 teal="#65E3D0", rust="#f0a43a", dim="#3a4757", hi="#f0a43a"),
}
STAGES = ["perturb", "fit", "correct", "expose"]
W_IN, H_IN = 10.0, 5.625
FS = 13.3          # body text; 10 in -> 14 cm scales by 0.55: 12.8 pt -> 7.0 pt


def held(name):
    rows = load(ROOT / "results" / ("%s.csv" % name))
    return stats([r for r in rows if r["seed"] >= HELD_OUT])


def px_nm(mag, width):
    return REF_WIDTH_M * 1e9 / (mag * width)


def spectrum(im, half=96):
    from scipy.ndimage import gaussian_filter
    im = np.asarray(im, float)
    h, w = im.shape
    F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * np.outer(np.hanning(h), np.hanning(w))))) ** 2
    L = gaussian_filter(np.log(F + 1e-9), 3)[h // 2 - half:h // 2 + half, w // 2 - half:w // 2 + half]
    return np.clip((L - np.percentile(L, 40)) / (np.percentile(L, 99.8) - np.percentile(L, 40)), 0, 1)


def micro(ax, im, px, bar_nm, crop=None):
    im = np.asarray(im, float)
    if crop:
        h, w = im.shape
        im = im[(h - crop[0]) // 2:(h + crop[0]) // 2, (w - crop[1]) // 2:(w + crop[1]) // 2]
    lo, hi = np.percentile(im, [1, 99.5])
    ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    h, w = im.shape
    L = bar_nm / px                               # bar length in pixels, from the pixel size
    x1, y0 = w * 0.96, h * 0.86
    ax.add_patch(plt.Rectangle((w * 0.02, h * 0.74), w * 0.96, h * 0.24, fc="black", alpha=0.6, lw=0))
    ax.plot([x1 - L, x1], [y0, y0], color="white", lw=2.5, solid_capstyle="butt")
    ax.text(x1 - L - 0.04 * w, y0, "%g nm" % bar_nm, color="white", fontsize=FS - 0.5, ha="right", va="center",
            weight="bold")
    ax.text(w * 0.03, h * 0.05, "simulated", color="white", fontsize=FS - 4, ha="left", va="top",
            bbox=dict(fc="black", alpha=0.6, lw=0, pad=1.5))            # every micrograph comes from the digital twin


def load_cap(path=None):
    """Recorded run for the panels; recorded with docs/video/capture.py (S1-a, seed 0) if missing."""
    path = Path(path) if path else ROOT / "runs" / "schematic" / "CAP.npz"
    if not path.exists():
        import subprocess
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "docs" / "video" / "capture.py"), str(path)], check=True, cwd=ROOT)
    return np.load(path, allow_pickle=True)


def draw(theme="light", active=None, cap=None):
    T = THEMES[theme]
    cap = cap if cap is not None else load_cap()
    plt.rcParams.update({"font.family": FONT})
    fig = plt.figure(figsize=(W_IN, H_IN), facecolor=T["bg"])
    on = lambda k: active is None or active == k                                     # noqa: E731
    ink = lambda k: T["ink"] if on(k) else T["dim"]                                  # noqa: E731
    acc = lambda k: T["teal"] if on(k) else T["dim"]                                 # noqa: E731

    def box(x, y, w, h, k, ec=None):
        sel = active == k
        fig.patches.append(FancyBboxPatch((x, y), w, h, transform=fig.transFigure, boxstyle="round,pad=0.004",
                                          zorder=-5, fc=T["panel"], ec=T["hi"] if sel else "none", lw=2.4 if sel else 0))

    def txt(x, y, s, k, size=FS, color=None, **kw):
        fig.text(x, y, s, fontsize=size, color=color or ink(k), **kw)

    def arrow(p, q, color, k=None, style="-|>", **kw):
        fig.patches.append(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle=style, mutation_scale=14,
                                           color=color, lw=1.6, **kw))

    def img_ax(rect, k):
        ax = fig.add_axes(rect)
        ax.set_facecolor(T["panel"])
        if not on(k):
            ax.set_alpha(0.3)
        return ax

    def fade(ax, k):
        if not on(k):
            for a in ax.get_images() + ax.lines + ax.patches + ax.texts:
                a.set_alpha(0.22)
        for s in ax.spines.values():
            s.set_visible(False)

    # ---------------------------------------------------------------- stage columns
    cw, gap, x0 = 0.234, 0.0107, 0.012
    ytop, ybot = 0.985, 0.385
    cx = [x0 + i * (cw + gap) for i in range(4)]
    iw = (cw - 0.030) / 2
    ih = iw * W_IN / H_IN * 0.75                              # 4:3 image tiles
    iy = 0.705
    lab_y = iy + ih + 0.012
    ty = [0.650, 0.609, 0.568]                               # three text lines
    api_y = [0.477, 0.436]                                   # instrument calls
    heads = ["PERTURB", "FIT", "CORRECT", "EXPOSE"]
    texts = [["ΔWD ±6 µm · 20 nm/px", "ΔWD ±0.6 µm · 3 nm/px", "→ phase diversity"],
             ["probe OTF fitted to", "both power spectra", "→ defocus, A1, σ"],
             ["WD → fitted focus", "one stigmator step", "Δstig = −M⁻¹·A1"],
             ["CNR = K·√n ≥ 5 + margin", "pixel = target / 2.4", "fastest scan, I_p ≤ limit"]]
    api = [["Set AP_WD", "Grab (2 pairs)"], ["no instrument call", "(fit runs on the PC)"],
           ["Set AP_WD", "Set AP_STIG_X/Y"], ["Set AP_IPROBE, AP_MAG", "Execute rate · Grab"]]
    for i, k in enumerate(STAGES):
        box(cx[i], ybot, cw, ytop - ybot, k)
        txt(cx[i] + 0.010, ytop - 0.058, heads[i], k, size=FS + 3, color=acc(k), weight="bold")
        for j, t in enumerate(texts[i]):
            txt(cx[i] + 0.010, ty[j], t, k, size=FS)
        fig.lines.append(plt.Line2D([cx[i] + 0.008, cx[i] + cw - 0.008], [0.530, 0.530], transform=fig.transFigure,
                                    color=T["bg"], lw=1.6))
        for j, t in enumerate(api[i]):
            txt(cx[i] + 0.010, api_y[j], t, k, size=FS - 0.5, family=FONT,
                color=T["muted"] if on(k) else T["dim"])
        if i < 3:
            arrow((cx[i] + cw - 0.004, iy + ih / 2), (cx[i + 1] + 0.004, iy + ih / 2),
                  T["muted"] if on(STAGES[i + 1]) else T["dim"])
    sub = lambda i, j, s, k: txt(cx[i] + 0.010 + j * (iw + 0.010) + iw / 2, lab_y, s, k, size=FS - 0.5,  # noqa: E731
                                 ha="center", color=T["muted"] if on(k) else T["dim"])
    # Perturb: fine through-focus pair (3 nm/px) with scale bars
    k = "perturb"
    for j, (fi, lab) in enumerate(((2, "−0.6 µm"), (3, "+0.6 µm"))):
        im = cap["frames"][fi]
        ax = img_ax([cx[0] + 0.010 + j * (iw + 0.010), iy, iw, ih], k)
        micro(ax, im, px_nm(cap["mag"][fi], im.shape[1]), 300)
        fade(ax, k)
        sub(0, j, lab, k)
    # Fit: power spectra of the same pair
    k = "fit"
    for j, (fi, lab) in enumerate(((2, "spectrum −"), (3, "spectrum +"))):
        S = spectrum(cap["frames"][fi])
        S = S[S.shape[0] // 2 - 72:S.shape[0] // 2 + 72, :]
        ax = img_ax([cx[1] + 0.010 + j * (iw + 0.010), iy, iw, ih], k)
        ax.imshow(S, cmap="magma", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        fade(ax, k)
        sub(1, j, lab, k)
    # Correct: fit misfit vs working distance; its minimum is the new WD
    k = "correct"
    ax = img_ax([cx[2] + 0.030, iy + 0.062, cw - 0.042, ih - 0.040], k)
    z = (cap["zs"] - cap["fit"][0]) * 1e6
    ax.plot(z, cap["cost_z"] - cap["cost_z"].min(), color=acc(k), lw=2)
    ax.axvline(0, color=T["rust"] if on(k) else T["dim"], lw=1.4, ls="--")
    ax.set_facecolor(T["panel"])
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([])
    mc = T["muted"] if on(k) else T["dim"]
    ax.tick_params(labelsize=FS - 1, colors=mc, length=2, pad=1)
    ax.set_xlabel("WD − focus (µm)", fontsize=FS - 0.5, color=mc, labelpad=0)
    ax.set_ylabel("misfit", fontsize=FS - 0.5, color=mc, labelpad=2)
    fade(ax, k)
    # Expose: final image with scale bar
    k = "expose"
    im = cap["final"]
    ax = img_ax([cx[3] + 0.010, iy, 2 * iw + 0.010, ih], k)
    micro(ax, im, px_nm(cap["mag"][-1], im.shape[1]), 100, crop=(300, 600))
    fade(ax, k)
    txt(cx[3] + 0.010 + iw + 0.005, lab_y, "final image · 2 nm target", k, size=FS - 0.5, ha="center", color=mc if on(k)
        else T["dim"])

    # adaptive guard: loop Fit -> Perturb, and the interface note
    gc = T["rust"] if on("fit") else T["dim"]
    yl = 0.352
    fig.lines.append(plt.Line2D([cx[1] + cw / 2, cx[1] + cw / 2, cx[0] + cw / 2], [ybot - 0.004, yl, yl],
                                transform=fig.transFigure, color=gc, lw=1.6))
    arrow((cx[0] + cw / 2, yl), (cx[0] + cw / 2, ybot - 0.004), gc)
    fig.text((cx[0] + cx[1] + cw) / 2, yl, "σ high → +1 pair, refit", fontsize=FS, color=gc, va="center",
             ha="center", weight="bold", bbox=dict(fc=T["bg"], ec="none", pad=1.5))
    ic = T["teal"] if active in (None, "profiles") else T["muted"]
    fig.text(cx[2] + 0.010, yl, "Interface: SmartSEM Get / Set / Execute / Grab only", fontsize=FS, color=ic,
             va="center", weight="bold")

    # ---------------------------------------------------------------- profile + results
    k = "profiles"
    yb, hb = 0.105, 0.215
    bxs = [(x0, 0.358), (0.378, 0.247), (0.633, 0.355)]
    box(bxs[0][0], yb, bxs[0][1], hb, k)
    xt = x0 + 0.010
    txt(xt, yb + hb - 0.050, "One profile (YAML) per instrument", k, size=FS, color=acc(k), weight="bold")
    txt(xt, yb + hb - 0.095, "probe-current limit, stigmator", k, size=FS)
    txt(xt, yb + hb - 0.138, "matrix M, scan timings", k, size=FS)
    txt(xt, yb + 0.012, "new tool: sem_s1.calibrate measures it", k, size=FS, family=FONT)
    for j, (name, lab, lim) in enumerate((("rose_adaptive_twin", "A · twin profile", "I_p ≤ 30 nA"),
                                          ("rose_adaptive_real", "B · real-tool currents, twin optics",
                                           "I_p ≤ 8.67 nA (15 kV), 5.06 nA (5 kV)"))):
        st = held(name)
        bx, bw = bxs[j + 1]
        box(bx, yb, bw, hb, k)
        txt(bx + 0.008, yb + hb - 0.050, lab, k, size=FS - 0.5, color=acc(k), weight="bold")
        txt(bx + 0.008, yb + hb - 0.095, "held-out: %d/%d pass" % (st["passed"], st["n"]), k, size=FS - 0.5)
        txt(bx + 0.008, yb + hb - 0.138, "score %.3f · %.2f s" % (st["score"], st["time"]), k, size=FS - 0.5)
        txt(bx + 0.008, yb + 0.012, lim, k, size=FS - 0.5, color=T["muted"] if on(k) else T["dim"])
    # abbreviations, each spelled out once
    for j, s in enumerate(("ΔWD working-distance (focus) offset · OTF optical transfer function · A1 two-fold "
                           "astigmatism · σ fit uncertainty",
                           "CNR contrast-to-noise ratio · K specimen contrast · n electrons per pixel · "
                           "I_p probe current · WD working distance")):
        fig.text(x0, 0.058 - j * 0.043, s, fontsize=FS - 0.5, color=T["muted"])
    return fig


if __name__ == "__main__":
    import shutil
    out = ROOT / "runs" / "schematic_compare"
    out.mkdir(parents=True, exist_ok=True)
    cap = load_cap(sys.argv[1] if len(sys.argv) > 1 else None)
    f = draw("light", None, cap)
    f.savefig(out / "new_report.png", dpi=170, facecolor=f.get_facecolor())
    for st in [None] + STAGES + ["profiles"]:
        f = draw("dark", st, cap)
        f.savefig(out / ("new_video_%s.png" % (st or "all")), dpi=192, facecolor=f.get_facecolor())
        plt.close(f)
    shutil.copy(ROOT / "docs" / "figures" / "overview.png", out / "old_report.png")
