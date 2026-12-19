"""Worked example for the S1 report: one focus pair on the SEM twin, every intermediate step, then the pair again
after the correction. usage: make_walkthrough.py TASK SEED  -> figs/walk_<task>_seed<N>_{1,2}.png and .json"""
import contextlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "MLM3_Challenges"))
sys.path.insert(0, os.path.join(ROOT, "solver"))
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mlm3.sem import open_session
import s1_solver
from blurfit import _spec, _fft2, _ifft2, blur_difference, image_shift

task, seed = sys.argv[1], int(sys.argv[2])
FIGS = os.path.join(HERE, "figs")
tag = "walk_%s_seed%d" % (task, seed)
cfg = s1_solver.task_config(task)
with contextlib.redirect_stdout(sys.stderr):
    s = open_session(task, seed, prefer="edmore")
assert s.backend == "edmore", "the SEM twin is not running"
t = s.twin
NAMES = ("AP_STIG_X", "AP_STIG_Y", "AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y", "AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y")
for n in NAMES:                                           # open_session keeps the last run's values
    t.Set(n, 0.0)
ctl = s1_solver._Controls(t)
s1_solver._setup(ctl)
px, d = cfg["stages"][0]
alpha = cfg["alpha"]
t.Set("AP_MAG", s1_solver.FIELD_REF_M / (512 * px))
tmp = os.path.join(FIGS, tag + "_tmp.tif")
J_STIG_INV, J_AP_INV = np.linalg.inv(cfg["J_STIG"]), np.linalg.inv(cfg["J_AP"])
kappa = (alpha / 2) ** 2 * 4 * d / px ** 2


def grab():
    assert t.Grab(0, 0, 1024, 768, 0, tmp) == 0
    return np.array(Image.open(tmp))


def pair(wd):
    t.Set("AP_WD", wd + d); ia = grab()
    t.Set("AP_WD", wd - d); ib = grab()
    t.Set("AP_WD", wd)
    return ia, ib


def xcorr(a, b):
    """The phase-correlation surface of blurfit.image_shift (same whitening and low-pass), centred."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    R = _fft2((a - a.mean()) * win) * np.conj(_fft2((b - b.mean()) * win))
    ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.fftfreq(w)[None, :]
    R = R / (np.abs(R) + 1e-9) * np.exp(-(kx ** 2 + ky ** 2) / (2 * 0.08 ** 2))
    return np.fft.fftshift(np.real(_ifft2(R)))


def analyse(ia, ib):
    r = blur_difference(ia, ib)
    raw = r["D"] / kappa
    A = np.array([r["p"], r["q"]]) / kappa * 1e6
    sh_px = np.array(image_shift(ia, ib))
    sh = sh_px * px * 1e9 / (2 * d * 1e6)
    m = J_AP_INV @ sh
    return dict(D=r["D"], P=r["p"], Q=r["q"], c0=r["c0"], n=r["n"], chi2=r["chi2"], raw_um=raw * 1e6, A_um=A.tolist(),
                shift_px=sh_px.tolist(), shift_nm_per_um=sh.tolist(), ap_pct=m.tolist(),
                dstig_pct=(-J_STIG_INV @ A).tolist())


INK, MUTED = "#1f2328", "#59636e"
plt.rcParams.update({"font.size": 7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#c8ccd1", "font.family": "DejaVu Sans",
                     "axes.titlesize": 7.5, "axes.titlepad": 3})
DIV = LinearSegmentedColormap.from_list("div", ["#1f5fa8", "#7fa8d6", "#d0d3d6", "#e39a7c", "#b8432b"]); DIV.set_bad("white")
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f6f8", "#a9c4e2", "#4f86c0", "#1f4e8c", "#0f2d55"])


def figure(ia, ib, res, path, vm=None):
    Pa, KX, KY = _spec(ia); Pb, _, _ = _spec(ib)
    K = np.hypot(KX, KY)
    Na, Nb = np.median(Pa[K > 0.44]), np.median(Pb[K > 0.44])
    Sa, Sb = Pa - Na, Pb - Nb
    sel = (K > 0.008) & (K < 0.42) & (Sa > 3 * Na) & (Sb > 3 * Nb)
    y = np.full(K.shape, np.nan); y[sel] = np.log(Sa[sel] / Sb[sel])
    c = -4 * np.pi ** 2
    model = res["c0"] + c * (res["D"] * (KX ** 2 + KY ** 2) + res["P"] * (KX ** 2 - KY ** 2) + res["Q"] * 2 * KX * KY)
    model = np.where(sel, model, np.nan)
    vm = vm or float(np.nanpercentile(np.abs(y), 98))
    kr = min(float(K[sel].max()) * 1.1, 0.45)
    ext = [KX.min(), KX.max(), KY.max(), KY.min()]
    fig, axs = plt.subplots(2, 4, figsize=(7.1, 3.55), constrained_layout=True,
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    hh, ww = ia.shape; cr = 80                                # central crop: the blur and the shift are visible
    crop = lambda im: im[hh // 2 - cr:hh // 2 + cr, ww // 2 - cr:ww // 2 + cr]
    for ax, im, ttl in ((axs[0, 0], ia, "1a. frame at WD + d (centre)"), (axs[1, 0], ib, "1b. frame at WD − d (centre)")):
        ax.imshow(crop(im), cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_title(ttl)
        L = 500e-9 / px
        ax.plot([8, 8 + L], [2 * cr - 10, 2 * cr - 10], color="black", lw=4); ax.plot([8, 8 + L], [2 * cr - 10, 2 * cr - 10], color="white", lw=2)
        ax.text(8 + L / 2, 2 * cr - 15, "500 nm", color="white", ha="center", va="bottom", fontsize=6,
                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.2))
        ax.set_xlim(-0.5, 2 * cr - 0.5); ax.set_ylim(2 * cr - 0.5, -0.5); ax.set_xticks([]); ax.set_yticks([])
    lo, hi = np.log10(min(Na, Nb)), np.log10(max(Pa[K > 0.008].max(), Pb[K > 0.008].max()))
    for ax, P, ttl in ((axs[0, 1], Pa, "2a. power spectrum, WD + d"), (axs[1, 1], Pb, "2b. power spectrum, WD − d")):
        h1 = ax.imshow(np.log10(P), cmap=SEQ, vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
        ax.set_xlim(-kr, kr); ax.set_ylim(kr, -kr); ax.set_title(ttl); ax.tick_params(labelsize=5.5, length=2)
    cb = fig.colorbar(h1, ax=axs[:, 1], fraction=0.05, pad=0.02, location="bottom"); cb.set_label("log10 power", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_visible(False)
    for ax, im, ttl in ((axs[0, 2], y, "3. log ratio of 2a and 2b"), (axs[1, 2], model, "4. fitted model")):
        h2 = ax.imshow(im, cmap=DIV, vmin=-vm, vmax=vm, extent=ext, interpolation="nearest")
        ax.set_xlim(-kr, kr); ax.set_ylim(kr, -kr); ax.set_title(ttl); ax.tick_params(labelsize=5.5, length=2)
    cb = fig.colorbar(h2, ax=axs[:, 2], fraction=0.05, pad=0.02, location="bottom"); cb.set_label("ln(P+ / P−)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_visible(False)
    for ax in (axs[1, 1], axs[1, 2]):
        ax.set_xlabel("$k_x$ (1/pixel)", fontsize=6)
    axs[0, 1].set_ylabel("$k_y$ (1/pixel)", fontsize=6); axs[1, 1].set_ylabel("$k_y$ (1/pixel)", fontsize=6)
    # residual of the fit
    ax = axs[0, 3]
    ax.imshow(y - model, cmap=DIV, vmin=-vm, vmax=vm, extent=ext, interpolation="nearest")
    ax.set_xlim(-kr, kr); ax.set_ylim(kr, -kr); ax.set_title("5. residual, 3 minus 4"); ax.tick_params(labelsize=5.5, length=2)
    # phase correlation
    ax = axs[1, 3]
    C = xcorr(ia, ib); h, w = C.shape; r = 14
    sub = C[h // 2 - r:h // 2 + r + 1, w // 2 - r:w // 2 + r + 1]
    ax.imshow(sub, cmap=SEQ, extent=[-r - 0.5, r + 0.5, r + 0.5, -r - 0.5], interpolation="nearest")
    ax.axhline(0, color="#59636e", lw=0.5); ax.axvline(0, color="#59636e", lw=0.5)
    sx, sy = res["shift_px"]
    ax.plot([sx], [sy], marker="+", ms=9, mew=1.4, color="#b8432b")
    ax.annotate("shift (%+.1f, %+.1f) px" % (sx, sy), (sx, sy), xytext=(0, -r + 2.2), fontsize=6, ha="center",
                color=INK, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2))
    ax.set_title("6. phase correlation"); ax.tick_params(labelsize=5.5, length=2)
    ax.set_xlabel("shift x (pixel)", fontsize=6); ax.set_ylabel("shift y (pixel)", fontsize=6)
    fig.savefig(path, dpi=230); plt.close(fig)
    return vm


wd0 = float(t.Get("AP_WD", 0)[1])
ia, ib = pair(wd0)
r1 = analyse(ia, ib)
vm = figure(ia, ib, r1, os.path.join(FIGS, tag + "_1.png"))
# the full correction of this one pair, nominal gain (the solver itself applies a fraction and calibrates the gain)
wd1 = wd0 - r1["raw_um"] * 1e-6
stig1 = np.array(r1["dstig_pct"])
ap1 = -np.array(r1["ap_pct"])
t.Set("AP_STIG_X", float(stig1[0])); t.Set("AP_STIG_Y", float(stig1[1]))
t.Set("AP_APERTURE_ALIGN_X", float(ap1[0])); t.Set("AP_APERTURE_ALIGN_Y", float(ap1[1]))
ia2, ib2 = pair(wd1)
r2 = analyse(ia2, ib2)
figure(ia2, ib2, r2, os.path.join(FIGS, tag + "_2.png"), vm=vm)
os.remove(tmp)
meta = dict(task=task, seed=seed, px_nm=px * 1e9, d_um=d * 1e6, alpha_mrad=alpha * 1e3, kappa_px2_per_um=kappa * 1e-6,
            wd0_m=wd0, wd1_m=wd1, stig1_pct=stig1.tolist(), ap1_pct=ap1.tolist(), pair1=r1, pair2=r2,
            J_STIG=cfg["J_STIG"].tolist(), J_AP=cfg["J_AP"].tolist())
json.dump(meta, open(os.path.join(FIGS, tag + ".json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
