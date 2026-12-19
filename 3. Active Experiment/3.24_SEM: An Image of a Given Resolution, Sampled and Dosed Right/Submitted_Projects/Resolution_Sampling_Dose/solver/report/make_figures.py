"""Figures of the S1 report (harness, option B): before / after frames and the spectral-ratio fit.
usage: make_figures.py TASK SEED [harness|edmore] [zero]   ("zero": stigmators and alignments set to 0 first)  -> solver/report/figs/*.png and figs/<task>_seed<N>.json"""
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
from mlm3.sem.score import score_s1
import s1_solver
from blurfit import _spec, blur_difference

task, seed = sys.argv[1], int(sys.argv[2])
FIGS = os.path.join(HERE, "figs")
backend = sys.argv[3] if len(sys.argv) > 3 else "harness"
tag = "%s_seed%d" % (task, seed) + ("_twin" if backend == "edmore" else "")
cfg = s1_solver.task_config(task)
with contextlib.redirect_stdout(sys.stderr):
    s = open_session(task, seed, prefer=backend)
assert s.backend == backend, "backend %s not available" % backend
t = s.twin
if len(sys.argv) > 4 and sys.argv[4] == "zero":          # open_session keeps the last run's stigmators and alignments
    for n in ("AP_STIG_X", "AP_STIG_Y", "AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y", "AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y"):
        t.Set(n, 0.0)


def grab(path):
    code = t.Grab(0, 0, 1024, 768, 0, path)
    assert code == 0, code
    return np.array(Image.open(path))


# ---- before: the starting column state, at the final frame's settings
for n, v in s1_solver.REQUIRED_STATE:
    t.Set(n, v)
t.Set("DP_IMAGE_STORE", cfg["store"])
t.Set("AP_MAG", s1_solver.FIELD_REF_M / (cfg["store_w"] * cfg["final_px"]))
t.Execute("CMD_SCANRATE%d" % cfg["final_rate"])
before = grab(os.path.join(FIGS, tag + "_before.tif"))
rb = score_s1(s)

# ---- first focus pair (stage 0), from the starting state: the data of the fit
px, d = cfg["stages"][0]
wd0 = float(t.Get("AP_WD", 0)[1])
start = {n: s1_solver._read(t, n) for n in ("AP_STIG_X", "AP_STIG_Y", "AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y",
                                            "AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y")}
t.Set("DP_IMAGE_STORE", "512 * 384")
t.Set("AP_MAG", s1_solver.FIELD_REF_M / (512 * px))
t.Execute("CMD_SCANRATE1")
t.Set("AP_WD", wd0 + d); ia = grab(os.path.join(FIGS, tag + "_pair_plus.tif"))
t.Set("AP_WD", wd0 - d); ib = grab(os.path.join(FIGS, tag + "_pair_minus.tif"))
t.Set("AP_WD", wd0)
fit = blur_difference(ia, ib)

# ---- solve (final frame kept out of runs/: under report/runs)
s1_solver.HERE = os.path.join(HERE, "x")
out = s1_solver.solve(s, task=task)
ra = score_s1(s)
after = np.array(Image.open(out["final_image"]))
meta = dict(task=task, seed=seed, before={k: rb[k] for k in ("resolution_nm", "cnr", "pixel_nm", "passed")},
            after={k: ra[k] for k in ("resolution_nm", "cnr", "pixel_nm", "passed")},
            stage0=dict(px_nm=px * 1e9, d_um=d * 1e6, D=fit["D"], p=fit["p"], q=fit["q"], n=fit["n"], chi2=fit["chi2"]),
            history=out["history"], gain=out["gain"], wd_start_m=wd0, wd_final_m=out["wd_m"],
            stig_final=out["stig_pct"], pixel_m=out["pixel_m"], start=start, backend=backend,
            aperture_align_final=out["aperture_align_pct"], stig_align_final=out["stig_align_pct"], scan_rate=out["scan_rate"])
json.dump(meta, open(os.path.join(FIGS, tag + ".json"), "w"), indent=1)
print(json.dumps({k: meta[k] for k in ("before", "after", "stage0", "gain")}), file=sys.stderr)

INK, MUTED = "#1f2328", "#59636e"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#c8ccd1", "font.family": "DejaVu Sans"})


def scalebar(ax, n_px, px_nm, length_nm):
    L = length_nm / px_nm
    x0, y0 = 0.05 * n_px, 0.93 * n_px
    ax.plot([x0, x0 + L], [y0, y0], color="black", lw=4.5, solid_capstyle="butt")
    ax.plot([x0, x0 + L], [y0, y0], color="white", lw=2.5, solid_capstyle="butt")
    ax.text(x0 + L / 2, y0 - 0.025 * n_px, "%g nm" % length_nm, color="white", ha="center", va="bottom", fontsize=8,
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.5))


# ---- figure 1: before / after (central crop, same field and settings)
N = 384 if cfg["store_w"] == 1024 else 512
def crop(im):
    h, w = im.shape
    return im[h // 2 - N // 2:h // 2 + N // 2, w // 2 - N // 2:w // 2 + N // 2]
pxf = out["pixel_m"] * 1e9
bar = {0.9: 100, 1.8: 200, 4.5: 500}.get(round(pxf, 1), round(0.3 * N * pxf, -1))
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.6), constrained_layout=True)
for ax, im, ttl, r in ((axs[0], before, "Before: starting state", rb), (axs[1], after, "After: solver's final frame", ra)):
    ax.imshow(crop(im), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title("%s\nprobe d50 %.1f nm, CNR %.1f" % (ttl, r["resolution_nm"], r["cnr"]), fontsize=8.5)
    ax.set_xlim(-0.5, N - 0.5); ax.set_ylim(N - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    scalebar(ax, N, pxf, bar)
fig.savefig(os.path.join(FIGS, tag + "_before_after.png"), dpi=220)
plt.close(fig)

# ---- figure 2: the focus pair and the log ratio of its power spectra, measured and fitted
Pa, KX, KY = _spec(ia); Pb, _, _ = _spec(ib)
K = np.hypot(KX, KY)
Na, Nb = np.median(Pa[K > 0.44]), np.median(Pb[K > 0.44])
Sa, Sb = Pa - Na, Pb - Nb
sel = (K > 0.008) & (K < 0.42) & (Sa > 3 * Na) & (Sb > 3 * Nb)
y = np.where(sel, np.log(np.where(sel, Sa / np.where(sel, Sb, 1), 1)), np.nan)
c = -4 * np.pi ** 2
model = fit["c0"] + c * (fit["D"] * (KX ** 2 + KY ** 2) + fit["p"] * (KX ** 2 - KY ** 2) + fit["q"] * 2 * KX * KY)
model = np.where(sel, model, np.nan)
div = LinearSegmentedColormap.from_list("div", ["#1f5fa8", "#7fa8d6", "#d0d3d6", "#e39a7c", "#b8432b"])
div.set_bad("white")
vm = float(np.nanpercentile(np.abs(y), 98))
kr = float(K[sel].max()) * 1.08
fig, axs = plt.subplots(1, 4, figsize=(6.8, 1.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.33, 1.33, 1, 1]))
for ax, im, ttl in ((axs[0], ia, "frame at WD + d"), (axs[1], ib, "frame at WD − d")):
    ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_title(ttl, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
ext = [KX.min(), KX.max(), KY.max(), KY.min()]
for ax, im, ttl in ((axs[2], y, "measured log(P+/P−)"), (axs[3], model, "fitted model")):
    h = ax.imshow(im, cmap=div, vmin=-vm, vmax=vm, extent=ext, interpolation="nearest")
    ax.set_xlim(-kr, kr); ax.set_ylim(kr, -kr); ax.set_title(ttl, fontsize=8)
    ax.set_xlabel("$k_x$ (1/pixel)", fontsize=7); ax.tick_params(labelsize=6, length=2)
axs[2].set_ylabel("$k_y$ (1/pixel)", fontsize=7); axs[3].set_yticklabels([])
cb = fig.colorbar(h, ax=axs[2:], fraction=0.06, pad=0.03); cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
fig.savefig(os.path.join(FIGS, tag + "_fit.png"), dpi=220)
plt.close(fig)
