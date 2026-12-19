"""Worked example for the S1 report: the stigmator-centring pair on the SEM twin, before and after the correction.
usage: make_centring.py TASK SEED  -> figs/centring_<task>_seed<N>.png and .json"""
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
from blurfit import _fft2, _ifft2, blur_difference, image_shift

task, seed = sys.argv[1], int(sys.argv[2])
FIGS = os.path.join(HERE, "figs")
tag = "centring_%s_seed%d" % (task, seed)
cfg = s1_solver.task_config(task)
with contextlib.redirect_stdout(sys.stderr):
    s = open_session(task, seed, prefer="edmore")
assert s.backend == "edmore", "the SEM twin is not running"
t = s.twin
for n in ("AP_STIG_X", "AP_STIG_Y", "AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y", "AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y"):
    t.Set(n, 0.0)                                         # open_session keeps the last run's values
s1_solver._setup(s1_solver._Controls(t))
tmp = os.path.join(FIGS, tag + "_tmp.tif")
J_STIG_INV, J_AP_INV, G_SA = np.linalg.inv(cfg["J_STIG"]), np.linalg.inv(cfg["J_AP"]), cfg["G_SA"]
G_SA_INV = np.linalg.inv(G_SA)
alpha = cfg["alpha"]


def grab():
    assert t.Grab(0, 0, 1024, 768, 0, tmp) == 0
    return np.array(Image.open(tmp))


def set_stig(v):
    t.Set("AP_STIG_X", float(v[0])); t.Set("AP_STIG_Y", float(v[1]))


# ---- rough focus, stigmation and aperture first (as in the solver: centring comes after the 3 nm stage);
#      here the full correction of one pair per stage, nominal gain
wd = float(t.Get("AP_WD", 0)[1]); stig = np.zeros(2); ap = np.zeros(2)
pre = []
for px, d in cfg["stages"][:2]:
    t.Set("AP_MAG", s1_solver.FIELD_REF_M / (512 * px))
    t.Set("AP_WD", wd + d); ia = grab()
    t.Set("AP_WD", wd - d); ib = grab()
    r = blur_difference(ia, ib)
    kappa = (alpha / 2) ** 2 * 4 * d / px ** 2
    raw = r["D"] / kappa; A = np.array([r["p"], r["q"]]) / kappa * 1e6
    m = J_AP_INV @ (np.array(image_shift(ia, ib)) * px * 1e9 / (2 * d * 1e6))
    wd -= raw; stig = stig - J_STIG_INV @ A; ap = ap - m
    t.Set("AP_WD", wd); set_stig(stig)
    t.Set("AP_APERTURE_ALIGN_X", float(ap[0])); t.Set("AP_APERTURE_ALIGN_Y", float(ap[1]))
    pre.append(dict(px_nm=px * 1e9, d_um=d * 1e6, raw_um=raw * 1e6, A_um=A.tolist(), ap_pct=m.tolist()))

# ---- the centring pair: fixed WD, stigmators at stig + delta and stig - delta
px, delta = s1_solver.CENTRE_PX, s1_solver.CENTRE_DELTA
t.Set("AP_MAG", s1_solver.FIELD_REF_M / (512 * px))


def cpair():
    set_stig(stig + delta); ia = grab()
    set_stig(stig - delta); ib = grab()
    set_stig(stig)
    sh = np.array(image_shift(ia, ib))
    w = sh * px * 1e9 / (2 * delta)
    return ia, ib, dict(shift_px=sh.tolist(), shift_nm=(sh * px * 1e9).tolist(), nm_per_pct=w.tolist(), c_pct=(G_SA_INV @ w).tolist())


def xcorr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    R = _fft2((a - a.mean()) * win) * np.conj(_fft2((b - b.mean()) * win))
    ky = np.fft.fftfreq(h)[:, None]; kx = np.fft.fftfreq(w)[None, :]
    R = R / (np.abs(R) + 1e-9) * np.exp(-(kx ** 2 + ky ** 2) / (2 * 0.08 ** 2))
    return np.fft.fftshift(np.real(_ifft2(R)))


a1, b1, r1 = cpair()
sa = -np.array(r1["c_pct"])                               # AP_STIG_ALIGN was 0
t.Set("AP_STIG_ALIGN_X", float(sa[0])); t.Set("AP_STIG_ALIGN_Y", float(sa[1]))
a2, b2, r2 = cpair()
os.remove(tmp)
meta = dict(task=task, seed=seed, px_nm=px * 1e9, delta_pct=delta, stig_pct=stig.tolist(), pre=pre, G_SA=np.asarray(G_SA).tolist(),
            stig_align_pct=sa.tolist(), pair1=r1, pair2=r2)
json.dump(meta, open(os.path.join(FIGS, tag + ".json"), "w"), indent=1)
print(json.dumps(meta, indent=1))

INK, MUTED = "#1f2328", "#59636e"
plt.rcParams.update({"font.size": 7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#c8ccd1", "font.family": "DejaVu Sans",
                     "axes.titlesize": 7.5, "axes.titlepad": 3})
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f6f8", "#a9c4e2", "#4f86c0", "#1f4e8c", "#0f2d55"])
cr, r = 110, 50
fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.25), constrained_layout=True)
for row, (ia, ib, res, when) in enumerate(((a1, b1, r1, "before centring"), (a2, b2, r2, "after centring"))):
    h, w = ia.shape
    for ax, im, sign in ((axs[row, 0], ia, "+"), (axs[row, 1], ib, "−")):
        ax.imshow(im[h // 2 - cr:h // 2 + cr, w // 2 - cr:w // 2 + cr], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.axhline(cr, color="#e39a7c", lw=0.6); ax.axvline(cr, color="#e39a7c", lw=0.6)      # fixed reference lines
        L = 200e-9 / px
        ax.plot([8, 8 + L], [2 * cr - 12, 2 * cr - 12], color="black", lw=4); ax.plot([8, 8 + L], [2 * cr - 12, 2 * cr - 12], color="white", lw=2)
        ax.text(8 + L / 2, 2 * cr - 18, "200 nm", color="white", ha="center", va="bottom", fontsize=6,
                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1.2))
        ax.set_xlim(-0.5, 2 * cr - 0.5); ax.set_ylim(2 * cr - 0.5, -0.5); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("stigmators %s %g %%, %s" % (sign, delta, when))
    ax = axs[row, 2]
    C = xcorr(ia, ib)
    ax.imshow(C[h // 2 - r:h // 2 + r + 1, w // 2 - r:w // 2 + r + 1], cmap=SEQ, extent=[-r - 0.5, r + 0.5, r + 0.5, -r - 0.5], interpolation="nearest")
    ax.axhline(0, color=MUTED, lw=0.5); ax.axvline(0, color=MUTED, lw=0.5)
    sx, sy = res["shift_px"]
    ax.plot([sx], [sy], marker="+", ms=9, mew=1.4, color="#b8432b")
    ax.text(0, -r + 3, "shift (%+.1f, %+.1f) px" % (sx, sy), fontsize=6, ha="center", va="top", color=INK,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2))
    ax.set_title("phase correlation, %s" % when); ax.tick_params(labelsize=5.5, length=2)
    ax.set_xlabel("shift x (pixel)", fontsize=6); ax.set_ylabel("shift y (pixel)", fontsize=6)
fig.savefig(os.path.join(FIGS, tag + ".png"), dpi=230); plt.close(fig)
