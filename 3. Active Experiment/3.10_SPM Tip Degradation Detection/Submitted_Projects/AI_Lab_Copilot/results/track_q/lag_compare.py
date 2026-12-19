"""Lag grade of the 40 Nanosurf scans from two signals: the error channel (as in the report card) and the heights alone.
Run from the repo root, isolated (untrusted data):
conda run -n microhack python -I results/track_q/lag_compare.py <data folder> <out.png>

Heights alone: lag shifts the two passes in opposite directions, so the direction-odd part of the forward/backward
difference measures it. A constant scanner offset between the passes looks the same, therefore also a variant with
the offset removed (median per run, from `fit_error_scale`, which uses the error channel: not fully independent).
The error channel is compared with and without its fitted scale; the scale is fitted on the heights, the unscaled
channel is independent of them."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from copilot.quality import nhf
from copilot.quality.repeat import _turn
from copilot.quality.score import fit_error_scale, quality_score

K = ("height_trace", "height_retrace", "error_trace", "error_retrace")
scans = [nhf.load_nhf(p) for p in nhf.list_files(Path(sys.argv[1]))]
label = {d["name"]: r for r, group in nhf._runs(scans) for d in group}
run = np.array([label[d["name"]] for d in scans])
fits = [fit_error_scale(*(d[k] for k in K)) for d in scans]
med = {r: [float(np.median([f[k] for f, q in zip(fits, run) if q == r])) for k in ("error_scale", "offset_px")] for r in dict.fromkeys(run)}
col = {k: [] for k in ("err", "err_raw", "odd", "odd0", "g_err", "g_odd", "g_odd0")}
for d, r in zip(scans, run):
    t, b, et, eb = (np.asarray(d[k], float) for k in K)
    px, (scale, off) = d["pixel_size_nm"], med[r]
    e, e1 = (quality_score(t, b, et, eb, pixel_size_nm=px, error_scale=s) for s in (scale, 1.0))
    h = quality_score(t, b, pixel_size_nm=px)
    h0 = quality_score(t, _turn(b, (off, 0.0), -1.0), pixel_size_nm=px)      # offset taken out of the backward pass
    for k, v in (("err", e["tracking_nm"]), ("err_raw", e1["tracking_nm"]), ("odd", h["tracking_nm"]), ("odd0", h0["tracking_nm"]),
                 ("g_err", e["lag_grade"]), ("g_odd", h["lag_grade"]), ("g_odd0", h0["lag_grade"])):
        col[k].append(v)
col = {k: np.array(v) for k, v in col.items()}
print("run: error scale, offset px | median lag error nm (error channel, unscaled, heights, heights offset removed) | grades (error, heights, heights offset removed)")
for r, (s, o) in med.items():
    q = run == r
    print(f"{r:10s} {s:.2f} {o:+.2f} |", *(f"{np.median(col[k][q]):.3f}" for k in ("err", "err_raw", "odd", "odd0")), "|",
          *(f"{np.median(col[k][q]):.2f}" for k in ("g_err", "g_odd", "g_odd0")))


def within(v):
    return np.concatenate([v[run == r] - v[run == r].mean() for r in med])


for a, b in (("err", "odd"), ("err", "odd0"), ("err_raw", "odd"), ("err_raw", "odd0"), ("g_err", "g_odd"), ("g_err", "g_odd0")):
    x, y = col[a], col[b]
    per = [pearsonr(x[run == r], y[run == r])[0] for r in med]
    print(f"{a:8s} vs {b:7s} r {pearsonr(x, y)[0]:+.2f} rho {spearmanr(x, y)[0]:+.2f} | inside the runs r {pearsonr(within(x), within(y))[0]:+.2f} "
          f"({', '.join(f'{v:+.2f}' for v in per)}) | ratio {np.median(y / x):.2f} ({(y / x).min():.2f}-{(y / x).max():.2f})")

INK, GREY = "#191919", "#666666"
plt.rcParams.update({"font.size": 10.5, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, sharex=True, constrained_layout=True)
marks = dict(zip(med, zip(("#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"), "osD^v")))
lo, hi = min(col[k].min() for k in ("g_err", "g_odd", "g_odd0")) - 0.02, max(col[k].max() for k in ("g_err", "g_odd", "g_odd0")) + 0.02
for ax, k, title in zip(axes, ("g_odd", "g_odd0"), ("Heights as recorded", "Heights, scanner offset between the passes removed")):
    ax.plot([lo, hi], [lo, hi], color="#bbbbbb", lw=1, zorder=0)
    for r, (c, m) in marks.items():
        ax.scatter(col["g_err"][run == r], col[k][run == r], s=60, color=c, marker=m, edgecolors="white", linewidths=1, label=r)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="lag grade from the error signal (report card)")
    ax.set_title(f"{title}\nr = {pearsonr(col['g_err'], col[k])[0]:.2f}, inside the runs {pearsonr(within(col['g_err']), within(col[k]))[0]:.2f}", loc="left", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("lag grade from forward against backward heights")
axes[0].legend(frameon=False, loc="best", title="run", alignment="left")
fig.suptitle("Feedback lag of the 40 real scans, measured two ways (line = equal)", x=0.01, ha="left", fontsize=13)
fig.savefig(sys.argv[2], dpi=130)
