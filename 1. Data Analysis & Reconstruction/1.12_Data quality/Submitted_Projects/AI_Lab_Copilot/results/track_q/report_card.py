"""Report card of the 40 Nanosurf silicon scans. Run from the repo root, isolated (untrusted data):
conda run -n microhack python -I results/track_q/report_card.py <data folder> <repeat_pairs.json> <out folder>

Per file: noise grade, lag grade, grade of both together (`within`), smallest trusted detail predicted from this scan
alone and measured against repeat scans, line wander (shown, not counted), raw-data check. The tip is not assessed:
there is no tip estimate for these files. Error channel scaled by the median fitted scale of the run."""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from copilot.quality import nhf
from copilot.quality.repeat import EDGES_NM, predict, trusted_nm
from copilot.quality.score import fit_error_scale, quality_score

K = ("height_trace", "height_retrace", "error_trace", "error_retrace")
data, pairs, out = Path(sys.argv[1]), json.load(open(sys.argv[2]))["pairs"], Path(sys.argv[3])
scans = [nhf.load_nhf(p) for p in nhf.list_files(data)]
label = {d["name"]: r for r, group in nhf._runs(scans) for d in group}
run = [label[d["name"]] for d in scans]
FLOOR = trusted_nm(np.ones(len(EDGES_NM) - 1))      # finest value the method can report; a value there means "at most"
fits = [fit_error_scale(*(d[k] for k in K))["error_scale"] for d in scans]
rows = []
for d, r in zip(scans, run):
    scale = float(np.median([f for f, q in zip(fits, run) if q == r]))
    q = quality_score(*(d[k] for k in K), pixel_size_nm=d["pixel_size_nm"], error_scale=scale)
    p = predict(d["height_trace"], d["height_retrace"], d["pixel_size_nm"])
    seen = [o["meas"] for o in pairs if d["name"] in (o["a"], o["b"]) and o["res"] < 1]
    rows.append({"file": d["name"], "run": r, "noise_grade": q["noise_grade"], "lag_grade": q["lag_grade"],
                 "within_grade": q["within"], "noise_nm": q["noise_nm"], "lag_error_nm": q["tracking_nm"],
                 "structure_nm": q["signal_nm"], "trusted_detail_predicted_nm": p["trusted_nm"],
                 "trusted_detail_measured_nm": trusted_nm(np.median(seen, axis=0)) if seen else float("nan"),
                 "repeat_scans_used": len(seen), "predicted_at_method_limit": p["trusted_nm"] <= FLOOR,
                 "measured_at_method_limit": bool(seen) and trusted_nm(np.median(seen, axis=0)) <= FLOOR, "line_wander_nm": q["wander_nm"], "raw_data_check": q["raw_ok"],
                 "tip": "not assessed"})
order = sorted(dict.fromkeys(run), key=lambda r: -np.median([x["within_grade"] for x in rows if x["run"] == r]))
rows.sort(key=lambda x: (order.index(x["run"]), -x["within_grade"]))
with open(out / "report_card.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in x.items()} for x in rows)
for r in order:
    v = [x for x in rows if x["run"] == r]
    med = {k: np.nanmedian([x[k] for x in v]) for k in list(rows[0])[2:10] + ["line_wander_nm"]}
    print(f"{r:10s} n {len(v)} " + " ".join(f"{k} " + ("at most " if k.startswith("trusted") and m <= FLOOR else "") + f"{m:.3g}" for k, m in med.items()), "raw ok", sum(x["raw_data_check"] for x in v))
d = np.array([[x["trusted_detail_predicted_nm"], x["trusted_detail_measured_nm"]] for x in rows])
ok = np.isfinite(d).all(1)
print(f"trusted detail predicted / measured: {ok.sum()} files, median ratio {np.median(d[ok, 0] / d[ok, 1]):.2f}, range "
      f"{(d[ok, 0] / d[ok, 1]).min():.2f}-{(d[ok, 0] / d[ok, 1]).max():.2f}; without a usable repeat: {[x['file'] for x, k in zip(rows, ok) if not k]}")

free = ok & (d[:, 0] > FLOOR)
print(f"limit of the method {FLOOR:.3f} nm: predicted there in {(d[:, 0] <= FLOOR).sum()} files, measured there in {(d[ok, 1] <= FLOOR).sum()}; "
      f"ratio in the {free.sum()} files predicted above it: median {np.median(d[free, 0] / d[free, 1]):.2f}, range "
      f"{(d[free, 0] / d[free, 1]).min():.2f}-{(d[free, 0] / d[free, 1]).max():.2f}; measured for files predicted at it: up to {d[ok & ~free, 1].max():.2f} nm")

INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9.5, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK})
fig, ax = plt.subplots(1, 2, figsize=(11, 9.5), sharey=True, constrained_layout=True, width_ratios=(1.5, 1))
y, pos = [], 0.0
for i, x in enumerate(rows):
    pos += 0.0 if i == 0 else (1.0 if x["run"] == rows[i - 1]["run"] else 2.0)
    y.append(pos)
y = np.array(y)
g = np.array([[x["noise_grade"], x["lag_grade"]] for x in rows])
ax[0].hlines(y, g.min(1), g.max(1), color="#d9d9d9", lw=2, zorder=1)
ax[0].scatter(g[:, 0], y, s=42, color=BLUE, zorder=2, label="noise")
ax[0].scatter(g[:, 1], y, s=42, color=ORANGE, marker="D", zorder=2, label="feedback lag")
ax[0].set(xlim=(0.5, 1.0), xlabel="grade (1 = perfect, 0.5 = error as high as the structure)", yticks=y, yticklabels=[x["file"] for x in rows])
ax[0].set_title("What limits each scan?", loc="left", fontsize=11)
ax[0].legend(frameon=False, loc="upper right")
ax[1].scatter(d[:, 1], y, s=70, facecolors="none", edgecolors=GREY, linewidths=1.4, label="measured with repeat scans")
ax[1].scatter(d[:, 0], y, s=20, color=BLUE, label="predicted from this scan alone")
ax[1].set(xlim=(4, 8.5), xlabel="smallest repeatable detail, nm (left = finer)\nvalues at the dashed line mean \"at most\"")
ax[1].axvline(FLOOR, color=GREY, lw=1, ls=(0, (4, 3)), zorder=0)
ax[1].annotate(f"at most {FLOOR:.1f} nm:\nlimit of the method", (FLOOR, y[-1]), (6, 0), textcoords="offset points", fontsize=8.5, color=GREY, va="center")
ax[1].set_title("How fine does the detail repeat?", loc="left", fontsize=11)
ax[1].legend(frameon=False, loc="upper right")
for a in ax:
    a.spines[["top", "right", "left"]].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.grid(axis="x", color="#ececec", lw=0.8)
    a.set_axisbelow(True)
ax[0].invert_yaxis()
fig.savefig(out / "report_card.png", dpi=120, bbox_inches="tight", pad_inches=0.15)