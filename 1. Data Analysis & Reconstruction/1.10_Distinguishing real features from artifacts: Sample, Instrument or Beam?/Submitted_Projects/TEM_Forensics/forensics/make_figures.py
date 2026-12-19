import json, csv, sys, warnings
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
FIG = Path(sys.argv[2]); FIG.mkdir(parents=True, exist_ok=True)
RES = Path(sys.argv[3])
sys.path.insert(0, str(Path(__file__).parent))
from common import META, SYN, CASES, LAB_DEV, calibrate, rule, cv_predict
from paths import DATA as D
cases, lab = CASES, LAB_DEV
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
C = {"sample": "#257de0", "instrument": "#f47230", "beam": "#00b894", "gray": "#9c9c9c", "ink": "#191919", "muted": "#666666"}
S5 = [r for r in SYN if r["n"] == 5]
kinds = np.array([META[r["case"]]["kind"] for r in S5])
st_ = json.load(open(RES / "study.json"))
mk_ = st_["main"]["logistic_hybrid"]["twin_cv_by_kind"]; rk_ = st_["rules_v2_twin"]["by_kind"]
base = json.load(open(RES / "fidelity.json"))["baseline_on_twin"]
order = ["none", "dose", "focus", "astig", "drift", "hot", "column"]
label = {"none": "Stage only", "dose": "Dose damage", "focus": "Focus step", "astig": "Astig. step",
         "drift": "Unlogged drift", "hot": "Hot pixels", "column": "Column gain"}
acc_model = {k: mk_[k][0] / mk_[k][1] for k in order}
acc_rules = {k: rk_[k][0] / rk_[k][1] for k in order}
acc_base = {k: base["by_kind"][k][0] / base["by_kind"][k][1] for k in order}
json.dump(dict(model=acc_model, rules=acc_rules, base=acc_base, n={k: int((kinds == k).sum()) for k in order}), open(RES / "by_kind.json", "w"), indent=1)

# Fig 1: by-kind accuracy on twin series
fig, ax = plt.subplots(figsize=(7.4, 3.4))
xs = np.arange(len(order)); w = 0.26
for j, (nm, d, col) in enumerate([("Organizer baseline", acc_base, C["gray"]), ("v2 rules (twin-calibrated)", acc_rules, "#f2a600"),
                                  ("V3, twin-fitted (5-fold CV)", acc_model, C["sample"])]):
    ax.bar(xs + (j - 1) * w, [100 * d[k] for k in order], w - 0.03, color=col, label=nm)
ax.set_xticks(xs, [f"{label[k]}\nn={int((kinds==k).sum())}" for k in order], fontsize=8.5)
ax.set_ylabel("Correct origin (%)"); ax.set_ylim(0, 105); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(FIG / "fig_by_kind.png", dpi=200); plt.close(fig)

# Fig 2: bio contrast jump (label-free finding)
D_ = D
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for c in cases.values():
    if c["specimen"] != "bio": continue
    f = np.load(D_ / c["file"])["frames"].astype(float); m = f.mean((1, 2))
    con = np.sqrt(np.maximum(f.var((1, 2)) - m, 0)) / m; r = con / con[0]
    o = lab.get(c["case"]); col = C[o] if o else "#c8c8c8"
    ax.plot(range(1, 6), r, "-o", color=col, lw=1.6 if o else 1.0, ms=4, alpha=0.95 if o else 0.7, zorder=3 if o else 2)
for o in ("sample", "instrument", "beam"):
    ax.plot([], [], "-o", color=C[o], label=f"{o} (labeled)")
ax.plot([], [], "-o", color="#c8c8c8", label="unlabeled")
ax.axvspan(2, 3, color="#f4f4f4", zorder=0)
ax.set_xticks(range(1, 6), [f"F{i}" for i in range(1, 6)]); ax.set_ylabel("Contrast relative to frame 1")
ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="y", color="#e6e6e6")
fig.tight_layout(); fig.savefig(FIG / "fig_bio_jump.png", dpi=200); plt.close(fig)

# Fig 3: frames needed
st = json.load(open(RES / "study.json"))
fig, ax = plt.subplots(figsize=(4.6, 3.2))
n = [2, 3, 4, 5]
ax.plot(n, [st["frames"][f"{k}_hybrid"]["twin_cv"][2] for k in n], "-o", color=C["sample"], lw=2, ms=7, label="1,836 twin series (cross-validated)")
ax.plot(n, [st["frames"][f"{k}_hybrid"]["dev"][2] for k in n], "-s", color=C["instrument"], lw=2, ms=7, label="30 labeled series (not used to fit)")
ax.axhline(json.load(open(RES / "fidelity.json"))["baseline_on_dev"]["score"][2], color=C["gray"], ls="--", lw=1); ax.text(4.1, 52.5, "baseline, 5 frames", fontsize=8, color=C["muted"])
ax.set_xticks(n, [f"{k} frames" for k in n]); ax.set_ylabel("Challenge score"); ax.set_ylim(45, 100)
ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="y", color="#e6e6e6")
fig.tight_layout(); fig.savefig(FIG / "fig_frames.png", dpi=200); plt.close(fig)

# Fig 4: two labeled series as the operator sees them (raw counts, light smoothing for display)
from scipy.ndimage import gaussian_filter
diag = {r["case"]: r for r in csv.DictReader(open(RES / "diagnoses_dev.csv"))}
show = [("case-073", "hot pixels and a bright column appear at F4"), ("case-079", "confident miss: shared F3 jump, fine detail drops at F5")]
fig, axes = plt.subplots(2, 5, figsize=(7.4, 3.3))
for row, (cid, note) in enumerate(show):
    f = np.load(D / cases[cid]["file"])["frames"].astype(float)
    lo, hi = np.percentile(f, [1, 99.5])
    for k in range(5):
        a = axes[row, k]; a.imshow(gaussian_filter(f[k], 0.6), cmap="gray", vmin=lo, vmax=hi); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"F{k+1}", fontsize=8, color=C["muted"])
        for sp_ in a.spines.values(): sp_.set_visible(False)
    d = diag[cid]
    axes[row, 0].set_ylabel(f"{cid[-3:]} · {cases[cid]['specimen']}", fontsize=8.5)
    txt = f"truth {d['truth']} · V3 {d['origin']} (p={max(float(d['p_sample']), float(d['p_instrument']), float(d['p_beam'])):.2f}) · {note}"
    axes[row, 2].text(0.5, -0.16, txt, transform=axes[row, 2].transAxes, ha="center", va="top", fontsize=8, color=C["ink"])
fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.09, hspace=0.62, wspace=0.05); fig.savefig(FIG / "fig_cases.png", dpi=200); plt.close(fig)
print("ok", acc_model, acc_rules)
