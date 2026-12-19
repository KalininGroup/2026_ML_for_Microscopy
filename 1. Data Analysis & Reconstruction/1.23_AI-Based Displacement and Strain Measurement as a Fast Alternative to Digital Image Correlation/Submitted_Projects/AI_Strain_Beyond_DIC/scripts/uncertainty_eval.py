"""Validate per-pixel confidence on synthetic data (needs results/cache from benchmark_synth.py).

Even-indexed pairs: calibration (fit logistic model).  Odd-indexed: evaluation.
"""
import glob, json, pickle, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aidic.uncertainty import TAU, Calibrator, features, sparsification  # noqa: E402
from aidic.plotstyle import setup, C, SEQ, CONF  # noqa: E402

setup()
files = sorted(glob.glob(str(ROOT / "results/cache/synth_[0-9]*.npz")))
B = 8
F, E, D, K, RAFT_FB, RAFT_E, DIC = [], [], [], [], [], [], []
for f in files:
    z = np.load(f)
    ref, de = z["ref"].astype(np.float32) / 255, z["deff"].astype(np.float32) / 255
    ft = features(ref, de, z["ens"], z["ens_sa"], z["ens_se"], z["ens_bwd"])
    err = np.sqrt(((z["ens"] - z["gt"]) ** 2).sum(0))
    sl = (slice(B, -B), slice(B, -B))
    F.append({k: v[sl] for k, v in ft.items()})
    E.append(err[sl])
    D.append(z["disc"][sl] | ~z["valid"][sl])
    K.append(str(z["kind"]))
    # RAFT with its own fb check as the 'pretrained' baseline uncertainty
    fr = features(ref, de, z["raft"], bwd=z["raft_bwd"])
    RAFT_FB.append(fr["fb_inconsistency"][sl])
    RAFT_E.append(np.sqrt(((z["raft"] - z["gt"]) ** 2).sum(0))[sl])
    # DIC: 1 - ZNCC at grid points
    xs, ys = z["xs"], z["ys"]
    de_ = np.sqrt((z["dic_u"] - z["gt"][0][ys, xs]) ** 2 + (z["dic_v"] - z["gt"][1][ys, xs]) ** 2)
    DIC.append((de_.ravel(), 1 - z["dic_z"].ravel()))

names = list(F[0].keys())
cal_idx = [i for i in range(len(F)) if i % 2 == 0]
ev_idx = [i for i in range(len(F)) if i % 2 == 1]
cal = Calibrator(names).fit([F[i] for i in cal_idx], [E[i] for i in cal_idx])
(ROOT / "models").mkdir(exist_ok=True)
pickle.dump(cal, open(ROOT / "models/calibrator.pkl", "wb"))
# fast calibrator for the live pipeline: no backward pass needed
fast_names = [n for n in names if n != "fb_inconsistency"]
cal_fast = Calibrator(fast_names).fit([F[i] for i in cal_idx], [E[i] for i in cal_idx])
pickle.dump(cal_fast, open(ROOT / "models/calibrator_fast.pkl", "wb"))

# single-feature calibrators for ablation
singles = {n: Calibrator([n]).fit([F[i] for i in cal_idx], [E[i] for i in cal_idx]) for n in names}

def pooled(idx, fn):
    return np.concatenate([fn(i).ravel() for i in idx])

err_ev = pooled(ev_idx, lambda i: E[i])
conf_ev = pooled(ev_idx, lambda i: cal.predict(F[i]))
y = err_ev < TAU
res = {"tau_px": TAU, "n_eval_pixels": int(len(err_ev)), "frac_good": float(y.mean()),
       "auroc_combined": float(roc_auc_score(y, conf_ev))}
for n, c in singles.items():
    res[f"auroc_{n}"] = float(roc_auc_score(y, pooled(ev_idx, lambda i: c.predict(F[i]))))
# AUSE averaged over evaluation images
def ause_for(get_unc, errs=E, idx=ev_idx):
    a = []
    for i in idx:
        _, _, _, s = sparsification(errs[i].ravel(), get_unc(i).ravel())
        a.append(s)
    return float(np.mean(a))
res["auroc_fast_no_backward"] = float(roc_auc_score(y, pooled(ev_idx, lambda i: cal_fast.predict(F[i]))))
res["ause_combined"] = ause_for(lambda i: 1 - cal.predict(F[i]))
for n in names:
    res[f"ause_{n}"] = ause_for(lambda i, n=n: F[i][n])
res["ause_raft_fb"] = ause_for(lambda i: RAFT_FB[i], RAFT_E)
dic_a = []
for i in ev_idx:
    e, u = DIC[i]
    m = np.isfinite(e) & np.isfinite(u)
    if m.sum() > 50:
        dic_a.append(sparsification(e[m], u[m])[3])
res["ause_dic_zncc"] = float(np.mean(dic_a))
# crack / no-correspondence detection
crack_ev = [i for i in ev_idx if K[i] == "crack"]
dd = pooled(crack_ev, lambda i: D[i])
cc = pooled(crack_ev, lambda i: cal.predict(F[i]))
res["crack_auroc_1-conf"] = float(roc_auc_score(dd, 1 - cc))
res["crack_auroc_photometric"] = float(roc_auc_score(dd, pooled(crack_ev, lambda i: F[i]["photometric"])))
# reliability
bins = np.linspace(0, 1, 11)
rel = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf_ev >= lo) & (conf_ev < hi)
    rel.append((float((lo + hi) / 2), float(y[m].mean()) if m.sum() > 100 else np.nan, int(m.sum())))
res["reliability"] = rel
res["ece"] = float(np.nansum([abs(c - f) * n for c, f, n in rel if np.isfinite(f)]) / sum(n for _, f, n in rel if np.isfinite(f)))
print(json.dumps(res, indent=1))
json.dump(res, open(ROOT / "results/tables/uncertainty_metrics.json", "w"), indent=1)

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
i0 = ev_idx
curves = {"combined confidence": lambda i: 1 - cal.predict(F[i])}
curves.update({n.replace("_", " "): (lambda i, n=n: F[i][n]) for n in ["sigma_aleatoric", "sigma_ensemble", "fb_inconsistency", "photometric"]})
cols = [C[0], C[1], C[2], C[3], C[4]]
for (lab, fn), col in zip(curves.items(), cols):
    cu = np.mean([sparsification(E[i].ravel(), fn(i).ravel())[1] for i in i0], 0)
    ax[0].plot(np.linspace(0, 0.95, 20), cu, color=col, label=lab)
orc = np.mean([sparsification(E[i].ravel(), E[i].ravel())[2] for i in i0], 0)
ax[0].plot(np.linspace(0, 0.95, 20), orc, "k--", label="oracle")
ax[0].set_xlabel("fraction of pixels removed (most uncertain first)")
ax[0].set_ylabel("mean error of remaining (normalised)")
ax[0].set_title("Sparsification (synthetic, held-out)")
ax[0].legend(fontsize=7, frameon=False)
cx = [r[0] for r in rel]; fy = [r[1] for r in rel]
ax[1].plot([0, 1], [0, 1], "k--", lw=1)
ax[1].plot(cx, fy, "o-", color=C[0])
ax[1].set_xlabel("predicted confidence  P(error < 0.1 px)")
ax[1].set_ylabel("observed fraction with error < 0.1 px")
ax[1].set_title(f"Reliability (ECE = {res['ece']:.3f})")
fig.tight_layout()
fig.savefig(ROOT / "results/figures/uncertainty_validation.png", dpi=160)

# example crack case
ci = [i for i in ev_idx if K[i] == "crack"][:2] + [i for i in ev_idx if K[i] == "band"][:1]
fig, ax = plt.subplots(len(ci), 4, figsize=(11, 2.8 * len(ci)))
for r, i in enumerate(ci):
    z = np.load(files[i])
    sl = (slice(B, -B), slice(B, -B))
    ax[r, 0].imshow(z["deff"][sl], cmap="gray"); ax[r, 0].set_title(f"deformed ({K[i]})")
    im = ax[r, 1].imshow(np.sqrt((z["gt"] ** 2).sum(0))[sl], cmap=SEQ); ax[r, 1].set_title("|u| true (px)"); plt.colorbar(im, ax=ax[r, 1], fraction=0.046)
    im = ax[r, 2].imshow(E[i], cmap=SEQ, vmin=0, vmax=0.3); ax[r, 2].set_title("|error| RefineNet (px)"); plt.colorbar(im, ax=ax[r, 2], fraction=0.046)
    im = ax[r, 3].imshow(cal.predict(F[i]), cmap=CONF, vmin=0, vmax=1); ax[r, 3].set_title("confidence"); plt.colorbar(im, ax=ax[r, 3], fraction=0.046)
    for a_ in ax[r]: a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout()
fig.savefig(ROOT / "results/figures/uncertainty_examples.png", dpi=150)
print("figures saved")
