"""Official-format outputs (roi_results.csv, summary.json) for the starter 10 kV replay.
Frozen models (fitted on development data of the other two specimens). Actions limited to the
challenge's replay: bse_low, optional bse_high, accept/abstain. Cost proxy as in the starter."""
import json, csv, numpy as np, cv2
from skimage.filters import threshold_otsu
from policy_v2 import models_for
from policy_v import run_unit, index
from final_policy import width
DEV = json.load(open("multi_dev.json")) + json.load(open("multi_starter.json"))
ST = json.load(open("multi_starter.json"))
M = models_for(DEV); IDX = index(ST)
S = "../michack3-reliable-sem/data/processed"
PX = {"Detail": 0.0192308, "Overview": 0.104167}
def norm(a):
    a = a.astype(np.float32); lo, hi = np.percentile(a, [1, 99]); return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
def mask(u, view, key):
    im = norm(np.load(f"{S}/images/{u['src']}__{view}.npy")); p = PX[u["kind"]]
    s = float(key[1:]) if key.startswith("G") else 0.45
    sm = cv2.GaussianBlur(im, (0, 0), s / p); dark = sm < threshold_otsu(sm)
    if key.startswith("ds_"):
        w, R = map(float, key[3:].split("_"))
        d = im - cv2.GaussianBlur(im, (0, 0), max(0.1 / p, 0.7)); e = np.log(cv2.GaussianBlur(d * d, (0, 0), w / p) + 1e-7)
        tex = (dark & (e >= threshold_otsu(e[dark]))).astype(np.uint8); k = max(int(round(R / p)), 1)
        patch = cv2.morphologyEx(tex, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))).astype(bool)
        dark = dark & ~patch
    return dark
def iou(a, b): return float((a & b).sum() / max((a | b).sum(), 1))
rows = []
for u in ST:
    m = M[u["specimen"]]; lab = np.load(f"{S}/labels/{u['src']}.npy").astype(bool)
    dl, dh = u["cost"]["bse_low"] * 1e6 * 1024 * 1024, u["cost"]["bse_high"] * 1e6 * 1024 * 1024
    for pol in ["always_low", "always_high", "kws_dwell_policy"]:
        if pol == "kws_dwell_policy":
            r = run_unit(u, m, IDX, allow_kv=False); up, acc = r["upgraded"], r["accepted"]
        else:
            up, acc = pol == "always_high", True
        key = m["kd"] if up else m["kl"]; view = "bse_high" if up else "bse_low"
        pr = mask(u, view, key)
        rows.append(dict(held_out_specimen=u["specimen"], specimen=u["specimen"], roi=u["src"], policy=pol,
                         prediction_fraction=float(pr.mean()), reference_fraction=float(lab.mean()),
                         error_pp=abs(pr.mean() - lab.mean()) * 100, iou=iou(pr, lab), accepted=acc,
                         cost_proxy=dl + (dh if up else 0), requested="bse_low" + (",bse_high" if up else ""),
                         bracket_width_pp=width(u), dark_class_spread=u["low"]["spread"]))
with open("official/roi_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
specs = sorted({r["specimen"] for r in rows}); summ = {}
for pol in ["always_low", "always_high", "kws_dwell_policy"]:
    pr = [r for r in rows if r["policy"] == pol]; per = []
    for s in specs:
        g = [r for r in pr if r["specimen"] == s]; a = [r for r in g if r["accepted"]]
        per.append(dict(specimen=s, n_rois=len(g), coverage=len(a)/len(g), mae_pp=float(np.mean([r["error_pp"] for r in g])),
                        accepted_mae_pp=float(np.mean([r["error_pp"] for r in a])) if a else None,
                        iou=float(np.mean([r["iou"] for r in g])), wrong_stop_fraction_of_all=sum(r["error_pp"] > 5 for r in a)/len(g),
                        wrong_stop_fraction_of_accepted=(sum(r["error_pp"] > 5 for r in a)/len(a)) if a else None,
                        cost_proxy=float(np.mean([r["cost_proxy"] for r in g]))))
    mean = lambda k: float(np.mean([p[k] for p in per if p[k] is not None]))
    summ[pol] = dict(n_rois=len(pr), per_specimen=per, coverage=mean("coverage"), mae_pp=mean("mae_pp"), accepted_mae_pp=mean("accepted_mae_pp"),
                     iou=mean("iou"), wrong_stop_fraction_of_all=mean("wrong_stop_fraction_of_all"),
                     wrong_stop_fraction_of_accepted=mean("wrong_stop_fraction_of_accepted"), cost_proxy=mean("cost_proxy"))
json.dump(dict(synthetic_demo=False, method="kws: physical-scale blurred Otsu (low) / dark-and-smooth (high); models fitted on other specimens across 3 development instruments",
               tolerance_pp=5.0, cost_units="dwell_microseconds_times_registered_crop_pixels; not actual time or dose",
               starter_reference={"training_mean": 14.26, "always_low_otsu": 15.67, "quality_gate_otsu": 15.09, "random_upgrade_otsu": 14.43},
               policies=summ), open("official/summary.json", "w"), indent=1)
for k, v in summ.items():
    print(f"{k:18s} MAE {v['mae_pp']:5.2f} | accepted MAE {v['accepted_mae_pp']:5.2f} | cov {v['coverage']*100:3.0f}% | IoU {v['iou']:.3f} | cost {v['cost_proxy']/1e6:5.2f} M")
