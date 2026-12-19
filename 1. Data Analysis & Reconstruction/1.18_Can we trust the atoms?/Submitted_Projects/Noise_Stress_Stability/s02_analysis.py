import json
import os
import numpy as np
from scipy.stats import rankdata

# --- settings ---
SPLITS = ["validation", "test", "experimental"]
METHODS = ["raw", "gauss1", "gauss2", "nlm", "tv"]
BINS = np.array([0, 0.25, 0.5, 0.75, 0.875, 1.0001])
OUT = "results/analysis.json"


os.makedirs("results", exist_ok=True)
res = {}
calib_table = None
for sp in SPLITS:
    cols = json.load(open("outputs/%s/columns.json" % sp))
    per = json.load(open("outputs/%s/per_image.json" % sp))
    summ = json.load(open("outputs/%s/summary.json" % sp))
    res[sp] = {}
    for m in METHODS:
        cm = [c for c in cols if c["method"] == m]
        stab = np.concatenate([np.array(c["stability"], float) for c in cm]) if cm else np.zeros(0)
        tp = np.concatenate([np.array(c["is_tp"], bool) for c in cm]) if cm else np.zeros(0, bool)
        sconf = np.concatenate([np.array(c["starter_conf"], float) for c in cm]) if cm else np.zeros(0)
        new = np.concatenate([np.array(c["new_vs_raw"], bool) for c in cm]) if cm else np.zeros(0, bool)
        lost = np.concatenate([np.array(c["lost_raw_is_tp"], bool) for c in cm if c["lost_raw_is_tp"]]) if any(c["lost_raw_is_tp"] for c in cm) else np.zeros(0, bool)
        ev = np.array([e for c in cm for e in c["err_vec"] if e[0] is not None], float).reshape(-1, 2)
        # --- AUROC: does a score rank true columns above false ones? ---
        aucs = {}
        for name, sc in [("stability", stab), ("starter", sconf)]:
            pos = sc[tp]
            neg = sc[~tp]
            if len(pos) and len(neg):
                ranks = rankdata(np.concatenate([pos, neg]))   # ties get their average rank
                aucs[name] = float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
            else:
                aucs[name] = None
        # --- reliability of stability as a probability of being a real column ---
        rel = []
        for b in range(len(BINS) - 1):
            sel = (stab >= BINS[b]) & (stab < BINS[b + 1])
            rel.append(dict(lo=float(BINS[b]), hi=float(min(BINS[b + 1], 1)), n=int(sel.sum()),
                            p_true=float(tp[sel].mean()) if sel.sum() else None))
        # --- image-level selective prediction from the evaluator curves ---
        sel_ours = summ[m]["selective_ours"]
        sel_st = summ[m]["selective_starter"]
        res[sp][m] = dict(
            f1=summ[m]["all"]["f1"], precision=summ[m]["all"]["precision"], recall=summ[m]["all"]["recall"],
            mean_error_px=summ[m]["all"]["mean_error_px"],
            new_columns=int(new.sum()), new_columns_real=float(tp[new].mean()) if new.sum() else None,
            lost_columns=int(len(lost)), lost_columns_real=float(lost.mean()) if len(lost) else None,
            mean_error_vector_px=ev.mean(axis=0).round(4).tolist() if len(ev) else None,
            auroc=aucs, reliability=rel,
            selective_ours=sel_ours, selective_starter=sel_st,
            unstable_false_share=float((~tp[stab < 0.5]).mean()) if (stab < 0.5).sum() else None)
    print("== %s" % sp)
    for m in METHODS:
        r = res[sp][m]
        y_o = [c for c in r["selective_ours"] if c["requested_coverage"] == 0.5]
        y_s = [c for c in r["selective_starter"] if c["requested_coverage"] == 0.5]
        print("%-7s F1 %.4f err %.3f | new %4d (real %s) lost %4d (real %s) | bias %s | AUROC stab %.3f starter %.3f | yield@50%% ours %.3f starter %.3f" % (
            m, r["f1"], r["mean_error_px"] or float("nan"), r["new_columns"],
            "%.2f" % r["new_columns_real"] if r["new_columns_real"] is not None else "-",
            r["lost_columns"], "%.2f" % r["lost_columns_real"] if r["lost_columns_real"] is not None else "-",
            r["mean_error_vector_px"], r["auroc"]["stability"] or float("nan"), r["auroc"]["starter"] or float("nan"),
            y_o[0]["reliable_yield"] if y_o else float("nan"), y_s[0]["reliable_yield"] if y_s else float("nan")))
json.dump(res, open(OUT, "w"), indent=1)
