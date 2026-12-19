"""Train on dev, score unseen once (SIMULATED). usage: evaluate_active.py <dev files...> -- <unseen files...>"""
import sys, os, json, warnings, hashlib
warnings.filterwarnings("ignore")
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, "..", "..", "src"))
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
ANS = {"none": "none", "low": "lag", "fast": "lag", "high": "high", "drift": "drift", "blunt": "tipround"}
ACCEPT = {"none": {"none", "tipround"}, "low": {"lag"}, "fast": {"lag"}, "high": {"high"}, "drift": {"drift"}, "blunt": {"tipround"}}
ACTION = {"none": "none", "lag": "speed_x0.5", "high": "gain_x0.5", "drift": "wait", "tipround": "new_tip"}
def load(files): rows = []; [rows.extend(json.load(open(f))) for f in files]; return rows
def X_of(rows, kind):
    if kind == "active": cols = sorted(rows[0]["vec"].keys()); return np.array([[r["vec"][c] for c in cols] for r in rows], float), cols
    if kind == "passive": cols = sorted(k for k in rows[0]["vec"] if k.startswith("a_")); return np.array([[r["vec"][c] for c in cols] for r in rows], float), cols
    cols = ["a_log_gain", "a_log_v"]; return np.array([[r["vec"][c] for c in cols] for r in rows], float), cols
def boot(x, n=10000, seed=0): r = np.random.default_rng(seed); x = np.asarray(x); idx = r.integers(0, len(x), (n, len(x))); m = x[idx].mean(1); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def main(dev_files, te_files):
    dev, te = load(dev_files), load(te_files); yd = np.array([ANS[r["cause"]] for r in dev]); out = dict(n_dev=len(dev), n_test=len(te)); ct = np.array([r["cause"] for r in te])
    preds = {}
    for kind in ("active", "passive", "settings"):
        Xd, cols = X_of(dev, kind); Xt, _ = X_of(te, kind); m = GradientBoostingClassifier(n_estimators=150, max_depth=2, random_state=0).fit(Xd, yd); preds[kind] = m.predict(Xt)
        cv = cross_val_predict(GradientBoostingClassifier(n_estimators=150, max_depth=2, random_state=0), Xd, yd, cv=StratifiedKFold(5, shuffle=True, random_state=0)); out["dev_cv5_acc_"+kind] = float(np.mean(cv == yd))
    acc = {k: float(np.mean([p in ACCEPT[c] for p, c in zip(preds[k], ct)])) for k in preds}; out["acceptable_rate"] = acc
    pa = preds["active"]; out["confusion_active"] = {c: {a: int(np.sum((ct == c) & (pa == a))) for a in ("none", "lag", "high", "drift", "tipround")} for c in ["none", "low", "fast", "high", "drift", "blunt"]}
    out["none_not_blamed"] = float(np.mean([p in ("none", "tipround") for p in pa[ct == "none"]])); out["none_exact"] = float(np.mean(pa[ct == "none"] == "none"))
    out["recall_high"] = float(np.mean(pa[ct == "high"] == "high")); out["recall_drift"] = float(np.mean(pa[ct == "drift"] == "drift")); out["tipround_share"] = float(np.mean(pa == "tipround"))
    out["by_family_acceptable"] = {f: float(np.mean([p in ACCEPT[c] for p, c, r in zip(pa, ct, te) if r["family"] == f])) for f in sorted(set(r["family"] for r in te))}
    out["probe_over_2x_ref"] = float(np.mean([r["probe"]["fpk_rel"] > 2*r["ref"]["fpk_rel"] for r in te]))
    def arm(acts): return np.array([r["outcomes"][a]["err_h"] for r, a in zip(te, acts)]), np.array([r["outcomes"][a]["fpk_rel"] > 2*r["ref"]["fpk_rel"] for r, a in zip(te, acts)])
    ours, vo = arm([ACTION[p] for p in pa]); sl, vs = arm(["speed_x0.5"]*len(te)); hd, vh = arm(["hand"]*len(te)); dn, vd = arm(["none"]*len(te)); orc = []
    for r in te:
        okm = [a for a in r["outcomes"] if r["outcomes"][a]["fpk_rel"] <= 2*r["ref"]["fpk_rel"]] or list(r["outcomes"]); orc.append(min(okm, key=lambda a: r["outcomes"][a]["err_h"]))
    orcv, _ = arm(orc); out["height"] = dict(median_err=dict(ours=float(np.median(ours)), slower=float(np.median(sl)), hand=float(np.median(hd)), nothing=float(np.median(dn)), oracle=float(np.median(orcv))),
        mean_err=dict(ours=float(ours.mean()), slower=float(sl.mean()), hand=float(hd.mean()), nothing=float(dn.mean()), oracle=float(orcv.mean())),
        force_viol=dict(ours=float(vo.mean()), slower=float(vs.mean()), hand=float(vh.mean()), nothing=float(vd.mean())))
    for nm, b in (("slower", sl), ("hand", hd), ("nothing", dn)): lr = np.log(ours/b); out["height"]["ln_ratio_vs_"+nm] = dict(mean=float(lr.mean()), ci95=boot(lr), ratio=float(np.exp(lr.mean())))
    out["pass"] = dict(A1=acc["active"] >= 0.85, A2=out["none_not_blamed"] >= 0.90, A3=bool(out["recall_high"] >= 0.70 and out["recall_drift"] >= 0.70 and out["none_exact"] >= 0.40 and out["tipround_share"] <= 0.35),
                       A4=out["probe_over_2x_ref"] <= 0.05, A5=bool(out["height"]["ln_ratio_vs_slower"]["ci95"][1] < 0 and out["height"]["ln_ratio_vs_hand"]["ci95"][1] < 0), A6=bool(acc["active"]-acc["passive"] >= 0.05))
    out["pass"]["ALL"] = bool(all(out["pass"].values())); out["code_sha256"] = {f: hashlib.sha256(open(os.path.join(H, f), "rb").read()).hexdigest() for f in ("gen.py", "evaluate_active.py")}
    json.dump(out, open(os.path.join(H, "..", "out", "active_eval.json"), "w"), indent=1); print(json.dumps(out, indent=1))
if __name__ == "__main__":
    a = sys.argv[1:]; i = a.index("--"); main(a[:i], a[i+1:])
