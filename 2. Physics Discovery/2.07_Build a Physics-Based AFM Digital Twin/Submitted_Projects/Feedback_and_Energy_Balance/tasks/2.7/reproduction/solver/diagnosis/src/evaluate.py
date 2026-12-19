"""Score the frozen rule on a table of cases (SIMULATED). usage: evaluate.py split_dir seeds... ; writes results/<split_dir>_eval.json
Trains the classifier ONLY on the dev tables named in results/tuned.json. Ours picks the action from observables; all outcomes are lookups of pre-simulated menu entries."""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, devlib, diag, cases
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
MODELS = {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
          "RF": lambda: RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=1),
          "GB": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, random_state=0)}
TUNED = json.load(open(os.path.join(devlib.R, "tuned.json")))
def load_full(d, seeds):
    rows = devlib.load(d, seeds); t2 = []
    for s in seeds: t2 += json.load(open(os.path.join(devlib.R, d, "table2_%d.json" % s)))
    for r, q in zip(rows, t2): assert r["seed"] == q["seed"] and r["cause"] == q["cause"]; r["outcomes"].update(q["outcomes"])
    return rows
TIME = {"speed_x0.5": 2.0, "speed_x0.25": 4.0}
def boot_ci(x, n=10000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x); idx = r.integers(0, len(x), (n, len(x))); m = x[idx].mean(1); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def wilson(k, n, z=1.96):
    p = k/n; d = 1+z*z/n; c = p+z*z/(2*n); a = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)); return float((c-a)/d), float((c+a)/d)
def main(split_dir, seeds):
    dev = load_full(TUNED["dev_dir"], TUNED["dev_seeds"]); te = load_full(split_dir, seeds)
    cols = diag.FEATURE_SETS[TUNED['feature_set']]; Xd = devlib.matrix(dev, cols); yd = devlib.labels(dev); Xt = devlib.matrix(te, cols); yt = devlib.labels(te)
    m = MODELS[TUNED["classifier"]]().fit(Xd, yd); pred = m.predict(Xt)
    so = {k: float(np.mean(mk().fit(devlib.matrix(dev, diag.SETTINGS_ONLY), yd).predict(devlib.matrix(te, diag.SETTINGS_ONLY)) == yt)) for k, mk in MODELS.items()}
    pset = MODELS[TUNED["classifier"]]().fit(devlib.matrix(dev, diag.SETTINGS_ONLY), yd).predict(devlib.matrix(te, diag.SETTINGS_ONLY))
    arrays_cols = [c for c in cols if c not in diag.SETTINGS_ONLY]
    ma = MODELS[TUNED["classifier"]]().fit(devlib.matrix(dev, arrays_cols), yd); parr = ma.predict(devlib.matrix(te, arrays_cols))
    out = dict(n=len(te), classifier=TUNED["classifier"], feature_set=TUNED["feature_set"])
    acc = float(np.mean(pred == yt)); out["diag_acc"] = acc; out["diag_acc_wilson95"] = wilson(int(np.sum(pred == yt)), len(te))
    out["settings_only_acc"] = float(np.mean(pset == yt)); out["settings_only_by_model"] = so; out["settings_only_best_of_3"] = max(so.values()); out["arrays_only_acc"] = float(np.mean(parr == yt))
    out["per_class_recall"] = {c: float(np.mean(pred[yt == c] == c)) for c in cases.CAUSES}
    out["confusion"] = {c: {p: int(np.sum((yt == c) & (pred == p))) for p in cases.CAUSES} for c in cases.CAUSES}
    out["none_left_alone"] = float(np.mean(pred[yt == "none"] == "none")); out["none_left_alone_wilson95"] = wilson(int(np.sum(pred[yt == "none"] == "none")), int(np.sum(yt == "none")))
    act = [TUNED["actions"][p] for p in pred]
    arms = {"ours": act, "slower(a)": ["speed_x0.5"]*len(te), "hand_ideal(b)": [TUNED["hand_rule"]]*len(te), "do_nothing": ["none"]*len(te)}
    # oracle: best menu entry under ceiling
    menu = [k for k in te[0]["outcomes"].keys()]
    orc = []
    for r in te:
        okm = [a for a in menu if r["outcomes"][a]["fpk_rel"] <= 2.0*r["ref"]["fpk_rel"]] or menu
        orc.append(min(okm, key=lambda a: r["outcomes"][a]["err_h"]))
    arms["oracle"] = orc
    res = {}
    for name, acts in arms.items():
        e = np.array([r["outcomes"][a]["err_h"] for r, a in zip(te, acts)]); fp = np.array([r["outcomes"][a]["fpk_rel"] for r, a in zip(te, acts)])
        ceil = np.array([2.0*r["ref"]["fpk_rel"] for r in te]); tm = np.array([TIME.get(a, 1.0) for a in acts])
        res[name] = dict(median_err_nm=float(np.median(e)), mean_err_nm=float(np.mean(e)), violation_rate=float(np.mean(fp > ceil)), median_fpk_rel=float(np.median(fp)),
                         mean_time_ratio=float(np.mean(tm)), err=e.tolist())
        res[name]["per_cause_median_err"] = {c: float(np.median(e[yt == c])) for c in cases.CAUSES}
        res[name]["per_cause_violation"] = {c: float(np.mean((fp > ceil)[yt == c])) for c in cases.CAUSES}
    for b in ("slower(a)", "hand_ideal(b)", "do_nothing"):
        lr = np.log(np.array(res["ours"]["err"])/np.array(res[b]["err"]))
        res["ours"]["ln_ratio_vs_" + b] = dict(mean=float(lr.mean()), ci95=boot_ci(lr), frac_cases_ours_better=float(np.mean(lr < 0)))
        out.setdefault("per_cause_ln_ratio_vs_" + b, {c: float(np.mean(lr[yt == c])) for c in cases.CAUSES})
    out["arms"] = res; out["actions"] = TUNED["actions"]; out["hand_rule"] = TUNED["hand_rule"]
    out["pass"] = dict(
        P1=acc >= 0.80,
        P2=all(res["ours"]["ln_ratio_vs_" + b]["ci95"][1] < 0 for b in ("slower(a)", "hand_ideal(b)")),
        P3=res["ours"]["violation_rate"] <= 0.05,
        P4=out["none_left_alone"] >= 0.90,
        P5=out["settings_only_best_of_3"] <= 0.70,
        P6=res["ours"]["mean_time_ratio"] <= res["slower(a)"]["mean_time_ratio"])
    out["pass"]["ALL"] = all(out["pass"].values())
    json.dump(out, open(os.path.join(devlib.R, "%s_eval.json" % split_dir), "w"), indent=1)
    s = {k: v for k, v in out.items() if k not in ("arms",)}
    print(json.dumps(s, indent=1)); 
    for n, v in res.items(): print(n, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k in ("median_err_nm", "mean_err_nm", "violation_rate", "median_fpk_rel", "mean_time_ratio")})
if __name__ == "__main__": main(sys.argv[1], [int(s) for s in sys.argv[2:]])
