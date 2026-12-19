"""Tune on DEV only: classifier choice (leave-family-out and leave-high-noise-out CV), action per class, idealised hand-rule rho. Writes results/tuned.json."""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, devlib, diag, cases
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
D = "dev_v3"; SEEDS = [3000, 3020]
rows = devlib.load(D, SEEDS)
t2 = []
for s in SEEDS: t2 += json.load(open(os.path.join(devlib.R, D, "table2_%d.json" % s)))
for r, q in zip(rows, t2): assert r["seed"] == q["seed"] and r["cause"] == q["cause"]; r["outcomes"].update(q["outcomes"])
y = devlib.labels(rows); X = devlib.matrix(rows, diag.FEATURE_ORDER); Xs = devlib.matrix(rows, diag.SETTINGS_ONLY)
fam = np.array([r["family"] for r in rows])
MODELS = {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
          "RF": lambda: RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=1),
          "GB": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, random_state=0)}
# noise level proxy for leave-noise-out: use the case table's draw (re-draw only the noise parameter from the generator: deterministic)
noise = np.array([cases.draw_case(r["seed"], "dev", r["cause"])["noise_d"] for r in rows])
hi = noise > np.quantile(noise, 0.67)
rep = {}
for fs, cols in diag.FEATURE_SETS.items():
  X = devlib.matrix(rows, cols)
  for name, mk in MODELS.items():
    cv = cross_val_predict(mk(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)); a1 = float(np.mean(cv == y))
    m = mk().fit(X[fam == "particles"], y[fam == "particles"]); a2 = float(np.mean(m.predict(X[fam == "film"]) == y[fam == "film"]))
    m = mk().fit(X[fam == "film"], y[fam == "film"]); a3 = float(np.mean(m.predict(X[fam == "particles"]) == y[fam == "particles"]))
    m = mk().fit(X[~hi], y[~hi]); a4 = float(np.mean(m.predict(X[hi]) == y[hi]))
    rep[fs + "/" + name] = dict(cv5=a1, particles_to_film=a2, film_to_particles=a3, lownoise_to_highnoise=a4)
    print(fs, name, rep[fs + "/" + name], flush=True)
sset = {name: float(np.mean(cross_val_predict(mk(), Xs, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)) == y)) for name, mk in MODELS.items()}
print("settings-only cv5", sset)
best = max(rep, key=lambda k: np.mean([rep[k][q] for q in ("particles_to_film", "film_to_particles", "lownoise_to_highnoise")]))
best_fs, best_model = best.split("/")
print("chosen:", best)
# ---- action per class (true-class dev cases)
def ceil_ok(r, act): return r["outcomes"][act]["fpk_rel"] <= 2.0*r["ref"]["fpk_rel"]
def stat(rs, act):
    e = np.array([r["outcomes"][act]["err_h"] for r in rs]); e0 = np.array([r["outcomes"]["none"]["err_h"] for r in rs])
    viol = np.mean([not ceil_ok(r, act) for r in rs]); return float(np.mean(np.log(e/e0))), float(viol), float(np.median(e))
CAND = {"none": ["none"], "low": ["gain_x3", "gain_x10", "gain_x30"], "high": ["gain_x0.5", "gain_x0.25"],
        "fast": ["speed_x0.5", "speed_x0.25"], "drift": ["wait"], "blunt": ["new_tip"]}
chosen = {}
for cl, cands in CAND.items():
    rs = [r for r in rows if r["cause"] == cl]
    st = {a: stat(rs, a) for a in cands}
    ok = [a for a in cands if st[a][1] <= 0.05] or cands
    bestv = min(st[a][0] for a in ok)
    near = [a for a in ok if st[a][0] <= bestv + 0.05]          # tie rule: smallest change among actions within 0.05 of the best mean log ratio
    pick = near[0]                                               # candidate lists are ordered from smallest to largest change
    chosen[cl] = pick
    print(cl, {a: tuple(round(v, 2) for v in st[a]) for a in cands}, "->", pick)
# ---- idealised hand rule
RH = ["rho_0.15", "rho_0.25", "rho_0.35", "rho_0.50", "rho_0.65", "rho_0.80"]
hs = {a: stat(rows, a) for a in RH}
for a in RH: print("hand", a, [round(v, 3) for v in hs[a]])
okh = [a for a in RH if hs[a][1] <= 0.05]
hand = min(okh or RH, key=lambda a: hs[a][0])
print("hand rule choice:", hand)
# reference stats of do-nothing and always-slower on dev
for a in ["none", "speed_x0.5"]: print(a, [round(v, 3) for v in stat(rows, a)])
json.dump(dict(classifier=best_model, feature_set=best_fs, settings_only_cv5=sset, classifier_report=rep, actions=chosen, hand_rule=hand, dev_dir=D, dev_seeds=SEEDS), open(os.path.join(devlib.R, "tuned.json"), "w"), indent=1)
