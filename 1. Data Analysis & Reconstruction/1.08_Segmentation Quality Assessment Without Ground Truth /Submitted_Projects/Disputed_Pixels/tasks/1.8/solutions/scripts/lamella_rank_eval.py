"""1.8 lamella: score candidates from lamella_features.csv and evaluate against key.csv.
Honest protocol: leave-one-batch-out (7 batches). Anything learned (feature choice, direction, model weights)
is fitted on the other 6 batches only and applied to the held-out batch. Label-free methods use no key at all.
Metrics: top1 = proofread picked; spearman = per-image rank corr. of score vs true pixel accuracy to proofread.
Usage: python -I lamella_rank_eval.py <dir with data.csv key.csv> [--seed N] [--dump picks.csv]"""
import sys, time, json, argparse, numpy as np, pandas as pd, tifffile
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dump", default=None)
ap.add_argument("--extra", default=None, help="extra per-candidate feature csv (image_id,slot,...) to merge")
a = ap.parse_args()
R = a.dir.rstrip("/") + "/"
t0 = time.time()
F = pd.read_csv(R + "../lamella_features.csv")
if a.extra:
    F = F.merge(pd.read_csv(a.extra), on=["image_id", "slot"])

# ---- truth (key.csv used here only for labels of the evaluation / training folds) ----
tpath = R + "../lamella_truth.csv"
try:
    T = pd.read_csv(tpath)
except FileNotFoundError:
    d = pd.read_csv(R + "data.csv").set_index("image_id"); k = pd.read_csv(R + "key.csv").set_index("image_id")
    rows = []
    for i in d.index:
        L = {s: tifffile.imread(R + d.loc[i, "label_" + s]) for s in "ABCD"}
        pr = [s for s in "ABCD" if k.loc[i, s] == "proofread"][0]
        for s in "ABCD":
            rows.append({"image_id": i, "slot": s, "who": k.loc[i, s], "true_acc": float((L[s] == L[pr]).mean())})
    T = pd.DataFrame(rows); T.to_csv(tpath, index=False)
F = F.merge(T, on=["image_id", "slot"])
F["y"] = (F.who == "proofread").astype(int)
feats = [c for c in F.columns if c not in ("image_id", "slot", "batch", "who", "true_acc", "y")]
# within-image centring: candidates are compared to each other, not across images
C = F[feats] - F.groupby("image_id")[feats].transform("mean")
Rk = F.groupby("image_id")[feats].rank()
X = pd.concat([C.add_suffix("_c"), Rk.add_suffix("_r")], axis=1).fillna(0)
batches = sorted(F.batch.unique())


SHUF = np.random.default_rng(1234 + a.seed)


def evaluate(score, name):
    """Slots are shuffled inside every image before argmax, so ties never favour slot A
    (proofread sits in slot A for 59/169 images)."""
    G = F.assign(s=score)
    top1, rho = [], []
    for _, g in G.groupby("image_id"):
        g = g.iloc[SHUF.permutation(len(g))]
        top1.append(g.y.values[np.argmax(g.s.values)] == 1)
        rho.append(spearmanr(g.s, g.true_acc)[0])
    acc = float(np.mean(top1)); se = (acc * (1 - acc) / len(top1)) ** 0.5
    per_b = {b: float(np.mean([t for t, (_, g) in zip(top1, G.groupby("image_id")) if g.batch.iloc[0] == b])) for b in batches}
    res = {"method": name, "top1": round(acc, 4), "ci95": round(1.96 * se, 3), "spearman": round(float(np.nanmean(rho)), 4),
           "min_batch_top1": round(min(per_b.values()), 3)}
    print(json.dumps(res)); return res


results = []
# 1. label-free single features with a direction fixed a priori (no key)
PRIOR = {"class_var": -1, "ncomp": -1, "n_small_comp": -1, "unique_dissent_frac": -1, "rough5": -1, "rough15": -1,
         "mode5_changed": -1, "band_fisher": +1, "edge_dist_mean": -1, "agree_mean": +1, "n_holes": -1}
for f, sgn in PRIOR.items():
    results.append(evaluate(sgn * F[f].values, f"lf_{f}"))
# 2. label-free rank fusion of the a-priori set (no key, no tuning)
fuse = sum(sgn * F.groupby("image_id")[f].rank().values for f, sgn in PRIOR.items())
results.append(evaluate(fuse, "lf_rankfusion_all"))
fuse2 = sum(sgn * F.groupby("image_id")[f].rank().values for f, sgn in
            {"class_var": -1, "ncomp": -1, "unique_dissent_frac": -1, "rough5": -1}.items())
results.append(evaluate(fuse2, "lf_rankfusion_4"))

# 3. LOBO-selected single feature (+direction) - generalises the baseline's half-split selection
sel = np.zeros(len(F))
for b in batches:
    tr, te = F.batch != b, F.batch == b
    best, bs = None, -1
    for f in feats:
        for sgn in (1, -1):
            v = (F[tr].assign(s=sgn * F[f][tr]).sort_values("s").groupby("image_id").tail(1).y.mean())
            if v > bs: best, bs = (f, sgn), v
    sel[te.values] = best[1] * F[best[0]][te].values
results.append(evaluate(sel, "lobo_best_single_feature"))

# 4. learned rankers, LOBO
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb


def lobo(make, cols, name, target="y"):
    s = np.zeros(len(F))
    for b in batches:
        tr, te = (F.batch != b).values, (F.batch == b).values
        m = make()
        if target == "y":
            m.fit(X.loc[tr, cols], F.y[tr]); s[te] = m.predict_proba(X.loc[te, cols])[:, 1]
        else:  # regression on true accuracy (QANet-style quality regressor)
            m.fit(X.loc[tr, cols], F.true_acc[tr] + F.y[tr] * 0.01); s[te] = m.predict(X.loc[te, cols])
    return evaluate(s, name), s


allc = list(X.columns)
res, s_lr = lobo(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)), allc, "lobo_logreg")
results.append(res)
res, s_gb = lobo(lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=a.seed, verbose=-1),
                 allc, "lobo_lgbm_cls")
results.append(res)
res, s_gr = lobo(lambda: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                                            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=a.seed, verbose=-1),
                 allc, "lobo_lgbm_quality_regressor", target="q")
results.append(res)
rk = lambda v: F.assign(v=v).groupby("image_id").v.rank().values
results.append(evaluate(rk(s_lr) + rk(s_gb) + rk(s_gr), "lobo_ensemble_lr_gb_gr"))
if a.dump:
    F.assign(score_lr=s_lr, score_gb=s_gb, score_gr=s_gr)[["image_id", "slot", "batch", "score_lr", "score_gb", "score_gr"]].to_csv(a.dump, index=False)
print(f"wall_s {time.time() - t0:.1f}")
