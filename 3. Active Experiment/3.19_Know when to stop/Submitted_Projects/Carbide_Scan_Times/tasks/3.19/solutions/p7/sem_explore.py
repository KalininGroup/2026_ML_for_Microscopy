"""Quick LOSO check: per-view held-out fraction error of an RF pixel classifier (exploration only, train labels only)."""
import sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from reliable_sem.core import Dataset
from sem_features import filter_bank, down

d = Dataset("data/processed")
COMBOS = sys.argv[1].split(",")
VIEWS = sorted({v for c in COMBOS for v in c.split("+")})
rng = np.random.default_rng(0)
F = {}
t = time.time()
for r in d.regions:
    lab = down(d.label(r["roi"]).astype(float)) > 0.5
    for v in VIEWS:
        F[r["roi"], v] = filter_bank(d.image(r["roi"], v))
    F[r["roi"], "y"] = lab
print("features", time.time() - t)
def feat(roi, combo):
    f = np.concatenate([F[roi, v] for v in combo.split("+")], -1)
    det = np.full(f.shape[:2] + (1,), float("Detail" in roi), np.float32)
    return np.concatenate([f, det], -1)

for v in COMBOS:
    errs = []
    for held, train, test in d.folds():
        X, Y = [], []
        for r in train:
            f = feat(r["roi"], v); f = f.reshape(-1, f.shape[-1]); y = F[r["roi"], "y"].ravel()
            idx = rng.choice(len(y), 20000, replace=False)
            X.append(f[idx]); Y.append(y[idx])
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1).fit(np.concatenate(X), np.concatenate(Y))
        for r in test:
            f = feat(r["roi"], v)
            p = clf.predict_proba(f.reshape(-1, f.shape[-1]))[:, 1]
            truth = F[r["roi"], "y"].mean()
            errs.append(100 * abs((p > 0.5).mean() - truth))
            print(v, r["roi"], f"pred={100*(p>0.5).mean():.1f} pmean={100*p.mean():.1f} truth={100*truth:.1f}")
    print(v, "MAE", np.mean(errs))
