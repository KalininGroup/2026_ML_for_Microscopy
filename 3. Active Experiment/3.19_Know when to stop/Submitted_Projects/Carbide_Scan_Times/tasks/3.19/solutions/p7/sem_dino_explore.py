"""LOSO check of DINOv2 patch features + logistic regression, per view combo (exploration)."""
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from reliable_sem.core import Dataset
d = Dataset("data/processed")
G = 73
def lab(roi):
    l = d.label(roi).astype(float)
    return l.reshape(G, 1024 // G if False else 1, -1, 1).mean() if False else np.array(
        [[l[int(i*1024/G):int((i+1)*1024/G), int(j*1024/G):int((j+1)*1024/G)].mean() for j in range(G)] for i in range(G)])
L = {r["roi"]: lab(r["roi"]) for r in d.regions}
def feat(roi, combo):
    return np.concatenate([np.load(f"results/p7_cache/dino/{roi}__{v}.npy").astype(np.float32) for v in combo.split("+")], -1)
for combo in sys.argv[1].split(","):
    errs = []
    for held, train, test in d.folds():
        X = np.concatenate([feat(r["roi"], combo).reshape(G*G, -1) for r in train]); Y = np.concatenate([L[r["roi"]].ravel() > 0.5 for r in train])
        clf = LogisticRegression(C=0.1, max_iter=2000).fit(X, Y)
        for r in test:
            p = clf.predict_proba(feat(r["roi"], combo).reshape(G*G, -1))[:, 1]
            e = 100 * ((p > 0.5).mean() - d.label(r["roi"]).mean()); errs.append(abs(e))
            print(combo, r["roi"], f"{e:+.1f}")
    print(combo, "MAE", round(float(np.mean(errs)), 2))
