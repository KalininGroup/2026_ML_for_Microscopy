import csv
import subprocess
import numpy as np

# --- settings ---
MINE_SYN = "results/ctf_synthetic.csv"
REF_SYN = "results/reference_synthetic.csv"
TRUTH_SYN = "synthetic/TRUTH.csv"
MINE_CHAL = "results/ctf_challenge.csv"
REF_CHAL = "results/reference_challenge.csv"
OUT_SYN_CV = "results/ctf_synthetic_calibrated_cv.csv"
OUT_CHAL = "results/ctf_challenge_calibrated.csv"
SCORER = "/home/claude/next/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/score_analysis.py"
AGREE_NM = 6.0         # nm, the reference is used where it agrees with my fit this well
N_FOLDS = 4
SEED = 3

# --- load ---
mine = {r["case"]: r for r in csv.DictReader(open(MINE_SYN))}
ref = {r["case"]: r for r in csv.DictReader(open(REF_SYN))}
tru = {r["case"]: r for r in csv.DictReader(open(TRUTH_SYN))}
cases = sorted(c for c in mine if c in tru)
cm = {r["case"]: r for r in csv.DictReader(open(MINE_CHAL))}
cr = {r["case"]: r for r in csv.DictReader(open(REF_CHAL))}

# --- features: my fit, with the reference used where both agree ---
tables = [(mine, ref, cases), (cm, cr, sorted(cm))]
feats = []
for m, rf, cs in tables:
    F = []
    for c in cs:
        df = float(m[c]["defocus_nm"])
        a1 = float(m[c]["astigmatism_nm"])
        ang = float(m[c]["astigmatism_deg"])
        dfr = float(rf[c]["defocus_nm"]) if c in rf and rf[c]["defocus_nm"] else np.nan
        a1r = float(rf[c]["astigmatism_nm"]) if c in rf and rf[c]["astigmatism_nm"] else np.nan
        angr = float(rf[c]["astigmatism_deg"]) if c in rf and rf[c]["astigmatism_deg"] else np.nan
        agree = abs(dfr - df) < AGREE_NM     # on A1-only disagreements the reference was right
        # the reference is more precise; my fit is the fallback where they disagree
        if agree:
            F.append([dfr, a1r, angr, 1.0])
        else:
            F.append([df, a1, ang, 0.0])
    feats.append(np.array(F))
X, XC = feats
y_df = np.array([float(tru[c]["defocus_nm"]) for c in cases])
y_a1 = np.array([float(tru[c]["astigmatism_nm"]) for c in cases])

# --- per-source bias offsets (median error), learned on training folds ---
rng = np.random.default_rng(SEED)
fold = rng.permutation(len(cases)) % N_FOLDS
pred = np.zeros((len(cases), 2))
for k in range(N_FOLDS + 1):
    tr = fold != k if k < N_FOLDS else np.ones(len(cases), bool)
    off = np.zeros((2, 2))                              # [source, (df, A1)]
    for src in (0, 1):
        sel = tr & (X[:, 3] == src)
        if sel.sum() >= 3:
            off[src, 0] = np.median(X[sel, 0] - y_df[sel])
            off[src, 1] = np.median(X[sel, 1] - y_a1[sel])
    if k < N_FOLDS:
        te = np.nonzero(fold == k)[0]
        for i in te:
            src = int(X[i, 3])
            pred[i, 0] = X[i, 0] - off[src, 0]
            pred[i, 1] = max(X[i, 1] - off[src, 1], 0.0)
    else:
        print("offsets [mine, reference] x [defocus, A1] nm:", np.round(off, 2).tolist())
        final_off = off

# --- write the cross-validated synthetic predictions and score them ---
with open(OUT_SYN_CV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"])
    for i, c in enumerate(cases):
        w.writerow([c, round(pred[i, 0], 2), round(pred[i, 1], 2), X[i, 2], "", ""])
res = subprocess.run(["python3", SCORER, OUT_SYN_CV, TRUTH_SYN], capture_output=True, text=True)
print("cross-validated synthetic score:", res.stdout.split("\n")[1].strip())

# --- apply the full-data correction to the challenge cases ---
with open(OUT_CHAL, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg"])
    for i, c in enumerate(sorted(cm)):
        src = int(XC[i, 3])
        d = XC[i, 0] - final_off[src, 0]
        a = max(XC[i, 1] - final_off[src, 1], 0.0)
        w.writerow([c, round(d, 2), round(a, 2), XC[i, 2]])
print("wrote", OUT_CHAL, len(cm), "cases;", int(XC[:, 3].sum()), "agree with the reference")
