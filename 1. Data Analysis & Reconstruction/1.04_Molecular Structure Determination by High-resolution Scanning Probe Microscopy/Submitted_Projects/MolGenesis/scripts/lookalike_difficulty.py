"""Difficulty as a property of the LIBRARY, not the molecule; and accuracy vs library size.

    python -P scripts/lookalike_difficulty.py <path to ResolveFusion> <out dir>

Builds on scripts/split_benchmark.py (team repo, branch amit/confidence-calibration), which found that an
a-priori difficulty index made from the molecule alone (out-of-plane height, siblings, side-group size) does not
predict errors (AUROC 0.53). Here we invert the question: a molecule is hard when the library holds another
molecule whose image looks like it. That is computable BEFORE any model is run, from the noise-free library
images alone.

Unit 1  Confusability. For every pair of library molecules (192 x 192), the best normalised cross-correlation of
        their noise-free simulated images (mid tip height, 60 pm template, the same image split_benchmark uses)
        over 36 in-plane rotations and all shifts. A molecule's confusability = its similarity to its nearest
        OTHER library molecule. Reported: AUROC of confusability for predicting a wrong top pick of the
        Independent stage (384 cached simulated stacks), against the molecule-only descriptors.
Unit 2  Library size. The cached Independent scores rank every stack against all 192 candidates. We re-rank
        against random sub-libraries of size L (truth always included) and against the full library with the
        nearest confusers removed. Gives top-1 as a function of L (the biometrics "gallery size" curve).
Intervals: 2000 resamples of molecules (both stacks of a molecule move together). All images are simulated.
"""
import json, os, sys
from pathlib import Path
import numpy as np

rf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_data import CAT, FAM, IDS, N            # noqa: E402
from fusion_model import read_cases                 # noqa: E402
from scipy.ndimage import rotate                    # noqa: E402

rng0 = np.random.default_rng(2026); NBOOT = 2000
cases = [(j, rep, X) for j, rep, style, single, X in read_cases() if not style]
G = np.array([c[0] for c in cases]); REP = np.array([c[1] for c in cases])
IND = np.stack([c[2] for c in cases])[:, :, 7]       # Independent stage score of every candidate, per stack
M = len(cases)
right = IND.argmax(1) == G

# ------------------------------------------------ unit 1: pairwise image similarity of the noise-free library
cache = out / "pair_similarity.npy"
if cache.exists():
    S = np.load(cache)
else:
    imgs = np.array([np.load(f"library/{i}.npy")[1, 2].astype(float) for i in IDS])   # (N, 56, 56)
    def prep(a):
        a = a - a.mean(); return a / (np.linalg.norm(a) + 1e-12)
    P = np.array([prep(a) for a in imgs]); sz = 2 * P.shape[1]
    FP = np.conj(np.fft.rfft2(P, s=(sz, sz)))                                          # zero-padded: linear, not circular, correlation
    S = np.full((N, N), -1.0)
    for ang in np.arange(0, 360, 10):
        R = np.array([prep(rotate(a, ang, reshape=False, order=1, mode="nearest")) for a in imgs])
        FR = np.fft.rfft2(R, s=(sz, sz))
        for j in range(N):
            cc = np.fft.irfft2(FR[j][None] * FP, s=(sz, sz)).reshape(N, -1).max(1)     # best shift, rotated j vs every k
            S[j] = np.maximum(S[j], cc)
    S = np.maximum(S, S.T)
    np.save(cache, S)
off = S.copy(); np.fill_diagonal(off, -np.inf)
nn_sim = off.max(1); nn_id = off.argmax(1)
n_close = (off > np.quantile(off[np.isfinite(off)], 0.99)).sum(1)   # how many look-alikes in the top 1 % of all pairs
same_core_nn = FAM[nn_id] == FAM

def boot(fn):
    by = [np.flatnonzero(G == j) for j in range(N)]; v = []
    for _ in range(NBOOT):
        idx = np.concatenate([by[j] for j in rng0.integers(0, N, N)]); v.append(fn(idx))
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
def auc(score, y):
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg): return np.nan
    return float((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean())

wrong = ~right
import pandas as pd                                 # noqa: E402
molcsv = Path(rf).parent.parent / "repo" / "docs" / "confidence_results" / "molecule_descriptors.csv"
D = pd.read_csv(molcsv) if molcsv.exists() else None
predictors = {"nearest look-alike similarity (library-relative, ours)": nn_sim[G],
              "number of close look-alikes (top 1 % of pairs)": n_close[G].astype(float)}
if D is not None and "difficulty" in D:
    D = D.set_index("id").loc[IDS]
    predictors["a-priori difficulty index (split_benchmark.py)"] = D["difficulty"].values[G]
    predictors["side group out of plane, A"] = D["oop"].values[G]
    predictors["heavy atoms"] = D["heavy"].values[G].astype(float)
    predictors["same-core siblings"] = D["siblings"].values[G].astype(float)
predictors["noise setting (strong=1)"] = (REP % 2).astype(float)
# Noise-aware combination: rank-average of look-alike similarity and noise. Fixed recipe, nothing fitted.
rk = lambda v: pd.Series(v).rank(pct=True).values
predictors["look-alike x noise (rank average, ours)"] = (rk(nn_sim[G]) + rk((REP % 2).astype(float))) / 2
pred_rows = [dict(predictor=k, auroc=auc(v, wrong), ci95=boot(lambda idx, v=v: auc(v[idx], wrong[idx]))) for k, v in predictors.items()]

# Bands of look-alike similarity
edges = np.quantile(nn_sim, [.25, .5, .75]); qb = np.digitize(nn_sim, edges)[G]
band_rows = []
for q in range(4):
    m = qb == q
    band_rows.append(dict(band=["Q1 most distinct", "Q2", "Q3", "Q4 most confusable"][q], sim_range=[float(nn_sim[np.digitize(nn_sim, edges) == q].min()), float(nn_sim[np.digitize(nn_sim, edges) == q].max())],
                          n_stacks=int(m.sum()), n_molecules=int(len(set(G[m]))), top1=float(right[m].mean()),
                          ci95=boot(lambda idx, m=m: right[idx][m[idx]].mean() if m[idx].any() else np.nan)))
# When wrong, was the pick the nearest look-alike?
picked = IND.argmax(1)
wrong_is_nn = float((picked[wrong] == nn_id[G[wrong]]).mean()) if wrong.any() else np.nan
wrong_rank_of_pick = [int((np.argsort(-off[G[i]]) == picked[i]).nonzero()[0][0]) + 1 for i in np.flatnonzero(wrong)]
wrong_same_core = float((FAM[picked[wrong]] == FAM[G[wrong]]).mean())

# ------------------------------------------------ unit 2: top-1 vs library size; confuser removal
rng = np.random.default_rng(7)
def top1_sub(L, reps=200):
    acc = np.zeros((reps, M))
    for t in range(reps):
        for i in range(M):
            others = np.delete(np.arange(N), G[i]); sub = np.r_[G[i], rng.choice(others, L - 1, replace=False)]
            acc[t, i] = IND[i, sub].argmax() == 0
    return acc.mean(0)
size_rows = []
for L in [2, 5, 10, 20, 50, 100, 150, N]:
    a = top1_sub(L) if L < N else right.astype(float)
    size_rows.append(dict(library_size=L, top1=float(a.mean()), ci95=boot(lambda idx, a=a: a[idx].mean()), n_stacks=M))
rem_rows = []
for k in [0, 1, 2, 3, 5, 10]:
    a = np.zeros(M)
    for i in range(M):
        drop = np.argsort(-off[G[i]])[:k]; keep = np.setdiff1d(np.arange(N), drop)
        a[i] = keep[IND[i, keep].argmax()] == G[i]
    rem_rows.append(dict(nearest_lookalikes_removed=k, library_size=N - k, top1=float(a.mean()), ci95=boot(lambda idx, a=a: a[idx].mean())))
same_core_removed = np.zeros(M)
for i in range(M):
    keep = np.flatnonzero((FAM != FAM[G[i]]) | (np.arange(N) == G[i])); same_core_removed[i] = keep[IND[i, keep].argmax()] == G[i]

res = dict(n_stacks=M, n_molecules=N, top1_full=float(right.mean()), top1_full_ci95=boot(lambda idx: right[idx].mean()),
           nearest_lookalike_same_core_share=float(same_core_nn.mean()),
           predictors=pred_rows, lookalike_bands=band_rows,
           when_wrong=dict(n_wrong=int(wrong.sum()), pick_is_nearest_lookalike=wrong_is_nn,
                           pick_lookalike_rank_median=float(np.median(wrong_rank_of_pick)), pick_same_core=wrong_same_core),
           library_size=size_rows, confuser_removal=rem_rows,
           same_core_removed=dict(top1=float(same_core_removed.mean()), ci95=boot(lambda idx: same_core_removed[idx].mean())),
           cannot_see="All 384 stacks are simulated with the same simulator as the library; look-alike similarity is measured on noise-free mid-height images at 10-degree rotation steps; real tips, tilt and relaxation are absent.")
pd.DataFrame(dict(id=IDS, core=FAM, nn_sim=nn_sim, nn_id=np.array(IDS)[nn_id], nn_same_core=same_core_nn, n_close=n_close)).to_csv(out / "lookalikes.csv", index=False)
(out / "bench_confusers.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("top1_full", "top1_full_ci95", "nearest_lookalike_same_core_share", "when_wrong", "same_core_removed")}, indent=1))
for r_ in pred_rows: print(f"{r_['auroc']:.3f} {r_['ci95']}  {r_['predictor']}")
for r_ in band_rows: print(r_)
for r_ in size_rows + rem_rows: print(r_)
