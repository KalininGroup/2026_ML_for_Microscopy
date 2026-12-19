"""Quantify the benchmark: accuracy by difficulty band, and how the numbers move when the split gets harder.

    python scripts/split_benchmark.py <path to ResolveFusion> <out dir>

Uses the ResolveFusion cached features for all 192 library molecules x 2 noise settings (384 simulated image
stacks; branch feature/resolvefusion-ai). Nothing is re-simulated. Three things are measured.

1. DIFFICULTY BANDS. Each molecule gets descriptors fixed before looking at results: heavy atoms, rings,
   elements beyond C and H, how far the side group sticks out of the molecular plane (angstrom, from the
   library geometry), how many same-core siblings it has in the library, and the noise setting of the stack.
   Top-1 accuracy of the selected stage (Independent, which has no trained parameters) is reported per band
   with a 95 % interval from resampling molecules.

2. SPLITS. Six ways of dividing molecules into train / calibration / test, each run as a 4-fold rotation so
   every molecule is tested exactly once:
     random-stack    the two stacks of one molecule may land on both sides (leaky; the optimistic baseline)
     random-molecule molecules assigned at random
     core            whole core families held out (the team's design; "scaffold split")
     difficulty      whole difficulty quartiles held out (train on three bands, test on the fourth)
     element         whole element classes held out (C/H only, contains O, contains N)
     image-cluster   molecules clustered on a rotation-invariant descriptor of their simulated image;
                     whole clusters held out, so test images look unlike anything trained on
   Per split: top-1 of the LEARNED pairwise ranker (trained on the train part, same recipe as
   fusion_model.learn, synthetic stacks only) on train and on test; and for the Independent stage the
   calibration of P(top pick right) fitted on the calibration part and read on the test part.
   The drop from the random split to a harder split is the share of the score that came from having seen
   similar molecules.

3. RISK-COVERAGE. With probabilities cross-fitted under the core split, cases are sorted by stated
   confidence; error among the most confident x % is reported.

Intervals resample molecules (both stacks of a molecule move together), 2000 times. They do not include
simulator mismatch: every image here is simulated.
"""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("osc", HERE / "open_set_confidence.py"); osc = importlib.util.module_from_spec(spec); spec.loader.exec_module(osc)
os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_data import CAT, FAM, IDS, N            # noqa: E402
from fusion_model import read_cases                 # noqa: E402
from scipy.optimize import minimize                 # noqa: E402
from scipy.special import expit                     # noqa: E402
import pandas as pd                                 # noqa: E402

K, SEEDS, NBOOT = 4, 5, 2000
rng0 = np.random.default_rng(2026)

# ---------------------------------------------------------------- data
cases = [(j, rep, single, X) for j, rep, style, single, X in read_cases() if not style]
G = np.array([c[0] for c in cases]); REP = np.array([c[1] for c in cases])
XS = np.stack([c[3] for c in cases]); IND = XS[:, :, 7]                       # Independent stage score, as fusion_model.scores
M = len(cases)

def descriptors(g):
    el = np.array(g["elements"]); xyz = np.array(g["coords"], float); n = int(g["side_atoms"])
    heavy = el != "H"; core = np.arange(len(el)) >= n
    P = xyz[heavy & core]; c = P.mean(0); normal = np.linalg.svd(P - c)[2][-1]
    dev = np.abs((xyz - c) @ normal)
    nh = int(heavy.sum()); hb = sum(1 for a, b in ((b_[0], b_[1]) for b_ in g["bonds"]) if heavy[a] and heavy[b])
    hetero = sorted(set(el) - {"C", "H"})
    return dict(heavy=nh, rings=hb - nh + 1, hetero="".join(hetero) or "none", side_heavy=int(heavy[:n].sum()),
                oop=float(dev[:n].max()) if n else 0.0, oop_heavy=float(dev[:n][heavy[:n]].max()) if heavy[:n].any() else 0.0)
D = pd.DataFrame([descriptors(g) for g in CAT]); D["id"] = IDS; D["core"] = FAM
D["siblings"] = D.groupby("core")["id"].transform("count") - 1
pct = lambda s: s.rank(pct=True)
# A-priori difficulty index: sticks out of plane, has many near-identical siblings, and the side group is a small part of the molecule.
D["difficulty"] = (pct(D.oop) + pct(D.siblings) + pct(1 - D.side_heavy / D.heavy)) / 3
D["band"] = pd.qcut(D.difficulty.rank(method="first"), 4, labels=["Q1 easiest", "Q2", "Q3", "Q4 hardest"]).astype(str)
D["element_class"] = np.where(D.hetero == "none", "C,H only", np.where(D.hetero.str.contains("N"), "contains N", "contains O"))

def image_descriptor(i):
    a = np.load(f"library/{IDS[i]}.npy")[1, 2].astype(float)                  # 60 pm template, middle height
    a = (a - a.mean()) / (a.std() + 1e-9)
    yy, xx = np.indices(a.shape); rr = np.hypot(yy - a.shape[0] / 2 + .5, xx - a.shape[1] / 2 + .5).astype(int)
    radial = lambda v: np.bincount(rr.ravel(), v.ravel())[:24] / np.maximum(np.bincount(rr.ravel())[:24], 1)
    p = np.fft.fftshift(np.abs(np.fft.fft2(a)) ** 2)
    return np.r_[radial(a), radial(a * a), np.log1p(radial(p))]               # unchanged by rotating the image
E = np.array([image_descriptor(i) for i in range(N)]); E = (E - E.mean(0)) / (E.std(0) + 1e-9)
E = E @ np.linalg.svd(E - E.mean(0), full_matrices=False)[2][:8].T
def kmeans(Z, k, seed=0, it=100):
    r = np.random.default_rng(seed); C = Z[r.choice(len(Z), k, replace=False)]
    for _ in range(it):
        lab = ((Z[:, None] - C[None]) ** 2).sum(2).argmin(1)
        C = np.array([Z[lab == q].mean(0) if (lab == q).any() else Z[r.integers(len(Z))] for q in range(k)])
    return lab
best = min((kmeans(E, K, s) for s in range(20)), key=lambda lab: sum(((E[lab == q] - E[lab == q].mean(0)) ** 2).sum() for q in range(K)))
D["image_cluster"] = best

# ---------------------------------------------------------------- model pieces
def learn(train_cases):
    pool = np.unique(G[train_cases]); pairs = []
    for i in train_cases:
        j, X = G[i], XS[i]; neg = pool[pool != j]
        if not len(neg): continue
        hard = lambda a, n: a[np.argsort(-X[a, 0])[:n]]
        pairs.append(X[j] - X[np.unique(np.r_[hard(neg, 6), hard(neg[FAM[neg] == FAM[j]], 4)])])
    Dm = np.vstack(pairs); scale = np.maximum(.015, np.sqrt((Dm * Dm).mean(0))); Dm = Dm / scale
    loss = lambda w: (np.logaddexp(0, -(Dm @ w)).mean() + .005 * (w @ w), -Dm.T @ expit(-(Dm @ w)) / len(Dm) + .01 * w)
    return minimize(loss, np.zeros(XS.shape[2]), jac=True, method="L-BFGS-B").x / scale

def read(s, j):
    o = np.argsort(-s, kind="stable"); miss = o[o != j]
    return bool(o[0] == j), float(s[o[0]] - s[o[1]]), float(s[miss[0]] - s[miss[1]])
IND_READ = [read(IND[i], G[i]) for i in range(M)]
right_ind = np.array([r[0] for r in IND_READ]); margin = np.array([r[1] for r in IND_READ]); miss_margin = np.array([r[2] for r in IND_READ])

def folds_from_groups(unit_labels, seed=None):
    """unit_labels: one label per case. Returns fold index per case, whole labels kept together, K folds of near-equal size."""
    labs = np.unique(unit_labels)
    if len(labs) <= K: return np.searchsorted(labs, unit_labels)
    r = np.random.default_rng(seed); labs = r.permutation(labs)
    size = np.array([(unit_labels == l).sum() for l in labs]); order = np.argsort(-size); fold_of, load = {}, np.zeros(K)
    for q in order:
        f = int(load.argmin()); fold_of[labs[q]] = f; load[f] += size[q]
    return np.array([fold_of[l] for l in unit_labels])

def run(fold):
    k = int(fold.max()) + 1; res = dict(learn_test=np.zeros(M), learn_train=[], p=np.zeros(M))
    for f in range(k):
        te = np.flatnonzero(fold == f); ca = np.flatnonzero(fold == (f + 1) % k); tr = np.flatnonzero((fold != f) & (fold != (f + 1) % k))
        w = learn(tr)
        res["learn_test"][te] = [np.argmax(XS[i] @ w) == G[i] for i in te]
        res["learn_train"].append(np.mean([np.argmax(XS[i] @ w) == G[i] for i in tr]))
        cal = pd.DataFrame(dict(margin=margin[ca], rank=np.where(right_ind[ca], 1, 2), missing_margin=miss_margin[ca]))
        res["p"][te] = osc.p_right(osc.fit_stage(cal), margin[te], 1.0)
    return res

def boot(fn, n=NBOOT):
    by = [np.flatnonzero(G == j) for j in range(N)]; vals = []
    for _ in range(n):
        idx = np.concatenate([by[j] for j in rng0.integers(0, N, N)]); vals.append(fn(idx))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]
def ece(p, y, idx, bins=5):
    p, y = p[idx], y[idx]; edges = np.quantile(p, np.linspace(0, 1, bins + 1)); b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum((b == q).mean() * abs(p[b == q].mean() - y[b == q].mean()) for q in range(bins) if (b == q).any()))

# ---------------------------------------------------------------- 1. difficulty bands
allidx = np.arange(M); acc = lambda mask: (lambda idx: right_ind[idx][mask[idx]].mean() if mask[idx].any() else np.nan)
def band_rows(name, labels_per_case, order=None):
    rows = []
    for lab in (order or sorted(set(labels_per_case))):
        m = labels_per_case == lab
        rows.append(dict(factor=name, band=str(lab), n_stacks=int(m.sum()), n_molecules=int(len(set(G[m]))), top1=float(right_ind[m].mean()), ci95=boot(acc(m))))
    return rows
per_case = lambda col: D[col].values[G]
cut = lambda col, edges, names: np.array(names)[np.digitize(D[col].values[G], edges)]
bands = []
bands += band_rows("noise setting", np.where(REP % 2 == 0, "mild", "strong"), ["mild", "strong"])
bands += band_rows("difficulty index (a priori)", per_case("band"), ["Q1 easiest", "Q2", "Q3", "Q4 hardest"])
bands += band_rows("side group out of plane", cut("oop", [0.3, 1.0], ["flat (<0.3 A)", "0.3-1.0 A", ">1.0 A"]), ["flat (<0.3 A)", "0.3-1.0 A", ">1.0 A"])
bands += band_rows("heavy atoms", cut("heavy", [16, 22], ["<16", "16-21", "22+"]), ["<16", "16-21", "22+"])
bands += band_rows("rings", cut("rings", [3, 5], ["1-2", "3-4", "5+"]), ["1-2", "3-4", "5+"])
bands += band_rows("elements beyond C,H", per_case("element_class"), ["C,H only", "contains O", "contains N"])
bands += band_rows("same-core siblings in library", cut("siblings", [6, 13], ["0-5", "6-12", "13"]), ["0-5", "6-12", "13"])
side = np.array([g["group"].split("_")[0] for g in CAT])[G]
bands += band_rows("side group", side)
def auc(score, y):
    pos, neg = score[y], score[~y]; return float((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean())
diff_case = D.difficulty.values[G]
difficulty_predicts_error = dict(auroc=auc(diff_case, ~right_ind), ci95=boot(lambda idx: auc(diff_case[idx], ~right_ind[idx])),
                                 meaning="chance that a wrongly identified stack has a higher difficulty index than a rightly identified one; 0.5 = the index says nothing")

# ---------------------------------------------------------------- 2. splits
schemes = {
    "random-stack": [folds_from_groups(np.arange(M), s) for s in range(SEEDS)],
    "random-molecule": [folds_from_groups(G, s) for s in range(SEEDS)],
    "core": [folds_from_groups(FAM[G], s) for s in range(SEEDS)],
    "difficulty": [folds_from_groups(per_case("band"))],
    "element": [folds_from_groups(per_case("element_class"))],
    "image-cluster": [folds_from_groups(per_case("image_cluster"))],
}
split_rows, keep = [], {}
for name, fl in schemes.items():
    runs = [run(f) for f in fl]; lt = np.mean([r["learn_test"] for r in runs], 0); p = np.mean([r["p"] for r in runs], 0)
    keep[name] = dict(p=p, learn=lt, folds=fl[0])
    row = dict(split=name, repeats=len(fl), folds=int(fl[0].max()) + 1, fold_sizes=[int((fl[0] == f).sum()) for f in range(int(fl[0].max()) + 1)],
               learned_top1_train=float(np.mean([np.mean(r["learn_train"]) for r in runs])),
               learned_top1_test=float(lt.mean()), learned_ci95=boot(lambda idx: lt[idx].mean()),
               stated=float(p.mean()), observed=float(right_ind.mean()), calibration_gap=float(p.mean() - right_ind.mean()),
               gap_ci95=boot(lambda idx: p[idx].mean() - right_ind[idx].mean()), ece=ece(p, right_ind, allidx), ece_ci95=boot(lambda idx: ece(p, right_ind, idx)),
               log_loss=float(-np.mean(np.where(right_ind, np.log(np.clip(p, 1e-6, 1)), np.log(np.clip(1 - p, 1e-6, 1))))))
    if len(fl) == 1:                                                           # per held-out part, for the splits where the parts mean something
        f0 = fl[0]; lab = {"difficulty": per_case("band"), "element": per_case("element_class"), "image-cluster": per_case("image_cluster").astype(str)}[name]
        row["per_held_out_part"] = [dict(part=str(lab[f0 == f][0]), n_stacks=int((f0 == f).sum()), learned_top1=float(lt[f0 == f].mean()), independent_top1=float(right_ind[f0 == f].mean()),
                                         stated=float(p[f0 == f].mean())) for f in range(int(f0.max()) + 1)]
    split_rows.append(row)
base = keep["random-stack"]["learn"]
for row in split_rows:
    lt = keep[row["split"]]["learn"]; row["drop_vs_random_stack"] = float(base.mean() - lt.mean()); row["drop_ci95"] = boot(lambda idx: base[idx].mean() - lt[idx].mean())

# ---------------------------------------------------------------- 3. reliability and risk-coverage (core split, cross-fitted)
p = keep["core"]["p"]; order = np.argsort(-p)
rel = []
for lo, hi in [(0, .5), (.5, .7), (.7, .8), (.8, .9), (.9, 1.01)]:
    m = (p >= lo) & (p < hi)
    if m.any(): rel.append(dict(stated_band=f"{int(lo*100)}-{min(int(hi*100),100)} %", n=int(m.sum()), mean_stated=float(p[m].mean()), observed=float(right_ind[m].mean()),
                                ci95=boot(lambda idx: right_ind[idx][m[idx]].mean() if m[idx].any() else np.nan)))
def err_at(cov, idx=allidx):
    o = idx[np.argsort(-p[idx])][: max(1, int(round(cov * len(idx))))]; return float(1 - right_ind[o].mean())
rc = [dict(coverage=c, n=int(round(c * M)), error=err_at(c), ci95=boot(lambda idx: err_at(c, idx))) for c in (.1, .25, .5, .75, 1.0)]
curve = [dict(coverage=float((i + 1) / M), error=float(1 - right_ind[order[: i + 1]].mean())) for i in range(M)]

res = dict(n_molecules=N, n_stacks=M, stage="Independent (no trained parameters) for bands and calibration; learned pairwise ranker for the split comparison",
           overall_top1=float(right_ind.mean()), overall_ci95=boot(lambda idx: right_ind[idx].mean()),
           difficulty_definition="mean of three percentile ranks, fixed before looking at results: side-group height out of the core plane; number of same-core siblings in the library; 1 - share of heavy atoms that belong to the side group",
           difficulty_predicts_error=difficulty_predicts_error, bands=bands, splits=split_rows, reliability_core_split=rel, risk_coverage_core_split=rc,
           image_cluster_sizes=[int((best == q).sum()) for q in range(K)],
           image_cluster_vs_core=pd.crosstab(D.image_cluster, D.core).to_dict(), intervals="95 %, 2000 resamples of molecules; simulated images only")
(out / "split_benchmark.json").write_text(json.dumps(res, indent=1))
(out / "split_benchmark_curve.json").write_text(json.dumps(curve))
D.drop(columns=[]).to_csv(out / "molecule_descriptors.csv", index=False)
f = lambda x: f"{100*x:.0f}"
print(f"overall top-1 {f(res['overall_top1'])} % ({f(res['overall_ci95'][0])}-{f(res['overall_ci95'][1])}), n = {M} stacks of {N} molecules")
print("difficulty index predicts error, AUROC %.2f (%.2f-%.2f)" % (difficulty_predicts_error["auroc"], *difficulty_predicts_error["ci95"]))
for b in bands: print(f"  {b['factor']:32s} {b['band']:14s} n={b['n_stacks']:3d}  {f(b['top1'])} % ({f(b['ci95'][0])}-{f(b['ci95'][1])})")
for r in split_rows:
    print(f"{r['split']:16s} learned train {f(r['learned_top1_train'])} test {f(r['learned_top1_test'])} ({f(r['learned_ci95'][0])}-{f(r['learned_ci95'][1])}) drop {100*r['drop_vs_random_stack']:+.1f} ({100*r['drop_ci95'][0]:+.1f} to {100*r['drop_ci95'][1]:+.1f}) | "
          f"stated {f(r['stated'])} observed {f(r['observed'])} gap {100*r['calibration_gap']:+.1f} ({100*r['gap_ci95'][0]:+.1f} to {100*r['gap_ci95'][1]:+.1f}) ECE {100*r['ece']:.1f} logloss {r['log_loss']:.3f}")
    for q in r.get("per_held_out_part", []): print(f"      held out {q['part']:12s} n={q['n_stacks']:3d} learned {f(q['learned_top1'])} independent {f(q['independent_top1'])} stated {f(q['stated'])}")
for r in rel: print("stated", r["stated_band"], "n", r["n"], "mean stated", f(r["mean_stated"]), "observed", f(r["observed"]), [f(x) for x in r["ci95"]])
for r in rc: print("coverage", r["coverage"], "error", f(r["error"]), [f(x) for x in r["ci95"]])
