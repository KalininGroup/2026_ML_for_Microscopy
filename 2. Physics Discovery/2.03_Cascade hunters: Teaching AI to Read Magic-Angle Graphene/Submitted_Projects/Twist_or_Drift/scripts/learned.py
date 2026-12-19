"""Learned comparator: an amortised classifier trained only on fresh simulations from the public forward model.

Fair comparison with the physics fit: same generator, same candidate library (86 classes), same inputs (map + level),
CPU only. Training set: seed 21001, --per-cascade draws per cascade, level and profile uniform at random.
Model choice (PCA+logistic vs PCA+MLP) on sim-tune; reported once on sim-hold and dev.

    python scripts/learned.py --per-cascade 30 --out work/learned
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import argparse, csv, json, sys, time, pickle
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cascade_hunters as ch
from cascade_hunters._pseudoexp import make_pseudo, Grid
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS
from cascade_hunters.score import score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from evaluate import load_truth

NU = np.round(np.arange(-3.8, 3.8001, 0.1), 2)
LEV = ("easy", "medium", "hard")


def features(didv, bias, gate, level):
    sel = np.abs(bias) <= 60
    M = np.clip(didv[sel], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    M = gaussian_filter1d(M, 1.5 / (bias[1] - bias[0]), axis=0)[::2]
    nu = gate / 9.5                                           # nominal calibration only
    j = np.abs(nu[None, :] - NU[:, None]).argmin(1)
    F = np.log(M[:, j] + 0.05)
    return np.concatenate([F.ravel(), [10.0 * (level == l) for l in LEV]]).astype(np.float32)


_TH = {}


def gen(args):
    name, child = args
    r = np.random.default_rng(child)
    lev = LEV[r.integers(3)]; prof = list(PROFILES)[r.integers(4)]
    if name not in _TH:
        _TH[name] = ch.load_theory(name)
    p = params_for(PROFILES[prof], LEVELS[lev], r, jitter=(0.7, 1.3))
    pe = make_pseudo(_TH[name], p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
    return features(pe["didv"], pe["bias"], pe["gate"], lev)


def load_sims(d):
    ids, X = [], []
    for p in sorted(Path(d, "inputs").glob("*.npz")):
        z = np.load(p)
        ids.append(p.stem); X.append(features(z["didv"].astype(float), z["bias"].astype(float), z["gate"].astype(float), str(z["level"])))
    return ids, np.array(X)


def load_split(split):
    ids = ch.pseudo_ids(split); X = []
    for pid in ids:
        pe = ch.load_pseudo(pid, split)
        X.append(features(pe["didv"], pe["bias"], pe["gate"], pe["meta"]["level"]))
    return ids, np.array(X)


def preds(model, names, ids, X, rule="near"):
    """Same decision rule as the physics fit: maximise the (classifier) posterior near-hit probability."""
    from chid.posterior import library, near_matrix, decide
    nm, Pl = library(); assert list(nm) == list(names) and list(model.classes_) == list(range(len(names)))
    cands, near, exact = near_matrix(Pl)
    out = {}
    for pid, pr in zip(ids, model.predict_proba(X)):
        pred, _, _ = decide(np.log(np.maximum(pr, 1e-300)), Pl, cands, near, exact, rule)
        out[pid] = dict(theta=float(pred[0]), eps=float(pred[1]), w0w1=float(pred[2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cascade", type=int, default=30)
    ap.add_argument("--out", default="work/learned")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = sorted(r["name"] for r in ch.theory_index())
    jobs = [(n, None) for n in names for _ in range(a.per_cascade)]
    kids = np.random.SeedSequence(21001).spawn(len(jobs))
    jobs = [(n, k) for (n, _), k in zip(jobs, kids)]
    t0 = time.time()
    with Pool(6) as pool:
        Xtr = np.array(pool.map(gen, jobs, chunksize=a.per_cascade))
    ytr = np.array([names.index(n) for n, _ in jobs])
    t_gen = time.time() - t0
    print(f"generated {len(Xtr)} training maps ({Xtr.shape[1]} features) in {t_gen:.0f}s", flush=True)
    tune_ids, Xtu = load_sims("work/sims/tune"); tune_truth = load_truth("work/sims/tune/truth.csv")
    cands = {
        "pca200+logreg": make_pipeline(StandardScaler(), PCA(200, random_state=0), LogisticRegression(C=1.0, max_iter=2000)),
        "pca200+mlp": make_pipeline(StandardScaler(), PCA(200, random_state=0),
                                    MLPClassifier((512,), alpha=1e-3, max_iter=300, early_stopping=True, random_state=0)),
    }
    res = {"n_train": int(len(Xtr)), "gen_seconds": t_gen, "models": {}}
    best = None
    for k, m in cands.items():
        t = time.time(); m.fit(Xtr, ytr); tt = time.time() - t
        s = score(preds(m, names, tune_ids, Xtu), tune_truth)
        res["models"][k] = dict(train_seconds=tt, sim_tune=s)
        print(f"{k}: train {tt:.0f}s  sim-tune near {s['overall']:.3f} " + " ".join(f"{l} {s[l]['near']:.2f}" for l in LEV), flush=True)
        if best is None or s["overall"] > res["models"][best]["sim_tune"]["overall"]:
            best = k
    m = cands[best]
    res["chosen"] = best
    hold_ids, Xh = load_sims("work/sims/hold")
    dev_ids, Xd = load_split("dev")
    ph = preds(m, names, hold_ids, Xh); pd = preds(m, names, dev_ids, Xd)
    res["sim_hold"] = score(ph, load_truth("work/sims/hold/truth.csv"))
    res["dev"] = score(pd, load_truth("dev"))
    for nm, p in (("sim-hold", ph), ("dev", pd)):
        with open(out / f"learned_{nm}.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "theta", "eps", "w0w1"])
            w.writerows([[k, v["theta"], v["eps"], v["w0w1"]] for k, v in p.items()])
    for st in ("scale1.5", "random-families", "wide-jitter"):
        d = Path(f"work/sims/stress_{st}")
        if d.exists():
            sid, Xs = load_sims(d); ps = preds(m, names, sid, Xs)
            res[f"stress-{st}"] = score(ps, load_truth(str(d / "truth.csv")))
            with open(out / f"learned_stress-{st}.csv", "w", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "theta", "eps", "w0w1"])
                w.writerows([[k, v["theta"], v["eps"], v["w0w1"]] for k, v in ps.items()])
            print(f"stress-{st}: near {res[f'stress-{st}']['overall']:.3f}", flush=True)
    # independent cross-check on test (no labels exist; never used to change the frozen physics predictions)
    test_ids, Xt = load_split("test"); pt = preds(m, names, test_ids, Xt)
    with open(out / "learned_test.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "theta", "eps", "w0w1"])
        w.writerows([[k, v["theta"], v["eps"], v["w0w1"]] for k, v in pt.items()])
    res["sim_hold_map_rule"] = score(preds(m, names, hold_ids, Xh, "map"), load_truth("work/sims/hold/truth.csv"))
    (out / "learned_metrics.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"chosen {best}: sim-hold near {res['sim_hold']['overall']:.3f} (MAP rule {res['sim_hold_map_rule']['overall']:.3f})  "
          f"dev near {res['dev']['overall']:.3f}  hold by level " + " ".join(f"{l} {res['sim_hold'][l]['near']:.2f}" for l in LEV))


if __name__ == "__main__":
    main()
