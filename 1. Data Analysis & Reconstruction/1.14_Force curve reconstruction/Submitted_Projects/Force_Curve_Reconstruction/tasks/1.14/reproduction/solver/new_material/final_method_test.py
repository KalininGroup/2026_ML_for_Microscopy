# /// script
# requires-python = "==3.12.*"
# dependencies = ["nanosurf==2.0.7", "numpy>=2.3,<2.6", "scipy==1.18.1", "h5py==3.16.0"]
# ///
"""Extra test, after the final result: the FINAL method (a/a.py) on the new-material test, development rows 0-69 only.
Plan: PLAN_FINAL_METHOD.md (written before this was run).   uv run new_material/final_method_test.py  -> final_method_test.txt, ../results/new_material_final.json"""
import json, os, pathlib, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "2")
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path[:0] = [str(ROOT / d) for d in ("common", "a")]
import numpy as np
import a
import score114 as S
M = 15; EXTRA = (0, 50, 200); SEEDS = (0, 1, 2)

def lin(Y, i): return np.stack([np.interp(np.arange(S.N), i, y) for y in Y])
def clusters(F):
    """2-means on the range-normalised curve shape, exactly as in stress.py."""
    adh = -F.min(1); Z = (F - F[:, :37].mean(1, keepdims=True)) / np.ptp(F, axis=1)[:, None]; c = Z[[adh.argmin(), adh.argmax()]]
    for _ in range(50):
        lab = ((Z[:, None] - c) ** 2).sum(2).argmin(1); c = np.stack([Z[lab == k].mean(0) for k in (0, 1)])
    return lab

def main():
    t0 = time.time(); F, r = S.curves("Forward", "dev")
    assert r.max() < 70 and len(F) == 7000, "development rows 0-69 only"
    lab = clusters(F); print("cluster sizes", np.bincount(lab)); ev = S.uniform(M)
    res = {"cluster_sizes": np.bincount(lab).tolist(), "points": M, "runs": {}}; lines = []
    for extra in EXTRA:
        for seed in (SEEDS if extra else (None,)):
            rng = np.random.default_rng(seed if seed is not None else 0); E = {"lin": [], "final": []}; ft = time.time()
            for k in range(5):
                te = (r >= 14 * k) & (r < 14 * k + 14); tr = (r < 14 * k) | (r >= 14 * k + 14)
                train = F[tr & (lab == 0)]
                if extra: cal = np.flatnonzero(tr & (lab == 1)); train = np.vstack([train, F[rng.choice(cal, extra, replace=False)]])
                T = F[te & (lab == 1)]
                E["lin"].append(S.errors(lin(T[:, ev], ev), T))
                idx = np.sort(np.asarray(a.positions(M, train)))
                E["final"].append(S.errors(np.asarray(a.fit_predict(train, T[:, idx].copy(), idx)), T))
                print(f"  extra {extra} seed {seed} fold {k} {time.time() - ft:.0f} s", flush=True)
            key = f"+{extra} full curves" + (f", draw {seed}" if seed is not None else "")
            res["runs"][key] = {p: {q: float(np.median(np.concatenate([e[q] for e in E[p]]))) for q in ("rmse", "peak", "adhesion")} for p in E}
            res["runs"][key]["n_test_curves"] = int(sum(len(e["rmse"]) for e in E["final"]))
            lines.append(f"{key:28s} straight lines {res['runs'][key]['lin']['rmse']:6.2f}  final method {res['runs'][key]['final']['rmse']:6.2f}   adhesion {res['runs'][key]['lin']['adhesion']:.2f} / {res['runs'][key]['final']['adhesion']:.2f}   peak {res['runs'][key]['lin']['peak']:.2f} / {res['runs'][key]['final']['peak']:.2f}")
            print(lines[-1], flush=True)
    for extra in EXTRA:
        ks = [k for k in res["runs"] if k.startswith(f"+{extra} ")]
        res.setdefault("mean_of_draws", {})[f"+{extra}"] = {p: {q: float(np.mean([res["runs"][k][p][q] for k in ks])) for q in ("rmse", "peak", "adhesion")} for p in ("lin", "final")}
        m = res["mean_of_draws"][f"+{extra}"]; lines.append(f"mean of draws +{extra:3d}: straight lines {m['lin']['rmse']:.2f}, final method {m['final']['rmse']:.2f}")
    res["seconds"] = round(time.time() - t0)
    hdr = ["Extra test, after the final result: FINAL method (a/a.py), new-material test, 15 of 150 points, DEVELOPMENT rows 0-69, train on cluster 0, test on cluster 1.",
           "Median curve error, % of range (peak, adhesion also given as straight lines / final method). Plan: PLAN_FINAL_METHOD.md."]
    (HERE / "final_method_test.txt").write_text("\n".join(hdr + lines + [f"{res['seconds']} s"]) + "\n")
    (ROOT / "results/new_material_final.json").write_text(json.dumps(res, indent=1) + "\n"); print("\n".join(lines), res["seconds"], "s")

if __name__ == "__main__":
    main()
