"""Exploratory control for the mismatch ladder: how does a learned classifier behave when the physics leaves the
library? (Not part of the registration; added after the confirmation and labelled exploratory everywhere.)

A PCA + multinomial logistic regression is trained on fresh in-library simulations in the geometry of the ladder
(100 maps per template, new seeds, noise levels 1 and 2 in equal parts, the same nuisance prior as the ladder).
The confirmation maps are then regenerated from their seeds (the stored official-Baseline answers are used to
verify that the regenerated maps are the ones that were fitted) and classified. Choices fixed before looking at
any result of this script: 100 training maps per template; features = each gate column z-scored along bias, on the
nominal grid; 200 principal components; argmax class as the estimate; failure = |dtheta| > 0.03 deg.

    python scripts/ladder_learned.py --fov 0        # CPU only; about three minutes on four threads
"""
import argparse, glob, json, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from cascade_hunters._pseudoexp import TheoryCascade
from chreal.panels import PANELS, load_panel
from chreal.library import Library
from chreal.realfit import select

CONFIRM_SEED, TRAIN_SEED = 20261702, 20261801
ap = argparse.ArgumentParser()
ap.add_argument("--fov", type=int, default=0); ap.add_argument("--dir", default="results/ladder")
ap.add_argument("--n-train", type=int, default=100); ap.add_argument("--n-pc", type=int, default=200)
ap.add_argument("--procs", type=int, default=4); ap.add_argument("--n-boot", type=int, default=5000)
ap.add_argument("--thr", type=float, default=0.03); ap.add_argument("--cache", default="")
a = ap.parse_args()
t0 = time.perf_counter()
p = load_panel(*PANELS[a.fov])
bias, gate, _, nu_nom = select(p)
lib = Library(); labels = lib.labels(); W = lib.w


def scale_rows(A, s):                                 # same perturbations and nuisance prior as mismatch_ladder.py
    return np.array([np.interp(W / si, W, row, left=0.0, right=0.0) / si for row, si in zip(A, np.broadcast_to(s, len(A)))])


def perturb(it, fam, d):
    nu, Af, Ac = it["nu"], it["Af"], it["Ac"]
    if fam == "escale":
        Af, Ac = scale_rows(Af, d), scale_rows(Ac, d)
    elif fam == "phasym":
        s = 1.0 + d * np.sign(nu)
        Af, Ac = scale_rows(Af, s), scale_rows(Ac, s)
    elif fam == "nuwarp":
        nu = nu + d * np.sin(2 * np.pi * nu)
    elif fam == "sideweight":
        f = 1.0 + d * np.minimum(np.abs(W) / 30.0, 1.0)
        Af, Ac = Af * f, Ac * f
    return TheoryCascade(W, nu, Af, Ac, {})


def draw(rng):
    q = nuisance_off()
    sg = lambda: rng.choice([-1.0, 1.0])
    q.update(V_cnp=p["V_cnp"] + rng.uniform(-1, 1), dV_per_nu=p["dV"] * (1 + rng.uniform(-0.04, 0.04)),
             dE0=rng.uniform(-1.5, 1.5), gamma_tip=rng.uniform(-0.5, 0.5), T_exp=p["T_K"], V_mod=p["V_mod"],
             sigma_E=rng.uniform(0, 2), sigma_nu=rng.uniform(0, 0.03), r_cf=rng.uniform(0, 0.3),
             kappa=sg() * 0.15 * rng.uniform(0.7, 1.3), c1=sg() * 1e-3 * rng.uniform(0.7, 1.3),
             c2=sg() * 5e-6 * rng.uniform(0.7, 1.3), p_glitch=0.02, current_noise=0.005)
    return q


def render(job):
    """job = (seed list for nuisances, seed list for noise, template, family, dose, noise level)."""
    s_nuis, s_noise, key, fam, dose, noise = job
    q = draw(np.random.default_rng(s_nuis))
    q.update(noise_white=0.035 * noise, noise_floor=0.012 * noise, noise_pink=0.01 * noise, col_jitter=0.05 * noise)
    with np.errstate(over="ignore"):
        pe = make_pseudo(perturb(lib.items[key], fam, dose), q, Grid(bias, gate), np.random.default_rng(s_noise),
                         max_nu_gap=0.3, clip_gate=False)
    return pe["didv"].astype(np.float32)


def features(X):
    X = X - X.mean(1, keepdims=True)
    return (X / (X.std(1, keepdims=True) + 1e-9)).reshape(len(X), -1)


G = [r for f in sorted(glob.glob(f"{a.dir}/confirm_fov{a.fov}_part*.json")) for r in json.loads(Path(f).read_text())["records"]
     if r["kind"] == "grid"]
test_jobs = [([CONFIRM_SEED, a.fov, r["template"], 0], [CONFIRM_SEED, a.fov, r["template"], 1 + int(r["noise"])], r["template"],
              None if r["family"] == "in-library" else r["family"], r["dose"], r["noise"]) for r in G]
train_jobs = [([TRAIN_SEED, a.fov, k, j, 0], [TRAIN_SEED, a.fov, k, j, 1], k, None, 0.0, 1.0 + (j % 2))
              for k in range(len(lib)) for j in range(a.n_train)]
y_train = np.array([j[2] for j in train_jobs])
if a.cache and Path(a.cache).exists():              # rendered maps from an earlier call (same jobs, same seeds)
    with np.load(a.cache) as z:
        Xte, Xtr = z["Xte"], z["Xtr"]
    assert len(Xte) == len(test_jobs) and len(Xtr) == len(train_jobs)
    t1 = t2 = time.perf_counter()
else:
    with get_context("fork").Pool(a.procs) as pool:
        Xte = np.stack(pool.map(render, test_jobs, chunksize=32))
        t1 = time.perf_counter()
        Xtr = np.stack(pool.map(render, train_jobs, chunksize=32))
    t2 = time.perf_counter()
    if a.cache:
        np.savez(a.cache, Xte=Xte, Xtr=Xtr)
        print(f"rendered {len(Xte)} confirmation maps in {t1 - t0:.0f} s and {len(Xtr)} training maps in {t2 - t1:.0f} s; "
              f"cached, run again to train", flush=True)
        sys.exit(0)
print(f"{len(Xte)} confirmation maps ({t1 - t0:.0f} s) and {len(Xtr)} training maps ({t2 - t1:.0f} s) ready", flush=True)

# the regenerated maps are the fitted ones: the deterministic official Baseline must give the stored answers
from cascade_hunters.baseline import Baseline, DV
with np.errstate(over="ignore"):
    base = Baseline(bias=bias)
    chk = list(range(0, len(G), 8))
    same = sum([base.predict(Xte[i].astype(float), nu_nom * DV)[k] for k in ("theta", "eps", "w0w1")] == G[i]["baseline"] for i in chk)
print(f"Baseline answers reproduced on {same}/{len(chk)} regenerated maps", flush=True)
assert same == len(chk), "regenerated maps differ from the confirmation maps"

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
pca = PCA(n_components=a.n_pc, svd_solver="randomized", random_state=0).fit(features(Xtr))
Ztr = pca.transform(features(Xtr)); sc = StandardScaler().fit(Ztr)
clf = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(Ztr), y_train)
P = clf.predict_proba(sc.transform(pca.transform(features(Xte))))
t3 = time.perf_counter()
cls = clf.classes_[P.argmax(1)]
truth = np.array([r["truth"] for r in G]); est = labels[cls]
conf = P.max(1); th_mean = P @ labels[clf.classes_, 0]
th_sd = np.sqrt(np.maximum(P @ labels[clf.classes_, 0] ** 2 - th_mean ** 2, 0))
fail_l = np.abs(est[:, 0] - truth[:, 0]) > a.thr
fail_lm = np.abs(th_mean - truth[:, 0]) > a.thr
fail_o = np.abs(np.array([r["est"][0] for r in G]) - truth[:, 0]) > a.thr
fail_b = np.abs(np.array([r["baseline"][0] for r in G]) - truth[:, 0]) > a.thr
family = np.array([r["family"] for r in G]); dose = np.array([r["dose"] for r in G]); tmpl = np.array([r["template"] for r in G])
fam_id = np.array([f"{t[1]}_{t[2]}" for t in truth]); fams = np.unique(fam_id); fam_code = np.searchsorted(fams, fam_id)
rng = np.random.default_rng(1)
draws = rng.integers(0, len(fams), (a.n_boot, len(fams)))
Wt = np.stack([np.bincount(d, minlength=len(fams)) for d in draws]).astype(float)
ci = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]


def ratio(x, mask):
    s = np.bincount(fam_code[mask], weights=np.asarray(x, float)[mask], minlength=len(fams))
    n = np.bincount(fam_code[mask], minlength=len(fams)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(value=float(s.sum() / n.sum()), ci95=ci((Wt @ s) / (Wt @ n)), n=int(n.sum()))


def auc_ci(score, y):
    def one(idx):
        yy = y[idx]; n1 = int(yy.sum()); n0 = len(yy) - n1
        return np.nan if not n1 or not n0 else (rankdata(score[idx])[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    members = [np.where(fam_code == k)[0] for k in range(len(fams))]
    b = [one(np.concatenate([members[k] for k in d])) for d in draws[:1000]]
    return dict(auc=float(one(np.arange(len(y)))), ci95=ci(np.array(b, float)), n_boot=1000)


mis = family != "in-library"
rungs = {}
for f in sorted(set(family)):
    for d in sorted(set(dose[family == f])):
        m = (family == f) & (dose == d)
        rungs[f"{f}|{d}"] = dict(learned_fail=ratio(fail_l, m), learned_posterior_mean_fail=ratio(fail_lm, m), ours_fail=ratio(fail_o, m),
                                 baseline_fail=ratio(fail_b, m), ours_minus_learned=ratio(fail_o.astype(float) - fail_l, m),
                                 learned_exact_class=ratio(cls == tmpl, m), learned_mean_confidence=ratio(conf, m))
out = dict(panel=p["key"], fov=a.fov, exploratory=True, n_train_per_template=a.n_train, n_pc=a.n_pc, train_seed=TRAIN_SEED,
           n_maps=len(G), baseline_check=dict(checked=len(chk), identical=int(same)),
           explained_variance=float(pca.explained_variance_ratio_.sum()), train_accuracy=float(clf.score(sc.transform(Ztr), y_train)),
           mismatch=dict(learned=ratio(fail_l, mis), learned_posterior_mean=ratio(fail_lm, mis), ours=ratio(fail_o, mis), baseline=ratio(fail_b, mis),
                         ours_minus_learned=ratio(fail_o.astype(float) - fail_l, mis),
                         learned_minus_baseline=ratio(fail_l.astype(float) - fail_b, mis)),
           in_library=dict(learned=ratio(fail_l, ~mis), learned_exact_class=ratio(cls == tmpl, ~mis), ours=ratio(fail_o, ~mis), baseline=ratio(fail_b, ~mis)),
           warning_signs_for_learned_failures={"1 - max class probability": auc_ci(1 - conf, fail_l),
                                               "posterior sd(theta) of the classifier": auc_ci(th_sd, fail_l)},
           confident_and_wrong=dict(threshold=0.9, share_of_learned_failures_with_confidence_above=float((conf[fail_l] > 0.9).mean()) if fail_l.any() else None,
                                    share_of_all_maps=float((fail_l & (conf > 0.9)).mean())),
           rungs=rungs, seconds=dict(render_test=round(t1 - t0, 1), render_train=round(t2 - t1, 1), fit_predict=round(t3 - t2, 1)),
           utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           per_map=dict(template=tmpl.tolist(), family=family.tolist(), dose=dose.tolist(), noise=[r["noise"] for r in G],
                        learned_class=cls.tolist(), confidence=np.round(conf, 4).tolist(), theta_posterior_mean=np.round(th_mean, 4).tolist()))
Path(a.dir, f"learned_fov{a.fov}.json").write_text(json.dumps(out))
s = lambda x: f"{100 * x['value']:.1f} [{100 * x['ci95'][0]:.1f}, {100 * x['ci95'][1]:.1f}]"
print("train accuracy", round(out["train_accuracy"], 4), "explained variance", round(out["explained_variance"], 3), "seconds", out["seconds"])
print("in-library: learned fail", s(out["in_library"]["learned"]), "exact class", s(out["in_library"]["learned_exact_class"]),
      "| ours", s(out["in_library"]["ours"]), "| baseline", s(out["in_library"]["baseline"]))
print("mismatch arms: learned", s(out["mismatch"]["learned"]), "| posterior mean", s(out["mismatch"]["learned_posterior_mean"]), "| ours", s(out["mismatch"]["ours"]),
      "| baseline", s(out["mismatch"]["baseline"]), "| ours - learned", s(out["mismatch"]["ours_minus_learned"]),
      "| learned - baseline", s(out["mismatch"]["learned_minus_baseline"]))
for k, v in rungs.items():
    print(f"{k:18s} learned {s(v['learned_fail'])} ours {100 * v['ours_fail']['value']:.1f} base {100 * v['baseline_fail']['value']:.1f} "
          f"ours-learned {s(v['ours_minus_learned'])} conf {v['learned_mean_confidence']['value']:.3f}")
print("warning signs", {k: (round(v["auc"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in out["warning_signs_for_learned_failures"].items()},
      "confident and wrong", out["confident_and_wrong"])
