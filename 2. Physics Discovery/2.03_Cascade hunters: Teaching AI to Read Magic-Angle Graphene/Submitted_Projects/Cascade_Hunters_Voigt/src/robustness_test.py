"""Robustness tests that do not use the 60 dev items (second pass). All maps are fresh simulations with the
organisers' forward model (own seeds), scored with the official score.py near-hit rule. Tests:
  control        on-grid cascades, hard tier (x2)                         -> should reproduce the validation result
  heldout_eps    removing known classes at inference: maps from the 18 grid cascades with w0/w1 = 0.8 and
                 eps in {5, 7, 9}; their classes are masked (CNN) or removed from the template library (method B);
                 a near hit means falling back to a neighbour (eps +-1). These cascades WERE CNN training classes,
                 so this measures fallback choices, not accuracy on unseen solver points.
  interp_theta   surrogate off-grid cascades: linear blend t*A1 + (1-t)*A2, t ~ U(0.25, 0.75), of two grid
  interp_eps     cascades adjacent in theta (resp. eps). NOT solver output; a blend of two spectra is not the
                 spectrum at the intermediate parameter. Truth = the linearly interpolated parameter.
  beyond_hard    on-grid cascades with the profile scale at x3 and x4 nominal (hard tier is x2; same generator, jitter, r_cf cap)
usage: python -I src/robustness_test.py [N_CNN=1000] [N_FIT=150]      -> results/robustness.json"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common, numpy as np, torch, cascade_hunters as ch
from cascade_hunters import score as S
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, Grid, TheoryCascade
from prep import prep_map
import predict as PR
from fit import Library, fit_map
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; NF = int(sys.argv[2]) if len(sys.argv) > 2 else 150
idx = ch.theory_index(); names = [r["name"] for r in idx]; cas = {n: ch.load_theory(n) for n in names}
key = {(r["theta"], r["eps"], r["w0w1"]): i for i, r in enumerate(idx)}
G = Grid.like("wong2020-low"); profs = list(PROFILES)
HELD = [i for i, r in enumerate(idx) if abs(r["w0w1"] - 0.8) < 1e-6 and r["eps"] in (5.0, 7.0, 9.0)]
KEEP = [i for i in range(len(idx)) if i not in HELD]

def blend(a, b, t):
    nu = np.intersect1d(np.round(a.nu, 2), np.round(b.nu, 2))
    ia = [int(np.argmin(np.abs(a.nu - n))) for n in nu]; ib = [int(np.argmin(np.abs(b.nu - n))) for n in nu]
    return TheoryCascade(a.w, nu, t * a.Af[ia] + (1 - t) * b.Af[ib], t * a.Ac[ia] + (1 - t) * b.Ac[ib], dict(blend=True))

def pairs(axis):
    out = []
    for (th, ep, w), i in key.items():
        if axis == "theta":
            j = key.get((round(th + 0.02, 2), ep, w))
        else:
            nxt = sorted(e for (t2, e, w2) in key if t2 == th and w2 == w and e > ep)
            j = key.get((th, nxt[0], w)) if nxt else None
        if j is not None: out.append((i, j))
    return out

def simulate(kind, n, seed, level=2.0):
    rng = np.random.default_rng(seed); items = []
    P = pairs("theta") if kind == "interp_theta" else pairs("eps") if kind == "interp_eps" else None
    for _ in range(n):
        pr = profs[rng.integers(4)]; r = np.random.default_rng(int(rng.integers(2**31)))
        if P is not None:
            i, j = P[rng.integers(len(P))]; t = float(rng.uniform(0.25, 0.75)); c = blend(cas[names[i]], cas[names[j]], t)
            truth = {k: t * idx[i][k] + (1 - t) * idx[j][k] for k in ("theta", "eps")}; truth["w0w1"] = idx[i]["w0w1"]
        else:
            i = int(rng.choice(HELD)) if kind == "heldout_eps" else int(rng.integers(len(names))); c = cas[names[i]]
            truth = {k: idx[i][k] for k in ("theta", "eps", "w0w1")}
        pe = make_pseudo(c, params_for(PROFILES[pr], level, r, jitter=(0.7, 1.3)), G, r, max_nu_gap=0.151)
        items.append(dict(pe=pe, truth=dict(truth, level="hard"), profile=pr))
    return items

def score(preds, items):
    sub = {f"x{i}": {k: str(p[k]) for k in ("theta", "eps", "w0w1")} for i, p in enumerate(preds)}
    ans = {f"x{i}": it["truth"] for i, it in enumerate(preds and items[:len(preds)])}
    r = S.score(sub, ans)["hard"]; k = round(r["near"] * r["n"]); n = r["n"]
    from scipy.stats import beta
    lo = float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0; hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    byp = {}
    for pr in profs:
        m = [i for i, it in enumerate(items[:len(preds)]) if it["profile"] == pr]
        byp[pr] = dict(n=len(m), near=S.score({f"x{i}": sub[f"x{i}"] for i in m}, {f"x{i}": ans[f"x{i}"] for i in m})["hard"]["near"]) if m else None
    return dict(n=n, near_hits=k, near=r["near"], exact=r["exact"], near_95ci_clopper_pearson=[lo, hi],
                mean_dtheta=r["mean_dtheta"], mean_deps=r["mean_deps"], near_by_profile=byp)

def cnn(items, mask=None):
    X = np.stack([prep_map(it["pe"]["didv"], it["pe"]["bias"], it["pe"]["gate"]) for it in items]); p = PR.posterior(MS, X)
    if mask is not None:
        p = p.copy(); p[:, mask] = 0; p /= p.sum(1, keepdims=True)
    return PR.decide(p, "map"), float(np.median(p.max(1)))

def fit(items, n, cands=None):
    out = []
    for it in items[:n]:
        pe = it["pe"]; b = fit_map(LIB, pe["didv"], pe["bias"], pe["gate"] / 9.5, n_rand=256, n_ref=2, cands=cands)
        out.append(idx[names.index(b["names"][int(np.argmax(b["corr"]))])])
    return out

if __name__ == "__main__":
    MS = PR.load_models(); LIB = Library(); t0 = time.time(); res = {}
    spec = [("control", "control", 2.0, None, 7001, 0), ("heldout_eps", "heldout_eps", 2.0, HELD, 7002, NF),
            ("interp_theta", "interp_theta", 2.0, None, 7003, NF // 2), ("interp_eps", "interp_eps", 2.0, None, 7004, NF // 2),
            ("beyond_hard_x3", "control", 3.0, None, 7005, 0), ("beyond_hard_x4", "control", 4.0, None, 7006, 0)]
    for name, kind, level, mask, seed, nf in spec:
        items = simulate(kind, N, seed, level); preds, pmed = cnn(items, mask)
        res[name] = dict(level_scale=level, seed=seed, cnn=dict(score(preds, items), median_p_best=pmed))
        if nf:
            res[name]["template_fit"] = score(fit(items, nf, KEEP if mask is not None else None), items)
        print(name, json.dumps(res[name]), round(time.time() - t0), flush=True)
        json.dump(dict(note="Fresh simulations, own seeds; official near-hit rule; dev items not used. See module docstring for what each test is.",
                       evaluated_on="synthetic ground truth (organisers' forward model); interp_* use blended, non-solver cascades",
                       n_heldout_classes=len(HELD), tests=res), open(common.SOL + "/results/robustness.json", "w"), indent=1)
