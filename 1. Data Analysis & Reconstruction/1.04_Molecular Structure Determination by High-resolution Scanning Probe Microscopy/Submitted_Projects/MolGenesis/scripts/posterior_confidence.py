"""A probability for every candidate, and separate confidences for the core and for the side group.

    python -P scripts/posterior_confidence.py <path to ResolveFusion> <out dir>

Reads the team's cached scores (ResolveFusion/fusion_cache, branch feature/resolvefusion-ai): 192 library
molecules x 2 noise settings = 384 simulated image stacks, each scored against all 192 candidates by the
untrained "Independent" stage. Nothing is re-simulated and no team file is changed.

What it does to the numbers
  1. POSTERIOR. A stack's 192 scores s_k become probabilities p_k = exp(s_k / T) / sum_j exp(s_j / T).
     T (the "temperature": how many score units count as one unit of evidence) is the only fitted number.
     It is fitted by leaving one whole core family out at a time (19 folds), so every probability quoted
     for a molecule comes from a T that never saw that molecule's family. A second form lets T depend on
     the stack's best score (a proxy for image quality): log T = a + b * top.
  2. THREE QUESTIONS, ONE POSTERIOR. Summing p_k over all candidates that share a core gives P(core).
     Summing over candidates that share core and side-group type gives P(core and group). p_k itself is
     P(exact structure, position included). So the easy part (core) and the hard part (side group) each
     get their own number instead of one blended one.
  3. CALIBRATION of each: reliability table (stated vs observed per bin), Brier score (mean squared gap
     between stated probability and the 0/1 outcome; 0 is perfect, 0.25 is a coin-flip stated as 50 %),
     log loss, expected calibration error (ECE: bin-size-weighted mean |stated - observed|), all with
     95 % intervals from resampling molecules 2000 times.
  4. PREDICTION SETS (split-conformal style). Instead of one name, return every candidate whose probability
     clears a bar; the bar is set on other families so that the true molecule clears it 90 % of the time. Reported: achieved coverage on held-out families and how long the lists are.
  5. BANDS. Everything in 3 is repeated for: side group flat vs raised out of the molecular plane, side
     group type, noise setting.

Limits: every image is simulated with the same simulator as the library; the posterior is closed-set (it
assumes the truth is one of the 192; open_set_decoys.py measures what happens when it is not).
"""
import json, os, sys
from pathlib import Path
import numpy as np

rf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_data import CAT, FAM, GROUP, IDS, N      # noqa: E402  (team code, read-only)
from fusion_model import read_cases                  # noqa: E402
from scipy.optimize import minimize                  # noqa: E402
from scipy.special import logsumexp                  # noqa: E402

NBOOT = 2000
rng = np.random.default_rng(1217)
cases = [(j, rep, X[:, 7]) for j, rep, style, single, X in read_cases() if not style]
G = np.array([c[0] for c in cases]); REP = np.array([c[1] for c in cases]); S = np.stack([c[2] for c in cases])
M = len(cases); assert M == 384 and S.shape == (384, N)
fams = sorted(set(FAM)); FI = np.array([fams.index(f) for f in FAM])
CG = np.array([f"{f}|{g}" for f, g in zip(FAM, GROUP)]); cgs = sorted(set(CG)); CGI = np.array([cgs.index(c) for c in CG])

# ---------------------------------------------------------------- descriptors (same definition as scripts/split_benchmark.py)
def oop(g):
    el = np.array(g["elements"]); xyz = np.array(g["coords"], float); n = int(g["side_atoms"])
    heavy = el != "H"; core = np.arange(len(el)) >= n
    P = xyz[heavy & core]; c = P.mean(0); normal = np.linalg.svd(P - c)[2][-1]
    dev = np.abs((xyz - c) @ normal)
    return (float(dev[:n].max()) if n else 0.0), float(np.ptp(((xyz - c) @ normal)[heavy & core]))
OOP, CORE_SPAN = map(np.array, zip(*[oop(g) for g in CAT]))

# ---------------------------------------------------------------- posterior with leave-one-family-out temperature
def logp(s, par):
    top = s.max(1, keepdims=True)
    T = np.exp(par[0] + (par[1] * (top - 0.8) if len(par) > 1 else 0.0))
    z = (s - top) / T
    return z - logsumexp(z, axis=1, keepdims=True)
def fit(idx, k):
    nll = lambda par: -logp(S[idx], par)[np.arange(len(idx)), G[idx]].mean() + (1e-3 * par[1] ** 2 if k > 1 else 0)
    return minimize(nll, [np.log(0.01)] + [0.0] * (k - 1), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=4000)).x
LP = {}; PARS = {}
for k, name in ((1, "one temperature"), (2, "temperature depends on best score")):
    lp = np.zeros_like(S); pars = []
    for f in fams:
        te = np.flatnonzero(FAM[G] == f); tr = np.flatnonzero(FAM[G] != f)
        par = fit(tr, k); pars.append(par); lp[te] = logp(S[te], par)
    LP[name] = lp; PARS[name] = np.array(pars)
ll = {k: float(-v[np.arange(M), G].mean()) for k, v in LP.items()}
BEST = min(ll, key=ll.get); P = np.exp(LP[BEST])
print("log loss of the truth, held-out families:", ll, "-> using:", BEST)
print("T (score units), median over folds:", {k: float(np.exp(np.median(v[:, 0]))) for k, v in PARS.items()})

# ---------------------------------------------------------------- the three questions
def marg(P, index, n):
    Q = np.zeros((len(P), n)); np.add.at(Q.T, index, P.T); return Q
PF, PCG = marg(P, FI, len(fams)), marg(P, CGI, len(cgs))
Q = {}
for key, prob, truth in (("exact structure", P, G), ("core and side-group type", PCG, CGI[G]), ("core", PF, FI[G])):
    pick = prob.argmax(1)
    Q[key] = dict(conf=prob.max(1), right=(pick == truth).astype(float), p_truth=prob[np.arange(M), truth])
# side group GIVEN the core is right: P(group | core) for the picked core, scored only where the core pick is right
core_pick = PF.argmax(1); core_ok = core_pick == FI[G]
cond = np.array([[PCG[i, c] / PF[i, core_pick[i]] if cgs[c].split("|")[0] == fams[core_pick[i]] else 0.0 for c in range(len(cgs))] for i in range(M)])
Q["side-group type, given the core"] = dict(conf=cond.max(1), right=(cond.argmax(1) == CGI[G]).astype(float), p_truth=cond[np.arange(M), CGI[G]], use=core_ok)
# position GIVEN core and group right
cg_pick = PCG.argmax(1); cg_ok = cg_pick == CGI[G]
pos = np.where(CGI[None, :] == cg_pick[:, None], P, 0); pos = pos / pos.sum(1, keepdims=True)
nsame = np.array([(CGI == CGI[g]).sum() for g in G])
Q["position, given core and group"] = dict(conf=pos.max(1), right=(pos.argmax(1) == G).astype(float), p_truth=pos[np.arange(M), G], use=cg_ok & (nsame > 1))

BINS = [0, .5, .7, .8, .9, .95, 1.0000001]
mol_rows = {g: np.flatnonzero(G == g) for g in range(N)}
def boot_idx():
    for _ in range(NBOOT):
        yield np.concatenate([mol_rows[g] for g in rng.integers(0, N, N)])
BOOT = list(boot_idx())
def ci(fn, sel):
    v = []
    for b in BOOT:
        bb = b[sel[b]]
        if len(bb) > 2:
            x = fn(bb)
            if x is not None and np.isfinite(x): v.append(x)
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if len(v) > 50 else None
def ece(c, r):
    k = np.digitize(c, BINS) - 1
    return float(sum((k == b).mean() * abs(c[k == b].mean() - r[k == b].mean()) for b in range(len(BINS) - 1) if (k == b).any()))
def summarise(q, sel):
    c, r, pt = q["conf"], q["right"], np.clip(q["p_truth"], 1e-6, 1)
    sel = sel & q.get("use", np.ones(M, bool)); i = np.flatnonzero(sel)
    if len(i) < 8: return None
    d = dict(n_stacks=int(len(i)), n_molecules=int(len(set(G[i]))),
             accuracy=float(r[i].mean()), accuracy_ci=ci(lambda b: r[b].mean(), sel),
             mean_stated=float(c[i].mean()), gap_stated_minus_right=float(c[i].mean() - r[i].mean()), gap_ci=ci(lambda b: c[b].mean() - r[b].mean(), sel),
             brier=float(((c[i] - r[i]) ** 2).mean()), brier_ci=ci(lambda b: ((c[b] - r[b]) ** 2).mean(), sel),
             brier_constant=float(r[i].mean() * (1 - r[i].mean())),
             log_loss_truth=float(-np.log(pt[i]).mean()), ece=ece(c[i], r[i]), ece_ci=ci(lambda b: ece(c[b], r[b]), sel))
    rel = []
    k = np.digitize(c, BINS) - 1
    for b in range(len(BINS) - 1):
        s2 = sel & (k == b)
        if s2.sum():
            rel.append(dict(bin=f"{int(100*BINS[b])}-{min(100,int(100*BINS[b+1]))} %", n=int(s2.sum()), stated=float(c[s2].mean()), right=float(r[s2].mean()),
                            right_ci=ci(lambda bb: r[bb].mean(), s2)))
    d["reliability"] = rel
    return d

ALL = np.ones(M, bool)
side_n = np.array([int(CAT[g]["side_atoms"]) for g in G])
bands = {"all stacks": ALL, "mild noise": REP == 0, "strong noise": REP == 1,
         "no side group (bare core)": side_n == 0,
         "side group flat (< 0.3 A out of plane)": (side_n > 0) & (OOP[G] < .3),
         "side group raised (>= 0.3 A out of plane)": (side_n > 0) & (OOP[G] >= .3)}
for grp in ("OH", "Me", "NH2", "MeOH", "Et", "COOH", "diMe"):
    bands[f"side group {grp}"] = GROUP[G] == grp
res = dict(model=BEST, log_loss_by_model=ll, temperature_median={k: float(np.exp(np.median(v[:, 0]))) for k, v in PARS.items()},
           temperature_range={k: [float(np.exp(v[:, 0].min())), float(np.exp(v[:, 0].max()))] for k, v in PARS.items()}, questions={})
for key, q in Q.items():
    res["questions"][key] = {b: summarise(q, sel) for b, sel in bands.items()}
    a = res["questions"][key]["all stacks"]
    print(f"{key:34s} n={a['n_stacks']:3d} right {100*a['accuracy']:.0f}% ({100*a['accuracy_ci'][0]:.0f}-{100*a['accuracy_ci'][1]:.0f})  stated {100*a['mean_stated']:.0f}%  gap {100*a['gap_stated_minus_right']:+.1f} ({100*a['gap_ci'][0]:+.1f},{100*a['gap_ci'][1]:+.1f})  Brier {a['brier']:.3f} (constant {a['brier_constant']:.3f})  ECE {a['ece']:.3f}")

# where do the errors go?
wrong = Q["exact structure"]["right"] == 0
res["error_anatomy"] = dict(n_wrong=int(wrong.sum()), core_still_right=int((wrong & core_ok).sum()), core_and_group_still_right=int((wrong & cg_ok).sum()),
                            core_wrong=int((~core_ok).sum()))
print("errors:", res["error_anatomy"])

# which side groups get mistaken for which (stacks where the core was named right but the group type was not)
grp_of = lambda c: cgs[c].split("|")[1]
conf_pairs = {}
for i in np.flatnonzero(core_ok & ~cg_ok):
    key = f"{GROUP[G[i]]} -> {grp_of(cg_pick[i])}"; conf_pairs[key] = conf_pairs.get(key, 0) + 1
res["side_group_confusions"] = dict(sorted(conf_pairs.items(), key=lambda kv: -kv[1]))
heavy_in_group = {"H": 0, "OH": 1, "Me": 1, "NH2": 1, "MeOH": 2, "Et": 2, "COOH": 3, "diMe": 2, "ref": 0}
same_size = sum(v for k, v in conf_pairs.items() if heavy_in_group.get(k.split(" -> ")[0].replace("OH+", ""), -1) == heavy_in_group.get(k.split(" -> ")[1].replace("OH+", ""), -2))
res["side_group_confusions_same_heavy_atom_count"] = dict(same=int(same_size), total=int(sum(conf_pairs.values())))
print("side-group confusions (truth -> pick):", res["side_group_confusions"], "| same number of heavy atoms:", same_size, "of", sum(conf_pairs.values()))

# ---------------------------------------------------------------- prediction sets (threshold from other families)
def conformal(Pm, truth, target):
    """List every candidate whose probability is at least q. q is the (1 - target) quantile of the probability
    the TRUE molecule received in the other 18 families, so by construction about `target` of truths clear it."""
    pt = Pm[np.arange(len(Pm)), truth]
    size = np.zeros(len(Pm), int); cover = np.zeros(len(Pm), bool); qs = []
    for f in fams:
        te = np.flatnonzero(FAM[G] == f); tr = np.flatnonzero(FAM[G] != f)
        q = float(np.quantile(pt[tr], np.floor((len(tr) + 1) * (1 - target)) / len(tr), method="lower"))
        qs.append(q); size[te] = np.maximum((Pm[te] >= q).sum(1), 1); cover[te] = pt[te] >= q
    return size, cover, float(np.median(qs))
res["prediction_sets"] = {}
for target in (.8, .9, .95):
    size, cover, tau = conformal(P, G, target)
    one_core = np.array([len({FAM[k] for k in np.argsort(-P[i])[:size[i]]}) == 1 for i in range(M)])
    one_cg = np.array([len({CG[k] for k in np.argsort(-P[i])[:size[i]]}) == 1 for i in range(M)])
    d = dict(target=target, threshold_median=tau, coverage=float(cover.mean()), coverage_ci=ci(lambda b: cover[b].mean(), ALL),
             median_size=float(np.median(size)), mean_size=float(size.mean()), share_single=float((size == 1).mean()),
             share_up_to_3=float((size <= 3).mean()), share_one_core=float(one_core.mean()), share_one_core_and_group=float(one_cg.mean()), max_size=int(size.max()),
             by_band={b: dict(n=int(sel.sum()), coverage=float(cover[sel].mean()), coverage_ci=ci(lambda bb: cover[bb].mean(), sel), median_size=float(np.median(size[sel])), mean_size=float(size[sel].mean()))
                      for b, sel in bands.items() if sel.sum() >= 8})
    res["prediction_sets"][str(target)] = d
    print(f"sets for {int(100*target)} %: coverage {100*d['coverage']:.0f}% ({100*d['coverage_ci'][0]:.0f}-{100*d['coverage_ci'][1]:.0f}), median size {d['median_size']:.0f}, mean {d['mean_size']:.1f}, single {100*d['share_single']:.0f}%, all in one core {100*d['share_one_core']:.0f}%")
    if target == .9: SIZE90, COVER90 = size, cover

# ---------------------------------------------------------------- library geometry screen: is the CORE itself buckled?
screen = sorted(({"id": IDS[i], "core": FAM[i], "core_heavy_span_A": float(CORE_SPAN[i]), "side_out_of_plane_A": float(OOP[i])} for i in range(N)), key=lambda d: -d["core_heavy_span_A"])
byfam = {f: dict(n=int((FAM == f).sum()), median_core_span_A=float(np.median(CORE_SPAN[FAM == f])), max_core_span_A=float(CORE_SPAN[FAM == f].max())) for f in fams}
for f, d in sorted(byfam.items(), key=lambda kv: -kv[1]["median_core_span_A"]): print(f"   {f:20s} n={d['n']:2d} core span median {d['median_core_span_A']:.2f} A, max {d['max_core_span_A']:.2f} A")
res["geometry_screen"] = dict(by_family=byfam, n=N, n_core_span_over_0p3=int((CORE_SPAN > .3).sum()), n_core_span_over_1=int((CORE_SPAN > 1).sum()), top=screen[:25])
print("library cores spanning > 0.3 A out of plane:", res["geometry_screen"]["n_core_span_over_0p3"], "of", N, "| > 1 A:", res["geometry_screen"]["n_core_span_over_1"])

(out / "posterior_confidence.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(out / "posterior_arrays.npz", P=P.astype("f4"), G=G, REP=REP, size90=SIZE90, cover90=COVER90, OOP=OOP, CORE_SPAN=CORE_SPAN,
                    **{("conf_" + k.split(",")[0].replace(" ", "_")): v["conf"] for k, v in Q.items()}, **{("right_" + k.split(",")[0].replace(" ", "_")): v["right"] for k, v in Q.items()})
print("wrote", out / "posterior_confidence.json")
