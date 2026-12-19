"""Open-set benchmark: can a score tell "the true molecule is in the library" from "it is not"?

    python scripts/open_set_benchmark.py <path to ResolveFusion> <out dir>

Uses the ResolveFusion synthetic benchmark unchanged (its cached features, splits and stage scores; branch
feature/resolvefusion-ai). For every calibration and test case and each stage, the full score vector over
the 192 library graphs is read three ways:
  present        nothing removed (the truth is in the library)
  graph removed  the true graph is removed; its close analogues stay (hardest kind of unknown)
  family removed every graph of the true family is removed (an unknown with a new core)
Candidate rejection scores, higher = "more likely in the library and right":
  lead       top score minus second score (what the current accept gate uses)
  top        the top score itself (absolute match quality)
  top+lead   logistic combination of the two, fitted on calibration families only
AUROC = the chance that a randomly chosen "present and top pick right" case scores above a randomly chosen
"truth absent" case: 0.5 is a coin, 1.0 is perfect separation. Intervals: 2000 bootstrap resamples of test
graphs (the two stress views of a graph move together). Thresholds for the fixed-false-accept rows are set
on calibration families and applied to test families.
"""
import json, os, sys
from pathlib import Path
import numpy as np

rf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_data import FAM, IDS, N, split          # noqa: E402
from fusion_model import read_cases                 # noqa: E402
from scipy.optimize import minimize                 # noqa: E402

STAGES = ["Single", "Independent", "Shared", "Local"]
def stage_scores(single, X):
    return [single, X[:, 7], X[:, 0], .85 * X[:, 0] + .15 * (.60 * X[:, 3] + .35 * X[:, 4]) / .95]   # as fusion_model.scores

def top_lead(s, keep):
    v = np.sort(s[keep])[::-1]
    return float(v[0]), float(v[0] - v[1])

rows = []
for j, rep, style, single, X in read_cases():
    sp = split(j)
    if sp == "train": continue
    for stage, s in zip(STAGES, stage_scores(single, X)):
        allk = np.ones(N, bool); nog = np.arange(N) != j; nof = FAM != FAM[j]
        t, l = top_lead(s, allk)
        rows.append(dict(stage=stage, split=sp, graph=IDS[j], family=str(FAM[j]), stress=int(rep), right=bool(np.argmax(s) == j),
                         top=t, lead=l, top_g=top_lead(s, nog)[0], lead_g=top_lead(s, nog)[1], top_f=top_lead(s, nof)[0], lead_f=top_lead(s, nof)[1]))

def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))

def fit_logit(Xc, y):
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-12
    Z = np.column_stack([np.ones(len(Xc)), (Xc - mu) / sd])
    nll = lambda w: np.mean(np.logaddexp(0, -(2 * y - 1) * (Z @ w))) + 1e-3 * w[1:] @ w[1:]
    w = minimize(nll, np.zeros(Z.shape[1]), method="BFGS").x
    return lambda Xn: np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ w

res = []; curves = {}
rng = np.random.default_rng(0)
for stage in STAGES:
    R = [r for r in rows if r["stage"] == stage]
    cal, te = [r for r in R if r["split"] == "cal"], [r for r in R if r["split"] == "test"]
    arr = lambda rs, k: np.array([r[k] for r in rs], float)
    for kind, suf in (("graph removed", "_g"), ("family removed", "_f")):
        # combined score: present-and-right (1) against absent (0), calibration families only
        Xc = np.vstack([np.column_stack([arr(cal, "top"), arr(cal, "lead")])[arr(cal, "right") > 0], np.column_stack([arr(cal, "top" + suf), arr(cal, "lead" + suf)])])
        yc = np.concatenate([np.ones(int(arr(cal, "right").sum())), np.zeros(len(cal))])
        comb = fit_logit(Xc, yc)
        def feats(rs):
            P = {"lead": arr(rs, "lead"), "top": arr(rs, "top"), "top+lead": comb(np.column_stack([arr(rs, "top"), arr(rs, "lead")]))}
            A = {"lead": arr(rs, "lead" + suf), "top": arr(rs, "top" + suf), "top+lead": comb(np.column_stack([arr(rs, "top" + suf), arr(rs, "lead" + suf)]))}
            return P, A
        Pt, At = feats(te); Pc, Ac = feats(cal); right_t = arr(te, "right") > 0
        graphs = np.array([r["graph"] for r in te]); uniq = np.unique(graphs); idx = {u: np.where(graphs == u)[0] for u in uniq}
        for name in ("lead", "top", "top+lead"):
            a = auroc(Pt[name][right_t], At[name])
            boots = []
            for _ in range(2000):
                s = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
                boots.append(auroc(Pt[name][s][right_t[s]], At[name][s]))
            thr = float(np.quantile(Ac[name], 0.95, method="higher"))          # 5 % false accepts on calibration unknowns
            acc = Pt[name] > thr
            res.append(dict(stage=stage, unknown=kind, score=name, n_test=len(te), n_right=int(right_t.sum()), closed_set_accuracy=float(right_t.mean()),
                            auroc=a, auroc_ci95=[float(np.nanquantile(boots, q)) for q in (.025, .975)],
                            test_false_accept_rate=float((At[name] > thr).mean()), test_accepted=int(acc.sum()), test_accepted_right=int((acc & right_t).sum())))
            if stage == "Independent":
                curves[f"{kind}|{name}"] = dict(pos=Pt[name][right_t].tolist(), neg=At[name].tolist())
(out / "open_set_benchmark.json").write_text(json.dumps(res, indent=1))
(out / "open_set_curves_independent.json").write_text(json.dumps(curves))
for r in res:
    if r["stage"] in ("Independent", "Single"):
        print(f"{r['stage']:11s} {r['unknown']:14s} {r['score']:9s} AUROC {r['auroc']:.3f} ({r['auroc_ci95'][0]:.3f}-{r['auroc_ci95'][1]:.3f}) | at 5% cal false-accept: test false-accept {100 * r['test_false_accept_rate']:.0f}%, accepted {r['test_accepted']} of {r['n_test']}, right {r['test_accepted_right']}")
