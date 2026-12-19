"""Risk-coverage evaluation of label-free confidence scores (selective prediction).

AURC = mean over k=1..n of (mean error of the k most-confident regions). Lower is better.
Selection of blur sigma and estimator for the bracket uses training-specimen AURC only.
Scores compared on held-out specimens, pooled over the three folds (scores are absolute,
label-free numbers, so ranking all 12 regions together is legitimate):
  bracket width (ours), scale instability, dark-class spread, BSE-SE disagreement,
  random ordering (expected AURC = overall MAE), and the oracle ordering (lower bound).
"""
import json
import numpy as np
from policy import REF, SPEC, ROIS, SPECS, PH, SPREAD

P = json.load(open("/home/claude/kws/phasecount_cache.json"))
SIG = ["0.3", "0.45", "0.65", "1.0"]
EST = {"f2": lambda m: m["f2"], "mid": lambda m: 0.5 * (m["f2"] + m["f3"])}


def aurc(err, score):
    """err, score: lists. Ascending score = most confident first."""
    o = np.argsort(score, kind="stable")
    e = np.asarray(err)[o]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1))), np.cumsum(e) / np.arange(1, len(e) + 1)


def train_select(train):
    best = None
    for s in SIG:
        for en, ef in EST.items():
            vals = []
            for sp in sorted({SPEC[r] for r in train}):
                rr = [r for r in train if SPEC[r] == sp]
                err = [abs(ef(P[r]["bse_low"][s]) - REF[r]) * 100 for r in rr]
                w = [P[r]["bse_low"][s]["f2"] - P[r]["bse_low"][s]["f3"] for r in rr]
                vals.append(aurc(err, w)[0])
            sc = float(np.mean(vals))
            if best is None or sc < best[0]:
                best = (sc, s, en)
    return best[1], best[2]


rows = []
for s in SPECS:
    train = [r for r in ROIS if SPEC[r] != s]
    sig, en = train_select(train)
    # Day-1 measurement for the alternative scores: 2-class at the fold's chosen sigma
    for r in ROIS:
        if SPEC[r] != s:
            continue
        m = P[r]["bse_low"][sig]
        est = EST[en](m)
        rows.append(dict(roi=r, spec=s, sigma=sig, est_name=en, est=est * 100, ref=REF[r] * 100,
                         err=abs(est - REF[r]) * 100, width=(m["f2"] - m["f3"]) * 100,
                         scale=abs(PH[r]["bse_low"]["G0.3"] - PH[r]["bse_low"]["G0.65"]) * 100,
                         spread=SPREAD[r],
                         se=abs(PH[r]["bse_low"]["G0.45"] - PH[r]["se_low"]["G0.45"]) * 100))

err = [x["err"] for x in rows]
res = {}
for name in ["width", "scale", "spread", "se"]:
    a, curve = aurc(err, [x[name] for x in rows])
    res[name] = dict(aurc=a, curve=curve.tolist())
o, ocurve = aurc(err, err)
res["oracle"] = dict(aurc=o, curve=ocurve.tolist())
rng = np.random.default_rng(0)
rand = [aurc(err, rng.random(len(err)))[0] for _ in range(2000)]
rcurves = np.array([aurc(err, rng.random(len(err)))[1] for _ in range(2000)])
res["random"] = dict(aurc=float(np.mean(rand)), p10=float(np.percentile(rand, 10)), p90=float(np.percentile(rand, 90)),
                     curve=rcurves.mean(0).tolist(), lo=np.percentile(rcurves, 10, 0).tolist(),
                     hi=np.percentile(rcurves, 90, 0).tolist())
p_width = float(np.mean(np.array(rand) <= res["width"]["aurc"]))
print(f"Chosen per fold: {[(x['spec'], x['sigma'], x['est_name']) for x in rows[::4]]}")
print(f"Overall MAE of the estimator (no abstention): {np.mean(err):.2f} pp (pooled) ")
for k, v in res.items():
    extra = f"  (random 10-90%: {v['p10']:.2f}-{v['p90']:.2f})" if k == "random" else ""
    print(f"  AURC {k:7s} {v['aurc']:5.2f}{extra}")
print(f"  P(random ordering <= bracket AURC) = {p_width:.3f}")
for x in sorted(rows, key=lambda x: x["width"]):
    print(f"   {x['roi']:30s} width {x['width']:5.1f}  err {x['err']:5.1f}  [{x['sigma']},{x['est_name']}]")
json.dump(dict(rows=rows, res=res, p_width=p_width), open("/home/claude/kws/riskcov.json", "w"), indent=1)
