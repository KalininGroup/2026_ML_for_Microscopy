"""Phase-count bracket policy (label-free acceptance rule tied to the declared tolerance).

On the cheap bse_low image at blur sigma (chosen on training specimens):
  f2 = 2-class dark fraction, f3 = darkest class of a 3-class split.
  [f3, f2] brackets the carbide fraction depending on whether the intermediate grey
  constituent is carbide or matrix. Width w = f2 - f3 is a label-free ambiguity.
  ACCEPT if w <= 2*TOL, report estimator E (f2 or midpoint, chosen on training).
  ABSTAIN otherwise.
Controls: accept-all with the same estimator; random abstention at the same coverage per
specimen (200 draws); accept-all two-class (Day 1 baseline).
"""
import json
import numpy as np
from policy import REF, SPEC, ROIS, SPECS, COST

P = json.load(open("/home/claude/kws/phasecount_cache.json"))
TOL = 0.05
SIG = ["0.3", "0.45", "0.65", "1.0"]
EST = {"f2": lambda m: m["f2"], "mid": lambda m: 0.5 * (m["f2"] + m["f3"])}


def macro(vals):
    sp = {}
    for r, v in vals.items():
        sp.setdefault(SPEC[r], []).append(v)
    return float(np.mean([np.mean(v) for v in sp.values()])) if sp else float("nan")


def train_choice(train, view):
    best = None
    for s in SIG:
        for en, ef in EST.items():
            acc = {r: abs(ef(P[r][view][s]) - REF[r]) * 100 for r in train
                   if P[r][view][s]["f2"] - P[r][view][s]["f3"] <= 2 * TOL}
            if len(acc) < 3:
                continue
            sc = macro(acc)
            if best is None or sc < best[0]:
                best = (sc, s, en)
    return best[1], best[2]


def run(view="bse_low"):
    rows = []
    for s in SPECS:
        train = [r for r in ROIS if SPEC[r] != s]
        sig, en = train_choice(train, view)
        for r in ROIS:
            if SPEC[r] != s:
                continue
            m = P[r][view][sig]
            w = m["f2"] - m["f3"]
            est = EST[en](m)
            rows.append(dict(roi=r, spec=s, sigma=sig, est_name=en, width=w * 100, est=est * 100,
                             ref=REF[r] * 100, err=abs(est - REF[r]) * 100, accept=w <= 2 * TOL))
    return rows


if __name__ == "__main__":
    rows = run()
    acc = {x["roi"]: x["err"] for x in rows if x["accept"]}
    allerr = {x["roi"]: x["err"] for x in rows}
    cov = len(acc) / len(rows)
    wrong = sum(e > TOL * 100 for e in acc.values())
    print(f"Bracket policy: coverage {cov*100:.0f}% | accepted MAE {macro(acc):.2f} pp | wrong stops {wrong} | "
          f"same estimator accept-all MAE {macro(allerr):.2f} pp")
    # random abstention at the same per-specimen coverage
    n_acc = {s: sum(1 for x in rows if x["spec"] == s and x["accept"]) for s in SPECS}
    rng = np.random.default_rng(0)
    rm, rw = [], []
    for _ in range(200):
        pick = {}
        for s in SPECS:
            rs = [x for x in rows if x["spec"] == s]
            for i in rng.choice(len(rs), n_acc[s], replace=False):
                pick[rs[i]["roi"]] = rs[i]["err"]
        rm.append(macro(pick))
        rw.append(sum(e > TOL * 100 for e in pick.values()))
    print(f"Random abstention, same coverage (200 draws): accepted MAE median {np.median(rm):.2f} "
          f"[10-90%: {np.percentile(rm,10):.2f}-{np.percentile(rm,90):.2f}] | wrong stops median {np.median(rw):.0f} | "
          f"bracket better than {np.mean(np.array(rm) > macro(acc))*100:.0f}% of draws")
    for x in rows:
        print(f"  {x['roi']:30s} sigma {x['sigma']:4s} {x['est_name']:3s} width {x['width']:5.1f}  "
              f"{'ACCEPT ' if x['accept'] else 'abstain'} est {x['est']:5.1f} ref {x['ref']:5.1f} err {x['err']:5.1f}")
    json.dump(rows, open("/home/claude/kws/bracket_results.json", "w"), indent=1)
