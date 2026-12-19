"""Acquisition policies on the specimen-held-out folds.

Estimators (parameters chosen inside the training specimens of each fold):
  E_low  : Otsu on bse_low blurred at sigma (micrometres) in SIG_LOW
  E_high : dark AND NOT large-textured-patch on bse_high, (window, opening radius) in DS_CFG
Cheap warning signals, computed from images already acquired (no labels):
  s_scale : |fraction at 0.3 um - fraction at 0.65 um| on bse_low  (free)
  s_spread: width of the dark-class intensity distribution relative to the class gap (free)
  s_se    : |E_low(bse) - E_low(se_low)|; needs se_low, charged at its dwell cost
Policies: always low, always high, top-k upgrade by a signal (batch, budget k per specimen),
sequential threshold gate (threshold chosen on training specimens), random matched (20 seeds),
and an oracle (upgrades the ROIs where the upgrade helps most; a ceiling, not a method).
"""
import json
import numpy as np
import cv2
from skimage.filters import threshold_otsu
from physscale import load_f, pixel_sizes, DATA

PH = json.load(open("/home/claude/kws/phys_cache.json"))
DS = json.load(open("/home/claude/kws/darksmooth2_cache.json"))
F = json.load(open("/home/claude/kws/features.json"))
REF, COST = F["ref"], F["cost"]
SPEC = {r["roi"]: r["specimen"] for r in F["regions"]}
ROIS = list(REF)
SPECS = sorted(set(SPEC.values()))
SIG_LOW = ["G0.3", "G0.45", "G0.65", "G1.0"]
DS_CFG = [k for k in DS[ROIS[0]]["bse_high"] if k.startswith("dsp_")]
TOL = 5.0


def spread_signal():
    px = pixel_sizes()
    out = {}
    for r in ROIS:
        im = load_f(r, "bse_low")
        sm = cv2.GaussianBlur(im, (0, 0), 0.45 / px[(r, "bse_low")])
        t = threshold_otsu(sm)
        a, b = sm[sm < t], sm[sm >= t]
        out[r] = float(a.std() / (b.mean() - a.mean() + 1e-6))
    return out


SPREAD = spread_signal()


def signals(r, k_low):
    return dict(
        s_scale=abs(PH[r]["bse_low"]["G0.3"] - PH[r]["bse_low"]["G0.65"]),
        s_spread=SPREAD[r],
        s_se=abs(PH[r]["bse_low"][k_low] - PH[r]["se_low"][k_low]),
    )


def choose(train):
    k_low = min(SIG_LOW, key=lambda k: macro_err({r: PH[r]["bse_low"][k] for r in train}, train))
    k_high = min(DS_CFG, key=lambda k: macro_err({r: DS[r]["bse_high"][k] for r in train}, train))
    return k_low, k_high


def macro_err(est, rois):
    per = {}
    for r in rois:
        per.setdefault(SPEC[r], []).append(abs(est[r] - REF[r]) * 100)
    return float(np.mean([np.mean(v) for v in per.values()]))


def macro(vals, rois):
    per = {}
    for r in rois:
        per.setdefault(SPEC[r], []).append(vals[r])
    return float(np.mean([np.mean(v) for v in per.values()]))


def evaluate(decide, extra_cost=None):
    """decide(fold_info) -> set of ROIs to upgrade in that held-out specimen."""
    est, cost, up_all, rows = {}, {}, set(), []
    for s in SPECS:
        train = [r for r in ROIS if SPEC[r] != s]
        test = [r for r in ROIS if SPEC[r] == s]
        k_low, k_high = choose(train)
        up = decide(dict(s=s, train=train, test=test, k_low=k_low, k_high=k_high))
        up_all |= set(up)
        for r in test:
            est[r] = DS[r]["bse_high"][k_high] if r in up else PH[r]["bse_low"][k_low]
            cost[r] = COST[r]["bse_low"] + (COST[r]["bse_high"] if r in up else 0) + \
                (extra_cost(r) if extra_cost else 0)
            rows.append(dict(roi=r, upgraded=r in up, est=est[r], ref=REF[r], k_low=k_low, k_high=k_high,
                             err=(est[r] - REF[r]) * 100, **signals(r, k_low)))
    err = {r: abs(est[r] - REF[r]) * 100 for r in ROIS}
    return dict(mae=macro(err, ROIS), cost=macro(cost, ROIS), n_up=len(up_all),
                within=sum(e <= TOL for e in err.values()), rows=rows)


def topk(signal, k):
    def d(f):
        sc = {r: signals(r, f["k_low"])[signal] for r in f["test"]}
        return sorted(f["test"], key=lambda r: -sc[r])[:k]
    return d


def random_k(k, seed):
    def d(f):
        rng = np.random.default_rng(seed + 1000 * SPECS.index(f["s"]))
        return list(rng.choice(f["test"], k, replace=False)) if k else []
    return d


def oracle_k(k):
    def d(f):
        gain = {r: abs(PH[r]["bse_low"][f["k_low"]] - REF[r]) - abs(DS[r]["bse_high"][f["k_high"]] - REF[r])
                for r in f["test"]}
        return sorted(f["test"], key=lambda r: -gain[r])[:k]
    return d


def sequential(signal):
    """Threshold chosen on training specimens (cross-fitted estimators), then applied per ROI."""
    def d(f):
        train = f["train"]
        # cross-fit: estimators for each training specimen chosen on the other training specimen
        gains, sig = {}, {}
        for s2 in sorted({SPEC[r] for r in train}):
            inner = [r for r in train if SPEC[r] != s2]
            kl, kh = choose(inner)
            for r in train:
                if SPEC[r] == s2:
                    gains[r] = abs(PH[r]["bse_low"][kl] - REF[r]) - abs(DS[r]["bse_high"][kh] - REF[r])
                    sig[r] = signals(r, kl)[signal]
        cands = sorted(set(sig.values())) + [np.inf]
        # minimise training MAE: upgrade where signal >= tau; ties -> fewer upgrades
        def tr_err(tau):
            return np.mean([abs(PH[r]["bse_low"][f["k_low"]] - REF[r]) * 100 - (gains[r] * 100 if sig[r] >= tau else 0)
                            for r in train])
        tau = min(cands, key=lambda t: (tr_err(t), -t if np.isfinite(t) else -1e9))
        return [r for r in f["test"] if signals(r, f["k_low"])[signal] >= tau]
    return d


if __name__ == "__main__":
    se_cost = lambda r: COST[r]["se_low"]
    print("Fixed policies")
    for name, d, ec in [("always low", lambda f: [], None), ("always high", lambda f: f["test"], None),
                        ("sequential s_scale", sequential("s_scale"), None),
                        ("sequential s_spread", sequential("s_spread"), None),
                        ("sequential s_se (+se_low cost)", sequential("s_se"), se_cost)]:
        r = evaluate(d, ec)
        print(f"  {name:34s} MAE {r['mae']:5.2f} pp  cost {r['cost']/1e6:5.2f} M  upgrades {r['n_up']:2d}  within5 {r['within']}/12")
    print("\nBudget curve (k upgrades per specimen, of 4)")
    curve = {}
    for k in range(5):
        line = {}
        for sname in ["s_scale", "s_spread", "s_se"]:
            line[sname] = evaluate(topk(sname, k), se_cost if sname == "s_se" else None)["mae"]
        rnd = [evaluate(random_k(k, sd))["mae"] for sd in range(20)]
        line["random_median"], line["random_lo"], line["random_hi"] = np.median(rnd), np.percentile(rnd, 10), np.percentile(rnd, 90)
        line["oracle"] = evaluate(oracle_k(k))["mae"]
        line["cost"] = evaluate(topk("s_scale", k))["cost"]
        curve[k] = line
        print(f"  k={k} cost {line['cost']/1e6:5.2f} M | scale {line['s_scale']:5.2f} spread {line['s_spread']:5.2f} "
              f"se {line['s_se']:5.2f} | random median {line['random_median']:5.2f} "
              f"[{line['random_lo']:.2f}-{line['random_hi']:.2f}] | oracle {line['oracle']:5.2f}")
    full = evaluate(lambda f: f["test"])
    print("\nPer-ROI (always high vs always low)")
    low = {r["roi"]: r for r in evaluate(lambda f: [])["rows"]}
    for r in full["rows"]:
        print(f"  {r['roi']:30s} low err {low[r['roi']]['err']:+6.1f}  high err {r['err']:+6.1f}  "
              f"scale {r['s_scale']:.3f} spread {r['s_spread']:.3f} se {r['s_se']:.3f}  [{r['k_low']},{r['k_high']}]")
    json.dump({str(k): v for k, v in curve.items()}, open("/home/claude/kws/curve.json", "w"), indent=1, default=float)
