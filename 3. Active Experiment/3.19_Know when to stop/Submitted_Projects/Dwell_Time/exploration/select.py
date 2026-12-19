"""Nested, specimen-held-out selection of a measurement configuration.

Primary rule (declared before looking at test results): pick the configuration with the
lowest macro MAE over the two training specimens. Secondary rule, reported alongside:
lowest worst-specimen training MAE (minimax), which favours configurations that transfer.
"""
import json
import numpy as np

C = json.load(open("/home/claude/kws/measure_cache.json"))
F = json.load(open("/home/claude/kws/features.json"))
REF = F["ref"]
SPEC = {r["roi"]: r["specimen"] for r in F["regions"]}
ROIS = list(REF)
SPECS = sorted(set(SPEC.values()))


def spec_mae(cfg, view, rois):
    per = {}
    for r in rois:
        per.setdefault(SPEC[r], []).append(abs(C[r][view][cfg] - REF[r]) * 100)
    return {s: float(np.mean(v)) for s, v in per.items()}


def select(view, rule="mean"):
    cfgs = list(C[ROIS[0]][view])
    rows = []
    for s in SPECS:
        train = [r for r in ROIS if SPEC[r] != s]
        test = [r for r in ROIS if SPEC[r] == s]
        agg = (lambda d: np.mean(list(d.values()))) if rule == "mean" else (lambda d: max(d.values()))
        scores = {c: agg(spec_mae(c, view, train)) for c in cfgs}
        best = min(scores, key=scores.get)
        test_err = spec_mae(best, view, test)[s]
        # where would the chosen config rank on the test specimen among all configs?
        tr = sorted(cfgs, key=lambda c: spec_mae(c, view, test)[s])
        rows.append(dict(test=s, cfg=best, train_score=scores[best], test_mae=test_err,
                         test_rank=tr.index(best) + 1, n_cfg=len(cfgs),
                         per_roi={r: round((C[r][view][best] - REF[r]) * 100, 1) for r in test}))
    return rows


if __name__ == "__main__":
    for view in ["bse_low", "bse_high", "se_low"]:
        for rule in ["mean", "minimax"]:
            rows = select(view, rule)
            mac = np.mean([r["test_mae"] for r in rows])
            print(f"\n{view:9s} rule={rule:8s} held-out macro MAE = {mac:5.2f} pp")
            for r in rows:
                print(f"   test {r['test']:11s} cfg {r['cfg']:20s} train {r['train_score']:5.2f}  "
                      f"test {r['test_mae']:5.2f}  rank {r['test_rank']}/{r['n_cfg']}  {r['per_roi']}")
