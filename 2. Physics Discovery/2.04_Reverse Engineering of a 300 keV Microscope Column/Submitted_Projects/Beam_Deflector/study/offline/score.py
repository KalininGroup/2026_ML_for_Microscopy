"""Offline excerpt from EDMORE commit 324595b30937f25ed0a83df09bc4f7fa627252bd.
vendor/talos-twin/tem_twin3/column_oracle/score.py, lines 37-64.
Copyright 2026 the EDMORE contributors. See LICENSE and NOTICE.
Adapted 16 December 2026. Keep only prior_sigma and score. Remove the
oracle import and CLI. Supply the published prior SDs locally.
"""
PRIOR = dict(z_mm=2., half_width_rel=.15, gain=.05, hysteresis=.002,
             deflector_gain_rel=.1, rotation_deg=5.)

def prior_sigma(key, nominal):
    return {"z_mm": PRIOR["z_mm"], "half_width_mm": PRIOR["half_width_rel"] * nominal.get("half_width_mm", 1.0),
            "gain": PRIOR["gain"], "hysteresis": PRIOR["hysteresis"],
            "gain_mT_per_unit": PRIOR["deflector_gain_rel"] * nominal.get("gain_mT_per_unit", 0.1),
            "rotation_deg": PRIOR["rotation_deg"]}[key]


def score(sub: dict, truth: dict, nominal: dict) -> dict:
    rows, acc, itv = [], [], []
    est = sub.get("estimates", {})
    for el, params in truth.items():
        for key, true in params.items():
            sp = prior_sigma(key, nominal.get(el, {}))
            e = est.get(el, {}).get(key)
            if e is None:
                a = i = 0.0
                err = None
            else:
                v, s = (float(e[0]), abs(float(e[1]))) if isinstance(e, (list, tuple)) else (float(e), 0.0)
                err = v - true
                a = max(0.0, 1.0 - abs(err) / sp)
                IS = 4 * s + 40 * max(0.0, abs(err) - 2 * s)
                i = 1.0 / (1.0 + IS / (4 * sp))
            acc.append(a); itv.append(i)
            rows.append(dict(parameter="%s.%s" % (el, key), truth=true, error=err, prior_sigma=sp, accuracy=a,
                             interval=i, claimed=sub.get("identifiability", {}).get("%s.%s" % (el, key))))
    total = 0.6 * sum(acc) / len(acc) + 0.4 * sum(itv) / len(itv)
    return dict(total=total, accuracy=sum(acc) / len(acc), interval=sum(itv) / len(itv), rows=rows)
