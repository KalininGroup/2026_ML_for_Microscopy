"""Organizer-style audit of the 124 unused BSE pairs, rebuilt only from saved predictions.

Used by reproduce.py and by the notebook. Writes (all derived from full_test/results/per_image.json):
  decision_trace_124.csv   one row per pair: both errors, both costs, the rule's action, helped / hurt / wasted
  per_specimen_macro.csv   per specimen, mean of the 3 specimens, and pooled rows for every policy
  failure_diagnostics.json gate slopes, raw disagreement vs fitted risk, unanimous collapse, post-hoc |BSE-SE| check

Cost unit: dwell time x 1024^2 pixels, in million microseconds (M us), as in the frozen test.
Wrong stop = accepted answer more than 5 pp off. Two denominators: of all pairs and of accepted pairs.
IoU is averaged over ACCEPTED pairs only (the image the rule finally used). The training mean takes no image (cost 0, no IoU).
"""
import collections, csv, json
from pathlib import Path
import numpy as np

SPEC = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
TOL = 5.0
PX = 1024 ** 2
POLICIES = ["quick", "rule", "slow", "slow_at_5kV_posthoc", "training_mean"]
LABEL = {"quick": "Always quick", "rule": "Current rule (S0)", "slow": "Always slow",
         "slow_at_5kV_posthoc": "Post-hoc: slow at 5 kV, quick otherwise", "training_mean": "Training mean (no image)",
         "random": "Random, same slow count and refusals (expected)", "F": "Rule + familiarity line (F)", "C": "Rule + familiarity alarm (C)"}


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    a, b = x[y], x[~y]
    return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()) if y.any() and (~y).any() else float("nan")


def training_means(rows):
    """Mean true carbide share of the 8 known regions of the OTHER two specimens (the networks' training data)."""
    t = {r["roi"]: r["t"] for r in rows if r["det"] == "BSE" and r["known"]}
    assert len(t) == 12
    return {s: float(np.mean([v for k, v in t.items() if not k.startswith(s)])) for s in SPEC}


def policies(rows, U, prim, con):
    """Every policy as arrays over the 124 pairs: slow (extra image taken), acc (answer given), err, iou, cost."""
    L = [v["low"] for _, v in U]
    H = [v["high"] for _, v in U]
    e = np.array([[a["err"], b["err"]] for a, b in zip(L, H)])
    iou = np.array([[a.get("iou", np.nan), b.get("iou", np.nan)] for a, b in zip(L, H)])
    c = np.array([[a["dwell"], b["dwell"]] for a, b in zip(L, H)]) * PX
    sp = np.array([a["specimen"] for a in L])
    n = len(U)
    tm = training_means(rows)
    out = {}
    def mk(slow, acc, err=None, io=None, cost=None):
        slow = np.asarray(slow, bool)
        return dict(slow=slow, acc=np.asarray(acc, bool),
                    err=np.where(slow, e[:, 1], e[:, 0]) if err is None else err,
                    iou=np.where(slow, iou[:, 1], iou[:, 0]) if io is None else io,
                    cost=c[:, 0] + slow * c[:, 1] if cost is None else cost)
    out["quick"] = mk(np.zeros(n, bool), np.ones(n, bool))
    out["rule"] = mk(prim["rule"]["u"], prim["rule"]["a"])
    out["F"] = mk(prim["F"]["u"], prim["F"]["a"])
    out["C"] = mk(prim["C"]["u"], prim["C"]["a"])
    out["slow"] = mk(np.ones(n, bool), np.ones(n, bool))
    out["slow_at_5kV_posthoc"] = mk(np.array([kv == 5 for _, kv in con]), np.ones(n, bool))
    out["training_mean"] = mk(np.zeros(n, bool), np.ones(n, bool),
                              err=np.array([abs(tm[s] - x["low"]["t"]) for s, (_, x) in zip(sp, U)]),
                              io=np.full(n, np.nan), cost=np.zeros(n))
    return out, sp, e, c, tm


def metrics(p, mask):
    """Numbers of one policy on the pairs in `mask`."""
    a = p["acc"] & mask
    n, na = int(mask.sum()), int(a.sum())
    wrong = int((a & (p["err"] > TOL)).sum())
    return dict(n=n, n_accepted=na, n_wrong=wrong,
                coverage=na / n,
                mae=float(p["err"][a].mean()) if na else float("nan"),
                wrong_of_all=wrong / n,
                wrong_of_accepted=wrong / na if na else float("nan"),
                iou=float(np.nanmean(p["iou"][a])) if na and not np.all(np.isnan(p["iou"][a])) else float("nan"),
                cost=float(p["cost"][mask].mean()))


def random_expectation(e, c, rule_slow, rule_acc):
    """Exact expectation when the rule's numbers (accepted-quick, accepted-after-slow, total slow images) are placed at random."""
    nl, nh = int((rule_acc & ~rule_slow).sum()), int((rule_acc & rule_slow).sum())
    n_acc = nl + nh
    return dict(n=len(e), n_accepted=n_acc, n_slow=int(rule_slow.sum()),
                mae=(nl * e[:, 0].mean() + nh * e[:, 1].mean()) / n_acc,
                n_wrong=nl * float((e[:, 0] > TOL).mean()) + nh * float((e[:, 1] > TOL).mean()),
                cost=float(c[:, 0].mean() + rule_slow.sum() / len(e) * c[:, 1].mean()))


def effect(q_err, s_err):
    """Did the extra slow image help? wasted = the quick answer was already within 5 pp and so was the slow one."""
    if q_err <= TOL and s_err <= TOL:
        return "wasted"
    return "helped" if s_err < q_err else "hurt"


def write_trace(path, U, con, pol, e, c, tm):
    rule, five = pol["rule"], pol["slow_at_5kV_posthoc"]
    cols = ["region", "specimen", "sem", "kv", "quick_error_pp", "slow_error_pp", "quick_cost_M_us", "slow_extra_cost_M_us",
            "S0_quick_pp", "risk_quick_pp", "risk_slow_pp", "quick_iou", "slow_iou",
            "rule_action", "rule_accepted", "rule_final_error_pp", "rule_wrong_stop", "rule_cost_M_us",
            "upgrade_effect", "refusal_verdict", "slow_at_5kV_posthoc_takes_slow", "training_mean_error_pp"]
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, ((key, pair), (sem, kv)) in enumerate(zip(U, con)):
            lo, hi = pair["low"], pair["high"]
            up, ac = bool(rule["slow"][i]), bool(rule["acc"][i])
            fin = float(rule["err"][i])
            eff = effect(e[i, 0], e[i, 1]) if up else "no_upgrade"
            ref = "" if ac else ("refusal_needed" if fin > TOL else "refusal_unneeded")
            w.writerow([key[0], lo["specimen"], sem, kv, *(round(float(x), 6) for x in (e[i, 0], e[i, 1], c[i, 0], c[i, 1], lo["S0"], lo["risk0"], hi["risk0"])),
                        round(float(lo.get("iou", np.nan)), 6), round(float(hi.get("iou", np.nan)), 6),
                        "slow" if up else "quick", int(ac), round(fin, 6), int(ac and fin > TOL), round(float(rule["cost"][i]), 6),
                        eff, ref, int(five["slow"][i]), round(float(pol["training_mean"]["err"][i]), 6)])


def write_specimen_table(path, pol, sp, e, c):
    rows = []
    fields = ["n", "n_accepted", "n_wrong", "coverage_pct", "mae_pp", "wrong_of_all_pct", "wrong_of_accepted_pct", "iou_accepted_only", "cost_M_us"]
    def row(who, name, m):
        pct = lambda v: "" if np.isnan(v) else round(100 * v, 4)
        num = lambda v: "" if np.isnan(v) else round(v, 4)
        return [who, name, m["n"], m["n_accepted"], m["n_wrong"] if isinstance(m["n_wrong"], int) else round(m["n_wrong"], 2), pct(m["coverage"]), num(m["mae"]),
                pct(m["wrong_of_all"]), pct(m["wrong_of_accepted"]), num(m["iou"]), num(m["cost"])]
    for name in POLICIES:
        per = {s: metrics(pol[name], sp == s) for s in SPEC}
        for s in SPEC:
            rows.append(row(s, name, per[s]))
        nm = lambda v: float("nan") if np.all(np.isnan(v)) else float(np.nanmean(v))
        mac = {k: nm([per[s][k] for s in SPEC]) for k in ("coverage", "mae", "wrong_of_all", "wrong_of_accepted", "iou", "cost")}
        mac.update(n=sum(per[s]["n"] for s in SPEC), n_accepted=sum(per[s]["n_accepted"] for s in SPEC), n_wrong=sum(per[s]["n_wrong"] for s in SPEC))
        rows.append(row("MEAN_OF_3_SPECIMENS", name, mac))
        rows.append(row("POOLED_124", name, metrics(pol[name], np.ones(len(sp), bool))))
    r = random_expectation(e, c, pol["rule"]["slow"], pol["rule"]["acc"])
    rows.append(["POOLED_124", "random_same_slow_count", r["n"], r["n_accepted"], round(r["n_wrong"], 2), round(100 * r["n_accepted"] / r["n"], 4), round(r["mae"], 4),
                 round(100 * r["n_wrong"] / r["n"], 4), round(100 * r["n_wrong"] / r["n_accepted"], 4), "", round(r["cost"], 4)])
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["specimen", "policy"] + fields)
        w.writerows(rows)
    return rows


def rebuild_from_trace(path):
    """Headline numbers recomputed from decision_trace_124.csv alone (independent of the arrays above)."""
    T = list(csv.DictReader(Path(path).open()))
    f = lambda k: np.array([float(r[k]) for r in T])
    q, s = f("quick_error_pp"), f("slow_error_pp")
    c0, c1 = f("quick_cost_M_us"), f("slow_extra_cost_M_us")
    rs = np.array([r["rule_action"] == "slow" for r in T])
    ra = f("rule_accepted").astype(bool)
    k5 = f("slow_at_5kV_posthoc_takes_slow").astype(bool)
    tm = f("training_mean_error_pp")
    def pack(err, acc, cost):
        n_a = int(acc.sum())
        return dict(n=len(T), n_accepted=n_a, mae=float(err[acc].mean()), cov=n_a / len(T), wrong=int((err[acc] > TOL).sum()), cost=float(cost.mean()))
    out = {"quick": pack(q, np.ones(len(T), bool), c0),
           "slow": pack(s, np.ones(len(T), bool), c0 + c1),
           "rule": pack(np.where(rs, s, q), ra, c0 + rs * c1),
           "slow_at_5kV_posthoc": pack(np.where(k5, s, q), np.ones(len(T), bool), c0 + k5 * c1),
           "training_mean": pack(tm, np.ones(len(T), bool), np.zeros(len(T)))}
    nl, nh = int((ra & ~rs).sum()), int((ra & rs).sum())
    out["random"] = dict(n_accepted=nl + nh, mae=(nl * q.mean() + nh * s.mean()) / (nl + nh), wrong=nl * float((q > TOL).mean()) + nh * float((s > TOL).mean()),
                         cost=float(c0.mean() + rs.sum() / len(T) * c1.mean()))
    eff = collections.Counter(r["upgrade_effect"] for r in T)
    out["effects"] = dict(eff)
    out["refusals"] = dict(collections.Counter(r["refusal_verdict"] for r in T if r["refusal_verdict"]))
    return out


def diagnostics(rows, U, pol):
    """Why the rule failed: gate slopes, raw vs fitted disagreement, unanimous collapse, post-hoc detector cross-check."""
    gates = {}
    for s in SPEC:
        x = np.array([r["S0"] for r in rows if r["specimen"] == s])
        y = np.array([r["risk0"] for r in rows if r["specimen"] == s])
        b, a = np.polyfit(x, y, 1)          # risk0 = a + b * S0 exactly (per-specimen line stored in per_image.json)
        gates[s] = dict(a_pp=float(a), b=float(b), S0_that_triggers_upgrade_pp=float((TOL - a) / b))
    sp = np.array([x["low"]["specimen"] for _, x in U])
    rule = pol["rule"]
    for s in SPEC:
        m = sp == s
        gates[s].update(n_pairs=int(m.sum()), n_upgrades=int((rule["slow"] & m).sum()), n_refused=int((~rule["acc"] & m).sum()),
                        n_accepted=int((rule["acc"] & m).sum()), n_wrong_accepts=int((rule["acc"] & m & (rule["err"] > TOL)).sum()),
                        max_quick_S0_on_124_pairs_pp=float(max(x["low"]["S0"] for (_, x), t in zip(U, m) if t)))
    bs = [gates[s]["b"] for s in SPEC]
    q0 = np.array([x["low"]["S0"] for _, x in U])
    r0 = np.array([x["low"]["risk0"] for _, x in U])
    eq = np.array([x["low"]["err"] for _, x in U])
    out = dict(gate=gates, slope_ratio_max_over_min=float(max(bs) / min(bs)),
               auc_quick_error_gt3=dict(raw_S0=auc(q0, eq > 3), fitted_risk0=auc(r0, eq > 3)),
               auc_quick_error_gt5=dict(raw_S0=auc(q0, eq > 5), fitted_risk0=auc(r0, eq > 5)))
    # Unanimous collapse: wrong accepts taken straight from the quick image where the ensemble predicts almost no carbide
    by = {}
    for r in rows:
        by[(r["det"], r["roi"], r["sem"], r["kv"], r["dwell_cat"])] = r
    coll = []
    for i, (key, pair) in enumerate(U):
        lo = pair["low"]
        if rule["acc"][i] and not rule["slow"][i] and lo["err"] > TOL and lo["f"] < 2.0 and lo["t"] > 15:
            se = by.get(("SE", key[0], key[1], key[2], "low"))
            coll.append(dict(region=key[0], sem=key[1], kv=key[2], reference_pct=lo["t"], ensemble_mean_pct=lo["f"], S0_pp=lo["S0"],
                             risk_pp=lo["risk0"], quick_error_pp=lo["err"], iou=lo["iou"], slow_error_pp=pair["high"]["err"],
                             se_low_error_pp=se["err"] if se else None))
    out["unanimous_collapse_wrong_accepts"] = coll
    # Post-hoc idea only (found after seeing results): |BSE quick - SE quick| disagreement as a warning
    d, y = [], []
    for key, pair in U:
        se = by.get(("SE", key[0], key[1], key[2], "low"))
        if se:
            d.append(abs(pair["low"]["f"] - se["f"]))
            y.append(pair["low"]["err"])
    d, y = np.array(d), np.array(y)
    out["posthoc_bse_vs_se"] = dict(note="POST-HOC IDEA ONLY, found after seeing the results; not a result and not a rule", n_pairs_with_se_quick=len(d),
                                    auc_quick_error_gt5=auc(d, y > 5), auc_quick_error_gt3=auc(d, y > 3))
    return out
