"""Runs code written by the designer (Claude) in a separate process, ONLY with training data.

Modes:
  analyze  <code.py> <data.json> <out.json>  → runs the code with `episodes` (fold data) and captures stdout.
  evaluate <code.py> <data.json> <out.json>  → the policy (fit/act) in cross-validation within the
                                               two training specimens (fit on one, evaluate on the other).
There are no held-out specimen labels in data.json: design_policy.fold_data() builds it.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import traceback
from collections import defaultdict

TOL_PP = 5.0
OK, WRONG = 1.0, -2.0
LAM = 0.1


class Budget(Exception):
    pass


def public_episode(ep):
    """What the policy sees in `act`: metadata and costs, never segmentations or the reference."""
    return {k: ep[k] for k in ("sem", "kv", "etching", "kind", "specimen_state", "condition_seen_by_segmenter",
                               "lam")} | {"views": {v: {"cost_units": d["cost_units"]} for v, d in ep["views"].items()}}


def run_policy(ns, state, ep):
    """Returns (decision, requested views, cost in C units)."""
    requested = ["bse_low"]

    def observe(view):
        if view not in ep["views"]:
            raise ValueError(f"view {view} not available in this episode")
        if view not in requested:
            requested.append(view)
        s = ep["views"][view]
        return {k: s[k] for k in ("fraction", "fraction_std", "fraction_soft", "uncertain_px")}

    d = ns["act"](state, public_episode(ep), observe)
    if not isinstance(d, dict) or d.get("action") not in ("accept", "abstain"):
        raise ValueError(f"act must return {{'action': 'accept'|'abstain', 'fraction': float}}, got {d!r}")
    cost = sum(ep["views"][v]["cost_units"] for v in requested)
    if d["action"] == "accept":
        f = float(d["fraction"])
        if not 0.0 <= f <= 1.0:
            raise ValueError("accepted fraction must be in [0, 1]")
        d = {"action": "accept", "fraction": f}
    return d, requested, cost


def score(d, ref, cost):
    u = 0.0
    if d["action"] == "accept":
        u = OK if abs(d["fraction"] - ref) * 100 <= TOL_PP else WRONG
    return u - LAM * cost


def summarize(recs):
    n = len(recs)
    acc = [r for r in recs if r["accept"]]
    return {"n": n, "utility@0.1": round(sum(r["u"] for r in recs) / n, 4),
            "coverage": round(len(acc) / n, 3),
            "wrong_stop_rate": round(sum(r["wrong"] for r in recs) / n, 3),
            "mean_cost_units": round(sum(r["cost"] for r in recs) / n, 3),
            "mae_accepted_pp": round(sum(r["err"] for r in acc) / len(acc), 2) if acc else None}


def evaluate(ns, episodes):
    specs = sorted({e["specimen_state"] for e in episodes})
    out = {"protocol": "fit on one training specimen, evaluate on the other, both directions; "
                       "macro-average over the two evaluation specimens", "by_eval_specimen": {}}
    allrecs = defaultdict(list)
    for test_s in specs:
        train = [e for e in episodes if e["specimen_state"] != test_s]
        test = [e for e in episodes if e["specimen_state"] == test_s]
        state = ns["fit"](train)
        pol = defaultdict(list)
        for e in test:
            ref = e["reference_fraction"]
            for name in ("policy", "always_low", "always_high"):
                if name == "policy":
                    d, req, cost = run_policy(ns, state, e)
                else:
                    v = "bse_high" if name == "always_high" and "bse_high" in e["views"] else "bse_low"
                    d = {"action": "accept", "fraction": e["views"][v]["fraction"]}
                    cost = e["views"]["bse_low"]["cost_units"] + (e["views"][v]["cost_units"] if v != "bse_low" else 0)
                    req = sorted({"bse_low", v})
                acc = d["action"] == "accept"
                err = abs(d["fraction"] - ref) * 100 if acc else None
                pol[name].append({"accept": acc, "err": err, "wrong": acc and err > TOL_PP, "cost": cost,
                                  "u": score(d, ref, cost), "sem": e["sem"], "kv": e["kv"],
                                  "n_views": len(req)})
        out["by_eval_specimen"][test_s] = {k: summarize(v) for k, v in pol.items()}
        for k, v in pol.items():
            allrecs[k].append(v)
    macro = {}
    for k, per in allrecs.items():
        ss = [summarize(v) for v in per]
        macro[k] = {m: (round(sum(s[m] for s in ss if s[m] is not None) / max(1, sum(s[m] is not None for s in ss)), 4))
                    for m in ("utility@0.1", "coverage", "wrong_stop_rate", "mean_cost_units", "mae_accepted_pp")}
    out["macro"] = macro
    br = {}
    for key in ("sem", "kv"):
        g = defaultdict(list)
        for per in allrecs["policy"]:
            for r in per:
                g[r[key]].append(r)
        br[key] = {str(k): summarize(v) for k, v in sorted(g.items())}
    out["policy_breakdown"] = br
    return out


def main():
    mode, code_p, data_p, out_p = sys.argv[1:5]
    code = open(code_p, encoding="utf-8").read()
    episodes = json.load(open(data_p, encoding="utf-8"))
    buf = io.StringIO()
    res = {}
    try:
        with contextlib.redirect_stdout(buf):
            if mode == "analyze":
                ns = {"episodes": episodes}
                exec(compile(code, "<analyze>", "exec"), ns)
            else:
                ns = {}
                exec(compile(code, "<policy>", "exec"), ns)
                if "fit" not in ns or "act" not in ns:
                    raise ValueError("the code must define fit(train_episodes) and act(state, episode, observe)")
                res["evaluation"] = evaluate(ns, episodes)
    except Exception:  # noqa: BLE001 — the error is returned to the designer
        res["error"] = traceback.format_exc(limit=4)[-3000:]
    res["stdout"] = buf.getvalue()[-6000:]
    json.dump(res, open(out_p, "w", encoding="utf-8"), indent=1, default=str)


if __name__ == "__main__":
    main()
