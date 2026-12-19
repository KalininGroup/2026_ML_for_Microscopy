"""Locked analysis of the margin confirmation test (protocol: PREREG.md). Reads stats.jsonl, writes summary.json and TABLE.md.

Unit of inference: the material. Observations (windows, renderings) of one material are never treated as independent:
intervals come from a bootstrap that resamples materials, and verdicts count materials.

Usage: python analyze.py --stats stats.jsonl --out summary.json --table TABLE.md
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

THRESH = 0.10
BOOT_SEED = 20261718
N_BOOT = 2000
SETS = {"off_library_ipt": ("M", "U", "O"), "in_range_off_library_ipt": ("M", "U"), "all_ipt": ("L", "M", "U", "O"),
        "unseen_ipt": ("U", "O")}


def auc(score, positive):
    """P(score of a positive > score of a negative), ties 1/2. NaN when a class is empty."""
    score = np.asarray(score, float); positive = np.asarray(positive, bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate observation"
    return rows


def calibrate(rows):
    """Leave-own-material-out thresholds from the in-library group L in the same condition and window:
    tau_loss = largest per-pixel loss, tau_margin = smallest margin. Adds loss_ratio = loss_pp / tau_loss."""
    L = defaultdict(list)
    for r in rows:
        if r["group"] == "L":
            L[(r["cond"], r["window"])].append(r)
    for r in rows:
        ref = [x for x in L[(r["cond"], r["window"])] if x["material"] != r["material"]]
        r["tau_loss"] = max(x["loss_pp"] for x in ref)
        r["tau_margin"] = min(x["margin"] for x in ref)
        r["n_cal"] = len(ref)
        r["loss_ratio"] = r["loss_pp"] / r["tau_loss"]


RULES = {
    "R1_margin_0.10": lambda r: r["margin"] >= THRESH,
    "R2_margin_0.10_and_not_edge": lambda r: r["margin"] >= THRESH and not r["edge"],
    "RC_calibrated_loss": lambda r: r["loss_pp"] <= r["tau_loss"],
    "RM_calibrated_margin": lambda r: r["margin"] >= r["tau_margin"],
    "RA_trust_all": lambda r: True,
}


def rule_table(obs):
    out = {}
    n = len(obs); nw = sum(r["wrong"] for r in obs)
    for name, f in RULES.items():
        t = [r for r in obs if f(r)]; fl = [r for r in obs if not f(r)]
        out[name] = dict(n=n, n_wrong=nw, n_trusted=len(t), wrong_trusted=sum(r["wrong"] for r in t),
                         n_flagged=len(fl), wrong_flagged=sum(r["wrong"] for r in fl),
                         coverage=len(t) / n if n else None,
                         selective_risk=(sum(r["wrong"] for r in t) / len(t)) if t else None,
                         risk_flagged=(sum(r["wrong"] for r in fl) / len(fl)) if fl else None,
                         materials_trusted_wrong=sorted({r["material"] for r in t if r["wrong"]}))
    return out


def matched_coverage(obs, n_trusted):
    """Wrong calls among the n_trusted observations ranked most trustworthy by each score (ties broken by id)."""
    out = {}
    for name, key, sign in (("margin", "margin", -1), ("loss_ratio", "loss_ratio", 1), ("p_near", "p_near", -1)):
        o = sorted(obs, key=lambda r: (sign * r[key], r["id"]))[:n_trusted]
        out[name] = dict(n=len(o), wrong=sum(r["wrong"] for r in o))
    return out


def ranking(obs, rng):
    """Threshold-free ranking of wrong against right calls with a material-cluster bootstrap."""
    def stats(o):
        w = np.array([r["wrong"] for r in o], bool)
        a_m = auc([-r["margin"] for r in o], w); a_c = auc([r["loss_ratio"] for r in o], w)
        a_p = auc([-r["p_near"] for r in o], w)
        return a_m, a_c, a_p, a_m - a_c
    point = stats(obs)
    by = defaultdict(list)
    for r in obs:
        by[r["material"]].append(r)
    keys = sorted(by)
    draws = []
    for _ in range(N_BOOT):
        pick = rng.integers(len(keys), size=len(keys))
        s = stats([r for k in pick for r in by[keys[k]]])
        if np.isfinite(s[0]):
            draws.append(s)
    d = np.array(draws) if draws else np.zeros((0, 4))
    names = ("auc_margin", "auc_loss_ratio", "auc_p_near", "auc_margin_minus_loss")
    out = dict(n=len(obs), n_wrong=int(sum(r["wrong"] for r in obs)), n_materials=len(keys),
               n_materials_with_wrong=len({r["material"] for r in obs if r["wrong"]}), valid_draws=len(draws))
    for i, nm in enumerate(names):
        out[nm] = None if not np.isfinite(point[i]) else point[i]
        out[nm + "_ci95"] = [float(np.percentile(d[:, i], 2.5)), float(np.percentile(d[:, i], 97.5))] if len(d) >= 200 else None
    return out


def per_material(obs):
    by = defaultdict(list)
    for r in obs:
        by[(r["group"], r["material"])].append(r)
    out = []
    for (gname, key), o in sorted(by.items()):
        m = np.array([r["margin"] for r in o])
        out.append(dict(group=gname, material=key, truth_theta=o[0]["truth"][0], n=len(o),
                        n_flag=int((m < THRESH).sum()), flagged_majority=bool((m < THRESH).sum() * 2 >= len(o)),
                        n_wrong=int(sum(r["wrong"] for r in o)), n_edge=int(sum(r["edge"] for r in o)),
                        n_flag_loss=int(sum(r["loss_pp"] > r["tau_loss"] for r in o)),
                        margin_median=float(np.median(m)), margin_min=float(m.min()), margin_max=float(m.max()),
                        loss_ratio_median=float(np.median([r["loss_ratio"] for r in o])),
                        theta_hat=sorted(r["theta_hat"] for r in o)))
    return out


def verdict_k1(rk, rt):
    """Wrong-angle flag. rk = ranking(...), rt = rule_table(...)['R1_margin_0.10']."""
    if rk["n_wrong"] < 5 or rk["n"] - rk["n_wrong"] < 5:
        return "NOT ESTIMABLE"
    base = rk["n_wrong"] / rk["n"]
    risk = rt["selective_risk"]
    lo = rk["auc_margin_ci95"][0] if rk["auc_margin_ci95"] else float("nan")
    if rk["auc_margin"] <= 0.5 or (risk is not None and risk >= base):
        return "REFUTED"
    if rk["auc_margin"] >= 0.75 and lo > 0.5 and risk is not None and risk <= 0.5 * base:
        return "SUPPORTED"
    return "INCONCLUSIVE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="stats.jsonl"); ap.add_argument("--out", default="summary.json")
    ap.add_argument("--table", default="TABLE.md"); ap.add_argument("--expect-rows", type=int, default=None)
    a = ap.parse_args()
    rows = load(a.stats)
    blocks = sorted({(r["block"], r["cond"], r["rep"]) for r in rows})
    per_block = defaultdict(int)
    for r in rows:
        per_block[r["block"]] += 1
    assert len(set(per_block.values())) == 1, f"incomplete block: {dict(per_block)}"
    if a.expect_rows is not None:
        assert len(rows) == a.expect_rows
    calibrate(rows)
    rng = np.random.default_rng(BOOT_SEED)
    S = dict(n_rows=len(rows), blocks=[list(b) for b in blocks], threshold=THRESH, n_boot=N_BOOT, boot_seed=BOOT_SEED,
             conditions={})
    for cond in ("clean", "task"):
        obs = [r for r in rows if r["cond"] == cond]
        if not obs:
            continue
        C = dict(n_obs=len(obs), groups={}, sets={}, materials=per_material(obs))
        for gname in ("L", "M", "U", "O", "Q"):
            o = [r for r in obs if r["group"] == gname]
            mats = [m for m in C["materials"] if m["group"] == gname]
            m = np.array([r["margin"] for r in o])
            C["groups"][gname] = dict(
                n_obs=len(o), n_materials=len(mats), n_flag=int((m < THRESH).sum()), n_wrong=int(sum(r["wrong"] for r in o)),
                n_flag_and_wrong=int(sum((r["margin"] < THRESH) and r["wrong"] for r in o)),
                n_flag_loss=int(sum(r["loss_pp"] > r["tau_loss"] for r in o)),
                materials_flagged_majority=[x["material"] for x in mats if x["flagged_majority"]],
                materials_any_wrong=[x["material"] for x in mats if x["n_wrong"]],
                margin_median=float(np.median(m)), margin_min=float(m.min()), margin_max=float(m.max()),
                loss_pp_median=float(np.median([r["loss_pp"] for r in o])),
                loss_ratio_median=float(np.median([r["loss_ratio"] for r in o])))
        for sname, groups in SETS.items():
            o = [r for r in obs if r["group"] in groups]
            rt = rule_table(o); rk = ranking(o, rng)
            C["sets"][sname] = dict(groups=list(groups), rules=rt, ranking=rk,
                                    matched_coverage_at_R1=matched_coverage(o, rt["R1_margin_0.10"]["n_trusted"]),
                                    K1=verdict_k1(rk, rt["R1_margin_0.10"]))
        # K2 solver flag: matched CT-QMC against the unseen in-range IPT materials
        q2 = [r for r in obs if r["material"] == "qmc_plot2"]; u = [r for r in obs if r["group"] == "U"]
        nq = sum(r["margin"] < THRESH for r in q2)
        nu_flag = len(C["groups"]["U"]["materials_flagged_majority"])
        q_ok = nq * 2 >= len(q2)
        C["K2"] = dict(plot2_flagged=int(nq), plot2_n=len(q2), plot2_flagged_majority=bool(q_ok),
                       U_materials_flagged_majority=nu_flag, U_obs_flagged=int(sum(r["margin"] < THRESH for r in u)), U_n=len(u),
                       plot2_margin_max=float(max(r["margin"] for r in q2)), U_margin_min=float(min(r["margin"] for r in u)),
                       auc_plot2_vs_U_margin=auc([-r["margin"] for r in q2 + u], [True] * len(q2) + [False] * len(u)),
                       auc_plot2_vs_U_loss=auc([r["loss_ratio"] for r in q2 + u], [True] * len(q2) + [False] * len(u)),
                       plot2_flagged_by_loss=int(sum(r["loss_pp"] > r["tau_loss"] for r in q2)),
                       U_obs_flagged_by_loss=int(sum(r["loss_pp"] > r["tau_loss"] for r in u)),
                       condition_verdict="SUPPORTED" if (q_ok and nu_flag <= 1) else ("REFUTED" if (nu_flag >= 3 or not q_ok) else "INCONCLUSIVE"))
        # K3 missing-point flag
        nL, nM, nU = (len(C["groups"][x]["materials_flagged_majority"]) for x in "LMU")
        C["K3"] = dict(L=nL, M=nM, U=nU, met=bool(nU >= 6 and nM >= 6 and nL <= 1))
        # K4 out-of-range blind spot (0.96 and 1.14 cannot be called within tolerance)
        o = [r for r in obs if r["material"] in ("ipt_096_60_80", "ipt_114_60_80")]
        C["K4"] = dict(n=len(o), wrong=int(sum(r["wrong"] for r in o)), trusted_by_R1=int(sum(r["margin"] >= THRESH for r in o)),
                       at_edge=int(sum(r["edge"] for r in o)), trusted_by_loss=int(sum(r["loss_pp"] <= r["tau_loss"] for r in o)),
                       blind_spot=bool(sum(r["margin"] >= THRESH for r in o) * 2 > len(o)))
        S["conditions"][cond] = C
    k2 = [S["conditions"][c]["K2"]["condition_verdict"] for c in S["conditions"]]
    S["K2_overall"] = "SUPPORTED" if all(x == "SUPPORTED" for x in k2) else ("REFUTED" if "REFUTED" in k2 else "INCONCLUSIVE")
    S["K1_primary"] = {c: S["conditions"][c]["sets"]["off_library_ipt"]["K1"] for c in S["conditions"]}
    Path(a.out).write_text(json.dumps(S, indent=1))
    # ---- table
    T = ["# Margin confirmation test: tables (generated by analyze.py)", ""]
    for cond, C in S["conditions"].items():
        T += [f"## Condition `{cond}` ({C['n_obs']} observations)", "",
              "| Group | Materials | Obs | Margin < 0.10 | Wrong angle | Flagged and wrong | Loss above calibrated | Materials flagged (majority) | Margin median [min, max] | Loss / threshold (median) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for gname, G in C["groups"].items():
            T.append(f"| {gname} | {G['n_materials']} | {G['n_obs']} | {G['n_flag']} | {G['n_wrong']} | {G['n_flag_and_wrong']} | {G['n_flag_loss']} | "
                     f"{len(G['materials_flagged_majority'])} | {G['margin_median']:.3f} [{G['margin_min']:.3f}, {G['margin_max']:.3f}] | {G['loss_ratio_median']:.2f} |")
        T += ["", "| Material | Group | True angle | Obs | Margin < 0.10 | Wrong | At edge | Loss flag | Margin median [min, max] | Fitted angles |", "|---|---|---|---|---|---|---|---|---|---|"]
        for m in C["materials"]:
            T.append(f"| {m['material']} | {m['group']} | {m['truth_theta']:.2f} | {m['n']} | {m['n_flag']} | {m['n_wrong']} | {m['n_edge']} | {m['n_flag_loss']} | "
                     f"{m['margin_median']:.3f} [{m['margin_min']:.3f}, {m['margin_max']:.3f}] | {' '.join('%.2f' % t for t in m['theta_hat'])} |")
        for sname, X in C["sets"].items():
            rk = X["ranking"]
            T += ["", f"### Set `{sname}` ({'+'.join(X['groups'])}): {rk['n']} observations, {rk['n_wrong']} wrong, {rk['n_materials']} materials "
                      f"({rk['n_materials_with_wrong']} with a wrong call). K1: {X['K1']}", "",
                  "| Rule | Trusted | Wrong among trusted | Flagged | Wrong among flagged | Coverage | Selective risk |", "|---|---|---|---|---|---|---|"]
            for rn, R in X["rules"].items():
                sr = "n/a" if R["selective_risk"] is None else f"{R['selective_risk']:.3f}"
                T.append(f"| {rn} | {R['n_trusted']} | {R['wrong_trusted']} | {R['n_flagged']} | {R['wrong_flagged']} | {R['coverage']:.3f} | {sr} |")
            f = lambda k: "n/a" if rk[k] is None else (f"{rk[k]:.3f}" + (f" [{rk[k + '_ci95'][0]:.3f}, {rk[k + '_ci95'][1]:.3f}]" if rk[k + "_ci95"] else ""))
            mc_ = X["matched_coverage_at_R1"]
            T += ["", f"AUC wrong vs right: margin {f('auc_margin')}; calibrated loss {f('auc_loss_ratio')}; p_near {f('auc_p_near')}; "
                      f"margin minus loss {f('auc_margin_minus_loss')} (material bootstrap, {rk['valid_draws']} valid draws).",
                  f"Wrong calls among the {mc_['margin']['n']} most trusted: margin {mc_['margin']['wrong']}, calibrated loss {mc_['loss_ratio']['wrong']}, p_near {mc_['p_near']['wrong']}."]
        T += ["", f"K2 (solver flag): {json.dumps(C['K2'])}", "", f"K3 (missing-point flag): {json.dumps(C['K3'])}", "", f"K4 (out-of-range): {json.dumps(C['K4'])}", ""]
    T += [f"K1 primary (off-library IPT): {json.dumps(S['K1_primary'])}; K2 overall: {S['K2_overall']}", ""]
    Path(a.table).write_text("\n".join(T))
    print("K1", S["K1_primary"], "| K2", S["K2_overall"], "| rows", len(rows))


if __name__ == "__main__":
    main()
