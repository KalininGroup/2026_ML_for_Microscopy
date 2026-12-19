"""Applies the decision words of PLAN.md to a cases file. usage: analyze.py results/final_cases.csv results/final_summary.json"""
import csv, json, sys
import numpy as np
SCAN, REV_S, WAIT_S = 512.0, 20.0, 600.0
E, L = "hold early", "hold late"
ALTS = {"wait 10 min, none": ("a wait 10 min", WAIT_S), "wait 10 min, bank V3": ("b wait 10 min + correction", WAIT_S),
        "rate ends": ("c 2 re-visits, straight line, after scan", 2 * REV_S), "revisits after": ("d re-visits every 64 s, after scan", 9 * REV_S),
        "revisits live": ("e re-visits every 64 s, live", 9 * REV_S), "fused bank V3 after": ("f correction + re-visits, after", 9 * REV_S),
        "wait 10 min, 2 re-visits": ("g wait 10 min + 2 re-visits, straight line", WAIT_S + 2 * REV_S)}


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ("D3", "X", "Y", "Z", "cal_dur"): r[k] = float(r[k])
        r["world"], r["prog"] = int(r["world"]), int(r["prog"])
    return rows


def boot(m, B=20000):
    return m[np.random.default_rng(0).integers(0, len(m), (B, len(m)))].mean(1)


def per_world(rows, case, arm, phase):
    v = {}
    for r in rows:
        if r["case"] == case and r["arm"] == arm and r["phase"] == phase: v.setdefault(r["world"], []).append(r["D3"])
    return np.array([np.mean(v[k]) for k in sorted(v)])


def per_case(rows, case, arm, phase):
    d = {(r["world"], r["prog"]): r["D3"] for r in rows if r["case"] == case and r["arm"] == arm and r["phase"] == phase}
    return np.array([d[k] for k in sorted(d)])


def mean_ci(m):
    b = boot(m); return [float(m.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def word_hold(med_r, share_worse, mean_c, mean_u, mean_c_ctrl):
    if med_r > 0.50 or share_worse > 0.25 or mean_c > mean_u: return "BREAKS"
    if med_r <= 0.10 and share_worse <= 0.05 and mean_c <= 2 * mean_c_ctrl: return "HOLDS"
    return "DEGRADES"


def word_cmp(d):
    b = boot(d); lo, hi = np.quantile(b, .025), np.quantile(b, .975)
    return "BETTER" if hi < 0 else ("WORSE" if lo > 0 else "SAME"), [float(d.mean()), float(lo), float(hi)]


def analyse(rows):
    cases = list(dict.fromkeys(r["case"] for r in rows)); ctrl = cases[0]
    cD = {c: per_world(rows, c, "bank V3", E) for c in cases}
    out = {}
    for c in cases:
        U, C = per_case(rows, c, "none", E), per_case(rows, c, "bank V3", E)
        uw, cw = per_world(rows, c, "none", E), per_world(rows, c, "bank V3", E)
        r = C / U
        cal = np.mean([x["cal_dur"] for x in rows if x["case"] == c and x["arm"] == "none" and x["phase"] == E and x["prog"] == 0])
        res = dict(n_cases=len(U), U=mean_ci(uw), C=mean_ci(cw), median_remaining=float(np.median(r)), share_worse=float((C > U).mean()),
                   worst_ratio=float(r.max()), C_vs_control=float(cw.mean() / cD[ctrl].mean()), cal_seconds=float(cal))
        res["word"] = word_hold(res["median_remaining"], res["share_worse"], cw.mean(), uw.mean(), cD[ctrl].mean())
        res["axes_mean_C"] = {a: float(np.mean([x[a] for x in rows if x["case"] == c and x["arm"] == "bank V3" and x["phase"] == E])) for a in "XYZ"}
        res["late"] = dict(U=mean_ci(per_world(rows, c, "none", L)), C=mean_ci(per_world(rows, c, "bank V3", L)))
        res["alternatives"] = {}
        for arm, (label, cost) in ALTS.items():
            aw = per_world(rows, c, arm, E)
            w, d = word_cmp(cw - aw)
            res["alternatives"][label] = dict(error=mean_ci(aw), extra_seconds_per_scan=cost, correction_minus_alt=d, correction_is=w)
        out[c] = res
    return out


if __name__ == "__main__":
    rows = load(sys.argv[1]); out = analyse(rows)
    c0 = next(iter(out)); g = out[c0]
    out["_gate"] = dict(control_U=g["U"][0], control_C=g["C"][0], valid=bool(85 <= g["U"][0] <= 135 and 4.0 <= g["C"][0] <= 9.5))
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("%-62s %7s %7s %6s %6s %6s  %s" % ("case", "U nm", "C nm", "medR", "worse", "C/C0", "word"))
    for c, v in out.items():
        if c.startswith("_"): continue
        print("%-62s %7.1f %7.2f %6.3f %6.3f %6.2f  %s" % (c, v["U"][0], v["C"][0], v["median_remaining"], v["share_worse"], v["C_vs_control"], v["word"]))
    print(out["_gate"])
