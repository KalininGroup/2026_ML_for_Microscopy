"""1.9 targeted fixes for the failures left after combine.py, applied to its saved outputs (no refitting).
Rule A (from the challenge statement, not tuned): defocus lies in [-150, -20] nm. If the combined answer is more than
  TOL nm outside, our fitter has hit its alias (about -156 nm with ~0.5 nm astigmatism); take the bias-corrected
  reference fit if it lies inside the range, otherwise clamp to the range edge.
Rule B (set on s0 only, checked on held-out s1): when our fit and the reference agree on defocus within 3 nm but
  ours reports at least AST_GAP nm less astigmatism, keep the defocus and take the reference's astigmatism and axis.
Usage: python rangefix.py            -> scores s0 / s1 before and after (official per-case formula)
       python rangefix.py real       -> writes comb_real_fixed.json and predictions_fixed.csv (predictions.csv untouched)"""
import csv, json, sys
import numpy as np
from score import case_score
BIAS, LO, HI, TOL, AST_GAP = 1.11, -150.0, -20.0, 2.0, 3.0


def fix(c, r, rules="AB"):
    c = dict(c); rc = dict(defocus_nm=r["defocus_nm"] + BIAS, astigmatism_nm=r["astigmatism_nm"], astigmatism_deg=r["astigmatism_deg"])
    why = None
    if "A" in rules and not (LO - TOL <= c["defocus_nm"] <= HI + TOL):
        if LO - TOL <= rc["defocus_nm"] <= HI + TOL:
            c.update(rc); why = "A:ref"
        else:
            c["defocus_nm"] = float(np.clip(c["defocus_nm"], LO, HI)); why = "A:clamp"
    elif "B" in rules and c.get("pick") != "ref" and abs(c["defocus_nm"] - rc["defocus_nm"]) < 3 and rc["astigmatism_nm"] - c["astigmatism_nm"] >= AST_GAP:
        c["astigmatism_nm"], c["astigmatism_deg"] = rc["astigmatism_nm"], rc["astigmatism_deg"]; why = "B:ref-astig"
    c["fix"] = why
    return c


def evaluate():
    for s in ("s0", "s1"):
        T = json.load(open("synth/truth_%s.json" % s)); T = list(T.values()) if isinstance(T, dict) else T
        C = {c["case"]: c for c in json.load(open("comb_%s_corr.json" % s))}
        R = {c["case"]: c for c in json.load(open("ref_%s.json" % s))}
        for rules in ("", "A", "AB"):
            sc, fails, changed = [], 0, []
            for t in T:
                p = fix(C[t["case"]], R[t["case"]], rules) if rules else C[t["case"]]
                v = case_score(p, t); sc.append(v); fails += v < 50
                if rules and p.get("fix"):
                    changed.append("%s %s %.0f->%.0f" % (t["case"], p["fix"], case_score(C[t["case"]], t), v))
            print("%s rules %-2s mean %.2f  failures(<50) %d  changed: %s" % (s, rules or "-", np.mean(sc), fails, "; ".join(changed) or "none"))


def real():
    C = {c["case"]: c for c in json.load(open("comb_real.json"))}
    R = {c["case"]: c for c in json.load(open("ref_real.json"))}
    out = [fix(C[k], R[k], "A") for k in C]
    for o in out:
        if o["fix"]:
            print("real", o["case"], o["fix"], "-> %.1f nm, %.1f nm, %.0f deg" % (o["defocus_nm"], o["astigmatism_nm"], o["astigmatism_deg"]))
    json.dump(out, open("comb_real_fixed.json", "w"), indent=0)
    F = {o["case"]: o for o in out}
    rows = list(csv.DictReader(open("predictions.csv")))
    with open("predictions_fixed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        for row in rows:
            if row["case"] in F and F[row["case"]]["fix"]:
                o = F[row["case"]]
                row.update(defocus_nm="%.3f" % o["defocus_nm"], astigmatism_nm="%.3f" % o["astigmatism_nm"], astigmatism_deg="%.3f" % o["astigmatism_deg"])
            w.writerow(row)
    print("wrote predictions_fixed.csv (predictions.csv unchanged)")


if __name__ == "__main__":
    real() if "real" in sys.argv else evaluate()
