"""Task 3, stretch goal: one theory point outside the grid, computed with the organisers' solver (tbg-ipt), chosen where the feature fit pushes every sample:
beyond the corner (dielectric constant 10, tunnelling ratio 0.7), i.e. still weaker interactions. Points: theta 1.00, w0/w1 0.7, eps 14 and eps 20 (interactions scale as 1/eps).
Question: does going further in that direction bring the theory closer to the real samples, or does it trade one feature for another?
Solver run (about 20 min on 12 cores), in results/beyond with tbg-ipt cloned there:
  python -c "from cascade_hunters.params import write_params; write_params('params_th1.00_w0.7_eps14.json', theta=1.00, eps=14, w0w1=0.7)"
  IPT_TERMS=lmf IPT_PARAMS=params_th1.00_w0.7_eps14.json python tbg-ipt/src/sweep.py --start 0 --stop 3.9 --step 0.1 --T 11.6 --maxit 200 --dir th1.00_w0.7_eps14
  (the same with eps=20 and eps20 in the names)
python t3_beyond.py -> printed table, results/t3_beyond.json"""
import json
import numpy as np
import t3
from t3 import NAMES
from t3_features import chi2, SETS
from cascade_hunters._pseudoexp import TheoryCascade

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, linewidth=250); fmt = lambda v: " ".join("%7.2f" % q for q in v)
    B = json.load(open(t3.OUT / "t3_features.json")); bias = np.array(B["bias"], float); ix = B["theory"]["index"]; T = np.array(B["theory"]["T"], float); out = {}
    print("features:              ", " ".join("%7s" % n[:3] + n[-1] for n in NAMES)); print("grid corner 1.00/10/0.7", fmt(T[ix.index([1.0, 10.0, 0.7])])); print("QMC ref.    1.05/6/0.8 ", fmt(B["qmc"]))
    for eps in (14, 20):
        c = TheoryCascade.load(t3.OUT / f"beyond/th1.00_w0.7_eps{eps}"); x, sx, _ = t3.theory_features(c); out[eps] = dict(features=x.tolist(), err=sx.tolist(), samples={})
        print(f"\nnew point   1.00/{eps}/0.7", fmt(x), f"  ({len(c.nu)} converged fillings, {c.nu[0]:.1f} to {c.nu[-1]:.1f})")
        for label, s in B["samples"].items():
            if "AA" not in label: continue
            r = np.array(s["x"], float); e = np.array(s["err"], float); cn, n, P = chi2(r, e, x[None], sx[None], bias, "systematic", SETS["all"]); old = s["fits"]["systematic/all"]
            by = {g: round(float(chi2(r, e, x[None], sx[None], bias, "systematic", u)[0][0]), 1) for g, u in SETS.items()}; face = float(chi2(r, e, x[None], sx[None], 0 * bias, "systematic", SETS["all"])[0][0])
            out[eps]["samples"][label] = dict(chi2_new=float(cn[0]), n=n, chi2_best_grid=old["chi2"], by_group=by, chi2_without_bias_error=face)
            print(f"   {label:26s} chi2 {cn[0]:6.1f} on {n} (best of the grid {old['chi2']:.1f}) | by group {by} | without the solver bias in the error: {face:.0f}")
    json.dump(out, open(t3.OUT / "t3_beyond.json", "w"))
