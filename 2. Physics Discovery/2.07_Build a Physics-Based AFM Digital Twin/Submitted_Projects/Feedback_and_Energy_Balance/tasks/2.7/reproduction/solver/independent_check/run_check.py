"""Independent check of the tapping kernel: four cases against a scipy reference (limits in PREDECLARED.md, written before the first run), then the stiff
case at 256, 512 and 1024 steps per period. Writes results.json and report.txt in this folder. About 30 s. SIMULATION ONLY.
    uv run independent_check/run_check.py     (or python3 with numpy and scipy installed)"""
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
import os, sys, math, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ref_tapping import CASES, reference, tp
res = {}; lines = []
lines.append("%-3s %-9s %-9s %-9s %-10s %-9s %-9s %s" % ("id", "dA/A", "dphi_deg", "dFgrid/F", "dFtrue/F", "dEd", "dEd/Ed", "verdict (limits: PREDECLARED.md)"))
for name, (cant, tip, mat, zc) in CASES.items():
    T = 2*math.pi/cant.om; ns = int(math.ceil(10*cant.tau_amp()/T))
    a, _ = tp.steady(cant, tip, mat, zc, dt_per_period=256); b = reference(cant, tip, mat, zc, ns)
    dA = abs(a["A"]-b["A"])/b["A"]; dp = abs(a["phase"]-b["phase"])*180/math.pi
    dFg = abs(a["F_peak"]-b["F_peak_grid"])/abs(b["F_peak_grid"]); dFt = abs(a["F_peak"]-b["F_peak_true"])/abs(b["F_peak_true"])
    dE = abs(a["E_dis"]-b["E_dis"]); rel = dE/abs(b["E_dis"]) if abs(b["E_dis"]) > 1e-4 else float("nan"); cons = name != "V1"
    ok_e = (dE <= 1e-4 and abs(b["E_dis"]) < 1e-6) if cons else rel <= 1e-2
    ok = dA <= 5e-4 and dp <= 0.05 and dFg <= 1e-3 and dFt <= 2e-2 and ok_e
    res[name] = dict(kernel=a, reference=b, within_limits=bool(ok), energy_within_limit=bool(ok_e))
    lines.append("%-3s %-9.2e %-9.2e %-9.2e %-10.2e %-9.2e %-9.2e %s | E_dis kernel %.3g, reference %.3g" % (name, dA, dp, dFg, dFt, dE, rel, "within limits" if ok else "NOT within limits (energy)" if not ok_e else "NOT within limits", a["E_dis"], b["E_dis"]))
cant, tip, mat, zc = CASES["C3"]; res["C3_steps"] = {}
lines.append("\nStiff case C3, kernel energy per cycle by steps per period (reference %.2g nN nm; own limit 1e-4):" % res["C3"]["reference"]["E_dis"])
for n in (256, 512, 1024):
    r, _ = tp.steady(cant, tip, mat, zc, dt_per_period=n); res["C3_steps"][n] = dict(E_dis=r["E_dis"], A=r["A"], phase=r["phase"], F_peak=r["F_peak"])
    lines.append("  %4d steps: E_dis %.3e  amplitude %.6f  peak force %.5f" % (n, r["E_dis"], r["A"], r["F_peak"]))
json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1, default=float); open(os.path.join(HERE, "report.txt"), "w").write("\n".join(lines)+"\n"); print("\n".join(lines))
