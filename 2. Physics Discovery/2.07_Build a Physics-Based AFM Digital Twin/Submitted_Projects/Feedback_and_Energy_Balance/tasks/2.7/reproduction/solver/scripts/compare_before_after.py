"""Side by side: the 25 written items in two stored runs. Limits and criteria are the same in both runs (they live in the check scripts, unchanged).
  python3 scripts/compare_before_after.py                                   review fixes: results/before_review_fixes -> results/before_energy_fix, writes results/before_after.json (19 / 6 -> 19 / 6)
  python3 scripts/compare_before_after.py before_energy_fix . before_after_energy_fix.json   energy fix of the tapping kernel: stored run -> current results (19 / 6 -> 20 / 5)
Arguments: folder of the earlier run, folder of the later run ('.' = results/), output file name. SIMULATION ONLY."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results")
A = sys.argv[1:] or ["before_review_fixes", "before_energy_fix", "before_after.json"]
B = os.path.join(R, A[0]); N = os.path.normpath(os.path.join(R, A[1])); OUT = A[2]
ld = lambda d, n: json.load(open(os.path.join(d, n)))
sb, sa = ld(B, "summary_pass_fail.json"), ld(N, "summary_pass_fail.json")
tb, ta = ld(B, "checks_tapping.json"), ld(N, "checks_tapping.json"); cb, ca = ld(B, "trends_contact.json"), ld(N, "trends_contact.json"); ub, ua = ld(B, "trends_tapping.json"), ld(N, "trends_tapping.json")
def g(d, *path):
    for p in path: d = d[p]
    return d
KEY = {  # item -> (label, before, after)
 "T1": ("max amplitude error / peak, phase error deg", (g(tb, "T1", "max_amp_err_over_peak"), g(tb, "T1", "max_phase_err_deg")), (g(ta, "T1", "max_amp_err_over_peak"), g(ta, "T1", "max_phase_err_deg"))),
 "T3": ("no-loss |E_dis| (nN nm, limit 0.001); sin(phase) error viscous", (g(tb, "T3", "max_abs_Edis_conservative"), g(tb, "T3", "max_sinphi_err_viscous")), (g(ta, "T3", "max_abs_Edis_conservative"), g(ta, "T3", "max_sinphi_err_viscous"))),
 "T4": ("branch agreement fraction (limit 0.95); small-A0 hysteresis (limit 0.2)", (g(tb, "T4", "agreement_fraction"), g(tb, "T4", "A0_5nm", "max_hysteresis_over_A0")), (g(ta, "T4", "agreement_fraction"), g(ta, "T4", "A0_5nm", "max_hysteresis_over_A0"))),
 "T6": ("image error change 128 vs 256 steps", g(tb, "T6", "image_rel_change"), g(ta, "T6", "image_rel_change")),
 "C1": ("max rel deviation from s v / Ki", g(cb, "C1", "max_abs_rel_dev"), g(ca, "C1", "max_abs_rel_dev")),
 "C2_limit": ("max rel diff, stability limit", g(cb, "C2_limit", "max_abs_rel_diff"), g(ca, "C2_limit", "max_abs_rel_diff")),
 "C3": ("max rel diff, stability limit", g(cb, "C3", "max_abs_rel_diff"), g(ca, "C3", "max_abs_rel_diff")),
 "C4": ("max rel diff edge width", g(cb, "C4", "max_abs_rel_diff"), g(ca, "C4", "max_abs_rel_diff")),
 "C5_z": ("max rel dev z ramp", g(cb, "C5_z", "max_rel_dev"), g(ca, "C5_z", "max_rel_dev")),
 "C6": ("log-log slope (limit -1.3 to -0.7)", g(cb, "C6", "loglog_slope_low_gain"), g(ca, "C6", "loglog_slope_low_gain")),
 "A1": ("max rel deviation from s v / Ki", g(ub, "A1", "max_abs_rel_dev"), g(ua, "A1", "max_abs_rel_dev")),
 "A2": ("max rel diff ring-up time", g(ub, "A2", "max_abs_rel_diff"), g(ua, "A2", "max_abs_rel_diff")),
 "A3": ("peak force at A/A0 0.95 .. 0.5 (nN)", [round(r["F_peak"], 3) for r in g(ub, "A3", "rows")], [round(r["F_peak"], 3) for r in g(ua, "A3", "rows")]),
 "A4": ("max rel diff edge width (tapping)", g(ub, "A4", "max_abs_rel_diff"), g(ua, "A4", "max_abs_rel_diff")),
 "A5": ("phase deg at E* 0.1 .. 3 GPa", [round(r["phase_deg"], 2) for r in g(ub, "A5", "rows")], [round(r["phase_deg"], 2) for r in g(ua, "A5", "rows")]),
 "A6": ("peak force at H 0.02 .. 0.3 (nN)", [round(r["F_peak"], 3) for r in g(ub, "A6", "rows")], [round(r["F_peak"], 3) for r in g(ua, "A6", "rows")]),
 "A7": ("max rel dev z ramp (tapping)", g(ub, "A7", "max_rel_dev"), g(ua, "A7", "max_rel_dev")),
}
rows = []; flips = []
for k in sa:
    row = dict(item=k, before="pass" if sb.get(k) else "FAIL", after="pass" if sa[k] else "FAIL")
    if k in KEY: row["what"], row["value_before"], row["value_after"] = KEY[k]
    if row["before"] != row["after"]: flips.append(k)
    rows.append(row)
out = dict(count_before=dict(pass_=sum(bool(v) for v in sb.values()), fail=sum(not v for v in sb.values()), total=len(sb)),
           count_after=dict(pass_=sum(bool(v) for v in sa.values()), fail=sum(not v for v in sa.values()), total=len(sa)), changed_status=flips, items=rows)
json.dump(out, open(os.path.join(R, OUT), "w"), indent=1); print(json.dumps({k: out[k] for k in ("count_before", "count_after", "changed_status")}))
for r in rows:
    if "what" in r: print("%-9s %s -> %s | %s | %s -> %s" % (r["item"], r["before"], r["after"], r["what"], r["value_before"], r["value_after"]))
