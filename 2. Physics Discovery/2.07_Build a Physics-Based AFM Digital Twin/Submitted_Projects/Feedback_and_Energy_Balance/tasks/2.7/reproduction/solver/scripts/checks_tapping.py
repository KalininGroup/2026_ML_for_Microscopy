"""Known-answer checks of the tapping twin (SIMULATED). Criteria: PLAN2.md. Writes out/checks_tapping.json."""
import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); RES = os.path.join(ROOT, "results")
import numpy as np
from afm_twin import tapping as tp
from afm_twin import Sample, Tip, Material, Tapping, Cantilever, scan
OUT = {}
t0 = time.time()
c = tp.Cantilever(); tip = tp.Tip(); mat = tp.Material()
# ---- T1 free resonance curve
ratios = np.linspace(0.97, 1.03, 13); rows = []
for r in ratios:
    cr = tp.Cantilever(); cr.om = cr.om0*r            # same drive force Fd as the resonant cantilever, different drive frequency
    res, _ = tp.steady(cr, tip, mat, zc=600.0, measure_periods=40)
    A_th = cr.free_amplitude(); ph_th = cr.free_phase()
    rows.append(dict(ratio=float(r), A_sim=float(res["A"]), A_theory=float(A_th), phase_sim_deg=float(np.degrees(res["phase"])), phase_theory_deg=float(np.degrees(ph_th))))
Apk = max(x["A_theory"] for x in rows)
OUT["T1"] = dict(rows=rows, max_amp_err_over_peak=float(max(abs(x["A_sim"]-x["A_theory"]) for x in rows)/Apk),
                 max_phase_err_deg=float(max(abs(x["phase_sim_deg"]-x["phase_theory_deg"]) for x in rows)))
OUT["T1"]["pass"] = bool(OUT["T1"]["max_amp_err_over_peak"] <= 0.02 and OUT["T1"]["max_phase_err_deg"] <= 2.0)
# ---- T2 far from surface at resonance
res, _ = tp.steady(c, tip, mat, zc=600.0)
OUT["T2"] = dict(A=float(res["A"]), A0=c.A0, rel_err=float(abs(res["A"]-c.A0)/c.A0), phase_deg=float(np.degrees(res["phase"])))
OUT["T2"]["pass"] = bool(OUT["T2"]["rel_err"] <= 0.005 and abs(OUT["T2"]["phase_deg"]-90) <= 1.0)
# ---- T3 energy balance
rows = []; matv = tp.Material(E_star=1.0, eta=0.02)
sw = tp.sweep_zc(c, tip, matv, np.arange(18.0, 5.9, -2.0))
for r in sw:
    rows.append(dict(zc=r["zc"], A=float(r["A"]), E_dis=float(r["E_dis"]), sin_phi_sim=float(np.sin(r["phase"])), sin_phi_theory=float(tp.dissipation_phase_prediction(c, r["A"], r["E_dis"]))))
d3 = max(abs(x["sin_phi_sim"]-x["sin_phi_theory"]) for x in rows if x["E_dis"] > 1e-3 or True)
sw0 = tp.sweep_zc(c, tip, mat, np.arange(18.0, 5.9, -2.0))
rows0 = [dict(zc=r["zc"], A=float(r["A"]), E_dis=float(r["E_dis"]), sin_phi_sim=float(np.sin(r["phase"])), sin_phi_theory=float(tp.dissipation_phase_prediction(c, r["A"], r["E_dis"]))) for r in sw0]
OUT["T3"] = dict(viscous=rows, conservative=rows0, max_sinphi_err_viscous=float(d3), max_abs_Edis_conservative=float(max(abs(x["E_dis"]) for x in rows0)),
                 max_sinphi_err_conservative=float(max(abs(x["sin_phi_sim"]-x["sin_phi_theory"]) for x in rows0)),
                 min_Edis_viscous_repulsive=float(min(x["E_dis"] for x in rows if x["A"] < 0.9*c.A0)))
OUT["T3"]["pass"] = bool(d3 <= 0.02 and OUT["T3"]["max_abs_Edis_conservative"] <= 1e-3 and OUT["T3"]["max_sinphi_err_conservative"] <= 0.02)
# ---- T4 two branches
def branch_run(cant, zc_top, zc_bot, step):
    zs = np.arange(zc_top, zc_bot-1e-9, -step); app = tp.sweep_zc(cant, tip, mat, zs); st = None
    ret = tp.sweep_zc(cant, tip, mat, zs[::-1])    # NOTE: carries state from scratch; re-run retract continuing from the last approach state below
    # proper retract: continue from the approach end state
    ret = []; st = None
    res_last, st = tp.steady(cant, tip, mat, zs[-1])    # placeholder to obtain a state; replaced below
    return zs, app
def sweeps(cant, zc_top, zc_bot, step):
    zs = np.arange(zc_top, zc_bot-1e-9, -step); app = []; st = None
    for zc in zs:
        r, st = tp.steady(cant, tip, mat, zc, state=st); r["zc"] = float(zc); app.append(r)
    ret = []
    for zc in zs[::-1][1:]:
        r, st = tp.steady(cant, tip, mat, zc, state=st); r["zc"] = float(zc); ret.append(r)
    return app, ret
def classify(r, a0=0.3):
    return dict(zc=r["zc"], A=float(r["A"]), phase_deg=float(np.degrees(r["phase"])), gap_min=float(r["gap_min"]), F_mean=float(r["F_mean"]), x_mean=float(r["x_mean"]), F_peak=float(r["F_peak"]))
sets = {"A0_5nm": dict(k=40.0, f0_kHz=300.0, Q=400.0, A0=5.0, top=12.0, bot=1.0, step=0.25), "A0_40nm": dict(k=40.0, f0_kHz=300.0, Q=400.0, A0=40.0, top=70.0, bot=20.0, step=1.0)}
OUT["T4"] = {}; n_ok = n_all = 0; t5_bad = 0; t5_n = 0
for name, s in sets.items():
    cc = tp.Cantilever(k=s["k"], f0_kHz=s["f0_kHz"], Q=s["Q"], A0=s["A0"])
    app, ret = sweeps(cc, s["top"], s["bot"], s["step"])
    pts = [dict(branch="approach", **classify(r)) for r in app]+[dict(branch="retract", **classify(r)) for r in ret]
    for p in pts:
        free = abs(p["phase_deg"]-90) <= 0.3 and p["gap_min"] > 0.3
        p["interacting"] = not free; att = p["gap_min"] > 0.3
        p["agree"] = bool((att == (p["phase_deg"] > 90.0)) and (att == (p["F_mean"] < 0)))
        k_ = s["k"]; p["ident_err"] = abs(p["F_mean"]-k_*p["x_mean"]); p["ident_ok"] = bool(p["ident_err"] <= max(0.02*abs(p["F_mean"]), 1e-3))
    ia = [p for p in pts if p["interacting"]]; n_all += len(ia); n_ok += sum(p["agree"] for p in ia); t5_n += len(pts); t5_bad += sum(not p["ident_ok"] for p in pts)
    zc_a = {p["zc"]: p["A"] for p in pts if p["branch"] == "approach"}; zc_r = {p["zc"]: p["A"] for p in pts if p["branch"] == "retract"}
    hyst = max(abs(zc_a[z]-zc_r[z]) for z in zc_r if z in zc_a)/s["A0"]
    att_pts = [p for p in ia if p["gap_min"] > 0.3 and p["phase_deg"] > 90.3]
    low = [p for p in ia if p["A"] < 0.9*s["A0"]]
    OUT["T4"][name] = dict(points=pts, n_interacting=len(ia), n_agree=int(sum(p["agree"] for p in ia)), attractive_branch_points=len(att_pts), max_hysteresis_over_A0=float(hyst),
                           n_points_A_below_0p9_A0=len(low), n_attractive_among_them=int(sum(p["gap_min"] > 0.3 for p in low)))
OUT["T4"]["agreement_fraction"] = float(n_ok/n_all)
pr = OUT["T4"]["A0_5nm"]; pb = OUT["T4"]["A0_40nm"]
OUT["T4"]["prediction_small_A0_attractive_branch_and_hysteresis"] = bool(pr["attractive_branch_points"] > 0 and pr["max_hysteresis_over_A0"] > 0.2)
OUT["T4"]["prediction_large_A0_no_attractive_below_0p9"] = bool(pb["n_attractive_among_them"] == 0)
OUT["T4"]["pass_classification"] = bool(OUT["T4"]["agreement_fraction"] >= 0.95)
OUT["T4"]["pass"] = bool(OUT["T4"]["pass_classification"] and OUT["T4"]["prediction_small_A0_attractive_branch_and_hysteresis"] and OUT["T4"]["prediction_large_A0_no_attractive_below_0p9"])
# ---- T5 identity
OUT["T5"] = dict(n_points=t5_n, n_bad=t5_bad, pass_=bool(t5_bad == 0)); OUT["T5"]["pass"] = OUT["T5"].pop("pass_")
# ---- T6 time step
rows = []
for n in (128, 256, 512):
    r, _ = tp.steady(c, tip, mat, zc=14.0, dt_per_period=n); rows.append(dict(dt_per_period=n, A=float(r["A"]), phase_deg=float(np.degrees(r["phase"])), F_peak=float(r["F_peak"])))
a, b = rows[1], rows[2]
img = {}
smp = Sample.particles(seed=3, size_nm=400.0, n=15, r_range=(12, 25))
for n in (128, 256):
    rs = scan(smp, Tip(10.0), Material(1.0), Tapping(0.8, speed_nm_s=2000.0, gain_per_s=1000.0, nx=32, ny=6, dt_per_period=n))
    img[n] = rs.height_error_rms()
OUT["T6"] = dict(rows=rows, dA_rel_256_512=float(abs(a["A"]-b["A"])/b["A"]), dF_rel_256_512=float(abs(a["F_peak"]-b["F_peak"])/b["F_peak"]), dphase_deg_256_512=float(abs(a["phase_deg"]-b["phase_deg"])),
                 image_height_error_128=float(img[128]), image_height_error_256=float(img[256]), image_rel_change=float(abs(img[128]-img[256])/img[256]))
OUT["T6"]["pass"] = bool(OUT["T6"]["dA_rel_256_512"] <= 0.01 and OUT["T6"]["dF_rel_256_512"] <= 0.01 and OUT["T6"]["dphase_deg_256_512"] <= 0.5 and OUT["T6"]["image_rel_change"] <= 0.03)
OUT["all_pass"] = bool(all(OUT[k]["pass"] for k in ("T1", "T2", "T3", "T4", "T5", "T6"))); OUT["wall_s"] = time.time()-t0
os.makedirs(RES, exist_ok=True)
json.dump(OUT, open(os.path.join(RES, "checks_tapping.json"), "w"), indent=1)
print(json.dumps({k: (v if k in ("all_pass", "wall_s") else {kk: vv for kk, vv in v.items() if kk not in ("rows", "points", "viscous", "conservative", "A0_5nm", "A0_40nm")}) for k, v in OUT.items()}, indent=1))
