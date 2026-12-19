"""Figures for REPORT2 from out/*.json and one fresh scan pair (SIMULATED)."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); RES = os.path.join(ROOT, "results")
import numpy as np, matplotlib, matplotlib.ticker; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from afm_twin import Sample, Tip, Material, Contact, Tapping, Instrument, scan
O = RES; ld = lambda n: json.load(open(os.path.join(O, n)))
tc, tt, ck = ld("trends_contact.json"), ld("trends_tapping.json"), ld("checks_tapping.json")
# Fig 1: trends predicted vs measured
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
a = ax[0, 0]; x = [r["e_pred"] for r in tc["C1"]["rows"]]; y = [r["e_sim"] for r in tc["C1"]["rows"]]; a.loglog(x, y, "o", label="contact C1"); x2 = [r["e_pred"] for r in tt["A1"]["rows"]]; y2 = [r["e_sim"] for r in tt["A1"]["rows"]]; a.loglog(x2, y2, "s", label="tapping A1")
m = [min(x+x2), max(x+x2)]; a.plot(m, m, "k--", lw=1); a.set_xlabel("predicted lag error s v / Ki (nm)"); a.set_ylabel("simulated (nm)"); a.legend(); a.set_title("lag error on a ramp")
a = ax[0, 1]; rows = tc["C2_limit"]["rows"]+tc["C3"]["rows"]+tc["C2_limit_soft_extension"]["rows"]; p = [r["Ki_limit_pred"] for r in rows]; s = [r["Ki_limit_sim"] for r in rows]; a.loglog(p, s, "o"); m = [min(p), max(p)]; a.plot(m, m, "k--", lw=1); a.set_xlabel("Nyquist-predicted gain limit (1/s)"); a.set_ylabel("simulated limit (1/s)"); a.set_title("contact loop limit: 7 stiffnesses, 5 loads"); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a = ax[0, 2]; for_ = [(r["w_pred"], r["w_sim"], "contact") for r in tc["C4"]["rows"]]+[(r["w_pred"], r["w_sim"], "tapping") for r in tt["A4"]["rows"]]
a.loglog([f[0] for f in for_[:4]], [f[1] for f in for_[:4]], "o", label="contact"); a.loglog([f[0] for f in for_[4:]], [f[1] for f in for_[4:]], "s", label="tapping"); m = [5, 30]; a.plot(m, m, "k--", lw=1); a.set_xlabel("predicted 10-90 % edge width (nm)"); a.set_ylabel("simulated (nm)"); a.legend(); a.set_title("tip radius 10-100 nm")
a = ax[1, 0]; r3 = tt["A3"]["rows"]; a.plot([r["ratio"] for r in r3], [r["F_peak"] for r in r3], "o-"); a.invert_xaxis(); a.set_xlabel("tapping setpoint A/A0"); a.set_ylabel("peak force (nN)"); a.set_title("A3: rises, then plateaus (prediction: monotone)")
a = ax[1, 1]; r5 = tt["A5"]["rows"]; a.semilogx([r["E"] for r in r5], [r["F_peak"] for r in r5], "o-", label="peak force (nN)"); a2 = a.twinx(); a2.semilogx([r["E"] for r in r5], [r["phase_deg"] for r in r5], "s--", color="C1"); a2.set_ylim(40, 70); a2.set_ylabel("phase (deg), orange"); a.set_xlabel("sample E* (GPa)"); a.set_title("A5: force rises; phase does NOT fall")
a = ax[1, 2]; r6 = tt["A6"]["rows"]; a.semilogx([r["hamaker"] for r in r6], [r["F_peak"] for r in r6], "o-"); a.set_xlabel("Hamaker constant (nN nm)"); a.set_ylabel("peak force at A/A0 = 0.8 (nN)"); a.set_title("A6: operating point leaves contact (attractive branch)")
fig.suptitle("SIMULATED trends against formulas written before the run", fontsize=11); fig.tight_layout(); fig.savefig(os.path.join(O, "fig1_trends.png"), dpi=120)
# Fig 2: tapping branches and resonance
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); t1 = ck["T1"]["rows"]
ax[0].plot([r["ratio"] for r in t1], [r["A_theory"] for r in t1], "-", label="theory"); ax[0].plot([r["ratio"] for r in t1], [r["A_sim"] for r in t1], "o", label="simulation"); ax[0].set_xlabel("drive / f0"); ax[0].set_ylabel("free amplitude (nm)"); ax[0].legend(); ax[0].set_title("T1 free resonance curve")
for k, nm, c in (("A0_5nm", "A0 = 5 nm", "C0"), ("A0_40nm", "A0 = 40 nm", "C1")):
    pts = ck["T4"][k]["points"]; A0 = 5.0 if k == "A0_5nm" else 40.0
    for br, ls in (("approach", "-"), ("retract", "--")):
        q = [p for p in pts if p["branch"] == br]; ax[1].plot([p["A"]/A0 for p in q], [p["phase_deg"] for p in q], ls, color=c, label=nm+" "+br)
ax[1].axhline(90, color="k", lw=0.5); ax[1].set_xlabel("A / A0"); ax[1].set_ylabel("phase (deg)"); ax[1].legend(fontsize=6); ax[1].set_title("T4 attractive (>90) and repulsive (<90) branches")
rows = ck["T3"]["viscous"]; ax[2].plot([r["sin_phi_theory"] for r in rows], [r["sin_phi_sim"] for r in rows], "o"); ax[2].plot([0, 1], [0, 1], "k--", lw=1); ax[2].set_xlabel("sin(phase) from energy balance"); ax[2].set_ylabel("sin(phase) simulated"); ax[2].set_title("T3 phase vs dissipated energy")
fig.suptitle("SIMULATED tapping checks", fontsize=11); fig.tight_layout(); fig.savefig(os.path.join(O, "fig2_tapping_checks.png"), dpi=120)
# Fig 3: same sample in both modes
smp = Sample.particles(seed=7, size_nm=400.0, n=18, r_range=(10, 24)); q = Instrument(noise=0.0, z_noise=0.0)
rc = scan(smp, Tip(8.0), Material(1.0), Contact(2.0, 3000.0, 3000.0, nx=64, ny=16), q); rt = scan(smp, Tip(8.0), Material(1.0), Tapping(0.8, 2000.0, 1500.0, nx=64, ny=16), q)
fig, ax = plt.subplots(2, 4, figsize=(13, 6)); L = smp.L
def im(a, d, t, c="viridis"): h = a.imshow(d, extent=[0, L, L, 0], cmap=c, aspect="auto"); a.set_title(t, fontsize=9); plt.colorbar(h, ax=a, fraction=0.046)
im(ax[0, 0], rc.height_trace, "contact: height trace (nm)"); im(ax[0, 1], rc.error_trace, "contact: error channel (nm)", "coolwarm"); im(ax[0, 2], rc.force_peak_trace, "contact: peak force (nN)", "magma"); im(ax[0, 3], rc.height_trace-rc.height_retrace, "contact: trace - retrace (nm)", "coolwarm")
im(ax[1, 0], rt.height_trace, "tapping: height trace (nm)"); im(ax[1, 1], np.degrees(rt.phase_trace), "tapping: phase (deg)", "coolwarm"); im(ax[1, 2], rt.force_peak_trace, "tapping: peak force (nN)", "magma"); im(ax[1, 3], rt.amplitude_trace, "tapping: amplitude (nm)", "coolwarm")
fig.suptitle("SIMULATED, same sample (400 nm window), tip radius 8 nm; lines are 16 of a 64-line frame", fontsize=11); fig.tight_layout(); fig.savefig(os.path.join(O, "fig3_both_modes.png"), dpi=120); print("figs ok")
