"""Contact twin spot checks re-run through the round-2 API (round-1 files stay untouched). SIMULATED. Writes out/checks_contact.json."""
import sys, os, json
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); RES = os.path.join(ROOT, "results")
import numpy as np
from afm_twin import Sample, Tip, Material, Contact, Instrument, scan
import afm_twin.core as core
afm = core._afm
OUT = {}
c_off, dc, dg = afm.hertz_table(0.3, 1.0, 20.0, 0.0); c = c_off+dc*np.arange(len(dg)); A = 4/3*np.sqrt(20.0); sel = dg > 0.05
OUT["hertz_force_balance_max_rel_err"] = float(np.max(np.abs(0.3*dg[sel]-A*(c[sel]-dg[sel])**1.5)/(0.3*dg[sel])))
r = scan(Sample.flat(300.0), Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 1500.0, nx=32, ny=2), Instrument(noise=0.0, z_noise=0.0))
OUT["flat_static"] = dict(force_dev_nN=float(np.max(np.abs(r.force_peak_trace-2.0))), height_range_nm=float(np.ptp(r.height_trace)))
Rt, Hs = 30.0, 10.0; nn = 400; Xs = np.arange(nn)[None, :]*np.ones((nn, 1)); env = afm.dilate(np.where(Xs > 200, Hs, 0.0), 1.0, Rt)
u = np.array([2, 5, 8, 12, 16, 20]); pred = np.maximum(Hs-(Rt-np.sqrt(Rt**2-(u+1.0)**2)), 0); meas = np.array([env[200][int(200-q)] for q in u])
OUT["dilation_vs_sphere"] = dict(max_abs_err_nm=float(np.max(np.abs(meas-pred))))
rows = []
ds, pad, L = 4.0, 120.0, 800.0; n = int((L+2*pad)/ds)+2; X = (np.arange(n)*ds-pad)[None, :]*np.ones((n, 1)); h = np.where(X > 400.0, -0.3, 0.0)
for Ki in (300.0, 1000.0, 3000.0):
    r = afm.scan(h, ds, pad, L=L, nx=256, ny=1, v=20000.0, k=0.3, E=50.0, R=20.0, F0=2.0, Ki=Ki, kp_ratio=0.0, fz=1e6, zeta=0.7, tau_d=0.0, tau_c=2e-6, noise_d=0.0, noise_z=0.0, dt=0.5e-6)
    e = r["e_tr"][0]; pw = L/256; i0 = int(400/pw); seg = e[i0+1:i0+61]; t = (np.arange(60)+0.5)*pw/20000.0; m = np.abs(seg) > 0.02*np.abs(seg).max()
    p = np.polyfit(t[m][:20], np.log(np.abs(seg[m][:20])), 1); g = afm.setpoint_info(0.3, 50.0, 20.0, 2.0)["g"]; rows.append(dict(Ki=Ki, fitted=float(-p[0]), predicted=float(Ki*g)))
OUT["step_decay_rate"] = dict(rows=rows, max_rel=float(max(abs(x["fitted"]/x["predicted"]-1) for x in rows)))
OUT["pass"] = bool(OUT["hertz_force_balance_max_rel_err"] < 1e-5 and OUT["flat_static"]["force_dev_nN"] < 1e-6 and OUT["dilation_vs_sphere"]["max_abs_err_nm"] < 1e-3 and OUT["step_decay_rate"]["max_rel"] < 0.02)
os.makedirs(RES, exist_ok=True); json.dump(OUT, open(os.path.join(RES, "checks_contact.json"), "w"), indent=1); print(json.dumps(OUT, indent=1))
