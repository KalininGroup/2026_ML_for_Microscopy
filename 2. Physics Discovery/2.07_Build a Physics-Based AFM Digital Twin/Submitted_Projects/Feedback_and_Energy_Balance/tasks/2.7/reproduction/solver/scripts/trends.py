"""One-setting-at-a-time trends, each against the prediction fixed in PLAN2.md (SIMULATED). Writes out/trends.json."""
import sys, os, json, time
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); sys.path.insert(0, ROOT); RES = os.path.join(ROOT, "results")
import numpy as np
from afm_twin import tapping as tp
from afm_twin import Sample, Tip, Material, Cantilever, Contact, Tapping, Instrument, Drift, scan, contact_stability_limit
import afm_twin.core as core
afm = core._afm
OUT = {}; t0 = time.time()
quiet = Instrument(noise=0.0, z_noise=0.0)
def log(*a): print(*a, flush=True)

# ============ C1 gain and speed on a ramp (contact): e = s v / Ki ============
s_ramp = 0.05; ramp = Sample.ramp(s_ramp, L=500.0)
rows = []
for E in (0.1, 5.0):
    for v in (1000.0, 2000.0, 4000.0):
        for Ki in (400.0, 800.0, 1600.0):
            r = scan(ramp, Tip(20.0), Material(E), Contact(2.0, v, Ki, nx=64, ny=3), quiet)
            sl = slice(20, 44); e = 0.5*(r.error_trace[:, sl].mean()-r.error_retrace[:, sl].mean())
            rows.append(dict(E=E, v=v, Ki=Ki, e_sim=float(e), e_pred=float(s_ramp*v/Ki), ratio=float(e/(s_ramp*v/Ki))))
OUT["C1"] = dict(rows=rows, max_abs_rel_dev=float(max(abs(x["ratio"]-1) for x in rows))); OUT["C1"]["pass"] = bool(OUT["C1"]["max_abs_rel_dev"] <= 0.03); log("C1", OUT["C1"]["max_abs_rel_dev"])
# ============ C2 stiffness: lag error independent of E; stability limit vs Nyquist ============
rows = []
for E in (0.05, 0.2, 1.0, 5.0):
    r = scan(ramp, Tip(20.0), Material(E), Contact(2.0, 2000.0, 800.0, nx=64, ny=3), quiet); sl = slice(20, 44)
    rows.append(dict(E=E, e=float(0.5*(r.error_trace[:, sl].mean()-r.error_retrace[:, sl].mean()))))
es = np.array([x["e"] for x in rows]); OUT["C2_lag"] = dict(rows=rows, spread=float((es.max()-es.min())/es.mean())); OUT["C2_lag"]["pass"] = bool(OUT["C2_lag"]["spread"] <= 0.03)

def growth_ratio(Ki, k, E, R, F0, Fad, ins):
    """late/early std of the error after a small kick, flat sample, sampled every 2 us."""
    L = 800.0; ds, pad = 4.0, 120.0; n = int((L+2*pad)/ds)+2; X = (np.arange(n)*ds-pad)[None, :]*np.ones((n, 1))
    h = np.where(X > 5.0, 0.3, 0.0); npx = 1024
    r = afm.scan(h, ds, pad, L=L, nx=npx, ny=1, v=L/npx/2e-6, k=k, E=E, R=R, F0=F0, Ki=Ki, kp_ratio=30e-6, fz=ins.fz_kHz*1e3, zeta=ins.zeta, tau_d=ins.delay_us*1e-6,
                 tau_c=ins.deflection_tau_us*1e-6, noise_d=1e-4, noise_z=0.0, Fad=Fad, dt=0.5e-6, seed=3)
    e = r["e_tr"][0]; return np.std(e[600:1000])/max(np.std(e[40:200]), 1e-12)
def sim_limit(k, E, R, F0, Fad, ins, lo, hi):
    for _ in range(14):
        mid = np.sqrt(lo*hi)
        if growth_ratio(mid, k, E, R, F0, Fad, ins) > 1.0: hi = mid
        else: lo = mid
    return np.sqrt(lo*hi)
ins = Instrument(); rows = []
for E in (0.05, 0.2, 1.0, 5.0):
    pred, f180 = contact_stability_limit(Tip(20.0), Material(E), Contact(2.0, 1, 1), ins)
    sim = sim_limit(0.3, E, 20.0, 2.0, 0.0, ins, 0.2*pred, 3.0*pred)
    rows.append(dict(E=E, Ki_limit_pred=float(pred), Ki_limit_sim=float(sim), rel_diff=float(sim/pred-1)))
OUT["C2_limit"] = dict(rows=rows, max_abs_rel_diff=float(max(abs(x["rel_diff"]) for x in rows))); OUT["C2_limit"]["pass"] = bool(OUT["C2_limit"]["max_abs_rel_diff"] <= 0.10); log("C2", OUT["C2_lag"]["spread"], OUT["C2_limit"]["max_abs_rel_diff"])
rows = []   # extension added after seeing that 0.05-5 GPa changes g only from 0.8 to 1.0: much softer samples (g down to 0.2). Not part of the pre-registered set.
for E in (0.002, 0.005, 0.02):
    pred, f180 = contact_stability_limit(Tip(20.0), Material(E), Contact(2.0, 1, 1), ins)
    sim = sim_limit(0.3, E, 20.0, 2.0, 0.0, ins, 0.2*pred, 3.0*pred); g = afm.setpoint_info(0.3, E, 20.0, 2.0, 0.0)["g"]
    rows.append(dict(E=E, g=float(g), Ki_limit_pred=float(pred), Ki_limit_sim=float(sim), rel_diff=float(sim/pred-1)))
OUT["C2_limit_soft_extension"] = dict(rows=rows, max_abs_rel_diff=float(max(abs(x["rel_diff"]) for x in rows)))
# ============ C3 setpoint and adhesion ============
rows = []
for F0, Fad in [(0.5, 0.0), (2.0, 0.0), (8.0, 0.0), (2.0, 1.0), (2.0, 3.0)]:
    pred, _ = contact_stability_limit(Tip(20.0), Material(1.0, adhesion_nN=Fad), Contact(F0, 1, 1), ins)
    sim = sim_limit(0.3, 1.0, 20.0, F0, Fad, ins, 0.2*pred, 3.0*pred)
    rows.append(dict(setpoint=F0, adhesion=Fad, Ki_limit_pred=float(pred), Ki_limit_sim=float(sim), rel_diff=float(sim/pred-1)))
OUT["C3"] = dict(rows=rows, max_abs_rel_diff=float(max(abs(x["rel_diff"]) for x in rows))); OUT["C3"]["pass"] = bool(OUT["C3"]["max_abs_rel_diff"] <= 0.10); log("C3", OUT["C3"]["max_abs_rel_diff"])
# ============ C4 tip radius: edge width ============
def edge_width(z, x, H):
    z = z-np.min(z[:len(z)//4]); z = z/(np.mean(z[-len(z)//4:])); i10 = np.where(z >= 0.1)[0][0]; i90 = np.where(z >= 0.9)[0][0]
    f = lambda lev, i: x[i-1]+(lev-z[i-1])/(z[i]-z[i-1])*(x[i]-x[i-1]); return f(0.9, i90)-f(0.1, i10)
def w_pred(R, H): return np.sqrt(2*R*0.9*H-(0.9*H)**2)-np.sqrt(2*R*0.1*H-(0.1*H)**2)
Hs = 8.0; st = Sample.step(Hs, L=400.0, ds=1.0); rows = []
for R in (10.0, 20.0, 50.0, 100.0):
    r = scan(st, Tip(R), Material(1.0), Contact(2.0, 500.0, 3000.0, nx=200, ny=2), quiet); x = (np.arange(200)+0.5)*2.0
    z = 0.5*(r.height_trace[0]+r.height_retrace[0]); w = edge_width(z, x, Hs)
    rows.append(dict(R=R, w_sim=float(w), w_pred=float(w_pred(R, Hs)), rel_diff=float(w/w_pred(R, Hs)-1)))
OUT["C4"] = dict(rows=rows, max_abs_rel_diff=float(max(abs(x["rel_diff"]) for x in rows))); OUT["C4"]["pass"] = bool(OUT["C4"]["max_abs_rel_diff"] <= 0.20); log("C4", OUT["C4"]["max_abs_rel_diff"])
# ============ C5 drift (contact) ============
fl = Sample.flat(500.0); r = scan(fl, Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 1500.0, nx=64, ny=8), quiet, Drift(vz=0.3))
line_skip = (64/8)*2*500.0/2000.0; zl = r.height_trace.mean(1); zl = zl-zl[0]; pred = 0.3*line_skip*np.arange(8)
OUT["C5_z"] = dict(measured=zl.round(3).tolist(), predicted=pred.round(3).tolist(), max_rel_dev=float(np.max(np.abs(zl[1:]-pred[1:])/pred[1:]))); OUT["C5_z"]["pass"] = bool(OUT["C5_z"]["max_rel_dev"] <= 0.02)
st2 = Sample.step(5.0, L=500.0, x_edge=250.0); ra = scan(st2, Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 1500.0, nx=100, ny=8), quiet); rb = scan(st2, Tip(10.0), Material(1.0), Contact(2.0, 2000.0, 1500.0, nx=100, ny=8), quiet, Drift(vx=1.0))
def edge_pos(row): m = 0.5*(row.max()+row.min()); i = np.where(row > m)[0][0]; return (i+0.5)*5.0
line_skip_x = (100/8)*2*500.0/2000.0; tL = 7*line_skip_x+0.5*500.0/2000.0
shift = edge_pos(rb.height_trace[-1])-edge_pos(ra.height_trace[-1]); OUT["C5_x"] = dict(shift_sim=float(shift), shift_pred=float(-1.0*tL), pixel=5.0); OUT["C5_x"]["pass"] = bool(abs(shift+tL) <= 5.0)
log("C5", OUT["C5_z"]["max_rel_dev"], OUT["C5_x"])
# ============ C6 gain on a surface ============
part = Sample.particles(seed=5, size_nm=500.0, n=25, r_range=(12, 28)); tip5 = Tip(5.0); mat = Material(1.0)
lim, _ = contact_stability_limit(tip5, mat, Contact(2.0, 1, 1), ins); rows = []
for frac in (0.01, 0.02, 0.05, 0.1, 0.3, 1.2):
    r = scan(part, tip5, mat, Contact(2.0, 3000.0, frac*lim, nx=64, ny=12), quiet); rows.append(dict(frac_of_limit=frac, height_error_nm=r.height_error_rms(), peak_force_nN=r.peak_force))
fr = np.array([x["frac_of_limit"] for x in rows[:4]]); er = np.array([x["height_error_nm"] for x in rows[:4]]); slope = float(np.polyfit(np.log(fr), np.log(er), 1)[0])
env5 = afm.dilate(part.h, part.ds, 5.0); from scipy.ndimage import map_coordinates
def _env_px(nx, ny):
    xs = (np.arange(nx)+0.5)*part.L/nx; ys = (np.arange(ny)+0.5)*part.L/ny; GY, GX = np.meshgrid((ys+part.pad)/part.ds, (xs+part.pad)/part.ds, indexing="ij"); return map_coordinates(env5, [GY, GX], order=1, mode="nearest")
envpx = _env_px(64, 12); post = []
for frac in (0.01, 0.02, 0.05, 0.1, 0.3, 1.2):
    r = scan(part, tip5, mat, Contact(2.0, 3000.0, frac*lim, nx=64, ny=12), quiet); d = np.concatenate([(r.height_trace-envpx).ravel(), (r.height_retrace-envpx).ravel()]); post.append(float(np.sqrt(np.mean((d-d.mean())**2))))
slope_env = float(np.polyfit(np.log([0.01, 0.02, 0.05, 0.1]), np.log(post[:4]), 1)[0])
OUT["C6_posthoc_vs_envelope"] = dict(error_vs_tip_envelope_nm=post, loglog_slope_low_gain=slope_env)
OUT["C6"] = dict(rows=rows, loglog_slope_low_gain=slope, err_at_1p2=rows[5]["height_error_nm"], err_at_0p3=rows[4]["height_error_nm"]); OUT["C6"]["pass"] = bool(-1.3 <= slope <= -0.7 and rows[5]["height_error_nm"] > rows[4]["height_error_nm"]); log("C6", slope)
# qualitative: speed -> blur (contact)
rows = []
for v in (1000.0, 2000.0, 4000.0, 8000.0):
    r = scan(part, tip5, mat, Contact(2.0, v, 0.1*lim, nx=64, ny=12), quiet); rows.append(dict(v=v, height_error_nm=r.height_error_rms()))
OUT["Cq_speed"] = dict(rows=rows, pass_=bool(all(rows[i+1]["height_error_nm"] > rows[i]["height_error_nm"] for i in range(3)))); OUT["Cq_speed"]["pass"] = OUT["Cq_speed"].pop("pass_")
json.dump(OUT, open(os.path.join(RES, "trends_contact.json"), "w"), indent=1)

# ================================ TAPPING ================================
OUTT = {}
cant = tp.Cantilever(); tipT = tp.Tip(10.0); matT = tp.Material(1.0)
# ---- A1 ramp amplitude error = s v / Ki
rampT = Sample.ramp(s_ramp, L=300.0); rows = []
for v in (1000.0, 2000.0, 4000.0):
    for Ki in (500.0, 1000.0, 2000.0):
        r = scan(rampT, Tip(10.0), Material(1.0), Tapping(0.8, v, Ki, nx=24, ny=2), quiet); sl = slice(8, 16)
        Asp = r.setpoint_amplitude; e = 0.5*((Asp-r.amplitude_trace[:, sl]).mean()-(Asp-r.amplitude_retrace[:, sl]).mean())
        rows.append(dict(v=v, Ki=Ki, e_sim=float(e), e_pred=float(s_ramp*v/Ki), ratio=float(e/(s_ramp*v/Ki))))
OUTT["A1"] = dict(rows=rows, max_abs_rel_dev=float(max(abs(x["ratio"]-1) for x in rows))); OUTT["A1"]["pass"] = bool(OUTT["A1"]["max_abs_rel_dev"] <= 0.05); log("A1", OUTT["A1"]["max_abs_rel_dev"], flush=True) if False else log("A1", OUTT["A1"]["max_abs_rel_dev"])
# ---- A2 ring-up time constant
rows = []
for Q in (60.0, 120.0, 240.0):
    cq = tp.Cantilever(Q=Q); st = np.zeros(3); T = 2*np.pi/cq.om; P = tp._P(cq, tipT, matT, 256); ts = []; As = []; t = 0.0; nper = 5
    for b in range(int(np.ceil(7*cq.tau_amp()/(nper*T)))):
        out = np.zeros(8); tp._lib.osc_run(tp._p(P), 600.0, tp._p(st), nper, tp._p(out)); t += nper*T; ts.append(t-0.5*nper*T); As.append(out[0])
    ts = np.array(ts); As = np.array(As); y = np.log(np.clip(1-As/cq.A0, 1e-6, None)); m = (As/cq.A0 > 0.1) & (As/cq.A0 < 0.95)
    p = np.polyfit(ts[m], y[m], 1); tau = -1/p[0]; rows.append(dict(Q=Q, tau_sim_us=float(tau), tau_pred_us=float(cq.tau_amp()), rel_diff=float(tau/cq.tau_amp()-1)))
OUTT["A2"] = dict(rows=rows, max_abs_rel_diff=float(max(abs(x["rel_diff"]) for x in rows))); OUTT["A2"]["pass"] = bool(OUTT["A2"]["max_abs_rel_diff"] <= 0.05); log("A2", OUTT["A2"]["max_abs_rel_diff"])
# ---- helpers for operating points
def approach_to_ratio(cant, tip, mat, ratio, zc0=40.0, step=0.5):
    st = None; prev = None; zc = zc0
    while zc > 0:
        r, st_new = tp.steady(cant, tip, mat, zc, state=st, measure_periods=20)
        if r["A"]/cant.A0 < ratio:
            lo, hi = zc, prev[0]; st_hi = prev[1]
            for _ in range(10):
                mid = 0.5*(lo+hi); rm, stm = tp.steady(cant, tip, mat, mid, state=st_hi, measure_periods=20)
                if rm["A"]/cant.A0 < ratio: lo = mid
                else: hi = mid; st_hi = stm
            rr, _ = tp.steady(cant, tip, mat, 0.5*(lo+hi), state=st_hi, measure_periods=20); rr["zc"] = 0.5*(lo+hi); return rr
        prev = (zc, st_new); st = st_new; zc -= step
    return None
# ---- A3 setpoint
rows = []
for ratio in (0.95, 0.85, 0.75, 0.6, 0.5):
    r = approach_to_ratio(cant, tipT, matT, ratio); rows.append(dict(ratio=ratio, A_over_A0=float(r["A"]/cant.A0), F_peak=float(r["F_peak"]), phase_deg=float(np.degrees(r["phase"])), F_mean=float(r["F_mean"])))
fp = [x["F_peak"] for x in rows]; OUTT["A3"] = dict(rows=rows, pass_=bool(all(fp[i+1] > fp[i] for i in range(4)))); OUTT["A3"]["pass"] = OUTT["A3"].pop("pass_"); log("A3", fp)
# ---- A4 tip radius edge width (tapping)
rows = []; st = Sample.step(Hs, L=300.0, ds=1.0)
for R in (10.0, 20.0, 50.0, 100.0):
    r = scan(st, Tip(R), Material(1.0), Tapping(0.8, 500.0, 2000.0, nx=100, ny=1), quiet); x = (np.arange(100)+0.5)*3.0
    z = 0.5*(r.height_trace[0]+r.height_retrace[0]); w = edge_width(z, x, Hs); rows.append(dict(R=R, w_sim=float(w), w_pred=float(w_pred(R, Hs)), rel_diff=float(w/w_pred(R, Hs)-1)))
OUTT["A4"] = dict(rows=rows, max_abs_rel_diff=float(max(abs(x["rel_diff"]) for x in rows))); OUTT["A4"]["pass"] = bool(OUTT["A4"]["max_abs_rel_diff"] <= 0.30); log("A4", OUTT["A4"]["max_abs_rel_diff"])
# ---- A5 stiffness
rows = []
for E in (0.1, 0.3, 1.0, 3.0):
    r = approach_to_ratio(cant, tipT, tp.Material(E), 0.8); rows.append(dict(E=E, F_peak=float(r["F_peak"]), phase_deg=float(np.degrees(r["phase"]))))
fp = [x["F_peak"] for x in rows]; ph = [x["phase_deg"] for x in rows]
OUTT["A5"] = dict(rows=rows, pass_=bool(all(fp[i+1] > fp[i] for i in range(3)) and all(ph[i+1] < ph[i] for i in range(3)))); OUTT["A5"]["pass"] = OUTT["A5"].pop("pass_"); log("A5", fp, ph)
# ---- A6 adhesion
rows = []
for Hm in (0.02, 0.07, 0.15, 0.30):
    tipH = tp.Tip(10.0, hamaker=Hm); r = approach_to_ratio(cant, tipH, matT, 0.8)
    sw = tp.sweep_zc(cant, tipH, matT, np.arange(30.0, 0.0, -0.25), measure_periods=20); n_att = int(sum(1 for q in sw if np.degrees(q["phase"]) > 90.3 and q["gap_min"] > 0.3))
    rows.append(dict(hamaker=Hm, F_peak=float(r["F_peak"]), n_attractive_points=n_att))
fp = [x["F_peak"] for x in rows]; na = [x["n_attractive_points"] for x in rows]
OUTT["A6"] = dict(rows=rows, pass_=bool(all(fp[i+1] > fp[i] for i in range(3)) and na[-1] > na[0])); OUTT["A6"]["pass"] = OUTT["A6"].pop("pass_"); log("A6", fp, na)
# ---- A7 drift (tapping)
r = scan(Sample.flat(300.0), Tip(10.0), Material(1.0), Tapping(0.8, 2000.0, 1500.0, nx=24, ny=4), quiet, Drift(vz=0.3))
line_skip = (24/4)*2*300.0/2000.0; zl = r.height_trace.mean(1); zl = zl-zl[0]; pred = 0.3*line_skip*np.arange(4)
OUTT["A7"] = dict(measured=zl.round(3).tolist(), predicted=pred.round(3).tolist(), max_rel_dev=float(np.max(np.abs(zl[1:]-pred[1:])/pred[1:]))); OUTT["A7"]["pass"] = bool(OUTT["A7"]["max_rel_dev"] <= 0.03); log("A7", OUTT["A7"]["max_rel_dev"])
# ---- qualitative: speed and Q -> blur (tapping)
partT = Sample.particles(seed=5, size_nm=400.0, n=18, r_range=(12, 25)); rows = []
for v in (1000.0, 2000.0, 4000.0, 8000.0):
    r = scan(partT, Tip(5.0), Material(1.0), Tapping(0.8, v, 1500.0, nx=40, ny=6), quiet); rows.append(dict(v=v, height_error_nm=r.height_error_rms()))
rowsQ = []
for Q in (60.0, 240.0):
    r = scan(partT, Tip(5.0), Material(1.0), Tapping(0.8, 4000.0, 1500.0, cantilever=Cantilever(3.0, 70.0, Q, 20.0), nx=40, ny=6), quiet); rowsQ.append(dict(Q=Q, height_error_nm=r.height_error_rms()))
OUTT["Aq"] = dict(speed=rows, Q=rowsQ, pass_speed=bool(all(rows[i+1]["height_error_nm"] > rows[i]["height_error_nm"] for i in range(3))), pass_Q=bool(rowsQ[1]["height_error_nm"] > rowsQ[0]["height_error_nm"]))
OUTT["Aq"]["pass"] = OUTT["Aq"]["pass_speed"] and OUTT["Aq"]["pass_Q"]
json.dump(OUTT, open(os.path.join(RES, "trends_tapping.json"), "w"), indent=1)
allp = {k: v["pass"] for d in (OUT, OUTT) for k, v in d.items() if "pass" in v}
log(json.dumps(allp, indent=1)); log("wall", time.time()-t0)
