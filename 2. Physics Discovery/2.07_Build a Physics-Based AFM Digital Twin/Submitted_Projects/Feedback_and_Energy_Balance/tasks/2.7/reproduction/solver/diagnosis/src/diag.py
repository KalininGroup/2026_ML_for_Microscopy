"""Diagnosis + advice from OBSERVABLES ONLY (SIMULATED data).
observe(res, c) copies only what an operator sees: trace/retrace height, error channel, scan size, line speed, gain setting,
setpoint force and spring constant. It never touches the hidden cause, tip radius, loop crossover (Ki_crit), E, drift."""
import numpy as np
KI_NOM = 5000.0   # instrument unit: gain 1.0 == 5000 /s (a nominal full-scale-ish value, the same for every case)

def observe(res, c):
    return dict(z_tr=res["z_tr"], z_rt=res["z_rt"], e_tr=res["e_tr"], e_rt=res["e_rt"], L=res["L"], v=res["v"],
                gain=res["Ki"]/KI_NOM, F0=c["F0"], k=c["k"], d_sp=c["F0"]/c["k"], nx=res["nx"], ny=res["ny"])

def _rms(a): return float(np.sqrt(np.mean(np.square(a))))

def features(o):
    nx, ny, L, v = o["nx"], o["ny"], o["L"], o["v"]; p = L/nx
    f = {}
    f["log_gain"] = np.log10(o["gain"]); f["log_v"] = np.log10(v); f["log_dsp"] = np.log10(o["d_sp"])
    ztr, zrt, etr, ert = o["z_tr"], o["z_rt"], o["e_tr"], o["e_rt"]
    # slope of height along x (nm/nm), central difference on lightly smoothed line
    def slope(z): return np.gradient(z, p, axis=1)
    s_tr, s_rt = slope(ztr), slope(zrt)
    # lag model: e = beta * slope (beta ~ v/Ki, sign flips with direction since the same x-direction slope is traversed the other way)
    def beta(e, s, sgn):
        x = sgn*s; return float(np.sum(x*e)/(np.sum(x*x)+1e-12)), x
    b1, x1 = beta(etr, s_tr, +1); b2, x2 = beta(ert, s_rt, -1)
    bet = 0.5*(b1+b2)
    f["lag_ratio"] = np.log10(max(bet, 1e-6)*o["gain"]*KI_NOM/v)      # ~0 when e follows s*v/Ki
    res1 = etr-b1*x1; res2 = ert-b2*x2
    f["e_rms_rel"] = np.log10(0.5*(_rms(etr)+_rms(ert))/o["d_sp"]+1e-9)
    f["e_res_rel"] = np.log10(0.5*(_rms(res1)+_rms(res2))/o["d_sp"]+1e-9)
    f["e_res_frac"] = float(0.5*(_rms(res1)/(_rms(etr)+1e-12)+_rms(res2)/(_rms(ert)+1e-12)))
    # high-frequency part of error: second difference energy relative to error energy
    def hf(e): d2 = e[:, 2:]-2*e[:, 1:-1]+e[:, :-2]; return _rms(d2)/(np.sqrt(6)*(_rms(e)+1e-12))
    f["e_hf"] = float(0.5*(hf(etr)+hf(ert)))
    f["e_hf_abs"] = np.log10(0.5*(_rms(etr[:, 2:]-2*etr[:, 1:-1]+etr[:, :-2])+_rms(ert[:, 2:]-2*ert[:, 1:-1]+ert[:, :-2]))/np.sqrt(6)/o["d_sp"]+1e-9)
    # error-channel lag-1 autocorrelation of residual (ringing -> oscillation, noise -> ~0)
    def ac(e): r = e-e.mean(1, keepdims=True); return float(np.mean(np.sum(r[:, 1:]*r[:, :-1], 1)/(np.sum(r*r, 1)+1e-12)))
    f["e_ac1"] = 0.5*(ac(res1)+ac(res2))
    # height-channel roughness at pixel scale
    def zr(z): d2 = z[:, 2:]-2*z[:, 1:-1]+z[:, :-2]; return _rms(d2)/np.sqrt(6)
    f["z_hf"] = np.log10(0.5*(zr(ztr)+zr(zrt))+1e-9); f["z_hf_rel"] = np.log10((0.5*(zr(ztr)+zr(zrt)))/ (np.std(ztr)+1e-9)+1e-9)
    # trace-retrace: best common x-shift (sub-pixel via parabola on cross-correlation), residual, ramp of difference
    dz = ztr-zrt
    f["tr_rt_rms"] = np.log10(_rms(dz-dz.mean())+1e-9)
    xs = (np.arange(nx)-nx/2)*p
    # robust ramp slope of trace-retrace difference per line, then average; convert to total z drift over a frame
    sl = []
    for j in range(ny):
        y = dz[j]; yy = np.convolve(y, np.ones(5)/5, mode="same")[2:-2]; xx = xs[2:-2]
        sl.append(np.polyfit(xx, yy, 1)[0])
    ramp = float(np.median(sl)); f["zdrift_total"] = np.log10(abs(ramp)*L*nx+1e-9)   # nm
    f["zdrift_total_signed_abs"] = abs(ramp)*L*nx
    f["zdrift_snr"] = float(abs(np.median(sl))/(1.4826*np.median(np.abs(np.array(sl)-np.median(sl)))/np.sqrt(ny)+1e-12))
    # shift between trace and retrace from cross-correlation of line means (nm) minus what lag predicts (2*beta... handled by classifier)
    def xshift(a, b):
        a = a-a.mean(); b = b-b.mean(); cc = np.fft.irfft(np.fft.rfft(a)*np.conj(np.fft.rfft(b)), n=a.size); cc = np.roll(cc, a.size//2)
        i = int(np.argmax(cc)); 
        if 0 < i < a.size-1:
            y0, y1, y2 = cc[i-1], cc[i], cc[i+1]; den = (y0-2*y1+y2); d = 0.5*(y0-y2)/den if abs(den) > 1e-12 else 0.0
        else: d = 0.0
        return (i-a.size//2+d)*p
    sh = [xshift(ztr[j], zrt[j]) for j in range(ny)]
    f["shift_nm_med"] = float(np.median(sh)); f["shift_over_lag"] = float(np.median(sh))/(2*max(bet, 1e-6)+1e-9)
    # edge steepness and tip-imaging: radius of curvature at prominent local maxima along x
    z = 0.5*(ztr+zrt)
    sc = np.std(np.gradient(z, p, axis=1))
    f["slope_p99"] = float(np.percentile(np.abs(np.gradient(z, p, axis=1)), 99)); f["slope_p99_log"] = np.log10(f["slope_p99"]+1e-6)
    d2 = (z[:, 2:]-2*z[:, 1:-1]+z[:, :-2])/p**2
    mx = (z[:, 1:-1] > z[:, :-2]) & (z[:, 1:-1] >= z[:, 2:]) & (d2 < 0)
    # prominence: height above the local min within +-6 px
    from scipy.ndimage import minimum_filter1d
    zmin = minimum_filter1d(z, 13, axis=1)[:, 1:-1]; prom = z[:, 1:-1]-zmin
    sel = mx & (prom > 2.0)
    if sel.sum() >= 5:
        R = 1.0/np.abs(d2[sel]); f["peak_R_p10"] = np.log10(np.percentile(R, 10)); f["peak_R_med"] = np.log10(np.median(R)); f["n_peaks"] = float(sel.sum())
    else:
        f["peak_R_p10"] = np.log10(2000.0); f["peak_R_med"] = np.log10(2000.0); f["n_peaks"] = float(sel.sum())
    f["z_std"] = np.log10(np.std(z)+1e-9)
    # flatness: fraction of pixels with |e| below 0.02*d_sp
    f["frac_quiet"] = float(np.mean(np.abs(np.concatenate([etr.ravel(), ert.ravel()])) < 0.02*o["d_sp"]))
    f["frac_contact_lost"] = float(np.mean(np.concatenate([etr.ravel(), ert.ravel()]) < -0.8*o["d_sp"]))
    return f

FEATURE_ORDER = ["log_gain", "log_v", "lag_ratio", "e_rms_rel", "e_res_rel", "e_res_frac", "e_hf", "e_hf_abs", "e_ac1", "z_hf", "z_hf_rel", "tr_rt_rms",
                 "zdrift_total", "zdrift_snr", "shift_over_lag", "slope_p99_log", "peak_R_p10", "peak_R_med", "z_std", "frac_quiet", "frac_contact_lost", "log_dsp"]
SETTINGS_ONLY = ["log_gain", "log_v", "log_dsp"]

ROBUST_ORDER = [f for f in FEATURE_ORDER if f not in ("e_hf_abs", "z_hf", "tr_rt_rms", "frac_quiet", "z_std", "log_dsp")]
FEATURE_SETS = {"full": FEATURE_ORDER, "robust": ROBUST_ORDER}
