"""Per-pixel force-curve preparation and features. A pixel = one WaveMode period (612 points, 3 MS/s).
Model of the signal (see README): the cantilever is bent by photothermal drive, so the tip height is the deflection d(t)
and the free wave fw(t) is the height the tip would reach without the surface. x = d - fw (nm) is the extra deflection
caused by the surface; force = k * (x - baseline), repulsive positive. Approach = samples 0..IA (fw falls), retract = IA..611."""
import numpy as np
from fio import NPTS
import calib

IA = 306            # index of the free-wave minimum: the turning point
BW = (50, 140)      # baseline window on the approach branch, far from the surface

def to_x(curves, m):
    """int16 counts (n,612) -> (d, x) in nm."""
    d = curves.astype(np.float32) * np.float32(m.nm_per_count)
    fw = (m.fw * m.nm_per_count).astype(np.float32)
    return d, d - fw[None, :], fw

def baseline_fit(x, win=BW):
    """linear baseline (offset at window start, slope per sample) and residual rms on the window."""
    a, b = win; t = np.arange(a, b, dtype=np.float32); tc = t - t.mean()
    seg = x[:, a:b]; mu = seg.mean(1); sl = (seg * tc).sum(1) / (tc ** 2).sum()
    res = seg - mu[:, None] - sl[:, None] * tc[None]
    return mu, sl, t.mean(), res.std(1)

def hf_noise(x, win=BW):
    seg = x[:, win[0]:win[1]]; return np.diff(seg, axis=1).std(1) / np.sqrt(2)

def corrected(x):
    mu, sl, tm, rms = baseline_fit(x)
    t = np.arange(NPTS, dtype=np.float32)
    return x - mu[:, None] - sl[:, None] * (t[None] - tm), (mu, sl, rms)

def threshold_contact(xc, sigma, nsig=4.0, minnm=2.0, lo=100):
    """First approach sample after `lo` where xc stays above max(nsig*sigma, minnm) for 3 consecutive samples; index (float) or nan."""
    thr = np.maximum(nsig * sigma, minnm)[:, None]
    above = xc[:, lo:IA + 1] > thr
    ok = above[:, :-2] & above[:, 1:-1] & above[:, 2:]
    has = ok.any(1); i = ok.argmax(1) + lo
    return np.where(has, i, np.nan)

def smooth(x, w=5):
    k = np.ones(w, np.float32) / w
    pad = np.pad(x, ((0, 0), (w // 2, w // 2)), mode='edge')
    c = np.cumsum(np.pad(pad, ((0, 0), (1, 0))), axis=1)
    return (c[:, w:] - c[:, :-w]) / w

def features(curves, m, cal=None):
    """dict of per-pixel features (arrays of length n). cal = dict(a, phi) from calib.py adds the quantities on the calibrated height axis."""
    d, x, fw = to_x(curves, m)
    xc, (mu, sl, rms) = corrected(x)
    sig = hf_noise(x)
    xs = smooth(xc, 9)
    n = len(x); k = m.k
    # peak repulsive deflection on approach+early retract
    seg = xs[:, 150:IA + 80]; ip = seg.argmax(1) + 150; peak = seg.max(1)
    idx = np.arange(NPTS)[None]
    # adhesion: deepest attractive deflection after the peak
    after = np.where(idx > ip[:, None], xs, np.inf)
    adh = -np.minimum(after[:, :].min(1), 0)
    # loading slope rho = d xc / d(-fw) between 20% and 80% of peak on approach
    f = -fw[None]; lo = (xs > 0.2 * peak[:, None]) & (xs < 0.8 * peak[:, None]) & (idx < ip[:, None]) & (idx > 120)
    cnt = lo.sum(1); fm = (f * lo).sum(1) / np.maximum(cnt, 1); xm = (xs * lo).sum(1) / np.maximum(cnt, 1)
    cov = ((f - fm[:, None]) * (xs - xm[:, None]) * lo).sum(1); var = (((f - fm[:, None]) ** 2) * lo).sum(1)
    rho = np.where(cnt >= 5, cov / np.maximum(var, 1e-6), np.nan)
    # dissipation: loop integral of F dz over the contact part (aJ = nN nm)
    dd = np.diff(d, axis=1); F = k * xc
    diss = -(0.5 * (F[:, 1:] + F[:, :-1]) * dd)[:, 150:].sum(1)
    # contact time (samples above 3 sigma, smoothed) and contact point
    thr = np.maximum(4 * sig, 2.0)[:, None]
    tcont = (xs > thr).sum(1)
    ic = threshold_contact(xc, sig)
    zc = np.where(np.isnan(ic), np.nan, np.take_along_axis(d, np.nan_to_num(ic).astype(int)[:, None], 1)[:, 0])
    # ringing amplitude at the end of retract (high-pass)
    hp = xc[:, 480:] - smooth(xc[:, 480:], 41)
    ring = hp.std(1)
    out = dict(peak=peak, adh=adh, rho=rho, diss=diss, tcont=tcont.astype(np.float32), ic=ic, zc=zc, ring=ring,
               noise=sig, base_off=mu, base_slope=sl, base_rms=rms, dmin=d[:, IA - 40:IA + 40].min(1), ip=ip.astype(np.float32))
    if cal is None: return out
    # --- quantities on the calibrated height axis (calib.py): tip height = P + x, P = a * fw(t - tau)
    P = calib.position(fw, cal)
    rho_h, phi_h, rms_h = calib.harmonic(xc, fw)                 # in-contact slope and phase against the RAW free wave (no calibration needed)
    slope, kstor, tand = calib.stiffness(rho_h, phi_h, k, cal)   # slope on the calibrated axis (1 = rigid), sample stiffness N/m, apparent loss tangent
    ioff = np.where(idx > ip[:, None], xs, np.inf).argmin(1)     # sample of the adhesion minimum (pull-off)
    inwin = (np.nan_to_num(ic, nan=1e9) < calib.WIN[0]) & (ioff > calib.WIN[1])   # tip in contact during the whole fit window
    # dissipation = -loop integral of F dz over the WHOLE period, closed (last sample joined to the first). On a closed loop the x dx part of
    # F dz vanishes, and so does any baseline that is an offset or linear in the height: no baseline fit enters (the old `diss` starts at
    # sample 150 with a baseline extrapolated in time, which gave negative values on the stiff areas).
    xm = 0.5 * (x + np.roll(x, -1, axis=1))
    diss_cal = -k * (xm * (np.roll(P, -1) - P)[None]).sum(1); diss_raw = -k * (xm * (np.roll(fw, -1) - fw)[None]).sum(1)
    # adhesion and peak with a baseline that is linear in the HEIGHT (free wave), fitted on samples 30-147 (3 ringing periods), as Nanosurf's
    # script does. The baseline linear in TIME of `adh` is extrapolated 300 samples to the pull-off; judged by the force long after pull-off,
    # which must be zero, it is off by 10-15 nN on the stiff areas, the height-linear one by less than 0.6 nN (offset only: up to 1.3 nN).
    fb = fw[30:147] - fw[30:147].mean(); b1 = (x[:, 30:147] * fb[None]).sum(1) / (fb ** 2).sum()
    x0 = smooth(x - x[:, 30:147].mean(1, keepdims=True) - b1[:, None] * (fw[None] - fw[30:147].mean()), 9)
    peak0 = x0[:, 150:IA + 80].max(1); adh0 = -np.minimum(np.where(idx > ip[:, None], x0, np.inf).min(1), 0); out.update(base_hslope=b1, after=x0[:, 560:600].mean(1))
    out.update(adh0=adh0, peak0=peak0)
    zc_cal = np.where(np.isnan(ic), np.nan, (P[None] + xc)[np.arange(n), np.nan_to_num(ic).astype(int)])
    out.update(rho_h=rho_h, phi_h=phi_h, rms_h=rms_h, slope=slope, kstor=kstor, tand=tand, ioff=ioff.astype(np.float32), inwin=inwin.astype(np.float32),
               diss_cal=diss_cal, diss_raw=diss_raw, zc_cal=zc_cal, zc_raw=np.where(np.isnan(ic), np.nan, (fw[None] + xc)[np.arange(n), np.nan_to_num(ic).astype(int)]))
    return out
