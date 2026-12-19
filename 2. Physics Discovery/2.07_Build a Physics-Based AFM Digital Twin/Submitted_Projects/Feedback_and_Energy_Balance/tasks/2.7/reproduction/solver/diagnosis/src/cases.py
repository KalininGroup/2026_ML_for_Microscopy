"""Case generator (SIMULATED). split='dev' or 'unseen'. Surfaces, noise and cantilever/instrument ranges differ between splits.
Hidden cause is stored in case['cause'] and is NEVER passed to the diagnosis (see diag.py: it receives only observe(case, result))."""
import numpy as np
from scipy.ndimage import gaussian_filter
import afm

CAUSES = ["none", "low", "high", "fast", "drift", "blunt"]
NX, NY = 96, 24
DS, PAD = 4.0, 120.0
KP_RATIO = 30e-6   # Kp = Ki*30 us (one knob scales both)
EPS_LAG, S_REF = 0.06, 0.5

def _u(r, lo, hi): return float(r.uniform(lo, hi))
def _lu(r, lo, hi): return float(np.exp(r.uniform(np.log(lo), np.log(hi))))
def _either(r, a, b): return a if r.random() < 0.5 else b

def make_surface(r, family, L):
    n = int((L + 2*PAD)/DS) + 2
    xs = np.arange(n)*DS - PAD
    X, Y = np.meshgrid(xs, xs)
    h = np.zeros((n, n))
    def rough(amp, corr_nm):
        f = gaussian_filter(r.normal(size=(n, n)), corr_nm/DS); return f/np.std(f)*amp
    if family == "particles":
        h += rough(_u(r, 0.3, 1.2), _u(r, 25, 60))
        for _ in range(int(r.integers(120, 260))):
            rad = _u(r, 8, 25); ht = rad*_u(r, 0.4, 1.0); cx, cy = r.uniform(-PAD/2, L+PAD/2, 2)
            rr2 = (X-cx)**2+(Y-cy)**2; R2 = (rad**2+ht**2)/(2*ht)   # spherical cap
            cap = np.sqrt(np.maximum(R2**2-rr2, 0))-(R2-ht); h = np.maximum(h, np.maximum(cap, h) if False else h) if False else h
            h += np.where(rr2 < rad**2, np.maximum(cap, 0), 0.0)
    elif family == "film":
        h += rough(_u(r, 1.0, 2.5), _u(r, 25, 45))
        for _ in range(int(r.integers(20, 50))):
            w = _u(r, 30, 100); hh = _u(r, 1.0, 5.0)*_either(r, 1, -1); cx, cy = r.uniform(-PAD/2, L+PAD/2, 2); a = r.uniform(0, np.pi)
            u = (X-cx)*np.cos(a)+(Y-cy)*np.sin(a); v = -(X-cx)*np.sin(a)+(Y-cy)*np.cos(a)
            h += np.where((abs(u) < w/2) & (abs(v) < w*_u(r, 0.5, 1.2)/2), hh, 0.0)
    elif family == "terraces":
        h += rough(_u(r, 0.2, 0.6), _u(r, 15, 35))
        a = r.uniform(0, np.pi); n_edges = int(r.integers(8, 15))
        pos = np.sort(r.uniform(-PAD/2, L+PAD/2, n_edges)); wig = gaussian_filter(r.normal(size=n), 8)*0+0
        u = X*np.cos(a)+Y*np.sin(a) + gaussian_filter(r.normal(size=(n, n)), 12)*6
        for p in pos:
            hh = _u(r, 1.5, 8.0)*_either(r, 1, -1); wd = _u(r, 1.0, 3.0)
            h += hh*0.5*(1+np.tanh((u-p)/wd))
        for _ in range(int(r.integers(15, 40))):
            rad = _u(r, 15, 45); cx, cy = r.uniform(-PAD/2, L+PAD/2, 2); h -= _u(r, 1.5, 5)*(((X-cx)**2+(Y-cy)**2) < rad**2)
    elif family == "ripples":
        a = r.uniform(0, np.pi); per = _u(r, 60, 140); amp = _u(r, 2, 8)
        u = X*np.cos(a)+Y*np.sin(a); h += amp*np.sign(np.sin(2*np.pi*u/per))*np.abs(np.sin(2*np.pi*u/per))**0.5
        h = gaussian_filter(h, 1.2)
        for _ in range(int(r.integers(2, 6))):
            rad = _u(r, 60, 120); ht = _u(r, 10, 30); cx, cy = r.uniform(-PAD/2, L+PAD/2, 2)
            h += ht*np.exp(-((X-cx)**2+(Y-cy)**2)/(2*(rad/2)**2))
        h += rough(_u(r, 0.2, 0.6), 20)
    # static tilt (part of the true surface)
    return h, X, Y

def draw_case(seed, split, cause):
    r = np.random.default_rng(seed)
    dev = split == "dev"
    c = dict(seed=int(seed), split=split, cause=cause)
    c["L"] = _u(r, 800, 1400)
    c["family"] = r.choice(["particles", "film"] if dev else ["terraces", "ripples"])
    # cantilever / sample / instrument
    c["k"] = _lu(r, 0.12, 0.6) if dev else _either(r, _lu(r, 0.04, 0.09), _lu(r, 0.9, 2.0))
    c["E"] = _lu(r, 0.05, 2.0) if dev else _either(r, _lu(r, 0.008, 0.04), _lu(r, 3.0, 8.0))
    c["F0"] = _u(r, 1.0, 3.0) if dev else _either(r, _u(r, 0.5, 1.0), _u(r, 3.0, 5.0))
    c["Fad"] = _u(r, 0.0, 0.5) if dev else _u(r, 0.5, 2.0)
    c["R_sharp"] = _u(r, 10, 25) if dev else _either(r, _u(r, 8, 10), _u(r, 25, 40))
    c["noise_d"] = _u(r, 0.03, 0.08) if dev else _u(r, 0.08, 0.20)
    c["noise_z"] = _u(r, 0.02, 0.04) if dev else _u(r, 0.04, 0.08)
    c["fz"] = _u(r, 2500, 4500) if dev else _either(r, _u(r, 1600, 2500), _u(r, 4500, 6000))
    c["zeta"] = _u(r, 0.3, 0.6) if dev else _either(r, _u(r, 0.2, 0.3), _u(r, 0.6, 0.8))
    c["tau_d"] = _u(r, 30e-6, 80e-6) if dev else _either(r, _u(r, 20e-6, 30e-6), _u(r, 80e-6, 120e-6))
    c["tau_c"] = _u(r, 4e-6, 12e-6) if dev else _either(r, _u(r, 3e-6, 4e-6), _u(r, 12e-6, 18e-6))
    c["tilt"] = list(r.normal(size=2)/np.sqrt(2)*(0.006 if dev else 0.012))
    c["rho_ok"] = _u(r, 0.08, 0.3)
    # speed that this loop can follow: lag e = s*v/Ki (exact, see checks.json) kept below EPS of the setpoint deflection for slope S_REF
    g0 = afm.setpoint_info(c["k"], c["E"], c["R_sharp"], c["F0"], c["Fad"])["g"]
    Kc0, _ = afm.ki_crit(g0, KP_RATIO, 2*np.pi*c["fz"], c["zeta"], c["tau_d"], c["tau_c"])
    v_allow = float(np.clip(EPS_LAG*(c["F0"]/c["k"])*c["rho_ok"]*Kc0/S_REF, 800.0, 20000.0))
    c["v_allow"] = v_allow; c["v_ok"] = v_allow*_u(r, 0.4, 1.0)   # nm/s
    bg = r.normal(size=3)*0.004; c["drift_bg"] = list(bg)
    # cause-specific
    rho, vmul, drift, tau_th, Rm = c["rho_ok"], 1.0, list(bg), 0.0, 1.0
    if cause == "low": rho = _lu(r, 0.002, 0.010)
    elif cause == "high": rho = _u(r, 0.98, 1.4)
    elif cause == "fast": vmul = _u(r, 3.0, 10.0)*v_allow/c["v_ok"]
    elif cause == "drift":
        sgn = r.choice([-1, 1], size=3); mag = r.uniform(0.10, 0.40, size=3)
        drift = list(sgn*mag); tau_th = _u(r, 300, 1500)
    elif cause == "blunt": Rm = _u(r, 5.0, 12.0) if dev else _u(r, 4.0, 14.0)
    c["rho"] = rho; c["vmul"] = vmul; c["drift"] = drift; c["tau_th"] = tau_th; c["R_mult"] = Rm
    c["surf_seed"] = int(r.integers(1, 2**31)); c["noise_seed"] = int(r.integers(1, 2**31))
    return c

def build(c):
    """Materialise the true surface and nominal loop numbers."""
    r = np.random.default_rng(c["surf_seed"])
    h, X, Y = make_surface(r, c["family"], c["L"])
    h = h + c["tilt"][0]*X + c["tilt"][1]*Y
    R = c["R_sharp"]*c["R_mult"]
    info = afm.setpoint_info(c["k"], c["E"], R, c["F0"], c["Fad"])
    Kc, f180 = afm.ki_crit(info["g"], KP_RATIO, 2*np.pi*c["fz"], c["zeta"], c["tau_d"], c["tau_c"])
    return h, dict(g=info["g"], Ki_crit=Kc, f180=f180, d_sp=info["d_sp"])

_envcache = {}
def run(c, h, act=None, nlines=None, seed_off=0):
    """Run one frame for case c with optional action modifications act = dict(gain_mult, speed_mult, wait, R_mult_to_sharp)."""
    act = act or {}
    R = c["R_sharp"]*(1.0 if act.get("new_tip") else c["R_mult"])
    key = (c["seed"], round(R, 3), id(h))
    if key not in _envcache:
        if len(_envcache) > 6: _envcache.clear()
        _envcache[key] = afm.dilate(h, DS, R)
    env = _envcache[key]
    g = afm.setpoint_info(c["k"], c["E"], R, c["F0"], c["Fad"])["g"]
    Kc, _ = afm.ki_crit(g, KP_RATIO, 2*np.pi*c["fz"], c["zeta"], c["tau_d"], c["tau_c"])
    Ki = c["rho"]*Kc*act.get("gain_mult", 1.0) if "Ki_abs" not in act else act["Ki_abs"]
    v = c["v_ok"]*c["vmul"]*act.get("speed_mult", 1.0)
    t0 = act.get("wait", 0.0)
    ny = nlines or NY
    res = afm.scan(h, DS, PAD, L=c["L"], nx=NX, ny=ny, v=v, k=c["k"], E=c["E"], R=R, F0=c["F0"], Ki=Ki, kp_ratio=KP_RATIO,
                   fz=c["fz"], zeta=c["zeta"], tau_d=c["tau_d"], tau_c=c["tau_c"], noise_d=c["noise_d"], noise_z=c["noise_z"],
                   Fad=c["Fad"], drift=tuple(c["drift"]), tau_th=c["tau_th"], t0=t0, seed=c["noise_seed"]+seed_off, env=env)
    res.update(Ki=Ki, v=v, L=c["L"], nx=NX, ny=ny, F0=c["F0"], R=R)
    return res

def truth_at_pixels(h, c, ny=NY):
    L = c["L"]; xs = (np.arange(NX)+0.5)*L/NX; ys = (np.arange(ny)+0.5)*L/ny
    from scipy.ndimage import map_coordinates
    gx = (xs+PAD)/DS; gy = (ys+PAD)/DS
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    return map_coordinates(h, [GY, GX], order=1, mode="nearest")

def metrics(c, h, res):
    ny = res["ny"]; T = truth_at_pixels(h, c, ny)
    dtr = res["z_tr"]-T; drt = res["z_rt"]-T
    allv = np.concatenate([dtr.ravel(), drt.ravel()]); m = allv.mean()
    err = float(np.sqrt(np.mean((allv-m)**2)))
    fpk = float(res["fmax"])
    return dict(err_h=err, fpk=fpk, fpk_rel=fpk/c["F0"], force_rms=float(np.sqrt(np.mean(np.concatenate([(res["f_tr"]-c["F0"]).ravel(), (res["f_rt"]-c["F0"]).ravel()])**2))))
