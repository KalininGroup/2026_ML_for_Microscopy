"""Contact-mode AFM twin (SIMULATED). Python side: Hertz table, loop analysis, surfaces, scan wrapper.
Units: nm, s, nN, N/m == nN/nm, E in GPa == nN/nm^2."""
import ctypes, warnings, numpy as np
from . import _native, _pycontact
dp = ctypes.POINTER(ctypes.c_double)
_lib = _native.load("contact")
if _lib is not None:
    _lib.run_frame.argtypes = [dp, ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, ctypes.c_int, dp, ctypes.c_int] + [dp]*7
    _lib.dilate.argtypes = [dp, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, dp]
BACKEND = "c" if _lib is not None else "python"
def _p(a): return a.ctypes.data_as(dp)

def dilate(h, ds, R):
    h = np.ascontiguousarray(h, float)
    if _lib is None: return _pycontact.dilate(h, ds, R)
    out = np.empty_like(h); _lib.dilate(_p(h), h.shape[1], h.shape[0], ds, R, _p(out)); return out

def hertz_table(k, E, R, Fad=0.0, cmax=None, dc=0.01):
    """d_eq(c): cantilever deflection (nm) for closure c=d+delta (nm). k nN/nm, E GPa, R nm, Fad nN (constant pull-off).
    k d = A delta^1.5 - Fad, A=4/3 E sqrt(R). Contact exists for delta>0, d(c<c_off)=0 (snap-off, no hysteresis)."""
    A = 4.0/3.0*E*np.sqrt(R)
    c_off = -Fad/k
    if cmax is None: cmax = 12.0*(10/ k)**0 + 0
    # choose cmax so that max force ~ 40 nN
    dmax = 60.0/k; 
    # solve for delta grid, build c = d+delta
    dl = np.concatenate([[0], np.geomspace(1e-4, 400.0, 6000)])
    d = (A*dl**1.5 - Fad)/k
    c = d + dl
    keep = d <= dmax + 5
    c, d = c[keep], d[keep]
    cg = np.arange(c_off, c[-1], dc)
    dg = np.interp(cg, c, d)
    return c_off, dc, dg

def setpoint_info(k, E, R, F0, Fad=0.0):
    """Hertz indentation at setpoint, contact stiffness, deflection fraction g=dd/dc."""
    A = 4.0/3.0*E*np.sqrt(R)
    dl = ((F0+Fad)/A)**(2/3)
    kc = 1.5*A*dl**0.5
    g = kc/(k+kc)
    return dict(delta=dl, kc=kc, g=g, d_sp=F0/k)

def loop_L(w, Ki, Kp, g, wz, zeta, tau_d, tau_c):
    s = 1j*w
    return (Ki/s + Kp)*g*np.exp(-s*tau_d)*wz**2/(s**2+2*zeta*wz*s+wz**2)/(1+s*tau_c)

def ki_crit(g, Kp_over_Ki, wz, zeta, tau_d, tau_c):
    """Ki at which the open loop (Ki(1/s+Kp_over_Ki) g P(s)) has gain 1 at the -180deg crossing (Nyquist). Returns (Ki_crit, f180 Hz)."""
    w = np.geomspace(10, 2e6, 400000)
    L1 = loop_L(w, 1.0, Kp_over_Ki, g, wz, zeta, tau_d, tau_c)
    ph = np.unwrap(np.angle(L1))
    idx = np.where(ph < -np.pi)[0]
    if len(idx) == 0: return np.inf, np.nan
    i = idx[0]; w0 = w[i-1] + (w[i]-w[i-1])*(-np.pi-ph[i-1])/(ph[i]-ph[i-1])
    mag = abs(loop_L(np.array([w0]), 1.0, Kp_over_Ki, g, wz, zeta, tau_d, tau_c))[0]
    return 1.0/mag, w0/2/np.pi

def scan(surf, ds, pad, L, nx, ny, v, k, E, R, F0, Ki, kp_ratio, fz, zeta, tau_d, tau_c, noise_d, noise_z,
         tau_n=30e-6, Fad=0.0, drift=(0,0,0), tau_th=0.0, t0=0.0, seed=1, dt=2e-6, tip_R_for_dilate=None, env=None, zsat=0.0):
    """Run one frame. surf: 2D true surface on grid (spacing ds, origin -pad). Returns dict.
    If env is given it is used as the apex envelope; else computed from tip radius R (geometric dilation).
    line_skip: real time between simulated lines = (nx/ny)*2L/v (we simulate every (nx/ny)-th line of an nx-line frame), so ny must not exceed nx."""
    if ny > nx: raise ValueError("ny (%d) must not exceed nx (%d): ny lines are sampled evenly from an nx-line frame (line time = (nx/ny)*2L/v); use ny <= nx" % (ny, nx))
    if env is None: env = dilate(surf, ds, R if tip_R_for_dilate is None else tip_R_for_dilate)
    c_off, dc, dtab = hertz_table(k, E, R, Fad)
    d_sp = F0/k
    P = np.zeros(26)
    P[0]=L; P[1]=v; P[2]=dt; P[3]=tau_c; P[4]=d_sp; P[5]=Ki; P[6]=Ki*kp_ratio; P[7]=2*np.pi*fz; P[8]=zeta; P[9]=tau_d
    P[10]=noise_d; P[11]=noise_z; P[12]=tau_n; P[13],P[14],P[15]=drift; P[16]=tau_th; P[17]=t0; P[18]=pad; P[19]=ds
    P[20]=c_off; P[21]=dc; P[22]=k; P[23]=seed; P[24]=(nx/ny)*2*L/v; P[25]=zsat
    env = np.ascontiguousarray(env, float); dtab = np.ascontiguousarray(dtab, float)
    out = [np.zeros((ny, nx)) for _ in range(6)]; st = np.zeros(2)
    if _lib is None: _pycontact.run_frame(P, nx, ny, env, dtab, out, st)
    else: _lib.run_frame(_p(P), nx, ny, _p(env), env.shape[1], env.shape[0], _p(dtab), len(dtab), *[_p(o) for o in out], _p(st))
    z_tr, z_rt, e_tr, e_rt, f_tr, f_rt = out
    return dict(z_tr=z_tr, z_rt=z_rt, e_tr=e_tr, e_rt=e_rt, f_tr=f_tr, f_rt=f_rt, fmax=st[0], d_sp=d_sp, env=env)
