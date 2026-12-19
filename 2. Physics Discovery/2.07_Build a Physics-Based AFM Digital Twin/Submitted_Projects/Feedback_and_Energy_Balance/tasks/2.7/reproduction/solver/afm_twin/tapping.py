"""Tapping-mode (amplitude-modulation) AFM twin. SIMULATED. Units: nm, us, nN (k in N/m == nN/nm, E in GPa == nN/nm^2, Hamaker in nN*nm: 7e-20 J = 0.07)."""
import ctypes, numpy as np
from . import _native
dp = ctypes.POINTER(ctypes.c_double)
def _p(a): return a.ctypes.data_as(dp)
class _Lib:
    """Loads the compiled tapping kernel on first use (error with install hint if no compiler)."""
    _l = None
    def _get(self):
        if self._l is None:
            l = _native.require("tapping", "Tapping mode"); l.osc_run.argtypes = [dp, ctypes.c_double, dp, ctypes.c_int, dp]
            l.run_tap.argtypes = [dp, ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, ctypes.c_int] + [dp]*9; self._l = l
        return self._l
    def __getattr__(self, k): return getattr(self._get(), k)
_lib = _Lib()

class Cantilever:
    """First eigenmode point-mass cantilever. f0 in kHz, k in N/m."""
    def __init__(self, k=3.0, f0_kHz=70.0, Q=120.0, A0=20.0, drive_ratio=1.0):
        self.k, self.Q, self.A0 = k, Q, A0
        self.om0 = 2*np.pi*f0_kHz*1e-3          # rad/us
        self.m = k/self.om0**2                  # nN us^2/nm
        self.om = self.om0*drive_ratio
        r = self.om/self.om0
        # drive force so that the FREE amplitude at the drive frequency equals A0
        self.Fd = A0*k*np.sqrt((1-r*r)**2+(r/Q)**2)
    @property
    def f0_kHz(self): return self.om0/2/np.pi*1e3
    def free_amplitude(self, om=None):
        om = self.om if om is None else om; r = om/self.om0
        return self.Fd/self.k/np.sqrt((1-r*r)**2+(r/self.Q)**2)
    def free_phase(self, om=None):
        om = self.om if om is None else om; r = om/self.om0
        return np.arctan2(r/self.Q, 1-r*r)
    def tau_amp(self): return 2*self.Q/self.om0   # amplitude time constant in us

class Tip:
    """radius_nm; hamaker in nN*nm (7e-20 J = 0.07); a0 intermolecular distance nm."""
    def __init__(self, radius_nm=10.0, hamaker=0.07, a0=0.3): self.R, self.H, self.a0 = radius_nm, hamaker, a0

class Material:
    """Sample: reduced modulus E_star in GPa, viscosity eta in nN us/nm^2 (energy loss in contact; 0 = none)."""
    def __init__(self, E_star=1.0, eta=0.0): self.E, self.eta = E_star, eta

def _P(cant, tip, mat, dt_per_period):
    T = 2*np.pi/cant.om
    return np.array([T/dt_per_period, cant.m, cant.k, cant.om0, cant.Q, cant.om, cant.Fd, tip.R, mat.E, tip.H, tip.a0, mat.eta])

def steady(cant, tip, mat, zc, state=None, settle_periods=None, measure_periods=40, dt_per_period=256):
    """Run the oscillator at fixed rest height zc above a flat surface until steady, then measure. Returns dict and final state."""
    P = _P(cant, tip, mat, dt_per_period); T = 2*np.pi/cant.om
    st = np.array([cant.A0*np.cos(-cant.free_phase()), cant.A0*cant.om*np.sin(-cant.free_phase()), 0.0]) if state is None else np.array(state, float)
    if settle_periods is None: settle_periods = int(np.ceil(10*cant.tau_amp()/T))
    out = np.zeros(8); _lib.osc_run(_p(P), zc, _p(st), int(settle_periods), _p(out))
    _lib.osc_run(_p(P), zc, _p(st), int(measure_periods), _p(out))
    return dict(A=out[0], phase=out[1], E_dis=out[2], gap_min=out[3], F_peak=out[4], F_mean=out[5], x_mean=out[6], A_p2p=out[7]), st

def sweep_zc(cant, tip, mat, zcs, **kw):
    """Quasi-static approach (zcs decreasing) or retract (increasing): state carried between points. Returns list of dicts."""
    res = []; st = None
    for zc in zcs:
        r, st = steady(cant, tip, mat, zc, state=st, **kw); r["zc"] = zc; res.append(r)
    return res

def dissipation_phase_prediction(cant, A, E_dis):
    """Energy balance (power balance of a driven damped oscillator, as in Cleveland et al.): sin(phi) = (om/om0)(A/A0) + Q E_dis /(pi k A0 A),
    where A0 = Q Fd / k is the free amplitude AT RESONANCE (not at the drive frequency; the two are equal only for a resonant drive)."""
    A0 = cant.free_amplitude(cant.om0); return (cant.om/cant.om0)*A/A0 + cant.Q*E_dis/(np.pi*cant.k*A0*A)

def scan_tapping(env, ds, pad, L, nx, ny, v_nm_s, cant, tip, mat, A_sp, Ki=2000.0, kp_ratio=0.0, fz_kHz=3.0, zeta_z=0.5, tau_delay_us=50.0,
                 tau_lp_periods=10.0, noise_x=0.0, drift=(0, 0, 0), tau_th_s=0.0, t0_s=0.0, seed=1, dt_per_period=128, gap0=12.0, preroll_max_us=60000.0):
    """env: apex envelope (nm) on a grid (spacing ds, origin -pad). v in nm/s, drift in nm/s, Ki in 1/s, kp_ratio in s (Kp = Ki*kp_ratio, dimensionless).
    noise_x: rms of the detector noise in a 500 kHz band (nm), white, scaled with the time step so the lock-in noise does not depend on dt_per_period.
    ny lines are spread over the frame as if the frame had nx lines (time between simulated lines = (nx/ny) * 2L/v), so ny must not exceed nx.
    Engagement: each line starts in free oscillation and approaches until the amplitude is within 3 % of the setpoint; the allowed time grows as 1/gain
    (at most 10 s of simulated time); if a line still has not engaged a RuntimeError is raised."""
    if ny > nx: raise ValueError("ny (%d) must not exceed nx (%d): ny lines are sampled evenly from an nx-line frame (line time = (nx/ny)*2L/v); use ny <= nx" % (ny, nx))
    T = 2*np.pi/cant.om
    P = np.zeros(34)
    P[0] = L; P[1] = v_nm_s*1e-6; P[2] = T/dt_per_period; P[3] = cant.m; P[4] = cant.k; P[5] = cant.om0; P[6] = cant.Q; P[7] = cant.om; P[8] = cant.Fd
    P[9] = tip.R; P[10] = mat.E; P[11] = tip.H; P[12] = tip.a0; P[13] = mat.eta; P[14] = A_sp; P[15] = Ki*1e-6; P[16] = Ki*kp_ratio     # Kp is dimensionless: Ki (1/s) times kp_ratio (s), as in contact mode
    P[17] = 2*np.pi*fz_kHz*1e-3; P[18] = zeta_z; P[19] = tau_delay_us; P[20] = tau_lp_periods*T; P[21] = noise_x
    P[22], P[23], P[24] = [d*1e-6 for d in drift]; P[25] = tau_th_s*1e6; P[26] = t0_s*1e6; P[27] = pad; P[28] = ds; P[29] = seed
    Afree = cant.free_amplitude(); Ki_us = max(Ki*1e-6, 1e-12); need = 8.0*(Afree+gap0)/(Ki_us*max(Afree-A_sp, 0.02*Afree))     # approach time at the integral rate, microseconds
    pre = float(min(max(preroll_max_us, need), 1e7))
    P[30] = (nx/ny)*2*L/(v_nm_s*1e-6); P[31] = gap0; P[32] = pre; P[33] = Afree
    env = np.ascontiguousarray(env, float); out = [np.zeros((ny, nx)) for _ in range(8)]; st = np.zeros(2)
    _lib.run_tap(_p(P), nx, ny, _p(env), env.shape[1], env.shape[0], *[_p(o) for o in out], _p(st))
    if st[1] > 0: raise RuntimeError("tapping: %d of %d lines did not reach the setpoint amplitude during engagement (setpoint ratio %.3f, gain %.3g 1/s, %.1f s allowed). Raise the gain, lower the setpoint ratio or reduce the free amplitude." % (int(st[1]), ny, A_sp/Afree, Ki, pre*1e-6))
    z_tr, z_rt, a_tr, a_rt, p_tr, p_rt, f_tr, f_rt = out
    return dict(z_tr=z_tr, z_rt=z_rt, amp_tr=a_tr, amp_rt=a_rt, phase_tr=p_tr, phase_rt=p_rt, f_tr=f_tr, f_rt=f_rt, fmax=float(st[0]), A_sp=A_sp, v=v_nm_s, L=L, nx=nx, ny=ny)
