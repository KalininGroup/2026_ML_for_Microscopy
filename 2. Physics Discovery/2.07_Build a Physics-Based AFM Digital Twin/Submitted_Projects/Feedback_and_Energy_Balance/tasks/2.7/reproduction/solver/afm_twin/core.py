import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from . import contact as _afm                                   # contact kernel wrapper
from . import tapping as _tap                                   # tapping kernel

DS, PAD = 4.0, 120.0

class Sample:
    """True surface on a grid (nm). h[j, i] at x = i*ds - pad, y = j*ds - pad; the scanned window is [0, L]^2."""
    def __init__(self, h, L, ds=DS, pad=PAD, name="sample"): self.h, self.L, self.ds, self.pad, self.name = np.asarray(h, float), float(L), ds, pad, name
    @staticmethod
    def _grid(L, ds=DS, pad=PAD):
        n = int((L+2*pad)/ds)+2; xs = np.arange(n)*ds-pad; return np.meshgrid(xs, xs), n
    @classmethod
    def flat(cls, L=500.0, ds=DS): (X, Y), n = cls._grid(L, ds); return cls(np.zeros((n, n)), L, ds, name="flat")
    @classmethod
    def ramp(cls, slope=0.05, L=500.0, ds=DS): (X, Y), n = cls._grid(L, ds); return cls(slope*X, L, ds, name="ramp %.3f" % slope)
    @classmethod
    def step(cls, height_nm=8.0, L=500.0, x_edge=None, ds=DS):
        (X, Y), n = cls._grid(L, ds); xe = L/2 if x_edge is None else x_edge; return cls(np.where(X > xe, height_nm, 0.0), L, ds, name="step %.1f nm" % height_nm)
    @classmethod
    def grating(cls, period_nm=100.0, height_nm=8.0, L=500.0, ds=DS):
        (X, Y), n = cls._grid(L, ds); s = np.sin(2*np.pi*X/period_nm); return cls(gaussian_filter(np.where(s > 0, height_nm, 0.0), 1.0), L, ds, name="grating")
    @classmethod
    def particles(cls, seed=1, size_nm=600.0, n=40, r_range=(10, 30), roughness=0.4, ds=DS):
        r = np.random.default_rng(seed); (X, Y), N = cls._grid(size_nm, ds)
        f = gaussian_filter(r.normal(size=(N, N)), 40.0/ds); h = f/np.std(f)*roughness
        for _ in range(n):
            rad = r.uniform(*r_range); ht = rad*r.uniform(0.4, 1.0); cx, cy = r.uniform(-60, size_nm+60, 2)
            rr2 = (X-cx)**2+(Y-cy)**2; R2 = (rad**2+ht**2)/(2*ht); cap = np.sqrt(np.maximum(R2**2-rr2, 0))-(R2-ht)
            h += np.where(rr2 < rad**2, np.maximum(cap, 0), 0.0)
        return cls(h, size_nm, ds, name="particles seed %d" % seed)
    def at_pixels(self, nx, ny):
        xs = (np.arange(nx)+0.5)*self.L/nx; ys = (np.arange(ny)+0.5)*self.L/ny
        GY, GX = np.meshgrid((ys+self.pad)/self.ds, (xs+self.pad)/self.ds, indexing="ij")
        return map_coordinates(self.h, [GY, GX], order=1, mode="nearest")

class Tip:
    """Tip apex radius (nm). hamaker in nN*nm (7e-20 J = 0.07): used in tapping (attraction + adhesion) ; contact mode uses Material.adhesion_nN."""
    def __init__(self, radius_nm=10.0, hamaker=0.07, a0_nm=0.3): self.radius_nm, self.hamaker, self.a0_nm = radius_nm, hamaker, a0_nm

class Material:
    """E_star: reduced modulus (GPa). adhesion_nN: constant pull-off force in contact mode. eta: contact viscosity in tapping (nN us/nm^2)."""
    def __init__(self, E_star=1.0, adhesion_nN=0.0, eta=0.0): self.E_star, self.adhesion_nN, self.eta = E_star, adhesion_nN, eta

class Cantilever:
    """k in N/m. Tapping adds f0_kHz, Q and free amplitude A0_nm (drive at resonance)."""
    def __init__(self, k=0.3, f0_kHz=70.0, Q=120.0, A0_nm=20.0): self.k, self.f0_kHz, self.Q, self.A0_nm = k, f0_kHz, Q, A0_nm
    def tapping_model(self, k=None): return _tap.Cantilever(k=self.k if k is None else k, f0_kHz=self.f0_kHz, Q=self.Q, A0=self.A0_nm)

class Instrument:
    """Z scanner and electronics (shared by both modes). fz_kHz: z-piezo resonance, zeta: its damping, delay_us: ADC/DAC delay, deflection_tau_us (contact): sensor lag."""
    def __init__(self, fz_kHz=3.0, zeta=0.5, delay_us=50.0, deflection_tau_us=8.0, noise=0.03, z_noise=0.02):
        self.fz_kHz, self.zeta, self.delay_us, self.deflection_tau_us, self.noise, self.z_noise = fz_kHz, zeta, delay_us, deflection_tau_us, noise, z_noise

class Drift:
    """Relative tip-sample drift (nm/s) in x, y, z, optionally decaying with time constant tau_s after t0_s."""
    def __init__(self, vx=0.0, vy=0.0, vz=0.0, tau_s=0.0, t0_s=0.0): self.v, self.tau_s, self.t0_s = (vx, vy, vz), tau_s, t0_s

class Contact:
    """Contact (constant-force) mode. setpoint_nN, speed (nm/s), gain_per_s = integral gain Ki (1/s), kp_ratio = Kp/Ki (s)."""
    mode = "contact"
    def __init__(self, setpoint_nN=2.0, speed_nm_s=3000.0, gain_per_s=3000.0, kp_ratio=30e-6, cantilever=None, nx=64, ny=16, seed=1):
        self.setpoint_nN, self.speed, self.Ki, self.kp_ratio, self.cantilever, self.nx, self.ny, self.seed = setpoint_nN, speed_nm_s, gain_per_s, kp_ratio, cantilever or Cantilever(0.3), nx, ny, seed

class Tapping:
    """Amplitude-modulation tapping mode. setpoint_ratio = A_sp / A0 (free amplitude). gain_per_s = integral gain (1/s of z per nm of amplitude error), kp_ratio in s.
    noise_nm: detector noise (rms in a 500 kHz band, nm); None = use Instrument.noise. Instrument.z_noise is added to the recorded height. ny <= nx."""
    mode = "tapping"
    def __init__(self, setpoint_ratio=0.8, speed_nm_s=3000.0, gain_per_s=2000.0, kp_ratio=0.0, cantilever=None, nx=48, ny=8, seed=1, dt_per_period=256, tau_lp_periods=10.0, noise_nm=None):
        self.setpoint_ratio, self.speed, self.Ki, self.kp_ratio, self.cantilever, self.nx, self.ny, self.seed = setpoint_ratio, speed_nm_s, gain_per_s, kp_ratio, cantilever or Cantilever(3.0), nx, ny, seed
        self.dt_per_period, self.tau_lp_periods, self.noise_nm = dt_per_period, tau_lp_periods, noise_nm

def contact_stability_limit(tip, material, settings, instrument=None):
    """Integral gain (1/s) at which the contact loop starts to ring (Nyquist), and the ring frequency (Hz)."""
    ins = instrument or Instrument(); k = settings.cantilever.k
    info = _afm.setpoint_info(k, material.E_star, tip.radius_nm, settings.setpoint_nN, material.adhesion_nN)
    return _afm.ki_crit(info["g"], settings.kp_ratio, 2*np.pi*ins.fz_kHz*1e3, ins.zeta, ins.delay_us*1e-6, ins.deflection_tau_us*1e-6)

class Result:
    """Channels (ny x nx arrays): height_trace/retrace (nm); contact: error_trace/retrace (deflection error, nm); tapping: amplitude_*, phase_* (rad);
    force_peak_trace/retrace (nN per pixel); peak_force (nN, whole scan); truth (true surface at the pixels, nm)."""
    def __init__(self, **kw): self.__dict__.update(kw)
    def height_error_rms(self):
        d = np.concatenate([(self.height_trace-self.truth).ravel(), (self.height_retrace-self.truth).ravel()]); return float(np.sqrt(np.mean((d-d.mean())**2)))

def scan(sample, tip, material, settings, instrument=None, drift=None, seed=None):
    ins = instrument or Instrument(); drift = drift or Drift(); nx, ny, L = settings.nx, settings.ny, sample.L
    seed = settings.seed if seed is None else seed
    truth = sample.at_pixels(nx, ny)
    env = _afm.dilate(sample.h, sample.ds, tip.radius_nm)
    if settings.mode == "contact":
        k = settings.cantilever.k
        r = _afm.scan(sample.h, sample.ds, sample.pad, L=L, nx=nx, ny=ny, v=settings.speed, k=k, E=material.E_star, R=tip.radius_nm, F0=settings.setpoint_nN,
                      Ki=settings.Ki, kp_ratio=settings.kp_ratio, fz=ins.fz_kHz*1e3, zeta=ins.zeta, tau_d=ins.delay_us*1e-6, tau_c=ins.deflection_tau_us*1e-6,
                      noise_d=ins.noise, noise_z=ins.z_noise, Fad=material.adhesion_nN, drift=drift.v, tau_th=drift.tau_s, t0=drift.t0_s, seed=seed, env=env)
        return Result(mode="contact", height_trace=r["z_tr"], height_retrace=r["z_rt"], error_trace=r["e_tr"], error_retrace=r["e_rt"], force_peak_trace=r["f_tr"],
                      force_peak_retrace=r["f_rt"], peak_force=float(r["fmax"]), truth=truth, setpoint_nN=settings.setpoint_nN, nx=nx, ny=ny, L=L, speed=settings.speed)
    cant = settings.cantilever.tapping_model(); A_sp = settings.setpoint_ratio*cant.A0
    t = _tap.scan_tapping(env, sample.ds, sample.pad, L, nx, ny, settings.speed, cant, _tap.Tip(tip.radius_nm, tip.hamaker, tip.a0_nm), _tap.Material(material.E_star, material.eta), A_sp,
                          Ki=settings.Ki, kp_ratio=settings.kp_ratio, fz_kHz=ins.fz_kHz, zeta_z=ins.zeta, tau_delay_us=ins.delay_us, tau_lp_periods=settings.tau_lp_periods,
                          noise_x=(ins.noise if settings.noise_nm is None else settings.noise_nm), drift=drift.v, tau_th_s=drift.tau_s, t0_s=drift.t0_s, seed=seed, dt_per_period=settings.dt_per_period)
    if ins.z_noise > 0:
        rz = np.random.default_rng([int(seed), 7]); t["z_tr"] = t["z_tr"]+ins.z_noise*rz.standard_normal(t["z_tr"].shape); t["z_rt"] = t["z_rt"]+ins.z_noise*rz.standard_normal(t["z_rt"].shape)
    return Result(mode="tapping", height_trace=t["z_tr"], height_retrace=t["z_rt"], amplitude_trace=t["amp_tr"], amplitude_retrace=t["amp_rt"], phase_trace=t["phase_tr"],
                  phase_retrace=t["phase_rt"], force_peak_trace=t["f_tr"], force_peak_retrace=t["f_rt"], peak_force=t["fmax"], truth=truth, setpoint_amplitude=A_sp, nx=nx, ny=ny, L=L, speed=settings.speed)
