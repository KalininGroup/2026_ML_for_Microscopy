"""Digital twin of thermal drift in a heated-stage AFM (hackathon task 2.10). SIMULATION ONLY.

Linked thermal masses (temperatures are rises above a 23 C room, in K):

  heater - stage - holder - sample ~(air gap)~ head - frame       every part also leaks to the room
                      \\____________________________/              holder is bolted to the frame
  C_i dT_i/dt = P_i(t) + sum_j G_ij (T_j - T_i) + G_amb,i (T_room - T_i)

  D_axis(t) = sum_i alpha_i * L_(axis,i) * T_i + (cantilever bimetal bending, Z only)

D is the position of the SAMPLE RELATIVE TO THE TIP. +Dx: features appear shifted to +x.
+Dz: the surface appears higher. Units: s, K, W, J, nm (lengths in mm).

Model set-up (TwinParams) is separate from the temperature programme (Programme).
"""
from dataclasses import dataclass, field, replace
import numpy as np
from scipy.linalg import expm
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates

PARTS = ["heater", "stage", "holder", "sample", "head", "frame", "extra"]
HEATER, STAGE, HOLDER, SAMPLE, HEAD, FRAME, EXTRA = range(7)
AXES = "XYZ"


def _links(**kw):
    g = np.zeros((7, 7))
    for k, v in kw.items():
        a, b = (PARTS.index(s) for s in k.split("_"))
        g[a, b] = g[b, a] = v
    return g


@dataclass
class TwinParams:
    """All values are round-number assumptions for a small heated stage, not a fit to an instrument.
    Expansion coefficients are handbook values (see REPORT.md). 'extra' is an optional slow part,
    e.g. a glued clamp. It is switched off by default and used only to stress the estimators."""
    C: np.ndarray = field(default_factory=lambda: np.array(   # heat capacity, J/K
        [3.0, 15.0, 45.0, 4.0, 150.0, 2500.0, 60.0]))
    G: np.ndarray = field(default_factory=lambda: _links(     # conductance between parts, W/K
        heater_stage=1.5, stage_holder=0.25, holder_sample=0.30, sample_head=0.01,
        holder_frame=0.06, head_frame=0.35, holder_extra=0.0))
    G_amb: np.ndarray = field(default_factory=lambda: np.array(  # leak to the room, W/K
        [0.0, 0.02, 0.04, 0.005, 0.08, 0.50, 0.0]))
    alpha: np.ndarray = field(default_factory=lambda: np.array(  # expansion, 1e-6/K (= nm per mm per K)
        # (heater)  copper  Macor  silicon  aluminium  steel 304  (extra: steel)
        [0.0, 16.5, 9.3, 2.6, 23.0, 17.3, 17.3]))
    L: np.ndarray = field(default_factory=lambda: np.array([  # effective signed length in the loop, mm
        [0.0, 0.6, 1.5, 0.5, -1.2, 3.0, 0.0],                 # X
        [0.0, -0.4, 0.8, 0.5, -0.7, 2.0, 0.0],                # Y
        [0.0, 2.0, 4.0, 0.5, 2.0, -8.0, 0.0]]))               # Z: a taller frame lifts the tip -> minus
    bimetal: float = -15.0       # nm/K of tip temperature (reported cantilevers: about 4 to 170 nm/K)
    tip_mix: float = 0.3         # tip temperature = mix*sample + (1-mix)*head (cantilever is very fast)
    sens_W: np.ndarray = field(default_factory=lambda: np.array([  # what each sensor on the holder reads
        # heater stage holder sample head frame extra
        [0, 0.6, 0.4, 0.0, 0, 0.0, 0],     # S1 next to the stage contact
        [0, 0.0, 1.0, 0.0, 0, 0.0, 0],     # S2 middle of the holder
        [0, 0.0, 0.5, 0.5, 0, 0.0, 0],     # S3 next to the sample
        [0, 0.0, 0.8, 0.0, 0, 0.2, 0]]))   # S4 at the holder foot, near the frame
    sens_noise: float = 0.02     # K, per 1 s reading
    sens_bias: np.ndarray = field(default_factory=lambda: np.zeros(4))  # K, constant offset
    P_max: float = 25.0          # W, heater limit
    Kp: float = 6.0              # W/K      stage temperature controller (heating only)
    Ki: float = 0.30             # W/K/s
    room_amp: float = 0.0        # K, slow room temperature swing (unmodelled disturbance)
    room_period: float = 2400.0  # s
    room_phase: float = 0.0

    def matrix(self):
        g = self.G
        A = g - np.diag(g.sum(1) + self.G_amb)
        return A / self.C[:, None]

    def drift_map(self):
        """3 x 7 matrix, nm of relative displacement per K of each part."""
        M = self.L * self.alpha
        M[2, SAMPLE] += self.bimetal * self.tip_mix
        M[2, HEAD] += self.bimetal * (1 - self.tip_mix)
        return M

    def room(self, t):
        return self.room_amp * np.sin(2 * np.pi * np.asarray(t, float) / self.room_period + self.room_phase)


@dataclass
class Programme:
    """Piecewise-linear schedule, independent of the instrument.
    mode 'temperature': values are stage set-points (K above room), followed by the controller.
    mode 'power':       values are heater power (W)."""
    mode: str
    t: tuple
    v: tuple
    name: str = ""

    @property
    def duration(self):
        return float(self.t[-1])

    def __call__(self, t):
        return np.interp(t, self.t, self.v)

    @staticmethod
    def ramp_hold_cool(mode, value, t_heat, t_hold, t_cool, t_after=600.0, t_before=60.0, name=""):
        e = np.cumsum([0, t_before, t_heat, t_hold, t_cool, t_after])
        return Programme(mode, tuple(e), (0, 0, value, value, 0, 0), name)

    @property
    def phases(self):
        """(start, end) of heating, hold and cooling, for ramp_hold_cool programmes."""
        return {"heating": self.t[1:3], "hold": self.t[2:4], "cooling": (self.t[3], self.t[-1])}


def simulate(p: TwinParams, prog: Programme, dt=1.0, seed=0, T0=None, t_end=None):
    """Exact step of the linear network for power held over one step; controller acts once per second."""
    t = np.arange(0, (t_end or prog.duration) + dt / 2, dt)
    n = 7
    act = np.ones(n, bool)
    A = p.matrix()
    if p.G[EXTRA].sum() == 0:
        act[EXTRA] = False
        A = A.copy(); A[EXTRA] = 0; A[:, EXTRA] = 0
    B = np.column_stack([np.eye(n)[:, HEATER] / p.C[HEATER], np.where(act, p.G_amb / p.C, 0)])
    Z = expm(np.block([[A, B], [np.zeros((2, n + 2))]]) * dt)
    Ad, Bd = Z[:n, :n], Z[:n, n:]
    ref, room = prog(t), p.room(t + dt / 2)
    ref_mid = prog(t + dt / 2)
    x = np.zeros((len(t), n))
    P = np.zeros(len(t))
    if T0 is not None:
        x[0] = T0
    integ, u, every = 0.0, 0.0, max(1, int(round(1.0 / dt)))
    for k in range(len(t) - 1):
        if prog.mode == "power":
            u = ref_mid[k]
        elif k % every == 0:
            e = ref[k] - x[k, STAGE]
            raw = p.Kp * e + p.Ki * (integ + e)
            u = min(max(raw, 0.0), p.P_max)
            if raw == u:             # anti-windup: integrate only when not saturated
                integ += e
        P[k] = u
        x[k + 1] = Ad @ x[k] + Bd @ np.array([u, room[k]])
    P[-1] = P[-2]
    rng = np.random.default_rng(seed)
    sens = x @ p.sens_W.T + p.sens_bias + rng.normal(0, p.sens_noise, (len(t), p.sens_W.shape[0]))
    return dict(t=t, T=x, P=P, ref=ref, sensors=sens, drift=x @ p.drift_map().T, room=p.room(t))


# ---------------------------------------------------------------- surface and raster
FOV = 1000.0  # nm


def surface(x, y):
    """Reference height (nm) at any position: 3x3 pillars (20 nm high), one step edge, weak texture.
    Analytic, so nothing is clipped when the scan drifts outside the field of view."""
    z = np.zeros(np.broadcast(x, y).shape)
    for cx in (220, 500, 780):
        for cy in (220, 500, 780):
            z += 20 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 35 ** 2))
    z += 4 / (1 + np.exp(-(x - 0.25 * y - 560) / 6))
    return z + 0.5 * np.sin(x / 37) * np.sin(y / 29 + 1)


def raster(n=128, duration=512.0):
    """Time (s, from scan start) and tip position of every pixel; slow axis = y.
    Each line takes duration/n; the image uses the forward half, the rest is the return stroke."""
    line = duration / n
    c = np.arange(n) * FOV / n
    x, y = np.meshgrid(c, c)
    t = np.arange(n)[:, None] * line + np.arange(n)[None] * line / 2 / n
    return t, x, y


def scan(sim, t_start, n=128, duration=512.0, correction=None, relative=True):
    """Simulated AFM image. Drift is counted from the scan start (the operator centres and engages there).
    correction: optional function time -> (…,3) nm subtracted from the drift, i.e. an ideal re-scan."""
    t, x, y = raster(n, duration)
    f = CubicSpline(sim["t"], sim["drift"])
    d = f(t_start + t)
    if relative:
        d = d - f(t_start)
    if correction is not None:
        d = d - correction(t_start + t)
    return surface(x - d[..., 0], y - d[..., 1]) + d[..., 2], d


def level_lines(z):
    """Usual AFM flattening: subtract the median of every line."""
    return z - np.median(z, axis=1, keepdims=True)


def unwarp(z_img, d_est, n=128):
    """Correct a recorded image: put each pixel back at (x - Dx, y - Dy), height - Dz, and regrid."""
    from scipy.interpolate import griddata
    _, x, y = raster(n)
    pts = np.column_stack([(x - d_est[..., 0]).ravel(), (y - d_est[..., 1]).ravel()])
    return griddata(pts, (z_img - d_est[..., 2]).ravel(), (x, y), method="linear")


# ---------------------------------------------------------------- checks
def checks():
    """Returns a list of (name, value, limit, passed)."""
    out = []
    p = TwinParams()
    prog = Programme.ramp_hold_cool("temperature", 15, 180, 1800, 300)

    def add(name, v, lim):
        out.append((name, float(v), lim, bool(v <= lim)))
    # 1 energy balance: heater input = stored heat + heat lost to the room
    s = simulate(p, prog, dt=0.25)
    e_in = np.sum(s["P"][:-1]) * 0.25
    loss = np.trapezoid(s["T"] @ p.G_amb, dx=0.25)
    e_st = s["T"][-1] @ p.C
    add("energy balance error, share of heat input", abs(e_in - loss - e_st) / e_in, 1e-3)
    # 2 everything at one constant temperature: no drift at all, offset = sum(alpha L) T
    p2 = replace(p, G_amb=np.zeros(7))
    s2 = simulate(p2, Programme("power", (0, 7200), (0, 0)), T0=np.full(7, 10.0))
    add("uniform temperature: drift over 2 h (nm)", np.abs(s2["drift"] - s2["drift"][0]).max(), 1e-6)
    # 3 very long hold: drift rate dies out
    s3 = simulate(p, Programme.ramp_hold_cool("temperature", 15, 180, 3600 * 24, 300), dt=1.0, t_end=3600 * 24)
    add("24 h hold: remaining drift rate (nm/min)", np.abs(s3["drift"][-1] - s3["drift"][-61]).max(), 1e-3)
    # 4 time step
    a, b = simulate(p, prog, dt=1.0), simulate(p, prog, dt=0.05)
    add("time step 1 s vs 0.05 s: max drift change (nm)", np.abs(a["drift"] - b["drift"][::20]).max(), 0.5)
    # 5 sign: the stage pushes the sample towards the tip on heating, away on cooling
    h, c = prog.phases["heating"], prog.phases["cooling"]
    i = lambda q: int(q)
    up = a["drift"][i(h[1]), 2] - a["drift"][i(h[0]), 2]
    dn = a["drift"][i(c[0]) + 300, 2] - a["drift"][i(c[0]), 2]
    add("Z rises on heating and falls on cooling (0 = yes)", 0 if up > 0 > dn else 1, 0)
    # 6 stage really constant in a temperature hold, after settling
    q = prog.phases["hold"]
    add("stage temperature spread in hold after 2 min (K)", np.ptp(a["T"][i(q[0]) + 120:i(q[1]), STAGE]), 0.05)
    # 7 independent integrator
    from scipy.integrate import solve_ivp
    pw = Programme.ramp_hold_cool("power", 4, 180, 900, 30)
    A = p.matrix(); A[EXTRA] = 0; A[:, EXTRA] = 0
    e1 = np.eye(7)[HEATER] / p.C[HEATER]
    r = solve_ivp(lambda t, x: A @ x + e1 * pw(t), (0, pw.duration), np.zeros(7), method="LSODA",
                  t_eval=np.arange(0, pw.duration + .5), rtol=1e-9, atol=1e-10, max_step=5)
    add("own stepper vs scipy LSODA: max drift gap (nm)",
        np.abs(r.y.T @ p.drift_map().T - simulate(p, pw)["drift"]).max(), 0.1)
    return out


if __name__ == "__main__":
    for c in checks():
        print("%-58s %10.3g  limit %-8g %s" % (c[0], c[1], c[2], "PASS" if c[3] else "FAIL"))
