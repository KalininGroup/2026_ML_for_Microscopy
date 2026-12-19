"""A physics-based twin of an atomic force microscope: tapping mode and contact mode, with feedback.

Units everywhere: nm, nN, N/m (= nN/nm), seconds, degrees for the phase. Phase convention of most instruments: 90 = free lever at resonance,
above 90 = net attractive force, below 90 = net repulsive force.

    from twin import Lever, Sample, Loop, Twin
    t = Twin(Lever(k=21.3, f0=270.6e3, Q=470), Sample(E=5.0, R=10, H=0.2), Loop())
    c = t.approach(A0=10)                                 # amplitude, phase, peak force against distance
    s = t.scan(height, A0=10, setpoint=0.6, rate=1.0)     # trace and retrace of one line, with feedback

How tapping mode is computed. The lever rings with a slow envelope (0.5 ms at Q = 450) on a fast carrier (4 us). We follow only the envelope, a complex number a with
tip position z = Re(a exp(i w t)); the force enters through its average over one cycle (method of averaging). The averages are tabulated once, for unit strength of
each force, so changing the sample costs nothing. `full_ode` integrates every oscillation and is there to check this step.
"""
from dataclasses import dataclass, replace
import numpy as np
from numba import njit

KT = 4.11e-3                                              # nN nm at 298 K


@dataclass(frozen=True)
class Lever:
    k: float = 21.3                                       # N/m
    f0: float = 270.6e3                                   # Hz
    Q: float = 470.


@dataclass(frozen=True)
class Sample:
    """E: effective modulus of tip and sample (GPa = nN/nm^2); R: tip radius (nm); H: Hamaker constant (1e-18 J = nN nm); eta: viscosity (Pa s);
    gap: distance (nm) where contact begins and the attraction stops growing; 0.165 for clean dry surfaces.
    Fw, range: pull of the water film that covers surfaces in air: Fw (nN) at zero distance, falling linearly to zero at `range` (nm); constant in contact.
    loss: energy (nN nm = 1e-18 J) lost in every cycle in which the tip comes closer than `reach` (nm), whatever the amplitude. This is what a water bridge or a sticky contact does:
    it breaks later than it forms. Only the loss is computed, not the shift of the resonance that comes with it."""
    E: float = 5.
    R: float = 10.
    H: float = 0.2
    eta: float = 0.
    gap: float = 0.165
    Fw: float = 0.
    range: float = 3.
    loss: float = 0.
    reach: float = 0.3

    @property
    def strength(self):                                   # multipliers of the four unit forces below
        return np.array([self.H * self.R, 4 / 3 * self.E * np.sqrt(self.R), self.eta * 1e-9 * np.sqrt(self.R), self.Fw])       # Pa s = 1e-9 nN s / nm^2

    @property
    def row(self): return np.r_[self.strength, self.loss]

    @property
    def adhesion(self): return self.H * self.R / (6 * self.gap ** 2) + self.Fw * (1 - self.gap / self.range)


@dataclass(frozen=True)
class Loop:
    """Feedback and electronics. gain: nm/s of piezo speed per nm of amplitude error (integral), per nm of deflection in contact mode."""
    gain: float = 5000.
    prop: float = 0.                                      # proportional part, nm/nm
    f_detector: float = 5000.                             # Hz, low-pass of the lock-in
    f_piezo: float = 2000.                                # Hz, low-pass of the z piezo
    noise: float = 0.0                                    # nm / sqrt(Hz), white noise of the detected amplitude or deflection
    drift: float = 0.0                                    # nm/s, vertical drift between tip and sample


@njit(cache=True)
def f_unit(d, gap, rng):
    """Unit forces at distance d: van der Waals (cut at contact), elastic (DMT = Hertz + constant adhesion), the factor of the viscous force, and the water film."""
    if d > gap: return -1 / (6 * d * d), 0., 0., min(0., d / rng - 1)
    s = gap - d
    return -1 / (6 * gap ** 2), s ** 1.5, np.sqrt(s), gap / rng - 1


def force(d, sample, speed=0.):
    """Tip-sample force (nN) at distance d (nm); speed = indentation speed (nm/s)."""
    c = sample.strength; u = np.array([f_unit(x, sample.gap, sample.range) for x in np.atleast_1d(d)]).T
    return c[0] * u[0] + c[1] * u[1] + c[2] * u[2] * speed + c[3] * u[3]


# ---------------------------------------------------------------- tapping mode: force averaged over one cycle
U0, U1, NU, NA, AMIN, AMAX, W = -6.5, 6.5, 560, 160, 0.02, 130., 0.15      # closest approach d = W sinh(u); amplitude: uniform in sqrt


@njit(cache=True)
def make_table(gap, rng, reach, n=720):
    """For every closest approach d and amplitude A: (1/pi) * integral over a cycle of F cos(theta), for the three conservative forces, and of the viscous force with
    sin(theta), divided by A w; last, the loss per cycle, divided by pi A. Unit strength."""
    T = np.zeros((NU, NA, 5)); c = np.cos((np.arange(n) + .5) * np.pi / n); s2 = 1 - c * c
    for i in range(NU):
        dm = W * np.sinh(U0 + (U1 - U0) * i / (NU - 1))
        for j in range(NA):
            A = (AMIN ** .5 + (AMAX ** .5 - AMIN ** .5) * j / (NA - 1)) ** 2; a = b = v = q = 0.
            for m in range(n):
                f, e, g, h = f_unit(dm + A * (1 + c[m]), gap, rng); q += h * c[m]; a += f * c[m]; b += e * c[m]; v += g * s2[m]
            T[i, j, 0] = 2 * a / n; T[i, j, 1] = 2 * b / n; T[i, j, 2] = 2 * v / n; T[i, j, 3] = 2 * q / n
            T[i, j, 4] = 1 / (1 + np.exp(min(60., max(-60., (dm - reach) / .1)))) / np.pi                      # the loss sets in over about 0.1 nm, not at a sharp distance
    return T


_tables = {}
def table(sample=Sample()):
    key = (sample.gap, sample.range, sample.reach)
    if key not in _tables:
        if len(_tables) > 150: _tables.clear()
        _tables[key] = make_table(*key)
    return _tables[key]


@njit(cache=True, fastmath=True)
def averaged(T, c0, c1, c2, c3, c4, zc, A, w):
    """In-phase and dissipative average force for mean distance zc and amplitude A."""
    if A < AMIN: A = AMIN
    x = (np.arcsinh((zc - A) / W) - U0) / (U1 - U0) * (NU - 1); y = (A ** .5 - AMIN ** .5) / (AMAX ** .5 - AMIN ** .5) * (NA - 1)
    x = min(max(x, 0.), NU - 1.001); y = min(max(y, 0.), NA - 1.001); i = int(x); j = int(y); p = x - i; q = y - j
    a, b, c, d = (1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q
    ic = c0 * (a * T[i, j, 0] + b * T[i + 1, j, 0] + c * T[i, j + 1, 0] + d * T[i + 1, j + 1, 0]) + c1 * (a * T[i, j, 1] + b * T[i + 1, j, 1] + c * T[i, j + 1, 1] + d * T[i + 1, j + 1, 1])
    if c3: ic += c3 * (a * T[i, j, 3] + b * T[i + 1, j, 3] + c * T[i, j + 1, 3] + d * T[i + 1, j + 1, 3])
    iv = c2 * A * w * (a * T[i, j, 2] + b * T[i + 1, j, 2] + c * T[i, j + 1, 2] + d * T[i + 1, j + 1, 2]) if c2 else 0.
    if c4: iv += c4 / A * (a * T[i, j, 4] + b * T[i + 1, j, 4] + c * T[i, j + 1, 4] + d * T[i + 1, j + 1, 4])
    return ic, iv


@njit(cache=True, fastmath=True)
def rate(T, c0, c1, c2, c3, c4, zc, ar, ai, k, Q, w, w0, F0):
    """Time derivative of the envelope (ar, ai). w: drive, w0: resonance."""
    A = np.sqrt(ar * ar + ai * ai); ic, iv = averaged(T, c0, c1, c2, c3, c4, zc, A, w); cr, ci = (ar / A, ai / A) if A > 1e-9 else (1., 0.)
    # force envelope (ic + i iv') e^{i arg a}; the viscous force is +iv sin(theta) = Re(-i iv e^{i theta})
    fr = ic * cr + iv * ci; fi = ic * ci - iv * cr; m = k / (w0 * w0); g = k - m * w * w; h = m * w * w0 / Q
    nr = F0 + fr - g * ar + h * ai; ni = fi - g * ai - h * ar
    return ni / (2 * w * m), -nr / (2 * w * m)


@njit(cache=True, fastmath=True)
def run(T, hs, cs, dwell, k, Q, w, w0, F0, z0, speed, target, gi, gp, fd, fp, noise, drift, thermal, dt, seed, closed, a0):
    """Moves over the pixels hs (height) with the material cs (5 strengths per pixel), dwell seconds each. closed: feedback on, else the piezo moves at `speed`.
    Returns per pixel: piezo position, detected amplitude, phase, mean distance, true amplitude."""
    np.random.seed(seed); n = len(hs); out = np.zeros((n, 5)); ns = max(1, int(round(dwell / dt))); dt = dwell / ns
    ar, ai = a0; dr, di = a0; zi = z0; zp = z0; kd = 1 - np.exp(-2 * np.pi * fd * dt); kp = 1 - np.exp(-2 * np.pi * fp * dt); sn = noise * np.sqrt(.5 / dt); st = thermal * np.sqrt(dt); t = 0.
    for i in range(n):
        h0 = hs[i]; h1 = hs[min(i + 1, n - 1)]; c0, c1, c2, c3, c4 = cs[i]; s0 = s1 = s2 = s3 = sr = si = 0.
        for j in range(ns):
            zc = zp + drift * t - (h0 + (h1 - h0) * j / ns)
            A = np.sqrt(ar * ar + ai * ai); stiff = abs(averaged(T, c0, c1, c2, c3, c4, zc - .02, A, w)[0] - averaged(T, c0, c1, c2, c3, c4, zc, A, w)[0]) / .02
            sub = min(40, 1 + int(dt * w / k * stiff)); s = dt / sub                                 # a stiff contact turns the phase fast: shorter steps there
            for _ in range(sub):
                x1, y1 = rate(T, c0, c1, c2, c3, c4, zc, ar, ai, k, Q, w, w0, F0); x2, y2 = rate(T, c0, c1, c2, c3, c4, zc, ar + .5 * s * x1, ai + .5 * s * y1, k, Q, w, w0, F0)
                x3, y3 = rate(T, c0, c1, c2, c3, c4, zc, ar + .5 * s * x2, ai + .5 * s * y2, k, Q, w, w0, F0); x4, y4 = rate(T, c0, c1, c2, c3, c4, zc, ar + s * x3, ai + s * y3, k, Q, w, w0, F0)
                ar += s / 6 * (x1 + 2 * x2 + 2 * x3 + x4); ai += s / 6 * (y1 + 2 * y2 + 2 * y3 + y4)
            if st > 0: ar += st * np.random.normal(); ai += st * np.random.normal()
            dr += kd * (ar + (sn * np.random.normal() if sn > 0 else 0.) - dr); di += kd * (ai + (sn * np.random.normal() if sn > 0 else 0.) - di)      # lock-in: both components are filtered, then the amplitude is taken
            A = np.sqrt(ar * ar + ai * ai); det = np.sqrt(dr * dr + di * di)
            if closed:
                e = target - det; zi += gi * e * dt; zp += kp * (zi + gp * e - zp)                  # amplitude too small: move away
            else: zi += speed * dt; zp = zi
            t += dt; s0 += zp; s1 += det; s2 += zc; s3 += A; sr += ar; si += ai
        out[i, 0] = s0 / ns; out[i, 1] = s1 / ns; out[i, 2] = np.degrees(np.arctan2(-si, sr)); out[i, 3] = s2 / ns; out[i, 4] = s3 / ns
    return out, (ar, ai), zi


@njit(cache=True)
def full_ode(c0, c1, c2, c3, gap, rng, zc, k, Q, w, w0, F0, cycles, per, x, v, start=0., ramp=0, loss=0., reach=0., path=1.):
    """Every oscillation, Runge-Kutta 4, at mean distance zc, reached from `start` in `ramp` cycles if given. 
    loss: after a contact closer than `reach`, a constant pull loss/path holds the tip back over the first `path` nm of its way out. Returns amplitude and phase over the last tenth of the run, peak and mean force, final state."""
    m = k / w0 ** 2; dt = 2 * np.pi / w / per; n = cycles * per; n0 = n - (cycles // 10) * per; sc = ss = fm = 0.; pk = -1e9; low = 1e9; hold = False
    def acc(x, v, t, pull):
        z = zc + (start - zc) * max(0., 1 - t * w / (2 * np.pi * ramp)) if ramp else zc
        d = z + x; a, b, g, h = f_unit(d, gap, rng); f = c0 * a + c1 * b - c2 * g * v + c3 * h - pull
        return (F0 * np.cos(w * t) + f - k * x - m * w0 / Q * v) / m, f
    for i in range(n):
        t = i * dt; pull = 0.
        if loss > 0:
            d = (zc + (start - zc) * max(0., 1 - t * w / (2 * np.pi * ramp)) if ramp else zc) + x
            if v <= 0: low = d; hold = d < reach
            elif hold and d - low < path: pull = loss / path
        a1, f = acc(x, v, t, pull); a2, _ = acc(x + .5 * dt * v, v + .5 * dt * a1, t + .5 * dt, pull); a3, _ = acc(x + .5 * dt * (v + .5 * dt * a1), v + .5 * dt * a2, t + .5 * dt, pull); a4, _ = acc(x + dt * (v + .5 * dt * a2), v + dt * a3, t + dt, pull)
        if i >= n0: sc += x * np.cos(w * t); ss += x * np.sin(w * t); fm += f; pk = max(pk, f)
        x += dt * (v + dt / 6 * (a1 + a2 + a3)); v += dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    N = n - n0; return 2 / N * np.hypot(sc, ss), np.degrees(np.arctan2(ss, sc)), pk, fm / N, x, v


# ---------------------------------------------------------------- contact mode: the deflection of a soft lever
@njit(cache=True)
def run_contact(hs, cs, gap, rng, dwell, k, Q, w0, z0, speed, target, gi, gp, fd, fp, noise, drift, dt, seed, closed):
    """Full motion of the lever (deflection q). Returns per pixel: piezo position, detected deflection, tip-sample force, tip height."""
    np.random.seed(seed); m = k / w0 ** 2; n = len(hs); out = np.zeros((n, 4)); ns = max(1, int(round(dwell / dt))); dt = dwell / ns; q = v = det = 0.; zi = zp = z0; t = 0.
    kd = 1 - np.exp(-2 * np.pi * fd * dt); kp = 1 - np.exp(-2 * np.pi * fp * dt); sn = noise * np.sqrt(.5 / dt)
    for i in range(n):
        h0 = hs[i]; h1 = hs[min(i + 1, n - 1)]; c0, c1, c2, c3 = cs[i, :4]; s0 = s1 = s2 = s3 = 0.
        for j in range(ns):
            a, b, g, h = f_unit(zp + drift * t + q - (h0 + (h1 - h0) * j / ns), gap, rng); f = c0 * a + c1 * b - c2 * g * v + c3 * h
            v += dt * (f - k * q - m * w0 / Q * v) / m; q += dt * v                                  # symplectic Euler: stable, keeps the energy
            det += kd * (q + (sn * np.random.normal() if sn > 0 else 0.) - det)
            if closed: e = det - target; zi += gi * e * dt; zp += kp * (zi + gp * e - zp)             # pushed too hard: move away
            else: zi += speed * dt; zp = zi
            t += dt; s0 += zp; s1 += det; s2 += f; s3 += zp + q
        out[i, 0] = s0 / ns; out[i, 1] = s1 / ns; out[i, 2] = s2 / ns; out[i, 3] = s3 / ns
    return out, zi


def turn(p): return (p + 90) % 360 - 90                     # phase between -90 and 270, so that a short swing below 0 is not shown as 350


class Twin:
    def __init__(self, lever=Lever(), sample=Sample(), loop=Loop(), dt=1e-6, seed=0):
        self.lever, self.sample, self.loop, self.dt, self.seed = lever, sample, loop, dt, seed

    def but(self, **k):
        """A copy with some parameters changed, whichever part they belong to: twin.but(E=1, gain=2000)."""
        parts = {p: replace(getattr(self, p), **{a: b for a, b in k.items() if hasattr(getattr(self, p), a)}) for p in ("lever", "sample", "loop")}
        assert all(any(hasattr(getattr(self, p), a) for p in parts) for a in k), k
        return Twin(**parts, dt=self.dt, seed=self.seed)

    def _drive(self, A0, detune=0.):
        """Drive force that gives the free amplitude A0 at w = w0 + detune (Hz)."""
        l = self.lever; w0 = 2 * np.pi * l.f0; w = w0 + 2 * np.pi * detune; r = w / w0
        return w, w0, l.k * A0 * np.hypot(1 - r * r, r / l.Q)

    def _thermal(self):
        """Random step of the envelope per sqrt(s): gives the thermal energy kT/2 to the free lever (equipartition)."""
        l = self.lever; return np.sqrt(KT / l.k * 2 * np.pi * l.f0 / l.Q)

    def _material(self, n, maps):
        c = np.tile(self.sample.row, (n, 1))
        if maps:
            for i in range(n): c[i] = replace(self.sample, **{k: float(v[i]) for k, v in maps.items()}).row          # gap, range and reach must be the same everywhere
        return np.ascontiguousarray(c)

    def approach(self, A0, start=None, stop=None, speed=125., points=600, detune=0., retract=False, thermal=True):
        """Amplitude and phase against distance. speed in nm/s. With retract=True returns (approach, retract)."""
        start = 1.5 * A0 + 8 if start is None else start; stop = -1. if stop is None else stop; l, o = self.lever, self.loop; w, w0, F0 = self._drive(A0, detune); out = []
        ph = np.arctan2(w * w0 / l.Q, w0 ** 2 - w ** 2); a = (A0 * np.cos(ph), -A0 * np.sin(ph)); z = start
        for s in ((-1, 1) if retract else (-1,)):
            d, a, z = run(table(self.sample), np.zeros(points), self._material(points, None), (start - stop) / speed / points, l.k, l.Q, w, w0, F0, z, s * speed, 0., 0., 0., o.f_detector, o.f_piezo, o.noise, 0., self._thermal() if thermal else 0., self.dt, self.seed, False, a)
            out.append(dict(z=d[:, 3], amplitude=d[:, 1], phase=turn(d[:, 2]), peak_force=self.peak_force(d[:, 3], d[:, 4])))
        return out if retract else out[0]

    def peak_force(self, zc, A):
        """Largest push (nN, positive = repulsive) in a cycle of amplitude A around zc; about zero when the tip never touches."""
        zc, A = np.asarray(zc), np.asarray(A); return np.maximum(force(zc - A, self.sample), force(zc + A, self.sample))

    def scan(self, height, A0, setpoint, rate=1., maps=None, detune=0., thermal=True, settle=0.1):
        """One line there and back in tapping mode. height: surface (nm), one value per pixel; setpoint: fraction of A0; rate: lines per second (trace + retrace);
        maps: {"E": array, "H": array, "eta": array, "loss": array}, material per pixel. Returns arrays (trace, retrace), the retrace turned to the same direction."""
        h = np.asarray(height, float); n = len(h); l, o = self.lever, self.loop; w, w0, F0 = self._drive(A0, detune); m = self._material(n, maps); dwell = .5 / rate / n
        pre = max(2, int(np.ceil(settle / dwell))); hs = np.r_[np.full(pre, h[0]), h, h[::-1]]; cs = np.concatenate([np.repeat(m[:1], pre, 0), m, m[::-1]])
        ph = np.arctan2(w * w0 / l.Q, w0 ** 2 - w ** 2); start = h[0] + A0 * setpoint + 1.5
        d, _, _ = run(table(self.sample), hs, np.ascontiguousarray(cs), dwell, l.k, l.Q, w, w0, F0, start, 0., A0 * setpoint, o.gain, o.prop, o.f_detector, o.f_piezo, o.noise, o.drift, self._thermal() if thermal else 0., self.dt, self.seed, True, (A0 * np.cos(ph), -A0 * np.sin(ph)))
        d = d[pre:]; two = lambda q: np.stack([q[:n], q[n:][::-1]])
        push = np.array([Twin(sample=replace(self.sample, **({k: float(v[i]) for k, v in maps.items()} if maps else {}))).peak_force(z, a)[0] for z, a, i in zip(d[:, 3], d[:, 4], np.r_[np.arange(n), np.arange(n)[::-1]])])
        return dict(height=two(d[:, 0]), amplitude=two(d[:, 1]), phase=two(turn(d[:, 2])), peak_force=two(push))

    def contact_curve(self, start=15., stop=-15., speed=2e4, points=600):
        """Deflection and force against piezo distance in contact mode: (approach, retract)."""
        o, l = self.loop, self.lever; n = points
        both, _ = run_contact(np.zeros(n), self._material(n, None), self.sample.gap, self.sample.range, (start - stop) / speed / n, l.k, l.Q, 2 * np.pi * l.f0, start, -speed, 0., 0., 0., 1e6, 1e6, o.noise, 0., min(self.dt, 5e-8), self.seed, False)
        z = both[-1, 0]; back = self._retract_contact(z, start, speed, n)
        return dict(z=both[:, 0], deflection=both[:, 1], force=both[:, 2]), dict(z=back[:, 0], deflection=back[:, 1], force=back[:, 2])

    def _retract_contact(self, z, start, speed, n):
        l, o = self.lever, self.loop; pre = 60                                                       # settle in contact first, then move back
        d, _ = run_contact(np.zeros(n + pre), self._material(n + pre, None), self.sample.gap, self.sample.range, (start - z) / speed / n, l.k, l.Q, 2 * np.pi * l.f0, z - pre * (start - z) / n, speed, 0., 0., 0., 1e6, 1e6, o.noise, 0., min(self.dt, 5e-8), self.seed, False)
        return d[pre:]

    def contact_scan(self, height, load, rate=1., maps=None, settle=0.02):
        """One line there and back in contact mode at constant load (nN, on the lever)."""
        h = np.asarray(height, float); n = len(h); l, o = self.lever, self.loop; m = self._material(n, maps); dwell = .5 / rate / n; pre = max(2, int(np.ceil(settle / dwell)))
        d, _ = run_contact(np.r_[np.full(pre, h[0]), h, h[::-1]], np.ascontiguousarray(np.concatenate([np.repeat(m[:1], pre, 0), m, m[::-1]])), self.sample.gap, self.sample.range, dwell, l.k, l.Q, 2 * np.pi * l.f0, h[0] - load / l.k, 0., load / l.k, o.gain, o.prop, o.f_detector, o.f_piezo, o.noise, o.drift, min(self.dt, 5e-8), self.seed, True)
        d = d[pre:]; two = lambda q: np.stack([q[:n], q[n:][::-1]])
        return dict(height=two(d[:, 0]), deflection=two(d[:, 1]), force=two(d[:, 2]))
