"""Force curves with known contact, for training. The cantilever MOVES: two bending modes are integrated in time (16 steps per sample) while the tip is driven over a surface by a real
or a made-up free wave, so the jump, its ringing and the ringing left from the last pull-off come out of the physics. The contact law is drawn at random for every curve:
exponent 1-2.3, stiffness over four decades, four attraction laws, extra adhesion, a neck, relaxation, drag, a soft layer on a stiffer base, air damping near the surface.
Written for NVIDIA Warp: one GPU thread integrates one curve. All lengths in nm, all forces as force / spring constant (nm), time in samples (612 per drive period; sample 306 = lowest free position).
Two labels: first touch (the gap to the undeformed surface closes) and snap-in minimum (lowest noise-free deflection between first touch and the largest push)."""
import math, numpy as np, torch, warp as wp
N, SUB, L = 612, 16, 320
wp.config.quiet = True; wp.init()
DIM = 64          # random numbers per curve, see draw()
COLS = 'wave amp zs w1 q1 q2 opt a0 s0 att extra neck c m c1 m1 d1 gr tau eta sq lsq'.split(); C = {k: i for i, k in enumerate(COLS)}


@wp.kernel
def integrate(par: wp.array2d(dtype=wp.float32), waves: wp.array2d(dtype=wp.float32), x: wp.array2d(dtype=wp.float32), z: wp.array2d(dtype=wp.float32), touch: wp.array(dtype=wp.float32), free: wp.array(dtype=wp.int32)):
    i = wp.tid(); wv = int(par[i, 0]); amp = par[i, 1]; zs = par[i, 2]; w1 = par[i, 3]; g1 = w1 / par[i, 4]; w2 = 6.267 * w1; g2 = w2 / par[i, 5]; opt = par[i, 6]
    a0 = par[i, 7]; s0 = par[i, 8]; att = int(par[i, 9]); ar = a0 + par[i, 10]; neck = par[i, 11]; c = par[i, 12]; m = par[i, 13]; c1 = par[i, 14]; m1 = par[i, 15]; d1 = par[i, 16]; gr = par[i, 17]; tau = par[i, 18]; eta = par[i, 19]; sq = par[i, 20]; lsq = par[i, 21]
    dt = 1.0 / 16.0; u1 = float(0.0); v1 = float(0.0); u2 = float(0.0); v2 = float(0.0); r = float(0.0); rp = float(0.0); hp = float(0.0); stuck = int(0); fr = int(0); tt = float(-1.0); zp = float(1.0e6); NS = 612 * 16
    for step in range(150 * 16, 2 * NS):
        j = step % NS; zt = amp * waves[wv, j] + u1 + u2; s = zt - zs; f = float(0.0); vt = float(0.0)
        if zp < 1.0e5: vt = (zt - zp) / dt
        if s <= 0.0: stuck = 1
        if s > neck: stuck = 0
        if stuck == 1:
            h = wp.max(-s, 0.0); rep = float(0.0)
            if h > 0.0: rep = c1 * wp.pow(h, m1) + c * wp.pow(wp.max(h - d1, 0.0) + 1.0e-9, m)
            r = (r + rep - rp) / (1.0 + dt / tau); rp = rep; f = -ar + rep + gr * r + eta * wp.sqrt(h) * (h - hp) / dt; hp = h
        else:
            r = 0.0; rp = 0.0; hp = 0.0; y = 1.0 + s / s0
            if att == 0: f = -a0 / (y * y)
            elif att == 1: f = -a0 * wp.exp(-s / s0)
            elif att == 2: f = -a0 / y
            else: f = -a0 / (y * y * y)
        f = f - sq * vt * wp.exp(-wp.max(s, 0.0) / lsq)
        if step >= NS:
            if j == 0: fr = 1 - stuck
            if j % 16 == 0: x[i, j // 16] = u1 + opt * u2; z[i, j // 16] = zt
            if fr == 1 and tt < 0.0 and s <= 0.0: tt = (float(j) - s / wp.min(s - (zp - zs), -1.0e-6)) / 16.0
        zp = zt
        v1 = (v1 + dt * w1 * w1 * (f - u1)) / (1.0 + dt * g1); u1 = u1 + dt * v1
        if opt > 0.0: v2 = (v2 + dt * w2 * w2 * (f / 39.3 - u2)) / (1.0 + dt * g2); u2 = u2 + dt * v2
    touch[i] = tt; free[i] = fr


def run(par, waves):
    """par (n, columns) and waves (nw, 612*16) are torch tensors on the same device"""
    n = len(par); dv = str(par.device); o = lambda *s, t=torch.float32: torch.zeros(s, dtype=t, device=par.device); x, z, t, f = o(n, N), o(n, N), o(n), o(n, t=torch.int32)
    wp.launch(integrate, dim=n, inputs=[wp.from_torch(par.contiguous()), wp.from_torch(waves), wp.from_torch(x), wp.from_torch(z), wp.from_torch(t), wp.from_torch(f)], device=dv); wp.synchronize_device(dv)
    return x, z, t, f.bool()


def fine(fw, a=1.0, phi=0.0):
    """free tip position with 16 points per sample from the first 10 harmonics of a stored free wave (612 points, nm), turned so that its lowest point is sample 306; mean of the minimum = 0"""
    F = np.fft.rfft(fw)[:11] * a * np.exp(-1j * np.arange(11) * np.radians(phi)); pad = np.zeros(N * SUB // 2 + 1, complex); pad[:11] = F; w = np.fft.irfft(pad, N * SUB) * SUB
    w = np.roll(w, 306 * SUB - int(w.argmin())); return (w - w.min()).astype(np.float32)


def wave_table(real, n=96, seed=0):
    """the real free waves first (nm); then the same with changed harmonics; then plain cosines with a little of the harmonics 2 and 3"""
    r = np.random.default_rng(seed); W = [w for w in real]
    while len(W) < n:
        if len(W) % 2 and len(real):
            F = np.fft.rfft(real[r.integers(len(real))]); F[2:11] *= r.uniform(.5, 1.5, 9) * np.exp(1j * r.normal(size=9) * .15); w = np.fft.irfft(F, N * SUB) * r.uniform(.6, 1.6)
        else: t = 2 * np.pi * np.arange(N * SUB) / N / SUB; w = r.uniform(40, 250) * (np.cos(t) + r.normal() * .02 * np.cos(2 * t + r.uniform(0, 6)) + r.normal() * .01 * np.cos(3 * t + r.uniform(0, 6)))
        w = np.roll(w, 306 * SUB - int(w.argmin())); W.append(w - w.min())
    return np.stack(W).astype(np.float32)


def draw(n, waves, g, small=.5, none=.05, skip=(), dev='cuda', fixed=None, u=None):
    """random parameters. small = share of curves with the small signals of a stiffer, faster lever (push of a few nm); skip = names of effects left out (to test a law that was absent from training); u = the random numbers themselves, (n, DIM) in 0-1, if the caller wants to choose them (fit_real.py)"""
    u = torch.rand((n, DIM), generator=g, device=dev) if u is None else u; col = iter(u.unbind(1)); U = lambda a, b: a + (b - a) * next(col); LU = lambda a, b: torch.exp(U(math.log(a), math.log(b))); B = lambda p: next(col) < p; O = torch.zeros(n, device=dev); w = torch.where
    sm = B(small); p = dict(wave=U(0, len(waves) - 1e-3).floor(), amp=U(.9, 1.1)); D = LU(.012, .65) * p['amp'] * waves.amax(1)[p['wave'].long()]; p['zs'] = w(B(none), -U(5, 40), D)          # the free tip would go this far below the surface: up to 65 % of the stroke, as on the soft areas of the real maps
    p['w1'] = 2 * math.pi / w(B(.6), w(B(.5), U(22, 25.5), U(36, 45)), LU(14, 60)); p['q1'] = w(sm, LU(20, 200), LU(6, 100)); p['q2'] = LU(15, 100); p['opt'] = w(B(.8), U(2.5, 4), O)
    p['a0'] = w(B(.06), O, w(sm, LU(.03, 4), LU(.3, 25))); p['s0'] = LU(.4, 8); p['att'] = w(B(.5), O, U(1, 3.999).floor()); p['extra'] = w(B(.4), O, p['a0'] * LU(.05, 3)); p['neck'] = w(B(.5), O, U(0, 15))
    p['m'] = w(B(.35), O + 1.5, U(1, 2.3)); rho = LU(.015, 60); f = D / (1 + rho); p['c'] = f / (rho * f).clamp(min=1e-3) ** p['m']          # rho = compliance of the sample against that of the lever at the full push
    lay = B(0. if 'layer' in skip else .25); p['d1'] = w(lay, LU(.5, 20), O); p['m1'] = w(lay, U(1, 2), O + 1.5); rl = rho * LU(2, 60); fl = D / (1 + rl); p['c1'] = w(lay, fl / (rl * fl).clamp(min=1e-3) ** p['m1'], O)
    p['gr'] = w(B(0. if 'relax' in skip else .6), U(0, 1.5), O); p['tau'] = LU(3, 150); p['eta'] = w(B(0. if 'drag' in skip else .4), LU(.02, 12), O); p['sq'] = w(B(.3), LU(.01, .6), O); p['lsq'] = LU(3, 80)
    for k, (lo, hi) in (fixed or {}).items(): p[k] = U(lo, hi)          # one lever instead of any lever (explain_real.py)
    return torch.stack([p[k].float() for k in COLS], 1)


def labels(x, t):
    """snap-in minimum: lowest noise-free deflection between first touch and the largest push on the way in, before sample 330 (parabola through three samples); -1 stays -1"""
    i = torch.arange(N, device=x.device)[None]; a = t.floor()[:, None]; pk = torch.where((i >= a) & (i < 330), x, -torch.inf).argmax(1, keepdim=True); y = torch.where((i >= a) & (i <= pk), x, torch.inf); m = y.argmin(1)
    k = m.clamp(1, N - 2)[:, None]; l, c, r = (x.gather(1, k + d)[:, 0] for d in (-1, 0, 1)); d = (l - r) / (2 * (l - 2 * c + r)).clamp(min=1e-9); return torch.where(t < 0, t, torch.maximum(m + torch.where((l > c) & (r >= c), d.clamp(-.5, .5), 0.), t))


def spline_matrix(p):
    """linear map of p raw points of one period to 612 (periodic cubic spline, as the file reader does)"""
    from scipy.interpolate import CubicSpline
    e = min(8, p); t = np.arange(-e, p + e) / p; I = np.eye(p); return CubicSpline(t, np.concatenate([I[-e:], I, I[:e]]), axis=0)(np.arange(N) / N).astype(np.float32)

RAW = (128, 166, 220, 300, 420, 612); _M = {}


def measure(x, g, noise=(.015, .3)):
    """what the file would hold: fewer raw points, white and slow noise, 16-bit steps, background (offset, part linear in the height and in time, low harmonics), then 612 points again. Returns the curve and the number of raw points"""
    n, dv = len(x), x.device; U = lambda a, b: a + (b - a) * torch.rand(n, 1, generator=g, device=dv); N_ = lambda s: s * torch.randn(n, 1, generator=g, device=dv); t = 2 * math.pi * torch.arange(N, device=dv)[None] / N; size = x[:, 200:400].amax(1, keepdim=True).clamp(.5, 60)
    ph = U(0, 6.283); x = x + N_(5.) + torch.exp(U(math.log(2e-3), math.log(.06))) * size * (torch.cos(t + ph * .2) + .3 * N_(1.) * torch.cos(2 * t + ph) + .15 * N_(1.) * torch.cos(3 * t + 2 * ph)) + N_(.01) * size * (t - 1) + torch.where(U(0, 1) < .4, N_(.03), 0.) * (N * t / 6.2832 - 100)          # the last: a tilt in time, up to several nm over the approach
    s = torch.exp(U(math.log(noise[0]), math.log(noise[1]))); out = torch.empty_like(x); raw = torch.empty(n, device=dv); part = torch.randint(0, len(RAW), (n,), generator=g, device=dv)
    for q, p in enumerate(RAW):
        k = (part == q).nonzero()[:, 0]; y = x[k]
        if not len(k): continue
        if p < N: i = torch.arange(p, device=dv) * N / p; f = i.long(); w = i - f; y = y[:, f] * (1 - w) + y[:, (f + 1) % N] * w
        e = torch.randn(y.shape, generator=g, device=dv); slow = torch.nn.functional.avg_pool1d(torch.randn((len(k), 1, p + 8), generator=g, device=dv), 9, 1)[:, 0] * 3; y = y + s[k] * (e + (torch.rand(len(k), 1, generator=g, device=dv) * 1.2) * slow); y = torch.round(y / .01) * .01
        if p < N:
            if (p, dv) not in _M: _M[p, dv] = torch.tensor(spline_matrix(p), device=dv)
            y = y @ _M[p, dv].T
        out[k] = y; raw[k] = p
    return out, raw


def batch(n, waves, g, **kw):
    """n drawn curves, those that make sense kept: measured curve (nm), free position (nm), the two labels (-1 = no contact), ringing period (samples), raw points"""
    par = draw(n, waves, g, dev=str(waves.device), **kw); x, z, t, fr = run(par, waves); P = par[:, 1:2] * waves[par[:, 0].long()][:, ::SUB]; none = par[:, C['zs']] < 0
    ok = fr & torch.isfinite(x).all(1) & (x.abs().amax(1) < 250) & torch.where(none, t < 0, (t > 50) & (t < 303)) & (x[:, 20:60].std(1) < 12); x, P, t, par, z = x[ok], P[ok], t[ok], par[ok], z[ok]
    y, raw = measure(x, g); return dict(x=y, P=P, ft=t, sm=labels(x, t), period=2 * math.pi / par[:, C['w1']], raw=raw, clean=x, z=z, par=par)
