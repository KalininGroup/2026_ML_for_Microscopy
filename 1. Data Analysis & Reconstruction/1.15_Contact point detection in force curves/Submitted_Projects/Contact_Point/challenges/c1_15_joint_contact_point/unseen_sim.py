"""Test curves with contact laws that appear in NO training set and in neither of the two older simulators. Forces in nN, lengths in nm. Used once, after everything was frozen.
  jkr      JKR contact: the contact area follows the adhesion, the force is not a function of depth plus a constant, a neck holds the tip on the way out
  bridge   a liquid bridge forms suddenly at a few nm: the attraction jumps on BEFORE the tip touches; below it a cone with a round end
  film     a thin soft film on a hard base (Dimitriadis series, stiffening with depth) and a drive that loses a few percent of its amplitude close to the surface
Other things absent from training: 240 or 200 points per curve, a ringing period of 27-34 samples in a third of the curves, slow noise of 1/f type, three free waves of real levers only."""
import math, numpy as np, torch, warp as wp
N, SUB = 612, 16
LAWS = ('jkr', 'bridge', 'film')


@wp.kernel
def integrate(par: wp.array2d(dtype=wp.float32), waves: wp.array2d(dtype=wp.float32), x: wp.array2d(dtype=wp.float32), z: wp.array2d(dtype=wp.float32), touch: wp.array(dtype=wp.float32), free: wp.array(dtype=wp.int32)):
    i = wp.tid(); wv = int(par[i, 0]); law = int(par[i, 1]); k = par[i, 2]; w1 = par[i, 3]; g1 = w1 / par[i, 4]; w2 = 6.267 * w1; g2 = w2 / 40.0; E = par[i, 5]; R = par[i, 6]; W = par[i, 7]; z0 = par[i, 8]; zs = par[i, 9]; gap = par[i, 10]; fb = par[i, 11]; H = par[i, 12]; loss = par[i, 13]; tau = par[i, 14]; gv = par[i, 15]
    pi = 3.14159265; dt = 1.0 / 16.0; u1 = float(0.0); v1 = float(0.0); u2 = float(0.0); v2 = float(0.0); on = int(0); br = int(0); fr = int(0); tt = float(-1.0); sp = float(1.0e6); a = float(0.0); e = float(0.0); fp = float(0.0); NS = 612 * 16
    a3 = 2.0 * pi * W * R * R / E; at = wp.pow(a3, 1.0 / 3.0); ac = wp.pow(pi * W * R * R / (8.0 * E), 1.0 / 3.0); dc = ac * ac / R - wp.sqrt(2.0 * pi * ac * W / E)
    for step in range(100 * 16, 2 * NS):
        j = step % NS; P = waves[wv, j]
        if law == 2: P = P + loss * 60.0 * wp.exp(-wp.max(P - zs, 0.0) / 40.0)
        zt = P + u1 + u2; s = zt - zs; f = float(0.0); d = -s
        if s <= 0.0 and on == 0: on = 1; a = at; e = 0.0; fp = 0.0
        if law == 0:
            if on == 1 and d < dc: on = 0
            if on == 1:
                for q in range(4): a = wp.max(a - (a * a / R - wp.sqrt(2.0 * pi * a * W / E) - d) / wp.max(2.0 * a / R - 0.5 * wp.sqrt(2.0 * pi * W / (E * a)), 1.0e-3), ac * 1.0001)
                el = 4.0 * E * a * a * a / (3.0 * R); e = (e + el - fp) / (1.0 + dt / tau); fp = el; f = el - wp.sqrt(8.0 * pi * W * E * a * a * a) + gv * e
            else: f = -1.3333 * pi * R * W / ((1.0 + s / z0) * (1.0 + s / z0))
        else:
            if s < gap: br = 1
            if s > 3.0 * gap + 2.0: br = 0
            if s > 0.0: on = 0
            h = wp.max(d, 0.0); el = float(0.0)
            if law == 1:
                el = 1.3333 * E * wp.sqrt(R) * wp.pow(h, 1.5); hc = 0.3 * R
                if h > hc: el = 1.3333 * E * wp.sqrt(R) * (wp.pow(hc, 1.5) + 0.75 * wp.sqrt(hc) * ((h * h - hc * hc) / hc))
            else: c = wp.sqrt(R * h) / H; el = 1.3333 * E * wp.sqrt(R) * wp.pow(h, 1.5) * (1.0 + 1.133 * c + 1.283 * c * c + 0.769 * c * c * c + 0.0975 * c * c * c * c)
            e = (e + el - fp) / (1.0 + dt / tau); fp = el; f = el + gv * e - 2.0 * pi * R * W / ((1.0 + wp.max(s, 0.0) / z0) * (1.0 + wp.max(s, 0.0) / z0))
            if law == 1 and br == 1: f = f - fb * wp.max(1.0 - wp.max(s, 0.0) / (3.0 * gap + 2.0), 0.0)
        if step >= NS:
            if j == 0: fr = 1 - on
            if j % 16 == 0: x[i, j // 16] = u1 + 3.47 * u2; z[i, j // 16] = zt
            if fr == 1 and tt < 0.0 and s <= 0.0: tt = (float(j) - s / wp.min(s - sp, -1.0e-6)) / 16.0
        sp = s
        v1 = (v1 + dt * w1 * w1 * (f / k - u1)) / (1.0 + dt * g1); u1 = u1 + dt * v1; v2 = (v2 + dt * w2 * w2 * (f / (39.3 * k) - u2)) / (1.0 + dt * g2); u2 = u2 + dt * v2
    touch[i] = tt; free[i] = fr


def curves(n, levers, seed, device='cpu'):
    """levers: list of dicts (wave: fine free position, k, period, q range, push range, noise, pull = largest attraction in nN, peak = usual largest deflection in nm). Returns numpy arrays; the curves are measured as a file would hold them"""
    r = np.random.default_rng(seed); lu = lambda lo, hi: np.exp(r.uniform(np.log(lo), np.log(hi))); par = np.zeros((n, 16), np.float32); lev = r.integers(0, len(levers), n); law = r.integers(0, 3, n)
    for i in range(n):
        q = levers[lev[i]]; soft = lu(.002, 4); R = lu(8, 45); per = q['period'] * r.uniform(.97, 1.03) if r.random() < .67 else r.uniform(27, 34)
        par[i] = lev[i], law[i], q['k'] * r.uniform(.9, 1.1), 2 * np.pi / per, lu(*q['q']), soft, R, min(lu(.002, .08), q['pull'] / (6.3 * R) * lu(.25, 1)), lu(.4, 3), lu(*q['D']), r.uniform(1, 6), q['pull'] * lu(.05, .7), lu(4, 60), r.uniform(0, .06), lu(4, 80), r.uniform(0, .8)
    T = lambda v: wp.array(np.ascontiguousarray(v), device=device); waves = np.stack([q['wave'] for q in levers]).astype(np.float32); x, z = [wp.zeros((n, N), dtype=wp.float32, device=device) for _ in range(2)]; t = wp.zeros(n, dtype=wp.float32, device=device); f = wp.zeros(n, dtype=wp.int32, device=device)
    wp.launch(integrate, dim=n, inputs=[wp.array(par, dtype=wp.float32, device=device), wp.array(waves, dtype=wp.float32, device=device), x, z, t, f], device=device); x, z, t, f = (v.numpy() for v in (x, z, t, f))
    top = np.array([q['peak'] for q in levers])[lev]; ok = (f == 1) & np.isfinite(x).all(1) & (t > 135) & (t < 300) & (np.abs(x).max(1) < 120) & (x[:, 40:110].std(1) < 7) & (x[:, 200:400].max(1) > .4 * top) & (x[:, 200:400].max(1) < 2 * top);          # the feedback of the instrument keeps the largest push near one value: soft places are pressed deeper
    x, z, t, par, lev, law = (v[ok] for v in (x, z, t, par, lev, law)); m = len(x); P = waves[lev][:, ::SUB]; raw = np.where(r.random(m) < .5, 200, 240); y = np.empty_like(x); th = 2 * np.pi * np.arange(N) / N
    from scipy.interpolate import CubicSpline
    for i in range(m):
        p = raw[i]; s = levers[lev[i]]['noise'] * lu(.6, 2.5); w = np.interp(np.arange(p) * N / p, np.arange(N + 1), np.append(x[i], x[i, 0])); pink = np.fft.irfft(np.fft.rfft(r.normal(size=p)) / np.sqrt(np.maximum(np.arange(p // 2 + 1), 3)) * 5, p); top = max(x[i, 200:400].max(), .5); w = np.round((w + s * r.normal(size=p) + s * r.uniform(0, 1) * pink) / .01) * .01
        e = 6; q = np.arange(-e, p + e) / p; y[i] = CubicSpline(q, np.concatenate([w[-e:], w, w[:e]]))(np.arange(N) / N) + r.normal() * 4 + top * (.02 * r.normal() * np.cos(th) + .01 * r.normal() * np.sin(th) + .006 * r.normal() * np.cos(2 * th + 1) + .004 * r.normal() * np.sin(3 * th))
    known = np.stack([P[i] * (1 + .03 * r.normal()) for i in range(m)]); return dict(x=y.astype(np.float32), P=known.astype(np.float32), true=z, clean=x, ft=t, raw=raw, period=2 * np.pi / par[:, 3], k=par[:, 2], lever=lev, law=law, zs=par[:, 9], E=par[:, 5])
