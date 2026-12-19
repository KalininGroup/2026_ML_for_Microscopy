"""The tester's own simulator of WaveMode force curves with known contact (challenge 1.15). It shares no code with the simulators of the methods.

Units: nm, nN, nN/nm (= N/m); 1 MPa = 1e-3 nN/nm^2; 1 J/m^2 = 1 nN/nm. Time in samples, 612 per drive period.

Lever   two bending modes (k2 = 39.3 k, f2 = 6.267 f1) that answer to the tip force only (the drive is the known free wave, linear superposition; Gunstheimer 2025).
        Integrated by splitting: half kick by the force, exact damped rotation, half kick.
Gap     van der Waals -P0 / (1 + s/zeta)^2 with zeta from the Hamaker constant, and an electrostatic sphere term -c R / (s (s+R)) softened at the cut-off (Hudlet 1998).
Contact Maugis-Dugdale adhesion (between DMT and JKR, set by the Maugis parameter), elastic part of a cone with a round end (Briscoe 1994), optional film on a stiff base (Dimitriadis 2002),
        three relaxation times that imitate a power-law polymer, a viscous force that grows with the contact radius, adhesion that grows with the time of contact. The tip lets go where the Maugis-Dugdale branch ends;
        a thread of polymer or water then loses its force linearly over its length (way out only: it changes the ringing that is left, not the touch).
Labels  ft = first crossing of zero gap to the undeformed surface (interpolated inside a time step); sm = lowest noise-free deflection from ft to the largest push (sample 330 at most), ft if there is no dip.
Signal  centred average over half a raw interval, background = constant + share of the free wave (pairs measured on real pixels), noise with the size and autocorrelation measured on the real maps,
        counts, then the same periodic cubic spline to 612 points as for the real files, minus the stored free wave."""
import numpy as np, numba as nb
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_toeplitz
N = 612; SUB = 128; NQ = 3000; NM = 400


@nb.njit(cache=True, fastmath=False)
def integrate(w, sub, periods, zs, k, per, q1, q2, opt, P0, zeta, ces, Rs, dmin, qmax, Tel, Tad, Tneg, g, tau, age, tage, neck, cv, ct, x, z, force, gap):
    """w = free tip height on N*sub points. Fills deflection, tip height, force, gap at the N samples of the last period; returns (first touch or -1, free at the start of the last period, number of touches)"""
    w1 = 2 * np.pi / per; w2 = 6.267 * w1; dt = 1.0 / sub; M = N * sub; k2 = 39.3 * k
    b1 = w1 / (2 * q1); b2 = w2 / (2 * q2); o1 = np.sqrt(w1 * w1 - b1 * b1) if w1 > b1 else 1e-9; o2 = np.sqrt(w2 * w2 - b2 * b2)
    e1 = np.exp(-b1 * dt); e2 = np.exp(-b2 * dt); c1 = np.cos(o1 * dt); s1 = np.sin(o1 * dt); c2 = np.cos(o2 * dt); s2 = np.sin(o2 * dt)
    u = 0.0; v = 0.0; p = 0.0; y = 0.0; on = False; r = np.zeros(3); fe0 = 0.0; tc = 0.0; ft = -1.0; nt = 0; free = False; nq = len(Tel) - 1; nn = len(Tneg) - 1; dec = np.exp(-dt / tau); F = 0.0; sp = w[0] - zs
    thread = False; Fn = 0.0; sn = 0.0
    for step in range(periods * M):
        j = step % M; last = step >= (periods - 1) * M
        s = w[j] + u + p - zs
        if last and j == 0: free = not on and not thread
        if not on and s <= 0.0:
            on = True; tc = 0.0; fe0 = 0.0; r[:] = 0.0
            if last:
                nt += 1
                if nt == 1 and free: ft = (j - 1 + sp / (sp - s)) * dt if sp > 0 else j * dt
        if on and -s < dmin: on = False; thread = neck > 0; Fn = min(F, 0.0); sn = s
        if thread and (on or s > sn + neck or s < sn - 1.0): thread = False
        if on:
            d = -s
            if d >= 0:
                a = np.sqrt(d) / qmax * nq; i = min(int(a), nq - 1); f = a - i; fe = Tel[i] + (Tel[i + 1] - Tel[i]) * f; fa = Tad[i] + (Tad[i + 1] - Tad[i]) * f
            else:
                a = (d - dmin) / (-dmin) * nn; i = min(int(a), nn - 1); f = a - i; fe = 0.0; fa = Tneg[i] + (Tneg[i + 1] - Tneg[i]) * f
            F = fe + fa * (1 + age * (1 - np.exp(-tc / tage)))
            for m in range(3): r[m] = r[m] * dec[m] + g[m] * (fe - fe0); F += r[m]
            F -= cv * np.sqrt((d - dmin) / (1.0 - dmin)) * ((w[j] - w[j - 1]) / dt + v + y)
            fe0 = fe; tc += dt
        else:
            F = -P0 / (1 + s / zeta) ** 2
            if thread: q = min(1.0, 1 - (s - sn) / neck); F = min(F, Fn * q) - ct * q * ((w[j] - w[j - 1]) / dt + v + y)
        ss = max(s, 0.0) + 1.0; F -= ces * Rs / (ss * (ss + Rs))
        if last and j % sub == 0: i = j // sub; x[i] = u + opt * p; z[i] = w[j] + u + p; force[i] = F; gap[i] = s
        sp = s
        # full kick at the step centre = two half kicks of neighbouring steps; then exact free motion
        v += dt * w1 * w1 * F / k; y += dt * w2 * w2 * F / k2
        un = e1 * (u * c1 + (v + b1 * u) / o1 * s1); v = e1 * (v * c1 - (b1 * v + w1 * w1 * u) / o1 * s1); u = un
        pn = e2 * (p * c2 + (y + b2 * p) / o2 * s2); y = e2 * (y * c2 - (b2 * y + w2 * w2 * p) / o2 * s2); p = pn
    return ft, free, nt


_e = np.concatenate([np.logspace(-4.5, 0, 1500), np.logspace(0, 6, 1500)[1:]]); _m = 1 + _e; _q = np.sqrt(_e * (2 + _e)); _as = np.arctan(_q); _f1 = _q + (_m ** 2 - 2) * _as; _f2 = _q * _as - _e


def maugis(lam):
    """Maugis-Dugdale in reduced units: (indentation, load) along the stable branch, from the point of separation to deep contact"""
    a, b = lam / 2 * _f1, 4 * lam ** 2 / 3 * _f2; A = 2 / (b + np.sqrt(b * b + 4 * a)); D = A * A - 4 / 3 * A * lam * _q; P = A ** 3 - lam * A * A * (_q + _m ** 2 * _as)
    o = np.argsort(A); A, D, P = A[o], D[o], P[o]; i = int(D.argmin()); return D[i:], P[i:]


def tables(c):
    """force against indentation for one curve: elastic part, adhesive part (on a grid uniform in the square root of the indentation), stretched part (indentation below zero)"""
    R, Es, W = c['R'], c['E'] * 1e-3 / (1 - .45 ** 2 if c['E'] < 300 else 1 - .35 ** 2), c['W']; qmax = np.sqrt(c.get('dmax', 500.)); d = (np.linspace(0, 1, NQ + 1) * qmax) ** 2
    # round cone
    th = np.radians(c['angle']); b = R * np.cos(th); a = np.concatenate([np.linspace(0, b, 1500), b * np.logspace(0, 4, 4000)[1:]]); ab = np.maximum(a, b); ro = np.sqrt(np.maximum(ab ** 2 - b ** 2, 0))
    de = np.where(a <= b, a * a / R, ab / R * (ab - ro) + ab / np.tan(th) * np.arccos(b / ab)); fe = np.where(a <= b, 4 / 3 * a ** 3 / R, 2 * (ab * de - ab ** 2 / 2 / np.tan(th) * (np.pi / 2 - np.arcsin(b / ab)) - ab ** 3 / 3 / R + ro * (b / 2 / np.tan(th) + (ab ** 2 - b ** 2) / 3 / R)))
    if c.get('law') == 'power':          # plain power law with a constant pull and no contact-radius term (the family of laws of the colleague's training)
        dr, n = c['dref'], c['m']; Tel = 4 / 3 * Es * np.sqrt(R) * dr ** 1.5 * (d / dr) ** n; pu = np.pi * W * R * 2; return dict(Tel=Tel, Tad=np.full(NQ + 1, -pu), Tneg=np.linspace(0, -pu, NM + 1), dmin=-1., P0=float(pu), qmax=qmax, lam=0.)
    if c.get('law') == 'dmt':          # sphere, Hertz plus constant pull
        pu = np.pi * W * R * 2; return dict(Tel=4 / 3 * Es * np.sqrt(R) * d ** 1.5, Tad=np.full(NQ + 1, -pu), Tneg=np.linspace(0, -pu, NM + 1), dmin=-.05, P0=float(pu), qmax=qmax, lam=0.)
    if c.get('law') == 'hertz': return dict(Tel=4 / 3 * Es * np.sqrt(R) * d ** 1.5, Tad=np.zeros(NQ + 1), Tneg=np.zeros(NM + 1), dmin=-1e-6, P0=0., qmax=qmax, lam=0.)
    if c.get('law') == 'graded': Tel = np.interp(d, de, fe) * Es * (d / c['dg']) ** (c['mg'])          # modulus that grows with depth: exponent above that of a uniform body
    else:
        if c.get('film', 0) > 0: X = np.minimum(a / c['film'], 3.); fe = fe * (1 + 1.133 * X + 1.283 * X ** 2 + .769 * X ** 3 + .0975 * X ** 4)
        Tel = np.interp(d, de, fe) * Es
    if W <= 0: return dict(Tel=Tel, Tad=np.zeros(NQ + 1), Tneg=np.zeros(NM + 1), dmin=-1e-6, P0=0., qmax=qmax, lam=0.)
    K = 4 / 3 * Es; lam = 1.16 * (R * W ** 2 / Es ** 2 / c['z0'] ** 3) ** (1 / 3); D, P = maugis(min(max(lam, .01), 6.)); du = (np.pi ** 2 * W ** 2 * R / K ** 2) ** (1 / 3); pu = np.pi * W * R
    G = P - np.maximum(D, 0) ** 1.5; Tad = np.interp(d / du, D, G) * pu; n = np.linspace(D[0], 0, NM + 1); Tneg = np.interp(n, D, P) * pu
    return dict(Tel=Tel, Tad=Tad, Tneg=Tneg, dmin=float(D[0] * du), P0=float(-Tneg[-1]), qmax=qmax, lam=lam)


def fourier(P, sub, a=1., phi=0.):
    """periodic free height on N*sub points from its first 10 harmonics; a, phi (degrees) = error of the height calibration"""
    F = np.fft.rfft(P)[:11] * np.exp(-1j * np.arange(11) * np.radians(phi)); F[1:] *= a; pad = np.zeros(N * sub // 2 + 1, complex); pad[:11] = F; return np.fft.irfft(pad, N * sub) * sub


def simulate(c, P, zs=None, sub=SUB, periods=3, T=None):
    """one noise-free curve. c = parameters, P = free height (nm) told to the methods; zs = height of the undeformed surface"""
    T = T or tables(c); w = fourier(P, sub, c['ea'], c['ephi']); x, z, F, s = (np.empty(N) for _ in range(4)); zeta = np.sqrt(max(c['H'] * c['R'] / 6 / max(T['P0'], 1e-9), 1e-4)) if T['P0'] > 0 else 1.
    ft, free, nt = integrate(w, sub, periods, c['zs'] if zs is None else zs, c['k'], c['period'], c['Q1'], c['Q2'], c['opt'], T['P0'], c.get('zeta') or zeta, c['es'], c['R'], T['dmin'], T['qmax'], T['Tel'], T['Tad'], T['Tneg'], np.array(c['g'], float), np.array(c['tau'], float), c['age'], c['tage'], c['neck'], c['cv'], c['ct'], x, z, F, s)
    if ft < 0 or not free: return None
    i0 = int(np.ceil(ft)); hi = 330;
    if i0 >= hi - 1: return None
    pk = i0 + int(x[i0:hi].argmax()); i = i0 + int(x[i0:pk + 1].argmin()); xt = np.interp(ft, np.arange(N), x); sm = float(i) if x[i] < xt else ft
    return dict(x=x, z=z, F=F, gap=s, ft=ft, sm=sm, pk=pk, touches=nt, lam=T['lam'])


def solve_height(c, P, target, sub=32):
    """height of the surface for which the largest push (nm of deflection) is the wanted one: bisection"""
    T = tables(c); lo, hi = P.min() - 30., P.min() + .9 * np.ptp(P);
    for _ in range(13):
        m = (lo + hi) / 2; q = simulate(c, P, m, sub, 2, T); v = -1. if q is None and m < P.min() + 2 else 1e9 if q is None else q['x'][q['pk']]
        if v < target: lo = m
        else: hi = m
    return (lo + hi) / 2


def ar(ac, order=8):
    """autoregressive noise with the measured autocorrelation"""
    r = np.asarray(ac, float)[:order + 1].copy(); r[1:] *= .98; a = solve_toeplitz(r[:-1], r[1:]); return a, np.sqrt(max(1 - a @ r[1:], 1e-3))


def colour(n, a, e, rng, burn=200):
    w = rng.normal(size=n + burn) * e; o = np.zeros(n + burn)
    for i in range(len(a), n + burn): o[i] = w[i] + a @ o[i - len(a):i][::-1]
    return o[burn:]


def measure(q, lever, rng, noise_scale=1.):
    """what the instrument gives: raw counts and the 612-point deflection minus the stored free wave"""
    n = lever['nraw']; fw = lever['fw']; h = 612 / n / 4; t = np.arange(n) * 612 / n; S = CubicSpline(np.arange(N + 1), np.append(q['x'], q['x'][0]), bc_type='natural'); J = S.antiderivative(); per = J(612.)
    Y = lambda u: J(np.mod(u, 612)) + np.floor(u / 612) * per; x = (Y(t + h) - Y(t - h)) / (2 * h); F = np.fft.rfft(fw); H = np.exp(1j * 2 * np.pi * np.arange(len(F))[:, None] * t[None] / 612); H[1:-1] *= 2; f = (F[:, None] * H).real.sum(0) / 612
    d = f * (1 + q['bg'][1] / np.ptp(fw)) + x + q['bg'][0] + q['sd'] * noise_scale * colour(n, *lever['ar'], rng); raw = np.round(d / lever['nm']); r = raw * lever['nm']
    y = r if n == N else CubicSpline(np.arange(n + 1) / n, np.append(r, r[0]), bc_type='periodic')(np.arange(N) / N); return raw.astype(np.int16), (y - fw).astype(np.float32)
