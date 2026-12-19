"""Sample, instrument or beam? Measures on a registered TEM series, no training.

Two frames of the same unchanged object have the same Fourier phases. Blur (stage settling, envelope) scales the amplitudes and leaves the
phases; counting noise has a known power (the mean counts). So the cross spectrum divided by the noise-corrected powers, `coherence`, is 1 for
an unchanged object whatever the blur; a focus or astigmatism step turns whole rings negative, once; damage removes agreement a bit at every frame."""
import numpy as np
from scipy.ndimage import maximum_filter, median_filter
from scipy.optimize import minimize

LOG_NM = 0.02  # error of the stage readout given by the organisers


def detector(frames):
    """Defects stay on the same pixels while the specimen moves: hot pixels (count) and the worst column, in noise units."""
    hot, col = [], []
    for a in frames.astype(float):
        loc = median_filter(a, 5); hot.append(int((a > loc + 8 * np.sqrt(loc) + 1.5 * a.std() * 2).sum()))
        c = a.mean(0); r = c - median_filter(c, 7); col.append(r / (1.48 * np.median(np.abs(r)) + 1e-9))
    return hot, [float(np.abs(c).max()) for c in col], [int(np.abs(c).argmax()) for c in col]


class Pair:
    """Cross spectra of all frame pairs on the window they share, moved by the stage log plus a small free shift."""

    def __init__(self, frames, stage_nm, pixel_A, fmax=0.45):
        self.f = frames.astype(float); n = self.f.shape[1]; self.px = -stage_nm * 10 / pixel_A;  # features move against the stage
        self.sig = LOG_NM * 10 / pixel_A
        self.n = n; y, x = np.mgrid[:n, :n]; self.x, self.y = x, y
        ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"); self.kx, self.ky = kx, ky; self.k = np.hypot(kx, ky)
        ang = np.mod(np.arctan2(ky, kx), np.pi); self.ok = (self.k > 0.02) & (self.k < fmax)
        self.ring = (self.k * 40).astype(int); self.sect = (ang / np.pi * 6).astype(int) % 6; self.cell = self.ring * 6 + self.sect

    def win(self, d):
        """Hann window in the first frame's coordinates over the area both frames see; d = move of the second frame."""
        w = []
        for c, s in ((self.x, d[0]), (self.y, d[1])):
            lo, hi = max(0, s), min(self.n, self.n + s); u = (c - lo) / max(hi - lo - 1, 1); w.append(np.where((u >= 0) & (u <= 1), np.sin(np.pi * np.clip(u, 0, 1)) ** 2, 0))
        return w[0] * w[1]

    def spectra(self, i, j):
        d = self.px[j] - self.px[i]; out = []
        for k, s in ((i, d / 2), (j, -d / 2)):  # each frame is cut where the other one also sees, in its own pixels: no interpolation
            w = self.win(-s * 2); a = self.f[k]; m = (a * w).sum() / w.sum(); out.append((np.fft.fft2((a - m) * w), (w * w).sum() * a.mean()))
        return d, out

    def coherence(self, i, j):
        d, ((A, na), (B, nb)) = self.spectra(i, j)
        X = A * np.conj(B); P, Q = np.abs(A) ** 2 - na, np.abs(B) ** 2 - nb; ok = self.ok; c = self.cell[ok]; m = c.max() + 1
        W = np.bincount(c, P[ok], m), np.bincount(c, Q[ok], m); cnt = np.bincount(c, minlength=m)
        den = np.sqrt(np.clip(W[0], 0, None) * np.clip(W[1], 0, None)); good = (W[0] > .3 * na * cnt) & (W[1] > .3 * nb * cnt) & (cnt > 4)
        kx, ky, xx = self.kx[ok], self.ky[ok], X[ok]

        def cells(s):
            return np.bincount(c, (xx * np.exp(-2j * np.pi * (kx * (d[0] + s[0]) + ky * (d[1] + s[1])))).real, m)

        wt = np.where(good, np.sqrt(cnt), 0); wt = wt / max(wt.sum(), 1e-9)
        val = lambda s: float((wt * np.where(good, cells(s) / np.where(den > 0, den, 1), 0)).sum())
        return val, (lambda s: np.where(good, cells(s) / np.where(den > 0, den, 1), np.nan)), int(good.sum())

    def fit(self, i, j, span=3.0):
        """Best agreement with a free shift: within the readout error, and anywhere up to 8 pixels."""
        v, cells, ng = self.coherence(i, j); lim = span * self.sig * np.sqrt(2)
        def best(R, step):
            g = np.arange(-R, R + 1e-6, step); q = [(v((a, b)), a, b) for a in g for b in g if np.hypot(a, b) <= R + 1e-6]; _, a, b = max(q)
            r = minimize(lambda s: -v(s), (a, b), method="Nelder-Mead", options=dict(xatol=.01, fatol=1e-4, initial_simplex=[(a, b), (a + step / 2, b), (a, b + step / 2)])); return -r.fun, r.x
        near = best(lim, lim / 4); far = best(8, 0.5)
        return dict(near=near[0], shift=near[1], far=far[0], far_shift=far[1], cells=cells(near[1]), n=ng)


def coarse_loss(p, i, j, s):
    """Agreement lost between two frames in the coarse detail only (five bands up to 0.25 per pixel, 7 A for protein), where counting noise is small."""
    d, ((A, na), (B, nb)) = p.spectra(i, j); X = (A * np.conj(B) * np.exp(-2j * np.pi * (p.kx * (d[0] + s[0]) + p.ky * (d[1] + s[1])))).real; out = []
    for a, b in ((.02, .06), (.06, .1), (.1, .15), (.15, .2), (.2, .25)):
        g = (p.k >= a) & (p.k < b); P, Q = (np.abs(A[g]) ** 2 - na).sum(), (np.abs(B[g]) ** 2 - nb).sum(); out.append(1 - X[g].sum() / np.sqrt(max(P, 1) * max(Q, 1)))
    return float(np.mean(out))


def power(f):
    w = np.hanning(f.shape[0] + 2)[1:-1]; w = np.outer(w, w); return np.abs(np.fft.fft2((f - (f * w).sum() / w.sum()) * w)) ** 2 / (w * w).sum() - f.mean()


def wmedian(v, w):
    o = np.argsort(v); return float(np.interp(.5, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), v[o]))


def measure(frames, stage_nm, pixel_A):
    """agree[i, j]: median coherence; shift[i, j] (nm) and gain[i, j]: move the log does not know and the agreement it recovers;
    contrast[k]: change of the power spectrum between frames k and k + 1 that no blur explains (nan where too little of the spectrum is above the noise);
    spots[k]: the same for the strongest peaks of the spectrum; coarse: agreement lost between the first and the last frames in the coarse detail."""
    p = Pair(frames, stage_nm, pixel_A); agree, shift, gain = np.ones((5, 5)), np.zeros((5, 5)), np.zeros((5, 5)); n = np.bincount(p.cell[p.ok]).astype(float); coarse = []
    for i in range(5):
        for j in range(i + 1, 5):
            r = p.fit(i, j); c = r["cells"]; g = np.isfinite(c); agree[i, j] = wmedian(np.clip(c[g], -1, 1), n[:len(c)][g]) if g.sum() > 3 else np.nan
            shift[i, j] = np.hypot(*r["far_shift"]) * pixel_A / 10; gain[i, j] = r["far"] - r["near"]
            if j - i >= 3: coarse.append(coarse_loss(p, i, j, r["shift"]))
    P = [power(a) for a in p.f]; ok = p.ok & (p.k > .03); c = p.cell[ok]; m = len(n); cnt = np.bincount(c, minlength=m); B = [np.bincount(c, q[ok], m) for q in P]
    X = np.stack([np.bincount(c, q[ok], m) / np.maximum(cnt, 1) for q in (p.kx ** 2, p.ky ** 2, p.kx * p.ky)], 1); contrast = []
    for k in range(4):
        g = (B[k] > p.f[k].mean() * cnt) & (B[k + 1] > p.f[k + 1].mean() * cnt) & (cnt > 8)
        if g.sum() < 60: contrast.append(np.nan); continue
        y, w = np.log(B[k][g] / B[k + 1][g]), np.sqrt(cnt[g]); s = np.linalg.lstsq(X[g] * w[:, None], y * w, rcond=None)[0]; r = y - X[g] @ s
        contrast.append(wmedian(np.abs(r), cnt[g].astype(float)))
    return dict(agree=agree, shift=shift, gain=gain, contrast=np.array(contrast), spots=spot_steps(p.f), coarse=float(np.mean(coarse)))


def spot_steps(f, top=8):
    """Change of the 8 strongest peaks of the spectrum between neighbouring frames (rms of the log power ratio) that the best straight motion blur
    does not explain. A crystal has only a few peaks above the noise: this is where a small step in focus or astigmatism shows."""
    n = f.shape[1]; w = np.outer(np.hanning(n), np.hanning(n)); ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"); k = np.hypot(kx, ky); disc = (k < .02).sum()
    G = [np.abs(np.fft.fft2((a / a.mean() - 1) * w)) ** 2 - (w ** 2).sum() / a.mean() for a in f]; noise = np.mean([(w ** 2).sum() / a.mean() for a in f])
    S = np.where(((kx > 0) | ((kx == 0) & (ky > 0))) & (k > .04) & (k < .48), np.mean(G, 0), -1.); K, P = [], []
    for _ in range(top):
        i = np.unravel_index(S.argmax(), S.shape); near = np.hypot(kx - kx[i], ky - ky[i]); K.append((kx[i], ky[i])); P.append([g[near < .02].sum() for g in G]); S[near < .03] = -1
    K, P = np.array(K), np.array(P).T; snr = P.mean(0) / (noise * np.sqrt(disc)); ok = (snr > 8) & (P > 0).all(0)
    if ok.sum() < 3: return np.full(4, np.nan)
    L, K, w = np.log(P[:, ok]), K[ok], np.sqrt(np.minimum(snr[ok], 200)); out = []
    for y in np.diff(L, axis=0):
        if len(K) == 3: out.append(np.sqrt((w * y ** 2).sum() / w.sum())); continue              # three peaks are too few to fit a blur
        q = np.array([(K @ (np.cos(a), np.sin(a))) ** 2 for a in np.arange(0, np.pi, np.pi / 18)]); c = (q * w * y).sum(1) / np.maximum((q * q * w).sum(1), 1e-12); out.append(np.sqrt(((w * (y - c[:, None] * q) ** 2).sum(1) / w.sum()).min()))
    return np.array(out)


def defects(frames, stage_nm, pixel_A):
    """A defect stays on its pixels while the specimen moves. Count of one-pixel peaks, and height of the sharpest column, that persist from some
    frame to the last: on the detector, minus the same on the frames moved back onto the specimen."""
    f = frames.astype(float); d = np.round(-stage_nm * 10 / pixel_A).astype(int); hot = np.stack([a / np.maximum(median_filter(a, 5), 1) * (a > 1.2 * np.percentile(a, 99.5)) for a in f])  # also brighter than the atoms of a crystal
    col = np.stack([np.abs(c / median_filter(c, 5) - 1) for c in f.mean(1)]); hr = np.stack([np.roll(h, (-q[1], -q[0]), (0, 1)) for h, q in zip(hot, d)]); cr = np.stack([np.roll(c, -q[0]) for c, q in zip(col, d)])
    moved = np.hypot(*(stage_nm[3] - stage_nm[4])) * 10 / pixel_A
    n = lambda h: max(int((h[k:].min(0) > 2.5).sum()) for k in range(4)); m = lambda c: max(float(c[k:].min(0).max()) for k in range(4))
    # a defect that appears at frame q, also when the stage then hardly moves: compare with the same piece of specimen in the frames before
    new, lc = 0, 0.
    for q in range(1, 5):
        t = int(np.ceil(np.abs(d[:q] - d[q]).max())) + 2
        if 2 * t >= 80: continue
        near = maximum_filter(np.stack([np.roll(h, (d[q][1] - e[1], d[q][0] - e[0]), (0, 1)) for h, e in zip(hot[:q], d[:q])]).max(0), 3); new = max(new, int(((hot[q:].min(0) > 2.5) & (near < 1.5))[t:-t, t:-t].sum()))
        cn = maximum_filter(np.stack([np.roll(c, d[q][0] - e[0]) for c, e in zip(col[:q], d[:q])]).max(0), 3); lc = max(lc, float((col[q:].min(0) - cn)[t:-t].max()))
    return max(n(hot) - n(hr), new), max(m(col) - m(cr), lc), moved


def step_or_ramp(agree):
    """Squared error of 'one jump at frame k' and of 'a bit at every frame' on the loss of agreement."""
    I = [(i, j) for i in range(5) for j in range(i + 1, 5)]; L = np.array([1 - agree[q] for q in I]); ok = np.isfinite(L); best = []
    for k in range(4):
        x = np.array([i <= k < j for i, j in I], float); s = (L * x)[ok].sum() / x[ok].sum(); best.append(((L - s * x)[ok] ** 2).sum())
    d = np.array([j - i for i, j in I], float); g = np.geomspace(1e-3, 3, 200); ramp = min(((L - (1 - np.exp(-r * d)))[ok] ** 2).sum() for r in g)
    return min(best), int(np.argmin(best)), ramp


def can_damage(specimen, kV):
    """Beam damage needs a mechanism: radiolysis (protein, MOF) or knock-on. Below about 86 kV an electron cannot displace a carbon atom of
    graphene; gold, silicon and SrTiO3 stay whole at these doses."""
    return specimen in ("bio", "mof") or (specimen == "gr" and kV > 86)


# limits, fixed on the practice series (kit11, kit21) and not touched afterwards
PEAKS = dict(au=.24, si=.75, sto=.75, gr=.62)  # change of the strongest peaks in one step
COARSE = .0185                                 # loss of coarse detail that means damage, protein


def classify(m, hot, col, specimen, kV, beam=None):
    """Returns origin and reason from measure(), defects() and what the specimen is. beam: whether damage is possible (default: can_damage())."""
    beam, lattice = can_damage(specimen, kV) if beam is None else beam, specimen == "sto"; a = m["agree"]; adj = [(k, k + 1) for k in range(4)]; far_ = [(i, j) for i in range(5) for j in range(i + 2, 5)]
    if hot >= 5: return "instrument", "hot pixels"
    if col >= .25: return "instrument", "detector column"
    seen = specimen != "gr" or np.isfinite(m["spots"]).all()                                 # graphene near focus can have no measurable lattice at all
    moved = lambda q: m["shift"][q] > .15 and m["gain"][q] > .1
    if seen and (sum(moved(q) for q in adj) >= 3 or sum(moved(q) for q in far_) >= 5): return "instrument", "unlogged drift"
    s, k, r = step_or_ramp(a); loss = np.sort([1 - a[q] for q in adj]); far = np.nanmean([1 - a[0, 4], 1 - a[0, 3], 1 - a[1, 4]])
    here = 1 - a[adj[k]] >= loss[3]; once = here and s < r and loss[:3].mean() < .2 * loss[3] and loss[3] > .4 * far   # a step leaves the other pairs alone
    if seen and far > (.4 if lattice else .08) and (once or here and not beam): return "instrument", f"optics step after frame {k + 1}"
    if beam and far > .08: return "beam", "progressive loss"
    if specimen in PEAKS and seen:
        p = np.sort(m["spots"])
        if p[3] > PEAKS[specimen] and p[3] > 2 * p[2]: return "instrument", f"optics step after frame {int(np.argmax(m['spots'])) + 1} (peaks)"
    if specimen == "bio":
        if np.nanmax(np.r_[0, m["contrast"]]) > .2: return "instrument", f"optics step after frame {int(np.nanargmax(m['contrast'])) + 1} (contrast)"
        if m["coarse"] > COARSE: return "beam", "coarse detail fades"
    elif beam and far > .035: return "beam", "weak progressive loss"
    return "sample", "follows the stage"
