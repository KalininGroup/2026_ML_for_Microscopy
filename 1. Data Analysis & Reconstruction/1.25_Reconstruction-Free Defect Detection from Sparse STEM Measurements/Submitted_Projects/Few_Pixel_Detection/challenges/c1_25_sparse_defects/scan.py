"""A scanning beam played on a stored image: it counts dose, lets the sample drift and misplaces the beam.

Two frames are used. The LATTICE frame is the scanner frame of the first pass: the fitted crystal lives there. The SAMPLE frame is the stored image.
During the first pass (duration t1, row after row) and the second pass the sample moves, so lattice point q lies at sample point q - D(t1 * row / N).
The second pass sends the beam to q plus the estimated drift. It only ever sees pixel values; the true drift is used by the simulated microscope alone."""
from dataclasses import dataclass
import json, pathlib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from direct import *

PAR = json.load(open(pathlib.Path(__file__).resolve().parent / "results/par.json"))      # from calibrate.py and fitpar.py on the 60 development images (they write it to outputs/1.25)
PITCH = 13.78                        # distance between lattice rows in pixels, measured; the same in all 107 images
PM = 284.2 / PITCH                   # picometres per pixel, from a = 328.2 pm of WSe2 (rows are a * sqrt(3) / 2 apart)
SPOT = 100 / PM / 2.3548             # width (sigma, pixels) of the spot that irradiates an atom: 100 pm full width at half maximum, assumed. beam_width.py shows how the dose depends on it
LAW = 2.66, 41.3                     # noise variance against brightness, measured on 6 development images
START, STEP, ROUNDS, STOP, CHECK = .01, 4, 9, (6., 3.), 150      # first pass; pixels per visit; visits at most; stop limits (fixed earlier on development images)


@dataclass
class Beam:
    dwell: float = 20e-6             # seconds per pixel of the full scan and of both passes (Khan 2023: 20 us)
    jump: float = 100e-6             # seconds to move and settle between separate positions (assumed; the beam must be blanked meanwhile: no dose is counted)
    step: tuple = (0., 0.)           # sudden shift between the passes, pixels
    rate: tuple = (0., 0.)           # steady drift, pixels per second, during both passes
    jitter: float = 0.               # random error of each visit, pixels (sigma per axis)
    track: bool = False              # measure and correct the drift: CHECK random pixels before each block of visits show how far the lattice has moved


def spots(M, dwell=1.):
    """Dose map in units of the full scan: dwell of every measured pixel spread over the spot."""
    return gaussian_filter(M.astype(np.float32) * dwell, SPOT, mode="reflect")


def at(A, x):
    q = np.clip(x.round().astype(int), 0, N - 1); return A[q[:, 0], q[:, 1]]


def score(p, v, x, model, par=PAR):
    """Evidence of a vacancy at sites x from scattered pixels p (float positions), values v. Same formula as direct.evidence."""
    r, k = cKDTree(x).query(p, distance_upper_bound=7); ok = np.isfinite(r); r, k, res = r[ok], k[ok], (v - model(p))[ok]
    t = -par["depth"] * np.exp(-r ** 2 / 2 / par["width"] ** 2); s = np.maximum(np.bincount(k, t ** 2, len(x)), 1e-9); a = np.bincount(k, t * res, len(x)) / s; e2 = par["noise"] ** 2 / s
    z = np.minimum(a, par["mean"]); v1, v0 = par["sd"] ** 2 + e2, par["sd0"] ** 2 + e2
    return a, np.sqrt(e2), -(z - par["mean"]) ** 2 / 2 / v1 - .5 * np.log(v1) + z ** 2 / 2 / v0 + .5 * np.log(v0) + np.log(par["prior"] / (1 - par["prior"]))


def crystal(p, v):
    G = lattice(np.clip(p.round().astype(int), 0, N - 1), v); model, u, se, _ = perfect(p, v, G); return model, sites(G, u, se)


DISC = np.array([(a, b) for a in np.arange(-8, 9) for b in np.arange(-8, 9) if a * a + b * b <= 64], float)


def misfit(q, v, model, spread, centre=np.zeros(2)):
    """Shift s for which values v look most like the perfect crystal at q + s. spread: how far from centre (pixels, sigma) the shift is expected.
    A small shift only turns the phase of each lattice harmonic, so all trial shifts are one matrix product."""
    c, g, u, G, K = model.parts; k = len(HARM); wave = np.exp(2j * np.pi * phases(q, G, u, K) @ HARM.T) * (c[1:k+1] - 1j * c[k+1:]); gain = low(q, K) @ g; turn = 2j * np.pi * G.T @ HARM.T
    def cost(S): return ((v[:, None] - gain[:, None] * (c[0] + (wave @ np.exp(S @ turn).T).real)) ** 2).sum(0) / PAR["noise"] ** 2 + ((S - centre) ** 2).sum(1) / spread ** 2
    S = DISC + centre; s = S[cost(S).argmin()]
    for h in (.5, .2, .1): S = s + h * np.stack(np.meshgrid(*[np.arange(-2, 3)] * 2, indexing="ij"), -1).reshape(-1, 2); s = S[cost(S).argmin()]
    return s


def two_pass(I, seed=0, beam=Beam(), stop=STOP, rounds=ROUNDS, start=START, where="sites"):
    """First pass: random pixels give the lattice. Second pass: visits to selenium sites until each answer is clear.
    where = 'random' sends the same visits to random places instead. Returns a dict with sites, log odds, pixels per image share, dose map."""
    g = np.random.default_rng([77, seed]); step, rate = np.array(beam.step, float), np.array(beam.rate, float)
    M = np.zeros((N, N), bool); M.ravel()[g.choice(N * N, int(start * N * N), replace=False)] = 1; p = np.argwhere(M).astype(float)
    t1 = len(p) * (beam.dwell + beam.jump); early = lambda q: rate * (t1 * q[:, :1] / N)      # drift already in the lattice frame
    hit = np.zeros((N, N), np.float32); moved = rate.any()
    def read(c, D):                                           # beam at scanner position c, sample displaced by D
        s = (c - D).round().astype(int); ok = ((s >= 0) & (s < N)).all(1); np.add.at(hit, (s[ok, 0], s[ok, 1]), 1); return np.where(ok, I[np.clip(s[:, 0], 0, N-1), np.clip(s[:, 1], 0, N-1)], np.nan)
    v = read(p, early(p)); k = np.isfinite(v); p, v = p[k], v[k]; n1 = len(p); model, x = crystal(p, v); l = score(p, v, x, model)[2]
    alive = np.ones(len(x), bool); used = M.copy(); t = t1; H = []; B = []; track = []; p0, v0 = p, v
    for r in range(rounds):
        idx = np.flatnonzero(alive); idx = idx[np.lexsort((x[idx, 1], (x[idx, 0] // PITCH)))]
        for b in np.array_split(idx, int(np.ceil(len(idx) / 400)) or 1):
            if not len(b): continue
            c = x[b] if where == "sites" else g.uniform(4, N - 5, (len(b), 2)); q, d, ok = around(c, 5); cl = np.clip(q, 0, N - 1); d = np.where(ok & ~used[cl[..., 0], cl[..., 1]], d, 99); o = np.argsort(d, 1)[:, :STEP]
            good = np.take_along_axis(d, o, 1) < 99; new = q[np.arange(len(b))[:, None], o]; used[new[good][:, 0], new[good][:, 1]] = 1
            if beam.track:                        # random pixels in the rows of this block: they see the whole cell, so the shift is unambiguous within a cell
                n = CHECK * (1 if H else 3); u = np.stack([g.uniform(c[:, 0].min(), c[:, 0].max() + 1, n), g.uniform(2, N - 3, n)], 1).round(); u = u[np.argsort(u[:, 0])]; tu = t + np.arange(n) * (beam.dwell + beam.jump); t = tu[-1] + beam.dwell + beam.jump; tau = tu - t1 * u[:, 0] / N
                w = fit(H) if H else np.zeros(4); guess = w[:2] + np.outer(tau, w[2:]); z = read(u + guess - step - rate * tau[:, None], early(u)); k = np.isfinite(z); s = misfit(u[k], z[k], model, .7 if H else 4.)
                H.append((tau.mean(), guess.mean(0) - s, n)); B.append([u[k], z[k], s])
            when = t + np.arange(len(b)) * (STEP * beam.dwell + beam.jump); t = when[-1] + STEP * beam.dwell + beam.jump; tau = when - t1 * c[:, 0] / N      # time since this place was seen in the first pass
            w = np.zeros(4) if not H else fit(H); guess = (w[:2] + np.outer(tau, w[2:])) if beam.track else np.zeros((len(b), 2))
            err = guess - step - rate * tau[:, None] + (g.normal(0, beam.jitter, (len(b), 2)) if beam.jitter else 0)       # where the beam really lands, relative to where it should
            Q = new.reshape(-1, 2).astype(float); E = np.repeat(err, STEP, 0); z = read(Q + E, early(Q)); z[~good.ravel()] = np.nan; k = np.isfinite(z); track.append((t, np.linalg.norm(err, axis=1).mean()))
            Q, z = Q[k], z[k]; s = np.zeros(2)
            if beam.track and len(z) > 400: s = misfit(Q, z, model, .4); H.append((tau.mean(), guess.mean(0) - s, CHECK))
            B.append([Q, z, s])
        last = r in (1, rounds - 1)
        for _ in range(2 if beam.track and r in (0, 1, rounds - 1) else 1):         # crystal and shifts of the blocks improve each other
            p = np.concatenate([p0] + [q + s for q, _, s in B]); v = np.concatenate([v0] + [z for _, z, _ in B])
            if last or (beam.track and r == 0):
                model, x2 = crystal(p, v); near = cKDTree(x).query(x2)[1]; alive = alive[near]; x = x2
                if beam.track:
                    for e in B:
                        if len(e[1]) >= CHECK / 2: e[2] = misfit(e[0], e[1], model, .3, e[2])
        l = score(p, v, x, model)[2]; alive = (l > -stop[0]) & (l < stop[1])
    return dict(x=x, l=l, share=hit.sum() / N ** 2, first=n1 / N ** 2, seconds=t, hit=hit, early=early, landing=float(np.mean([a for _, a in track])), model=model, p=p, v=v)


def fit(H):
    """Steady drift from the shifts measured so far (recent ones and large blocks count more): offset a, rate b, weak priors."""
    T, S, n = map(np.array, zip(*H)); w = .8 ** np.arange(len(T))[::-1] * n / CHECK; A = np.stack([np.ones(len(T)), T], 1); c = np.linalg.solve((A * w[:, None]).T @ A + .005 * np.eye(2), (A * w[:, None]).T @ S); return c.ravel()


def uniform(I, share, seed=0, how="random"):
    """One pass with the same dose everywhere. random: random pixels; even: one random pixel in each small square; fast: every pixel, shorter dwell.
    The shorter dwell adds the counting noise that fewer electrons bring: variance per pixel grows as 1 / share."""
    g = np.random.default_rng([78, seed]); par = PAR
    if how == "fast":
        var = np.maximum(gaussian_filter(I, 1.5) * LAW[0] + LAW[1], 20); J = I + g.normal(size=I.shape) * np.sqrt(var * (1 / share - 1)); M = np.ones((N, N), bool); par = dict(PAR, noise=PAR["noise"] / share ** .5)
    elif share >= 1: J, M = I, np.ones((N, N), bool)
    else:
        J = I; M = np.zeros((N, N), bool)
        if how == "random": M.ravel()[g.choice(N * N, int(share * N * N), replace=False)] = 1
        else:
            s = share ** -.5; e = np.arange(0, N, s); a = np.stack(np.meshgrid(e, e, indexing="ij"), -1).reshape(-1, 2); a = (a + g.uniform(0, s, a.shape)).astype(int); a = a[(a < N).all(1)]; M[a[:, 0], a[:, 1]] = 1
    return J, M, par
