"""Structure from one STEM image and the chemical formula, by physics: python solve.py val|test WORKERS [N]
1. Translations that leave the image unchanged within its noise give the lattice. 2. Known crystals of the same stoichiometry (training set only),
with the elements of the formula placed on their sites, are possible arrangements; the image chooses. 3. The positions are refined against the
image. 4. Heights, which a projection cannot show, come from bond lengths. val = 350 training crystals held out (never used as references)."""
import collections, itertools, json, re, sys, time
import numpy as np
from math import gcd
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.optimize import least_squares
from jarvis.core.specie import Specie
from data import load, ROOT

PX, N, POW, EDGE = .05, 256, 1.91, 15.
WT = (.4, 1.5, 2.)                              # chemistry, cell area, distance moved against the image misfit: chosen on the first half of validation (tune.py)
import os; SD, KEEP = float(os.environ.get('SD', .004)), int(os.environ.get('KEEP', 12))
PROBE = ((.4049, .6409), (.6516, .3591))        # widths (A) and shares of the two Gaussians of the probe, fitted on the reference crystals (look_law.py)
Z = {}; R = {}
def zr(e):
    if e not in Z: s = Specie(e); Z[e] = s.Z; R[e] = float(s.atomic_rad if s.atomic_rad and s.atomic_rad > 0 else 1.5)
    return Z[e], R[e]


def count(f):
    c = collections.Counter()
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f): c[e] += int(n or 1)
    return c


def lat2(abc, gam):
    g = np.radians(gam); return np.array([[abc[0], 0], [abc[1] * np.cos(g), abc[1] * np.sin(g)]])


def translations(img, tmax=205):
    """Mean squared difference between the image and its shifted self, over the overlap, for all shifts (pixels), and its value for pure noise."""
    n = 512; o = np.zeros((n, n)); o[:N, :N] = 1; a = np.zeros((n, n)); s = gaussian_filter(img, 2.); s = s - s.mean(); a[:N, :N] = s
    F = np.fft.rfft2; inv = lambda q: np.fft.irfft2(q, (n, n)); fo, fa, f2 = F(o), F(a), F(a * a)
    ov = inv(fo.conj() * fo).round(); cross = inv(fa.conj() * fa); e1 = inv(f2.conj() * fo); e2 = inv(fo.conj() * f2)
    with np.errstate(divide="ignore", invalid="ignore"): m = (e1 + e2 - 2 * cross) / ov
    i = np.r_[-tmax:tmax + 1]; m = m[np.ix_(i, i)]; ov = ov[np.ix_(i, i)]; m[ov < 1800] = np.inf
    hp = img - gaussian_filter(img, 1.5); k = np.zeros((31, 31)); k[15, 15] = 1; k = k - gaussian_filter(k, 1.5)
    return m, ov, tmax


def peaks(img):
    """Shifts (in A) that map the image on itself, with their misfit relative to the image variance."""
    m, ov, c = translations(img); v = gaussian_filter(img, 2.).var() * 2; loc = (m == minimum_filter(m, 13)) & np.isfinite(m) & (m < .5 * v)
    out = []
    for i, j in np.argwhere(loc):
        if abs(i - c) < 25 and abs(j - c) < 25: continue
        if not (0 < i < 2 * c and 0 < j < 2 * c) or not np.isfinite(m[i-1:i+2, j-1:j+2]).all(): continue
        w = m[i-1:i+2, j-1:j+2]; d = lambda a, b, q: 0 if a + q - 2 * b <= 0 else (a - q) / (2 * (a + q - 2 * b))
        out.append(((i - c + d(w[0, 1], w[1, 1], w[2, 1])) * PX, (j - c + d(w[1, 0], w[1, 1], w[1, 2])) * PX, m[i, j] / v))
    return np.array(out).reshape(-1, 3)


class Image:
    def __init__(self, img):
        s = img.astype(float); self.i = s[::2, ::2] / 2 + s[1::2, 1::2] / 2; self.y = ((np.arange(N // 2) * 2 + .5) * PX)
        self.t = self.i - self.i.mean(); self.var = (self.t ** 2).mean(); self.floor = 1.

    def basis(self, L, gmax=.95):
        B = np.linalg.inv(L).T; n = int(np.ceil(gmax * np.linalg.norm(L, axis=1).max())) + 1
        h = np.array([q for q in itertools.product(range(-n, n + 1), repeat=2) if q > (0, 0)]); g = h @ B; k = np.hypot(*g.T) < gmax; return h[k], g[k]

    def harmonics(self, L, step=2):
        """Least squares Fourier coefficients of the image on the reciprocal lattice of L, and the share of variance left over."""
        h, g = self.basis(L); y = self.y[::step]; t = self.i[::step, ::step]; n = len(h)
        ex, ey = np.exp(2j * np.pi * np.outer(g[:, 0], y)), np.exp(2j * np.pi * np.outer(g[:, 1], y))
        # design: 1, cos, sin; normal equations from separable sums
        E = np.concatenate([np.ones((1, len(y))), ex, ex.conj()]), np.concatenate([np.ones((1, len(y))), ey, ey.conj()])
        G = (E[0].conj() @ E[0].T) * (E[1].conj() @ E[1].T); b = np.einsum("ki,ij,kj->k", E[0].conj(), t, E[1].conj(), optimize=True)
        c = np.linalg.solve(G + np.eye(len(G)) * 1e-3 * t.size, b); left = (t ** 2).sum() - (b.conj() @ c).real
        return h, g, c[1:n + 1], left / t.size / self.var


def amp(g): return sum(a * np.exp(-2 * (np.pi * s) ** 2 * (g ** 2).sum(1)) for s, a in PROBE)


def place(h, g, c, X, W, n=40):
    """Best origin for atoms X (fractional, (m, k, 2)) with weights W ((m, k)): score = share of the periodic signal explained."""
    M = np.einsum("mk,mkh->mh", W, np.exp(-2j * np.pi * np.einsum("mkd,hd->mkh", X, h))) * amp(g)
    F = np.zeros((len(X), n, n), complex); F[:, h[:, 0] % n, h[:, 1] % n] += c * M.conj(); q = np.fft.ifft2(F).real * n * n
    k = q.reshape(len(X), -1).argmax(1); best = q.reshape(len(X), -1).max(1); best = best.clip(min=0)
    return best ** 2 / (abs(M) ** 2).sum(1) / (abs(c) ** 2).sum(), np.stack([k // n, k % n], 1) / n


class References:
    def __init__(self, D):
        self.by = collections.defaultdict(list)
        for d in D:
            n = collections.Counter(d["el"]); self.by[tuple(sorted(n.values()))].append(dict(d, n=n, L=lat2(d["abc"], d["ang"][2]), id=d["id"]))

    def options(self, formula):
        """Every reference with the elements of the formula on its sites; lattice scaled by the atomic radii."""
        f = count(formula)
        for m in (1, 2, 4):
            want = {e: k * m for e, k in f.items()}
            for d in self.by.get(tuple(sorted(want.values())), []):
                old = list(d["n"])
                for p in itertools.permutations(want):
                    if any(want[e] != d["n"][o] for e, o in zip(p, old)): continue
                    mp = dict(zip(old, p)); el = [mp[o] for o in d["el"]]
                    s = sum(zr(e)[1] for e in el) / sum(zr(e)[1] for e in d["el"])
                    chem = sum(abs(np.log(zr(mp[o])[1] / zr(o)[1])) * 2 + .5 * (o != mp[o]) + 1.5 * (group(o) != group(mp[o])) for o in old) / len(old)
                    yield d, el, s, chem


def group(e):
    z = zr(e)[0]
    for r in (2, 10, 18, 36, 54, 86):
        if z > r: p = r
    q = z - (p if z > 2 else 0); n = 18 if z > 18 else 8
    if z > 54: q = 3 if 57 <= z <= 71 else (q - 14 if z > 71 else q)
    return q + 10 if z <= 18 and z > 2 and q > 2 else q


def cells(P, La, tol, lim=.35):
    """Pairs of image translations with the shape of La (any orientation, mirrored or not)."""
    a, b = np.linalg.norm(La, axis=1); cg = La[0] @ La[1] / a / b; q = P[P[:, 2] < lim]; l = np.hypot(q[:, 0], q[:, 1])
    A, B = q[abs(np.log(l / a)) < tol], q[abs(np.log(l / b)) < tol]; la, lb = np.hypot(*A.T[:2]), np.hypot(*B.T[:2]); c = (A[:, :2] @ B[:, :2].T) / la[:, None] / lb[None]
    ratio = np.log(la[:, None] / lb[None]) - np.log(a / b); i, j = np.nonzero((abs(c - cg) < .06) & (abs(ratio) < .12)); return np.stack([A[i, :2], B[j, :2]], 1)


def heights(d, el, L, xy, old):
    """Heights from bond lengths: each bond of the reference keeps its length scaled by the radii, its in-plane part is now measured."""
    z0 = d["x"][:, 2] * d["abc"][2]; n = len(el); r = np.array([zr(e)[1] for e in el]); r0 = np.array([zr(e)[1] for e in d["el"]])
    g = np.array(list(itertools.product((-1, 0, 1), repeat=2))); bi, bj, dxy, ln = [], [], [], []
    for i in range(n):
        for j in range(i, n):
            for s in g:
                if i == j: continue
                v0 = (d["x"][j, :2] + s - d["x"][i, :2]) @ d["L"]; l0 = np.hypot(np.hypot(*v0), z0[j] - z0[i])
                if l0 < 1.25 * (r0[i] + r0[j]): bi.append(i); bj.append(j); dxy.append(np.hypot(*((xy[j] + s - xy[i]) @ L))); ln.append(l0 * (r[i] + r[j]) / (r0[i] + r0[j]))
    sc = r.sum() / r0.sum(); zc = (z0 - z0.mean()) * sc
    if not bi: return zc
    bi, bj, dxy, ln = map(np.array, (bi, bj, dxy, ln))
    f = lambda z: np.r_[(np.sqrt(dxy ** 2 + (z[bj] - z[bi]) ** 2) - ln), .15 * (z - zc)]
    return least_squares(f, zc).x


def refine(im, L, xy, w, prior_xy, sd=SD, free_lattice=True):
    """Image-domain fit: lattice, origin, positions (held by a spring of sd A to the reference), scale, background."""
    y = im.y; t = im.i; n = len(w); gs = np.array(list(itertools.product(range(-9, 10), repeat=2)))
    nse = im.sd.ravel(); W = w / w.max()
    def model(p):
        Lq = p[:4].reshape(2, 2); X = p[4:4 + 2 * n].reshape(n, 2); c = (X @ np.linalg.inv(L0) @ Lq)[:, None] + (gs @ Lq)[None]; k = ((c > -2.2) & (c < N * PX + 2.2)).all(-1); wi = np.repeat(W[:, None], len(gs), 1)[k]; c = c[k]
        return sum(a / s ** 2 * np.einsum("ki,kj,k->ij", np.exp(-(y[None] - c[:, :1]) ** 2 / 2 / s ** 2), np.exp(-(y[None] - c[:, 1:]) ** 2 / 2 / s ** 2), wi) for s, a in PROBE)
    L0 = L.copy(); X0 = xy @ L; p0 = np.r_[L.ravel(), X0.ravel()]; ref = p0[4:].copy()
    def fit(p):
        m = model(p); a = np.stack([m.ravel(), np.ones(m.size)], 1); q, *_ = np.linalg.lstsq(a / nse[:, None], t.ravel() / nse, rcond=None); return q, (t.ravel() - a @ q) / nse
    def res(p):
        d = p[4:] - ref; d = (d.reshape(n, 2) - d.reshape(n, 2).mean(0)).ravel()
        return np.r_[fit(p)[1][::3] * .87, d / sd]
    o = least_squares(res, p0, x_scale=np.r_[np.full(4, .02), np.full(2 * n, .05)], max_nfev=12); p = o.x; q, r = fit(p); Lq = p[:4].reshape(2, 2)
    return Lq, p[4:].reshape(n, 2) @ np.linalg.inv(L0), float((r ** 2).mean()), float(((p[4:] - ref).reshape(n, 2) - (p[4:] - ref).reshape(n, 2).mean(0)).std())


def solve(rec, refs, keep=KEEP, explain=False):
    img = rec["img"].astype(float); im = Image(img); im.sd = ((4 + .8 * gaussian_filter(img, 1.5)[::2, ::2]) / 2) ** .5
    P = peaks(img); opts = list(refs.options(rec["formula"])); groups = collections.defaultdict(list)
    for o in opts:
        La = o[0]["L"] * o[2]; groups[(tuple((La / .25).round().astype(int).ravel()))].append(o)
    cache, rows = {}, []
    for key, os_ in groups.items():
        La = np.mean([o[0]["L"] * o[2] for o in os_], 0); C = cells(P, La, .16)
        if not len(C): continue
        done = set()
        for L in C:
            k = tuple((L / .06).round().astype(int).ravel())
            if k in done: continue
            done.add(k)
            if k not in cache: cache[k] = (L, *im.harmonics(L))
            L_, h, g, c, left = cache[k]; n = len(os_)
            for size in {len(o[1]) for o in os_}:
                q = [o for o in os_ if len(o[1]) == size]; X = np.stack([o[0]["x"][:, :2] for o in q]); W = np.array([[zr(e)[0] ** POW for e in o[1]] for o in q])
                s, t = place(h, g, c, X, W)
                for o, a, b in zip(q, s, t): rows.append((left + (1 - left) * (1 - a), L_, o, b, abs(np.log(abs(np.linalg.det(L_)) / abs(np.linalg.det(o[0]["L"] * o[2] ))))))
    if not rows: return None
    # cost = image misfit in units of its variance + small chemical and size terms
    pre = sorted(rows, key=lambda r: r[0] + float(os.environ.get('PC', .03)) * r[2][3] + .1 * r[4]); out, seen = [], collections.Counter()
    for r in pre:
        sig = (tuple(sorted(np.linalg.norm(r[1], axis=1).round(1))), len(r[2][1]), round(r[0], 3))
        if seen[sig] >= 1: continue
        seen[sig] += 1; d, el, s, chem = r[2]; w = np.array([zr(e)[0] ** POW for e in el], float)
        L, xy, chi, moved = refine(im, r[1], d["x"][:, :2] + r[3], w, None); out.append((chi + WT[0] * chem + WT[1] * r[4] + WT[2] * moved, chi, L, xy, d, el, chem, r[0], moved, r[4]))
        if len(out) >= keep: break
    ans = [answer(*q) for q in sorted(out, key=lambda q: q[0])]
    return dict(ans[0], others=ans[1:])


def answer(_, chi, L, xy, d, el, chem, pre0, moved, area):
    z = heights(d, el, L, xy, None); la, lb = np.linalg.norm(L, axis=1); gam = np.degrees(np.arccos(L[0] @ L[1] / la / lb)); c = np.ptp(z) + EDGE
    return dict(abc=[la, lb, c], gam=gam, L=L.tolist(), el=el, x=np.column_stack([xy % 1, (z - (z.max() + z.min()) / 2) / c + .5]).tolist(), chi=chi, ref=d["id"], chem=chem, moved=moved, pre=pre0, area=area)


def structure(abc, gam, el, x, al=90, be=90):
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice.from_parameters(*abc, al, be, gam), el, x)


def score(p, d):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    t = structure(d["abc"], d["ang"][2], d["el"], d["x"], *d["ang"][:2])
    if p is None: return None
    s = structure(p["abc"], p["gam"], p["el"], p["x"]); r = StructureMatcher(stol=.5, angle_tol=10, ltol=.3).get_rms_dist(s, t)
    v = (t.volume / len(t)) ** (1 / 3); return dict(rms=None if r is None else float(r[0]), rmsA=None if r is None else float(r[0] * v), a=abs(p["abc"][0] - d["abc"][0]), b=abs(p["abc"][1] - d["abc"][1]), ab=float(abs(np.sort(p["abc"][:2]) - np.sort(d["abc"][:2])).mean()), c=abs(p["abc"][2] - d["abc"][2]), natom=len(p["el"]) == len(d["el"]))


def split():
    D = load("train"); k = np.random.default_rng(28).permutation(len(D)); return [D[i] for i in k[350:]], [D[i] for i in k[:350]]


def work(i):
    t0 = time.time()
    try: p = solve(QUERY[i], REFS)
    except Exception as e: return i, None, f"{type(e).__name__} {e}", time.time() - t0
    return i, p, "", time.time() - t0


def baseline(d, refs):
    """No image: the chemically closest reference, scaled by the atomic radii."""
    o = min(refs.options(d["formula"]), key=lambda o: o[3], default=None)
    return None if o is None else dict(abc=[*(o[0]["abc"][:2] * o[2]), o[0]["abc"][2]], gam=o[0]["ang"][2], el=o[1], x=o[0]["x"])


if __name__ == "__main__":
    from multiprocessing import Pool
    what, w = sys.argv[1], int(sys.argv[2])
    if what == "val": tr, QUERY = split()
    else: tr, QUERY = load("train"), load("test")
    if len(sys.argv) > 3: QUERY = QUERY[:int(sys.argv[3])]
    REFS = References(tr)
    with Pool(w) as pool: R_ = pool.map(work, range(len(QUERY)), chunksize=1)
    if what == 'val':
        for r in R_:
            for q in (r[1] or {}).get('others', []): q['score'] = score(q, QUERY[r[0]])
    S, B = [score(r[1], QUERY[r[0]]) for r in R_], [score(baseline(d, REFS), d) for d in QUERY]
    json.dump([(QUERY[r[0]]["id"], r[1], r[2], r[3], s) for r, s in zip(R_, S)], open(ROOT / f"outputs/2.08/solve_{what}{os.environ.get('TAG', '')}.json", "w"), default=float)
    for name, s in (("baseline", B), ("image", S)):
        k = [q for q in s if q]; m = [q for q in k if q["rms"] is not None]
        print(name, f"answers {len(k)}/{len(s)} MAE a {np.mean([q['a'] for q in k]):.3f} b {np.mean([q['b'] for q in k]):.3f} sorted {np.mean([q['ab'] for q in k]):.3f} median {np.median([q['a'] for q in k]):.4f} c {np.mean([q['c'] for q in k]):.2f} | atoms right {np.mean([q['natom'] for q in k]):.3f} matched {len(m)/len(s):.3f} rms {np.mean([q['rms'] for q in m]):.4f} = {np.mean([q['rmsA'] for q in m]):.3f} A, median {np.median([q['rmsA'] for q in m]):.3f}; within .1 A {np.mean([q['rmsA'] < .1 for q in m])*len(m)/len(s):.3f}")
    print("seconds per crystal", np.mean([r[3] for r in R_]).round(2), "errors", collections.Counter(r[2] for r in R_ if r[2]).most_common(4))
    for r, s in list(zip(R_, S)):
        d = QUERY[r[0]]
        if (not s or s["rms"] is None or s["rmsA"] > .25 or s["a"] > .1) and what == "val": print(d["id"][:22], d["formula"], "true", d["abc"].tolist(), d["ang"][2], "| got", None if not r[1] else (np.round(r[1]["abc"], 2).tolist(), round(r[1]["gam"], 1), len(r[1]["el"]), len(d["el"]), "chi %.2f ref %s chem %.1f moved %.2f" % (r[1]["chi"], r[1]["ref"][:14], r[1]["chem"], r[1]["moved"])), s and {k: s[k] and round(s[k], 2) for k in ("rmsA", "a", "b")})
