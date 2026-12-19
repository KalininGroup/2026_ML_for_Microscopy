"""Which simulated cascade, seen through which imperfect microscope, gives this map? For every theory cascade the instrument's distortions are fitted
(gate calibration, energy shift, blur, background, admixture of c electrons); the cascade that then leaves the smallest residual wins.
python fit.py made N WORKERS | dev WORKERS | test WORKERS     (made = new pseudo-experiments of ours, from the kit's generator)"""
import itertools, json, pathlib, sys, time
import numpy as np
from scipy.optimize import least_squares
import cascade_hunters as ch
from cascade_hunters.io import theory_index, load_theory, load_pseudo, pseudo_ids, dev_answers
from cascade_hunters._pseudoexp import broaden, Grid, make_pseudo
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS

OUT = pathlib.Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)
IX = theory_index(); TH = {}
BLUR, SHIFT, RC = ((1.5, .7, .5), (2.5, 1.25, 1.), (5., 2.5, 2.)), np.arange(-6.5, 6.6, .65), .1
HX, HW = np.polynomial.hermite_e.hermegauss(7); HW = HW / HW.sum()


def prepare():
    for r in IX:
        c = load_theory(r["name"]); k = abs(c.w) < 130; w = c.w[k]; V = Grid.like("wong2020-low").bias
        B = [broaden(c.Af + RC * c.Ac, c.w, *b)[:, k] for b in BLUR]
        lib = [np.stack([np.array([np.interp(V - s, w, q) for q in b]) for s in SHIFT], 1) for b in B]   # nu, shift, V
        TH[r["name"]] = (c, [l.astype(np.float32) for l in lib])


def weights(D):
    m = np.median(abs(D), 0, keepdims=True); return 1 / (D ** 2 + (.35 * m) ** 2)


GATE = np.array(list(itertools.product(np.linspace(-1.5, 1.5, 9), 9.5 * (1 + np.linspace(-.09, .09, 13)), (-.12, -.06, 0., .06, .12)))); EN = np.array(list(itertools.product(np.arange(-1.3, 1.31, .65), np.arange(-1.3, 1.31, .65))))


def coarse(D, V, gate, wide=1.):
    """Cost of every cascade with the best point of a coarse grid of distortions; each column is free to scale and tilt."""
    W = weights(D); x = V / 75; out = []; n = len(gate); tot = (W * D * D).sum(0); G = GATE * [wide, 1, 1]
    nu = (gate[None] - G[:, :1] - 0) / G[:, 1:2]; nu = nu - G[:, 2:] * nu ** 2 / G[:, 1:2]
    for r in IX:
        c, lib = TH[r["name"]]; iN = np.abs(nu.ravel()[:, None] - c.nu[None]).argmin(1).reshape(nu.shape); best = (np.inf,)
        out_of = (nu < c.nu[0] - .1) | (nu > c.nu[-1] + .1)
        for b, L in enumerate(lib):
            m = L.reshape(-1, len(V)); s = lambda a, w: a @ w
            a11, a12, a22 = s(m * m, W), s(m * m * x, W), s(m * m * x * x, W); b1, b2 = s(m, W * D), s(m * x, W * D); det = a11 * a22 - a12 ** 2 + 1e-9 * a11 * a22
            C = 1 - ((a22 * b1 ** 2 - 2 * a12 * b1 * b2 + a11 * b2 ** 2) / det / tot[None]); C = C.reshape(len(c.nu), len(SHIFT), n)
            for e in EN:
                sh = np.abs((e[0] + e[1] * c.nu)[:, None] - SHIFT[None]).argmin(1); q = C[np.arange(len(c.nu)), sh]   # nu, column
                f = q[iN, np.arange(n)[None]].sum(1) + .5 * out_of.sum(1); k = f.argmin()
                if f[k] < best[0]: best = (f[k], G[k], e, b)
        out.append((best[0] / n, r["name"], best[1], best[2], best[3]))
    return sorted(out, key=lambda q: q[0])


class Fit:
    """Parameters: energy part (r_cf, T, V_mod, sigma_E, dE0, gamma, kappa, c1, c2) and filling part (V_cnp, dV, c_nl, sigma_nu)."""
    LO = np.array([0, 0, 0, 0, -3, -3, -.6, -5e-3, -3e-5]); HI = np.array([.35, 8, 4, 4, 3, 3, .6, 5e-3, 3e-5]); SC = np.array([.1, 1.5, 1, 1, .5, .5, .1, 1e-3, 5e-6])

    def __init__(self, name, D, V, gate):
        self.c = TH[name][0]; self.k = abs(self.c.w) < 130; self.D, self.V, self.gate = D, V, gate; self.W = weights(D) ** .5; self.tot = (self.W ** 2 * D * D).sum()

    def mix(self, g):
        disc = np.sqrt(np.maximum(g[1] ** 2 - 4 * g[2] * (g[0] - self.gate), 0)) if abs(g[2]) > 1e-9 else None
        nu = (self.gate - g[0]) / g[1] if disc is None else (-g[1] + disc) / (2 * g[2])
        M = np.zeros((len(nu), len(self.c.nu))); j = np.arange(len(nu)); xs, ws = (HX, HW) if g[3] > 1e-4 else (np.zeros(1), np.ones(1))
        for a, b in zip(xs, ws): np.add.at(M, (j, np.abs(np.clip(nu + g[3] * a, self.c.nu[0], self.c.nu[-1])[:, None] - self.c.nu[None]).argmin(1)), b)
        return M, nu

    def rows(self, e):
        return broaden((self.c.Af + e[0] * self.c.Ac), self.c.w, e[1], e[2], e[3])[:, self.k]

    def model(self, e, g, R=None, MN=None):
        R = self.rows(e) if R is None else R; M, nu = self.mix(g) if MN is None else MN; w = self.c.w[self.k]; L = M @ R; V = self.V
        s = (V[None] - e[4] - e[5] * nu[:, None] - w[0]) / (w[1] - w[0]); i = np.clip(s.astype(int), 0, len(w) - 2); f = s - i; j = np.arange(len(nu))[:, None]
        T = L[j, i] * (1 - f) + L[j, i + 1] * f; T = T.T * (np.exp(e[6] * V / 100) * (1 + e[7] * V + e[8] * V * V))[:, None]
        a = (self.W ** 2 * T * self.D).sum(0) / ((self.W * T) ** 2).sum(0); return T * a

    def cost(self, e, g, **k): return (((self.model(e, g, **k) - self.D) * self.W) ** 2).sum() / self.tot

    def run(self, g, e0, blur, rounds=3):
        e = np.array([RC, *BLUR[blur], e0[0], e0[1], 0, 0, 0.]); g = np.array([*g, .02]); rng = np.random.default_rng(0); c = np.inf
        step = np.array([.35, .12, .04, .02])
        for k in range(rounds):
            R = self.rows(e); c = self.cost(e, g, R=R)
            for t in range(220):          # the filling part is piecewise constant: random local search
                h = g + rng.standard_normal(4) * step * (rng.random(4) < .6) * rng.choice([1, .3]); h[3] = np.clip(abs(h[3]), 0, .08); h[2] = np.clip(h[2], -.2, .2); q = self.cost(e, h, R=R)
                if q < c: g, c = h, q
            MN = self.mix(g); o = least_squares(lambda u: ((self.model(u * self.SC, g, MN=MN) - self.D) * self.W).ravel(), np.clip(e, self.LO + 1e-9, self.HI - 1e-9) / self.SC, bounds=(self.LO / self.SC, self.HI / self.SC), max_nfev=7, diff_step=1e-3)
            e = o.x * self.SC; new = self.cost(e, g)
            if k and c_old - new < 2e-3 * new: c = new; break
            c_old = c = new; step *= .6
        return c, e, g


def solve(D, V, gate, keep=10, wide=1.):
    C = coarse(D, V, gate, wide); out = []
    for c0, name, g, e, b in C[:keep]:
        c, e, g = Fit(name, D, V, gate).run(g, e, b); r = next(q for q in IX if q["name"] == name); out.append(dict(name=name, theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], cost=float(c), coarse=float(c0), e=e.tolist(), g=g.tolist()))
    return sorted(out, key=lambda q: q["cost"])


def made(i):
    """A new pseudo-experiment, drawn as the kit's generator does, with our own seeds."""
    r = np.random.default_rng(10_000 + i); lev = ("easy", "medium", "hard")[i % 3]; prof = list(PROFILES)[(i // 3) % 4]; row = IX[r.integers(len(IX))]
    pe = make_pseudo(load_theory(row["name"]), params_for(PROFILES[prof], LEVELS[lev], r, jitter=(.7, 1.3)), Grid.like("wong2020-low"), r, max_nu_gap=.151)
    return pe, dict(id=f"made_{i}", level=lev, profile=prof, theta=row["theta"], eps=row["eps"], w0w1=row["w0w1"], cascade=row["name"])


def job(a):
    kind, i = a; t = time.time()
    if kind == "made": pe, ans = made(i)
    else: pe = load_pseudo(i, kind); ans = dict(id=i, level=pe["meta"]["level"], **({k: v for k, v in DEV[i].items() if k not in ("id", "level")} if kind == "dev" else {}))
    return ans, solve(np.asarray(pe["didv"], float), pe["bias"], pe["gate"]), time.time() - t


if __name__ == "__main__":
    from multiprocessing import Pool
    from cascade_hunters.score import score, report
    from cascade_hunters.baseline import Baseline
    kind = sys.argv[1]; prepare(); DEV = dev_answers()
    ids = range(int(sys.argv[2])) if kind == "made" else pseudo_ids(kind)
    with Pool(int(sys.argv[-1])) as p: R = p.map(job, [(kind, i) for i in ids], chunksize=1)
    json.dump([(a, s) for a, s, _ in R], open(OUT / f"{kind}.json", "w"))
    sub = {a["id"]: s[0] for a, s, _ in R}; print("seconds each", np.mean([t for *_, t in R]).round(1))
    if kind != "test":
        ans = {a["id"]: a for a, *_ in R}; print(report(score(sub, ans))); B = Baseline()
        get = lambda i, k: made(k)[0] if kind == "made" else load_pseudo(i, kind)
        print("BASELINE\n" + report(score({a["id"]: B.predict(*(lambda q: (q["didv"], q["gate"]))(get(a["id"], k))) for k, (a, *_) in enumerate(R)}, ans)))
        for a, s, _ in R:
            if s[0]["name"] != a["cascade"]:
                t = [q for q in s if q["name"] == a["cascade"]]; print(a["id"], a["level"], a["profile"], a["cascade"], "->", s[0]["name"], "cost %.5f" % s[0]["cost"], "true", "%.5f" % t[0]["cost"] if t else "not kept")
