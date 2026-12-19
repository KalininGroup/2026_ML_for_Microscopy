"""Heights learned from the training crystals. python heights.py val | test
1. Every reference with the same projection proposes heights: its bond lengths, scaled by element radii fitted on the training set, with the in-plane part measured by us.
2. A gradient boosting model, trained leave-one-out on the training crystals, predicts how wrong each proposal is (chemistry, lattice mismatch, agreement with the others).
3. The heights are the mean of the proposals that agree with the best one, weighted by the predicted error."""
import collections, itertools, pickle, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from solve import ROOT, zr, group
from look_heights import same, canon, near, rms
from jarvis.core.specie import Specie
GS = np.array(list(itertools.product((-1, 0, 1), repeat=2)))
EN = {}
def en(e):
    if e not in EN: x = Specie(e).X; EN[e] = float(x) if x and x > 0 else 1.5
    return EN[e]


def bonds(o):
    """All pairs of atoms with their shortest in-plane images: i, j, distance in the plane."""
    n = len(o["el"]); i, j = np.triu_indices(n, 1); f = o["xy"][j] - o["xy"][i]; f -= np.floor(f); u = np.einsum("pgd,dk->pgk", f[:, None] + GS[None] , o["L"]); d = np.hypot(u[..., 0], u[..., 1])
    k = d < 4.; p, g = np.nonzero(k); return i[p], j[p], d[p, g]


def prepare(O):
    for o in O:
        o["g"] = same(o); o["b"] = bonds(o); o["A"] = abs(np.linalg.det(o["L"])); o["t"] = None if o["truth"] is None else canon(o["truth"], o["g"])


def ref_bonds(o, r, cut=1.3):
    i, j, d = o["b"]; h = r["h"]; l0 = np.hypot(d * np.sqrt(r["area"] / o["A"]), h[j] - h[i]); e0 = [r["el0"][e] for e in o["el"]]
    q = np.array([zr(e)[1] for e in e0]); k = (l0 < cut * (q[i] + q[j])) & (l0 > .5); return i[k], j[k], d[k], l0[k], e0


def fit_radii(O, lam=3.):
    """log bond length = a(element 1) + a(element 2) + a term of the site, which cancels between crystals of the same arrangement."""
    els = sorted({e for o in O for e in o["el"]}); ix = {e: k for k, e in enumerate(els)}; n = len(els); G, b = np.zeros((n, n)), np.zeros(n)
    for o in O:
        if o["t"] is None: continue
        for r in o["refs"][:15]:
            h = near(r["h"], o["t"], o["g"])
            if rms(h * r["scale"] - o["t"]) > .25: continue
            i, j, d, l0, e0 = ref_bonds(o, dict(r, h=h)); l = np.hypot(d, o["t"][j] - o["t"][i])
            for a, c, x, y in zip(i, j, l, l0):
                v = np.zeros(n); v[ix[o["el"][a]]] += 1; v[ix[o["el"][c]]] += 1; v[ix[e0[a]]] -= 1; v[ix[e0[c]]] -= 1; k = np.nonzero(v)[0]
                if abs(np.log(x / y)) < .4: G[np.ix_(k, k)] += np.outer(v[k], v[k]); b[k] += v[k] * np.log(x / y)
    prior = np.array([np.log(zr(e)[1]) * .5 for e in els]); a = prior + np.linalg.solve(G + lam * np.eye(n), b - G @ prior); return dict(zip(els, a))


def propose(o, r, rad):
    i, j, d, l0, e0 = ref_bonds(o, r); a = lambda e: rad.get(e, np.log(zr(e)[1]) * .5); h = r["h"] * r["scale"]; n = len(h)
    if len(i) == 0: return h
    k = np.array([a(x) - a(y) for x, y in zip(o["el"], e0)]); l = l0 * np.exp(k[i] + k[j]); dz = np.sign(r["h"][j] - r["h"][i]) * np.sqrt(np.clip(l ** 2 - d ** 2, 0, None)); m = len(i)
    w = np.abs(dz) / l + .1                                        # a bond says little about heights when it lies in the plane
    A = np.zeros((m + n, n)); A[np.arange(m), j] = w; A[np.arange(m), i] = -w; A[m:] = np.eye(n) * .15; z = np.linalg.lstsq(A, np.r_[w * dz, .15 * h], rcond=None)[0]; return z - z.mean()


def table(o, rad):
    """One row of features per reference, and its proposal."""
    H = np.array([propose(o, r, rad) for r in o["refs"]]); g = o["g"]; H0 = np.array([canon(h, g) for h in H]); m = len(H)
    D = np.array([[rms(near(a, b, g) - b) for a in H] for b in H0]); c = np.array([r["chem"] for r in o["refs"]]); w = np.exp(-c / .5)
    cnt = collections.Counter(o["el"]); role = sorted(cnt, key=lambda e: (-cnt[e], en(e))); X = []
    for q, r in enumerate(o["refs"]):
        f = [r["chem"], r["dev"], np.log(r["scale"]), np.log(o["A"] / r["area"]), np.log(o["A"] / r["area"]) - 2 * np.log(r["scale"]), np.ptp(H[q]), len(H[q]), len(role), m, o["A"] / len(H[q])]
        k = D[q] < .2; f += [(w * k).sum() / w.sum(), k.mean(), (D[q] * w).sum() / w.sum(), (c < r["chem"]).sum(), np.ptp(H[q]) - (w * np.ptp(H, 1)).sum() / w.sum()]
        for s in range(3):
            if s < len(role): e = role[s]; x = r["el0"][e]; f += [rad.get(e, 0) - rad.get(x, 0), group(e) - group(x), zr(e)[0] - zr(x)[0], en(e) - en(x), group(e), en(e), zr(e)[0]]
            else: f += [np.nan] * 7
        f += [np.ptp(H[q]) / np.sqrt(o["A"])]; X.append(f)
    y = None if o["t"] is None else np.array([rms(near(h, o["t"], g) - o["t"]) for h in H]); return np.array(X, float), H, D, y


def blend(o, H, D, p, tau, rad_=.3):
    s = np.exp(-p / tau); v = (s[None] * np.exp(-(D / rad_) ** 2)).sum(1); b = int((v * 1.).argmax()); c = canon(H[b], o["g"]); k = s * np.exp(-(D[b] / rad_) ** 2)
    return (k[:, None] * np.array([near(h, c, o["g"]) for h in H])).sum(0) / k.sum()


_T = {}
def job(a): return table(_T["O"][a], _T["rad"])


def tables(O, rad, w=22):
    from multiprocessing import Pool
    _T.update(O=O, rad=rad)
    with Pool(w) as p: return p.map(job, range(len(O)), chunksize=8)


def learn(tag=""):
    T = [o for o in pickle.load(open(ROOT / f"outputs/2.08/transfer_train{tag}.pkl", "rb")) if o["refs"] and o["truth"] is not None]; prepare(T); rad = fit_radii(T); R = tables(T, rad)
    X = np.concatenate([r[0] for r in R]); y = np.concatenate([r[3] for r in R]); w = np.concatenate([np.full(len(r[3]), 1 / len(r[3]) ** .5) for r in R])
    ms = [HistGradientBoostingRegressor(loss="squared_error", max_iter=500, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1., max_features=.5, random_state=k).fit(X, np.log(y + .02), sample_weight=w) for k in range(4)]
    return rad, ms, len(T)


predict = lambda ms, X: np.exp(np.mean([m.predict(X) for m in ms], 0))

if __name__ == "__main__":
    rad, ms, n = learn(); print("learned on", n, "training crystals"); V = [o for o in pickle.load(open(ROOT / "outputs/2.08/transfer_val.pkl", "rb")) if o["refs"] and o["truth"] is not None]; prepare(V); R = tables(V, rad)
    pickle.dump((rad, ms), open(ROOT / "outputs/2.08/heights_model.pkl", "wb"))
    show = lambda s, v: print(f"{s:34s} mean {np.mean(v):.3f} median {np.median(v):.3f} above .25: {(np.array(v) > .25).sum()}")
    show("closest chemistry, new radii", [r[3][0] for r in R]); show("best reference (oracle)", [r[3].min() for r in R]); P = [predict(ms, r[0]) for r in R]; show("reference with least predicted error", [r[3][p.argmin()] for r, p in zip(R, P)])
    for half, nm in ((slice(0, 175), "first half"), (slice(175, None), "second half"), (slice(None), "all")):
        for tau in (.01, .02, .04, .08): show(f"{nm}, blend tau {tau}", [rms(near(blend(o, r[1], r[2], p, tau), o["t"], o["g"]) - o["t"]) for o, r, p in list(zip(V, R, P))[half]])
