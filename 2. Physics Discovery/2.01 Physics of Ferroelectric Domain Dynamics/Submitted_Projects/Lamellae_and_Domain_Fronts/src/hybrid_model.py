"""Couple a kinetic rate law (how much area switches) with the learned front model (where)."""

from front_model import *

from scipy.optimize import least_squares

dt = np.diff(t)


def law(p, A0, i0, i1):
    a = [A0]
    for i in range(i0, i1):
        x = a[-1]
        for _ in range(10):
            x = max(x - np.exp(p[0] - np.exp(p[1]) / V[i + 1]) * (x / 20) ** np.exp(p[2]) * dt[i] / 10, 1e-3)
        a.append(x)
    return np.array(a)


def fitlaw(S):
    A = (S & B).sum((1, 2)) * um
    p0 = np.array([-1.0, 0.0, 1.0])
    m = len(A)
    r = min(
        (
            least_squares(
                lambda p: np.r_[law(p, A[0], 0, m - 1) - A, 1e-2 * (p - p0)],
                p0 + np.random.default_rng(s).normal(0, 0.4 * (s > 0), 3),
            )
            for s in range(5)
        ),
        key=lambda r: r.cost,
    )
    return r.x, A


def hroll(M, s0, age0, Apred, Vs, tp, kind, K=16):
    out = np.zeros((len(Vs),) + s0.shape)
    for k in range(K):
        r = np.random.default_rng(k)
        s = s0.copy()
        age = age0.copy()
        for j, v in enumerate(Vs):
            need = int(round((s & B).sum() - Apred[j] / um))
            new = np.zeros(s.shape, bool)
            for sub in range(2):  # two sub-steps so fast tips can move several px
                nk = need // 2 if sub == 0 else need - need // 2
                if nk <= 0:
                    continue
                m = s & B & (edt(s) <= 6)
                p = np.clip(M.predict_proba(feats(s, age, v, tp, kind)[:, m].T)[:, 1], 1e-6, 1 - 1e-6)
                key = np.log(-np.log1p(-p)) + r.gumbel(size=len(p))
                o = np.argsort(-key)[:nk]
                yy, xx = np.where(m)
                s[yy[o], xx[o]] = 0
                new[yy[o], xx[o]] = 1
            age = upd(age, new)
            out[j] += s
    return out / K


def run(m, end, js, combos, truth, tag, ret=False):
    S, _ = steps(C[:m])
    h = H[:m].mean(0)
    tru = truth[m:end]
    p, A = fitlaw(S)
    Ap = law(p, A[-1], m - 1, end - 1)[1:]
    At = np.array([(x & B & S[-1]).sum() * um for x in tru])
    print(tag)
    print(
        "  law: Va %.1f V m %.1f; area pred/true" % tuple(np.exp(p[1:])),
        [(round(Ap[j], 1), round(At[j], 1)) for j in js],
        "switched true",
        [round(A[-1] - At[j], 2) for j in js],
    )
    print("  uniform erosion, TRUE area given ", np.round(erosion(S[-1], tru, js), 2))
    R = {}
    for kind, mod in combos:
        tp = topo(h)
        M, a = train(S, tp, kind, mod)
        P = hroll(M, S[-1], a, Ap, V[m:end], tp, kind)
        e = evaluate(P, S[-1], tru, js)
        R[kind, mod] = (M, a, P, tp, S, Ap, tru, p)
        print(
            "  %-4s %-5s" % (kind, mod),
            "FoM / same-area / area ratio",
            [tuple(round(float(q), 2) for q in x) for x in e],
        )
    return R


if __name__ == "__main__":
    S20, _ = steps(C[:20])
    run(
        12,
        20,
        [3, 7],
        [(k, m) for k in ("G", "GT", "GM", "GTM") for m in ("logit", "gbt")],
        S20,
        "VALIDATION train 0-11 -> 12-19",
    )
