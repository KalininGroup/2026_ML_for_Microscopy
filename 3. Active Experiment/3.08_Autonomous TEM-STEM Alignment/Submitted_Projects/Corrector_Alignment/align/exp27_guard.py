# runaway guard for the Lupini fine stage. exp26 showed that above ~1 A of source size the ring fit returns
# large wrong corrections and the loop diverges (final E in the hundreds). two checks per round, from data
# the loop already has:
#   ring floor: mean segment ring match q (L.local_H) below QMIN means no rings to fit -> don't apply, stop.
#     exp24: q = 0.135 point source, 0.062 at 2 A, ~0.05 with no rings at all.
#   confirm: from round 2, a correction bigger than the one before it means the last step didn't converge
#     -> undo it and stop. size = largest |c| in units of TU (one pi/4 at 30 mrad per term).
# every round's q, size and decision are saved so the agent layer (exp28) can be scored on the same rounds.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from sawada import hess
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
D, DNM, N = 60, 5, 5
QMIN = 0.08
CELLS = [(s, 0) for s in (0, 0.5, 1, 2, 5)] + [(s, 25) for s in (0, 0.5, 1)]


def fit_q(images, **kw):
    # L.fit plus the mean ring match over all segments of both images
    A, b, qs = [], [], []
    for d, im in images.items():
        th, H, q = L.local_H(im, d, **kw)
        Hk = hess(th[:, 0], th[:, 1])
        A.append(np.concatenate([Hk[0], Hk[1], Hk[2]]))
        b.append(np.concatenate([H[:, 0] - d, H[:, 1], H[:, 2] - d])); qs.append(q)
    A, b = np.concatenate(A), np.concatenate(b)
    u = np.ones(len(b))
    for _ in range(6):
        p, *_ = np.linalg.lstsq(A * u[:, None], b * u, rcond=None)
        r = np.abs(A @ p - b)
        sc = 1.4826 * np.median(r) + 1e-12
        u = np.sqrt(np.minimum(1, 2 * sc / (r + 1e-12)))
    return p, float(np.mean(np.concatenate(qs)))


def setup(k, src, dC1):
    # coarse stage as in exp26; returns the image function, hidden state and knob after it
    import ronchsim_torch as RT
    RT.N = 2048
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc=0):
        a = RT.ronch_pc(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), src, dC1, phase=ph, rng=nrng)
        return (nrng.poisson(N * a) / N).astype(np.float32)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    return img, hid, knob


def episode(args):
    k, src, dC1 = args
    img, hid, knob = setup(k, src, dC1)
    E0 = R.phase_error(M.to_ab(hid + knob))
    rounds, prev, last = [], None, None
    why = "6 rounds"
    for r in range(6):
        d = (300, 350, 400)[r % 3]
        c, q = fit_q({d * 10: img(knob, d), -d * 10: img(knob, -d)}, half=48, step=16)
        size = float(np.max(np.abs(c / L.TU)))
        rounds.append(dict(d=d, q=q, size=size))
        if q < QMIN:
            why = f"ring floor at round {r + 1}"; break
        if prev is not None and size > prev:
            knob = knob + last; why = f"undo at round {r + 1}"; break
        knob = knob - c; prev, last = size, c
    return k, src, dC1, E0, R.phase_error(M.to_ab(hid + knob)), why, rounds


if __name__ == "__main__":
    jobs = [(k, s, e) for (s, e) in CELLS for k in range(12)]
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for k, s, e, E0, E, why, rounds in ex.map(episode, jobs):
            res.setdefault((s, e), []).append((E0, E, why, rounds))
            print(f"src {s:3} dC1 {e:2} draw {k:2}: E {E0:5.1f} -> {E:6.1f}  {why:20s} q " + " ".join(f"{x['q']:.3f}" for x in rounds), flush=True)
    np.save("align/results/exp27.npy", {str(key): v for key, v in res.items()}, allow_pickle=True)
    print()
    for (s, e), v in res.items():
        E0 = np.array([x[0] for x in v]); E = np.array([x[1] for x in v])
        print(f"src {s:3} A dC1 {e:2} A: aligned {sum(E <= 2.6):2d} of 12, worse than coarse stage {sum(E > E0 + 0.5):2d}, max final E {E.max():6.1f}, mean score {np.mean([R.score(x) for x in E]):5.1f}")
