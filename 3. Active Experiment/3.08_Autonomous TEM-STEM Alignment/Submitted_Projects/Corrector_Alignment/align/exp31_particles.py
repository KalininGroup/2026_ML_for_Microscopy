# does a specimen with nanometre structure keep the coarse stage alive under a finite source? exp30: on the
# near-atomic carbon speckle (film blur 0.75 A) no matching scheme survives 1-2 A, because the blur removes the
# speckle itself. gold particles on carbon (as on the Weizmann sample) cast shadows tens of Angstrom across.
# specimen: the same random carbon film plus spherical particles, radius 8-25 A, about 8% coverage, phase
# proportional to projected thickness (0.1 rad per A, a stylized stand-in for Au's ~0.2 rad/A at 200 kV,
# kept lower so the particles don't saturate). same draws and noise seeds as exp26.
# arms: "coarse" = coarse stage only (E after it, compare exp30 base); "full" = guarded loop (align_loop v3).
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R
from concurrent.futures import ProcessPoolExecutor


def particles(dx, rng, cover=0.08, rmin=8, rmax=25, k=0.1):
    n = R.N
    y, x = np.mgrid[0:n, 0:n] * dx
    L = n * dx
    ph = np.zeros((n, n))
    area = 0.0
    while area < cover * L * L:
        r = rng.uniform(rmin, rmax); cx, cy = rng.uniform(0, L, 2)
        ddx = (x - cx + L / 2) % L - L / 2; ddy = (y - cy + L / 2) % L - L / 2
        ph += k * 2 * np.sqrt(np.clip(r * r - ddx**2 - ddy**2, 0, None))
        area += np.pi * r * r
    return ph


def episode(args):
    import measure as M
    from scope import SimScope, SafeScope
    from align_loop import align, D, DNM
    k, src, arm = args
    s = SimScope(k, src, 0)
    s.ph = s.ph + particles(R.geometry(45)[1], np.random.default_rng(9000 + k))
    E0 = s.truth_E()
    if arm == "coarse":
        for r in range(4):
            t1, t2, w = M.match(s.ronchigram(D), s.ronchigram(D + DNM), half=24, up=50)
            c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
            s.apply(-c)
        return k, src, arm, E0, s.truth_E(), ""
    out = align(SafeScope(s))
    return k, src, arm, E0, s.truth_E(), out["stop"]


if __name__ == "__main__":
    srcs = (0, 0.5, 1, 2, 5)
    jobs = [(k, s, a) for a in ("coarse", "full") for s in srcs for k in range(8)]
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for k, s, a, E0, E, why in ex.map(episode, jobs):
            res.setdefault((a, s), []).append((E0, E))
            print(f"{a:6s} src {s:3} draw {k}: {E0:5.1f} -> {E:6.1f}  {why}", flush=True)
    print()
    for s in srcs:
        c = np.array(res[("coarse", s)]); f = np.array(res[("full", s)])
        print(f"src {s:3} A | coarse only: median E {np.median(c[:, 1]):6.1f} | full guarded: aligned {sum(f[:, 1] <= 2.6)}/8, "
              f"worse than start {sum(f[:, 1] > f[:, 0])}, median E {np.median(f[:, 1]):6.1f}")
