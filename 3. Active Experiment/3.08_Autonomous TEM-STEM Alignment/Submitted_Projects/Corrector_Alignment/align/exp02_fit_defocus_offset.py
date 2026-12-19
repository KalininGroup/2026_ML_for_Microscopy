import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
rng = np.random.default_rng(2)
ap, dx = R.geometry(45)
for s in (1, 0.1, 0.01):
    ab = draws.draw(rng, s); ph = R.film(dx, rng=rng); true = M.to_vec(ab)
    for D in (0, 20, 50):
        for dnm in (2, 5):
            im1 = R.ronch(dict(ab, C1=ab["C1"] + D), phase=ph)
            im2 = R.ronch(dict(ab, C1=ab["C1"] + D + dnm), phase=ph)
            t1, t2, w = M.match(im1, im2)
            c = M.fit(t1, t2, dnm * 10, w); c[0] -= D * 10
            e = c - true
            print(f"s {s} D {D} d {dnm}  " + " ".join(f"{n} {t:.0f}/{v:.0f}" for n, t, v in zip(M.NAMES, true, c)))
