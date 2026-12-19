import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
rng = np.random.default_rng(1)
ap, dx = R.geometry(45)
for s in (1, 0.3, 0.1):
    ab = draws.draw(rng, s); ph = R.film(dx, rng=rng)
    true = M.to_vec(ab)
    im1 = R.ronch(ab, phase=ph)
    for dnm in (1, 3, 10):
        ab2 = dict(ab, C1=ab["C1"] + dnm)
        im2 = R.ronch(ab2, phase=ph)
        t1, t2, w = M.match(im1, im2)
        for sg in (1, -1):
            c = M.fit(t1, t2, dnm * 10, w, sign=sg)
            print(f"s {s} d {dnm} sign {sg:+d} n {len(w)}  " + " ".join(f"{n} {t:.0f}/{e:.0f}" for n, t, e in zip(M.NAMES, true, c)))
