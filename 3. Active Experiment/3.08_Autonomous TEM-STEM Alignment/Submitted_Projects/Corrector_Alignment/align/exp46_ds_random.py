# exp46: exp44 found DS = 40..120 step 20 nm at 30 images scoring 96.2 on held-out twin seeds vs 91.8 for the
# leaderboard's 10 defoci at 60 images. The twin has one fixed film (exp45), so a gain there can be film luck.
# Same settings on ronchsim with a fresh random film per draw: median final E (aligned means E <= 2.6).
# usage: python align/exp46_ds_random.py N
import sys, os; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, submission as SUB
from exp45_bias import Fake

ap, dx = R.geometry(45)
n = int(sys.argv[1])
for ds, budget in ((range(40, 131, 10), 60), (range(40, 131, 20), 30), (range(40, 131, 20), 40), (range(40, 131, 20), 60)):
    SUB.DS = ds; E = []
    for k in range(n):
        rng = np.random.default_rng(400 + k)
        hid = draws.draw(rng); f = Fake(hid, R.film(dx, rng=rng))
        SUB.corrector(f, budget)
        E.append(R.phase_error(M.to_ab(M.to_vec(hid) + M.to_vec(f.k))))
    E = np.array(E)
    print(f"DS {list(ds)} budget {budget}: median E {np.median(E):.2f}, mean {E.mean():.2f}, aligned {int((E <= 2.6).sum())}/{n}", flush=True)
