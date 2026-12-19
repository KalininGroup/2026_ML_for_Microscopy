# torch sim vs numpy sim: correlation and max relative error on twin seeds 1, 2 (512 grid, twin film) and on
# the 2048 grid (random films, defoci 0 / 300 / -400 nm), plus per-image timings and batched defoci.
import sys, time; sys.path.insert(0, "align")
import numpy as np, torch, ronchsim as R, ronchsim_torch as RT, draws, measure as M

def cmp(a, b):
    return np.corrcoef(a.ravel(), b.ravel())[0, 1], np.abs(a - b).max() / np.abs(a).max()

def timed(f, n):
    f(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n

for seed in (1, 2):
    # twin-like aberrations from the project's draw generator, on the twin's own film (seed 99)
    ab = M.to_ab(M.to_vec(draws.draw(np.random.default_rng(seed))))
    ph = R.film(R.geometry(45)[1])
    r, e = cmp(R.ronch(ab, phase=ph), RT.ronch(ab, phase=ph))
    print(f"N=512  seed {seed}: corr {r:.8f}  max rel err {e:.1e}")
tn = timed(lambda: R.ronch(ab, phase=ph), 5); tt = timed(lambda: RT.ronch(ab, phase=ph), 50)
print(f"N=512  per image: numpy {tn*1e3:.1f} ms, torch {tt*1e3:.2f} ms, x{tn/tt:.0f}")

R.N = RT.N = 2048
dx = R.geometry(45)[1]
for k in (0, 1):
    rng = np.random.default_rng(2000 + k)
    ab = M.to_ab(M.to_vec(draws.draw(rng))); ph = R.film(dx, rng=rng)
    for d in (0, 300, -400):
        a = dict(ab, C1=ab["C1"] + d)
        r, e = cmp(R.ronch(a, phase=ph), RT.ronch(a, phase=ph))
        print(f"N=2048 draw {k} C1+{d:4d}: corr {r:.8f}  max rel err {e:.1e}")
abs_ = [dict(ab, C1=ab["C1"] + d) for d in range(40, 131, 10)]
tn = timed(lambda: R.ronch(ab, phase=ph), 2); tt = timed(lambda: RT.ronch(ab, phase=ph), 20)
tb = timed(lambda: RT.ronch_batch(abs_, phase=ph), 10) / len(abs_)
bn = np.stack([R.ronch(a, phase=ph) for a in abs_]); bt = RT.ronch_batch(abs_, phase=ph)
print(f"N=2048 batch of {len(abs_)} defoci: min corr {min(cmp(x, y)[0] for x, y in zip(bn, bt)):.8f}")
print(f"N=2048 per image: numpy {tn*1e3:.0f} ms, torch {tt*1e3:.1f} ms (x{tn/tt:.0f}), torch batched {tb*1e3:.1f} ms (x{tn/tb:.0f})")
