# does the twin Ronchigram repeat at large defocus? the probe box is 99 A, so past ~110 nm the probe wraps
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, measure as M
ap, dx = R.geometry(45)
print("box", R.N * dx, "A")
rng = np.random.default_rng(3)
ph = R.film(dx, rng=rng)
zero = M.to_ab(np.zeros(10))
PX = 2 * 45 * 1.08e-3 / 256
for Dn in (60, 100, 150, 300):
    im = R.ronch(dict(zero, C1=Dn), phase=ph).astype(float)
    a = im[96:160, 30:94] - im[96:160, 30:94].mean()
    # correlation of the center block with copies shifted along x
    pred = R.N * dx / (Dn * 10) / PX
    sh = []
    for s in range(20, 133):
        b = im[96:160, 30 + s:94 + s] - im[96:160, 30 + s:94 + s].mean() if 94 + s <= 226 else None
        if b is None: break
        sh.append((s, (a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum())))
    s, c = max(sh, key=lambda t: t[1])
    print(f"D {Dn} nm: predicted repeat {pred:6.1f} px, best shift {s} px, correlation {c:.2f}")
