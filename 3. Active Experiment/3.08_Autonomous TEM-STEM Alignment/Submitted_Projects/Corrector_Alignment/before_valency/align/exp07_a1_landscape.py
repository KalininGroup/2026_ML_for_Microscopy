# draw 8 after the loop: flatness metric vs true A1 error over a grid of A1 knob changes, at several disc radii
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, polish as P
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap, dx = R.geometry(45)
rng = np.random.default_rng(2008)
hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
img = lambda kn, dc=0: R.ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
knob = np.zeros(10)
for rnd in range(4):
    t1, t2, w = M.match(img(knob, 60), img(knob, 65), half=24, up=50)
    c, u = M.fit_robust(t1, t2, 50, w); c[0] -= 600
    knob = knob - c
true_a1 = (hid + knob)[1:3]
print("A1 residual (A)", true_a1)
g = np.linspace(-40, 40, 17)
fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
for j, r in enumerate((10, 15, 20, 30)):
    Z = np.zeros((len(g), len(g))); Ez = np.zeros_like(Z)
    for a, x in enumerate(g):
        for b, y in enumerate(g):
            k = knob.copy(); k[1] += x; k[2] += y
            im = img(k)
            Z[b, a] = P.metric(im, r)
            Ez[b, a] = R.phase_error(M.to_ab(hid + k))
    bi = np.unravel_index(Z.argmin(), Z.shape); be = np.unravel_index(Ez.argmin(), Ez.shape)
    print(f"r {r}: metric min at A1 change ({g[bi[1]]:.0f}, {g[bi[0]]:.0f}) A, E there {Ez[bi]:.1f}; best E {Ez[be]:.1f} at ({g[be[1]]:.0f}, {g[be[0]]:.0f})")
    ax[j].contourf(g, g, np.log(Z), 20); ax[j].plot(-true_a1[0], -true_a1[1], "r+", ms=14); ax[j].plot(g[bi[1]], g[bi[0]], "wx", ms=10)
    ax[j].set_title(f"disc {r} mrad, + = true A1 zero, x = metric min"); ax[j].set_xlabel("A1x change (A)")
fig.tight_layout(); fig.savefig("align/results/exp07_a1_landscape.png", dpi=70)
