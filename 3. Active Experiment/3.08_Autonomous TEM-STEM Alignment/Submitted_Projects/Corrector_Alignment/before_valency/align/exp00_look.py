import sys; sys.path.insert(0, "align")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import ronchsim as R, draws
rng = np.random.default_rng(0)
ap, dx = R.geometry(45)
ph = R.film(dx, rng=rng)
fig, ax = plt.subplots(2, 4, figsize=(16, 8))
for i, s in enumerate([1, 1, 1, 0.3, 0.1, 0.03, 0.01, 0.0]):
    ab = draws.draw(rng, s)
    im = R.ronch(ab, phase=ph)
    ax.flat[i].imshow(im, cmap="gray"); ax.flat[i].set_title(f"scale {s}: B2 {ab['B2']:.0f} A2 {ab['A2']:.0f} C1 {ab['C1']:.1f}")
fig.tight_layout(); fig.savefig("align/results/exp00_look.png", dpi=70)
