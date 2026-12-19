# beam-dose-limited EELS mapping: measure spectra at a few pixels picked by a GP,
# predict the map everywhere else, compare with the full spectrum image
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from mickit.scope import STEM
from mickit import bo
from sklearn.decomposition import PCA

stem = STEM()
cube = stem.full_cube()  # only used for scoring and to fit the scalarizer basis
ny, nx = stem.image.shape[:2]
print("cube", cube.shape, "image", stem.image.shape)

# scalarizer: first PCA score of the spectrum. in a real problem this would be a physical
# quantity (edge intensity, peak position) picked from the task
pca = PCA(3).fit(cube.reshape(-1, cube.shape[-1]))
truth = pca.transform(cube.reshape(-1, cube.shape[-1]))[:, 0].reshape(cube.shape[:2])

pix = np.array([(i, j) for i in range(cube.shape[0]) for j in range(cube.shape[1])])

# structure features: PCA of the 7x7 HAADF patch around each pixel (the image is free,
# the spectra cost dose). this is the cheap version of deep kernel learning
w = 3
im = (stem.image - stem.image.mean()) / stem.image.std()
pad = np.pad(im, w, mode="reflect")
patches = np.array([pad[i:i + 2 * w + 1, j:j + 2 * w + 1].ravel() for i, j in pix])
feat = PCA(4).fit_transform(patches)
feat = feat / feat.std(0)
C = np.c_[feat, pix / pix.max(0)]  # structure + position


def measure(c):
    i, j = np.rint(c[-2:] * pix.max(0)).astype(int)
    s = stem.spectrum(i, j)
    return pca.transform(s.reshape(1, -1))[0, 0]


budget = int(0.05 * len(pix))
X, y, gp = bo.run(measure, C, n_init=10, n_iter=budget - 10, kind="std", verbose=False)
pred = gp.predict(bo.scale(C, gp.lo, gp.hi)).reshape(truth.shape)
X = np.rint(X[:, -2:] * pix.max(0))

err = np.sqrt(np.mean((pred - truth) ** 2)) / truth.std()
# compare against the same number of random points
rng = np.random.default_rng(1)
ri = rng.choice(len(pix), budget, replace=False)
print(f"{budget} of {len(pix)} pixels measured, normalized RMSE of the PC1 map:")
print(f"  image features, uncertainty sampling: {err:.3f}")
for name, F in [("image features, random", C), ("position only, random", pix / pix.max(0))]:
    g = bo.make_gp(F.shape[1]).fit(F[ri], truth.ravel()[ri])
    e = np.sqrt(np.mean((g.predict(F).reshape(truth.shape) - truth) ** 2)) / truth.std()
    print(f"  {name + ':':37s} {e:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
ax[0].imshow(stem.image, cmap="gray")
ax[0].set_title("HAADF")
ax[1].imshow(truth)
ax[1].set_title("PC1, full map")
ax[2].imshow(pred)
ax[2].plot(X[:, 1], X[:, 0], "r.", ms=3)
ax[2].set_title(f"GP from {budget} spectra")
plt.tight_layout()
os.makedirs("runs", exist_ok=True)
plt.savefig("runs/stem_active.png", dpi=100)
