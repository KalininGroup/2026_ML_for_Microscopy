import importlib.util
import numpy as np
from skimage import feature, registration
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = np.load(LAB + "exp4_seed83.npz")
r0, r1x, r1y = d["r0"], d["r1x"], d["r1y"]
for name, im in [("r0", r0), ("r1x", r1x)]:
    c = mod._flat(im)
    print(name, "flat contrast sd", c.std(), "robust", 1.4826 * np.median(np.abs(c - np.median(c))), "min", c.min(), "max", c.max())
a, b = mod._reg_image(r0), mod._reg_image(r1x)
print("pcc", mod._pcc(a, b))
# template matching of centre crop
crop = a[128:384, 128:384]
cc = feature.match_template(b, crop)
r, c = np.unravel_index(cc.argmax(), cc.shape)
print("template: peak", cc.max(), "at", (r, c), "-> crop was at (128,128) so shift (col,row) =", (c - 128, r - 128))
cc = feature.match_template(a, b[128:384, 128:384])
r, c = np.unravel_index(cc.argmax(), cc.shape)
print("template rev: peak", cc.max(), "at", (r, c), "shift a->b (col,row) =", (128 - c, 128 - r))
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(mod._flat(r0), cmap="gray", vmin=-0.1, vmax=0.1)
ax[1].imshow(mod._flat(r1x), cmap="gray", vmin=-0.1, vmax=0.1)
ax[2].imshow(mod._flat(d["r1y"]), cmap="gray", vmin=-0.1, vmax=0.1)
fig.savefig(LAB + "off3.png", dpi=60)
# on the 1024 pair
b0, b1 = mod._reg_image(d["b0"]), mod._reg_image(d["b1x"])
print("pcc 1024", mod._pcc(b0, b1))
