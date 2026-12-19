import importlib.util, sys
import numpy as np
from scipy import ndimage as ndi
from skimage import io as skio, measure
import warnings
warnings.filterwarnings("ignore")
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SKILL = "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = np.load(LAB + "tile_s51_1024_c.npy")
px = 2.936
n = d.shape[0]
sm = ndi.gaussian_filter(d, 2.0)
ref = float(np.percentile(sm, 90))
valid = sm > 0.5 * ref
print("valid frac", valid.mean(), "ref", ref)
valid = ndi.binary_erosion(valid, iterations=2, border_value=1)
print("valid frac after erosion", valid.mean())
w = valid.astype(float)
s_bg = max(8.0, 200.0 / px)
s_sm = max(0.7, 3.0 / px)
bg = ndi.gaussian_filter(d * w, s_bg) / np.maximum(ndi.gaussian_filter(w, s_bg), 1e-6)
r = ndi.gaussian_filter((d / np.maximum(bg, 1e-9) - 1.0) * w, s_sm)
sig = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid])))
print("s_bg", s_bg, "s_sm", s_sm, "sig", sig, "min r", r.min(), "p0.5", np.percentile(r, 0.5))
dark = (r < -3.2 * sig) & valid
print("dark px", dark.sum())
lab = measure.label(dark)
print("components", lab.max())
areas = np.array([p.area for p in measure.regionprops(lab)])
print("area pct", np.percentile(areas, [10, 50, 90, 100]))
mod_out = mod._detect(d, px, 20.0, 60.0, (1.0, 1.6), {})
print("detect round 20-60:", len(mod_out))
mod_out = mod._detect(d, px, 5.0, 200.0, (1.0, 1.6), {})
print("detect round 5-200:", len(mod_out))
mod_out2 = mod._detect(d, px, 5.0, 200.0, (3.0, 50), {})
print("detect rods 5-200:", len(mod_out2))
img = np.clip((r + 6 * sig) / (12 * sig), 0, 1)
rgb = np.stack([img] * 3, -1)
rgb[dark] = rgb[dark] * 0.4 + np.array([0.6, 0, 0])
skio.imsave(LAB + "off2_dark_s51.png", (rgb[:512, :512].repeat(2, 0).repeat(2, 1) * 255).astype(np.uint8), check_contrast=False)
