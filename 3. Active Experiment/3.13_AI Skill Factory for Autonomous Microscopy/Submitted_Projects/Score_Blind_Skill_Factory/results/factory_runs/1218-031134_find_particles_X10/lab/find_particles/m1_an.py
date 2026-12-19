"""Offline: outline detector of loop3/try2 on the recorded tiles of seed 238 (rods 10-30) with ground-truth labels.
Saves per-detection rows (small pickle) so later analyses are fast."""
import importlib.util, math, pickle, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop3/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "l3_seed%d.pkl" % seed, "rb"))
out, rec, tr = d["out"], d["rec"], d["particles"]
pix = out["pixel_nm"]
I2S = np.array(out["image_to_stage"])
x0n, y0n = d["truth"]["centre_nm"]
offs = out["tile_offsets_px"]
rows = []
tiles_small = []
for ti, r in enumerate(rec):
    img = r["data"].astype(float)
    n0 = img.shape[0]
    cen = (n0 - 1) / 2.0
    c = mod._flat(img, pix)
    g = ndi.gaussian_filter(c, 0.9)
    sig = 1.4826 * np.median(np.abs(g - np.median(g)))
    mask = g < -2.5 * sig
    mc = ndi.binary_closing(mask, structure=np.ones((3, 3)))
    filled = ndi.binary_fill_holes(mc)
    lab = label(filled)
    for rp in regionprops(lab, intensity_image=g / sig):
        if rp.area < 6:
            continue
        r0, c0, r1, c1 = rp.bbox
        edge = min(r0, c0, n0 - r1, n0 - c1)
        if edge <= 1:
            continue
        cy, cx = rp.centroid
        q = np.array([cx - cen, cy - cen]) + np.array(offs[ti])
        pos = pix * (I2S @ q)
        o = dict(tile=ti, pos=pos, area=float(rp.area), major=float(rp.axis_major_length), minor=float(rp.axis_minor_length),
                 edge=float(edge), solidity=float(rp.solidity), meanI=float(rp.mean_intensity), minI=float(rp.min_intensity),
                 ext=float(rp.extent), filled=True, depth=1e3)
        m_in = (mc[r0:r1, c0:c1] & (lab[r0:r1, c0:c1] == rp.label)).sum()
        o["fill_ratio"] = float(m_in) / float(rp.area)
        rows.append(o)
    print("tile", ti, "n", lab.max(), "sig", round(float(sig), 5), flush=True)
pickle.dump(dict(rows=rows, pix=pix), open(LAB + "m1_rows_%d.pkl" % seed, "wb"))
print("saved", len(rows))
