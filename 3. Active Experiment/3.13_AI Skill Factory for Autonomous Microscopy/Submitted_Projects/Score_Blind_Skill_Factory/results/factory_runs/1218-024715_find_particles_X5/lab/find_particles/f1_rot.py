import json, sys, math
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1])
d = np.load(LAB + "f1_%d.npy" % seed)
J = json.load(open(LAB + "f1_%d.json" % seed))
last = J["last"]; px = J["px"]
cx, cy = last["centre_nm"]
parts = last["objects"]["particles"]
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts])
n = d.shape[0]; f = 8
small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
bg = ndi.zoom(ndi.median_filter(small, size=9, mode="nearest"), f, order=1)
rel = d / bg - 1.0
hp = rel - ndi.gaussian_filter(rel, 4.0)
rms = np.sqrt(ndi.gaussian_filter(hp ** 2, 2.0))
med = np.median(rms); sg = 1.4826 * np.median(np.abs(rms - med))
mask = rms > med + 8 * sg
mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
lab, nl = ndi.label(mask)
cen_det = np.array(ndi.center_of_mass(mask, lab, range(1, nl + 1)))[:, ::-1]   # (col,row)
area = ndi.sum(mask, lab, range(1, nl + 1))
cen_det = cen_det[area > 12]
print("detections", len(cen_det), "truth objects", len(P))
c0 = (n - 1) / 2.0
best = []
for mir in (1, -1):
    for th in np.arange(0, 360, 0.5):
        t = math.radians(th)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        dxy = (P - np.array([cx, cy])) / px
        dxy = dxy * np.array([1, mir])
        cr = dxy @ R.T + c0
        tree = cKDTree(cr)
        dd, _ = tree.query(cen_det)
        best.append(((dd < 5).sum(), mir, th))
best.sort(reverse=True)
print(best[:8])
print("median of scores", np.median([b[0] for b in best]))
