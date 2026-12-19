import importlib.util, json, math, sys
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = np.load(LAB + "exp5_seed83.npz")
last = json.load(open(LAB + "exp5_last_seed83.json"))
px = 2.09005593
parts = last["objects"]["particles"]
cen = np.array(last["centre_nm"])
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts]) - cen
eq = np.array([p["equivalent_diameter_nm"] for p in parts])
shp = np.array([p["shape"] for p in parts])
asp = np.array([p["size_nm"]["L"] / p["size_nm"]["d"] if "L" in p["size_nm"] else 1.0 for p in parts])
n = 1024
ang = math.radians(5.0)
R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
SW = np.array([[0, 1], [1, 0]], dtype=float)
M = SW @ R
Q0 = (M @ P.T).T / px + 0.5 * (n - 1)      # (col,row)


def detect2(img, px_nm, lo_nm, k_rim=3.0):
    c = mod._flat(img)
    cs = ndi.gaussian_filter(c, 1.0)
    dd = cs - ndi.gaussian_filter(c, 3.0)
    sig = 1.4826 * float(np.median(np.abs(dd - np.median(dd))))
    rim = np.abs(dd) > k_rim * sig
    rim = morphology.binary_closing(rim, morphology.disk(1))
    filled = ndi.binary_fill_holes(rim)
    filled = morphology.binary_opening(filled, morphology.disk(1))
    lab, nl = ndi.label(filled)
    area_lo = math.pi * (0.5 * lo_nm / px_nm) ** 2
    min_area = max(6.0, 0.2 * area_lo)
    # markers: eroded blobs
    markers = np.zeros(lab.shape, dtype=int)
    nxt = 1
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        msk = lab[sl] == i
        if msk.sum() < min_area:
            continue
        er = ndi.binary_erosion(msk, iterations=2)
        if er.sum() < 2:
            dist = ndi.distance_transform_edt(msk)
            er = dist >= 0.8 * dist.max()
        markers[sl][er & (markers[sl] == 0)] = nxt
        nxt += 1
    bgm = ~ndi.binary_dilation(lab > 0, iterations=4)
    markers[bgm] = nxt
    grad = ndi.gaussian_gradient_magnitude(c, 1.0)
    ws = segmentation.watershed(grad, markers)
    ws[ws == nxt] = 0
    return ws, sig, c


def evaluate(ws, lo, hi, aspect_rng, q, label):
    props = measure.regionprops(ws)
    dets = []
    for rp in props:
        a = rp.area
        dets.append((rp.centroid[1], rp.centroid[0], 2 * math.sqrt(a / math.pi) * px, rp.axis_major_length / max(rp.axis_minor_length, 1), rp.axis_major_length * px, rp.axis_minor_length * px))
    dets = np.array(dets)
    print(label, "n detections", len(dets))
    inside = (q[:, 0] > 20) & (q[:, 0] < n - 20) & (q[:, 1] > 20) & (q[:, 1] < n - 20)
    want = inside & (eq >= lo) & (eq <= hi) & (asp >= aspect_rng[0]) & (asp <= aspect_rng[1])
    # match every detection to the nearest true particle
    res = {}
    matched_true = set()
    for k, (cx, cy, da, a, maj, mnr) in enumerate(dets):
        if not (20 < cx < n - 20 and 20 < cy < n - 20):
            continue
        dist = np.hypot(q[:, 0] - cx, q[:, 1] - cy) * px
        j = int(np.argmin(dist))
        if dist[j] <= 0.5 * eq[j] + 5:
            res.setdefault(shp[j], []).append((da / eq[j], a, asp[j]))
    for s, v in res.items():
        v = np.array(v)
        print("  ", s, "matched", len(v), "D_area/eq median %.2f (p10 %.2f p90 %.2f)" % (np.median(v[:, 0]), np.percentile(v[:, 0], 10), np.percentile(v[:, 0], 90)), "aspect_meas median %.2f" % np.median(v[:, 1]))
    return dets, want


for name in ("t04", "t16"):
    ws, sig, c = detect2(d[name], px, 10.0)
    print(name, "noise sigma(D)", sig)
    dets, want = evaluate(ws, 10, 30, (1.0, 1.6), Q0, name)
    # simple F1 with the skill's selection rules
    sel = [(x, y) for x, y, da, a, maj, mnr in dets if 10 <= da <= 30 and a <= 1.9 and 20 < x < n - 20 and 20 < y < n - 20]
    tp = 0
    used = set()
    for x, y in sel:
        for j in np.where(want)[0]:
            if j not in used and math.hypot(Q0[j, 0] - x, Q0[j, 1] - y) * px <= 0.5 * eq[j] + 5:
                used.add(j); tp += 1; break
    prec = tp / max(len(sel), 1); rec = tp / max(want.sum(), 1)
    print(name, "round 10-30: wanted", int(want.sum()), "selected", len(sel), "tp", tp, "prec %.2f rec %.2f f1 %.2f" % (prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
    # rods 10-30
    dets, want = evaluate(ws, 10, 30, (3.0, 50.0), Q0, name + " rods")
    sel = []
    for x, y, da, a, maj, mnr in dets:
        if not (20 < x < n - 20 and 20 < y < n - 20) or a < 2.5:
            continue
        L = maj / 1.1547; w = da * da * math.pi / 4 / L
        e = (1.5 * w * w * L) ** (1 / 3)
        if 10 <= e <= 30:
            sel.append((x, y))
    tp = 0; used = set()
    for x, y in sel:
        for j in np.where(want)[0]:
            if j not in used and math.hypot(Q0[j, 0] - x, Q0[j, 1] - y) * px <= 0.5 * eq[j] + 5:
                used.add(j); tp += 1; break
    prec = tp / max(len(sel), 1); rec = tp / max(want.sum(), 1)
    print(name, "rods: wanted", int(want.sum()), "selected", len(sel), "tp", tp, "prec %.2f rec %.2f f1 %.2f" % (prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
ws, sig, c = detect2(d["t16"], px, 10.0)
fig, ax = plt.subplots(1, 1, figsize=(12, 12))
ax.imshow(c, cmap="gray", vmin=-0.06, vmax=0.06)
ax.contour(ws > 0, [0.5], colors="r", linewidths=0.5)
bnd = segmentation.find_boundaries(ws)
fig.savefig(LAB + "off6.png", dpi=70)
