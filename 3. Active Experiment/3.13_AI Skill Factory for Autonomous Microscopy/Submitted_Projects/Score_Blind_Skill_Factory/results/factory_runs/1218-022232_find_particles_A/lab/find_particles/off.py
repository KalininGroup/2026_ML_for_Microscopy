import numpy as np, math, sys
from scipy import ndimage as ndi
from skimage import measure
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
Ks = {403: [[-0.03, -0.249], [-0.277, 0.017]], 79: [[-0.025, -0.31], [-0.229, 0.057]]}

def detect(d, px, sig, k, bgs=30, amin=5):
    g = ndi.gaussian_filter(d, sig); bg = ndi.gaussian_filter(d, bgs)
    r = g - bg
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    mask = r < -k * mad
    mask = ndi.binary_fill_holes(ndi.binary_opening(mask))
    lab = measure.label(mask)
    out = []
    for rp in measure.regionprops(lab):
        if rp.area < amin: continue
        cy, cx = rp.centroid
        out.append((cx, cy, 2 * math.sqrt(rp.area / math.pi) * px, rp.axis_major_length / max(rp.axis_minor_length, 1e-6)))
    return out

for seed in (403, 79):
    z = np.load(D + f"tile_{seed}.npz"); d = z["d"]; px = float(z["px"]); P = z["P"]
    size = z["size"]; asp = z["aspect"]
    K = np.array(Ks[seed]); U, S, Vt = np.linalg.svd(K); O = U @ Vt
    sel = (P[:, 2] >= size[0]) & (P[:, 2] <= size[1]) & (P[:, 3] >= asp[0]) & (P[:, 3] <= asp[1])
    T = P[sel]
    q = (-(O @ T[:, :2].T) / px).T + 512
    inb = (q[:, 0] > 10) & (q[:, 0] < 1014) & (q[:, 1] > 10) & (q[:, 1] < 1014)
    T = T[inb]; q = q[inb]
    print("seed", seed, "wanted in tile", len(T), size, asp)
    for sig in (1.0, 1.5, 2.0, 3.0):
        for k in (3.0, 4.0, 5.0):
            out = detect(d, px, sig, k)
            allp = np.array([[o[0], o[1]] for o in out])
            keep = [o for o in out if size[0] <= o[2] <= size[1] and asp[0] <= o[3] <= asp[1]]
            kp = np.array([[o[0], o[1]] for o in keep]) if keep else np.zeros((0, 2))
            tp = 0; used = set()
            for i, o in enumerate(keep):
                dist = np.hypot(q[:, 0] - o[0], q[:, 1] - o[1]) * px
                for j in np.argsort(dist):
                    if dist[j] <= 0.5 * T[j, 2] + 5 and j not in used:
                        used.add(j); tp += 1; break
            print(f" sig {sig} k {k}: blobs {len(out)} kept {len(keep)} tp {tp} recall {tp/max(len(T),1):.2f} prec {tp/max(len(keep),1):.2f}")
