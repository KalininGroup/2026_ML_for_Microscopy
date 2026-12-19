"""b2: offline variants of the outline detector + gates on the saved single tiles (seeds 302, 66, 413)."""
import sys, math, pickle, importlib.util, itertools
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
SK = "<repo>/results/factory_runs/1218-031134_find_particles_X10/loop4/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk1", SK)
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
LAB = "<repo>/results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
CUBE = S.CUBE_EQD


def objs(img, pix, close_nm, K=2.5, smooth=0.9, min_area=6):
    c = S._flat(img, pix)
    g = ndi.gaussian_filter(c, smooth)
    sig = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-12
    mask = g < -K * sig
    r = close_nm / pix
    if r <= 1.5:
        st = np.ones((3, 3))
    else:
        rr = int(round(r)); yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]; st = (yy ** 2 + xx ** 2 <= r * r)
    m2 = ndi.binary_closing(mask, structure=st)
    filled = ndi.binary_fill_holes(m2)
    lab = label(filled)
    n = img.shape[0]
    out = []
    for r_ in regionprops(lab):
        if r_.area < min_area:
            continue
        r0, c0, r1, c1 = r_.bbox
        if min(r0, c0, n - r1, n - c1) <= 1:
            continue
        rm = lab[r0:r1, c0:c1] == r_.label
        gv = g[r0:r1, c0:c1][rm]
        o = {"x": r_.centroid[1], "y": r_.centroid[0], "area": float(r_.area), "major": float(r_.axis_major_length),
             "minor": float(r_.axis_minor_length), "sol": float(r_.solidity), "depth": float(-gv.min() / sig),
             "meang": float(-gv.mean() / sig)}
        o["eqd"], o["asp"] = S._size_outline(o, pix)
        out.append(o)
    return out


def score(os_, D, lo, hi, amin, amax, win, gate):
    T, wanted, M, centre, pix, n_px = D["T"], D["wanted"], D["M"], D["centre"], D["pix"], D["n_px"]
    lf, hf, alf, ahf = win
    keep = [o for o in os_ if lf * lo <= o["eqd"] <= hf * hi and alf * amin <= o["asp"] <= ahf * amax and gate(o)]
    # wanted particles fully inside the tile
    Q = np.array([np.linalg.solve(M, T[i, :2]) / pix + centre for i in range(len(T))])
    inside = (Q[:, 0] > 30) & (Q[:, 0] < n_px - 30) & (Q[:, 1] > 30) & (Q[:, 1] < n_px - 30)
    W = int((wanted & inside).sum())
    used = set(); tp = 0
    for o in keep:
        pos = pix * (M @ np.array([o["x"] - centre, o["y"] - centre]))
        for i in np.where(wanted)[0]:
            if i in used:
                continue
            if math.hypot(T[i, 0] - pos[0], T[i, 1] - pos[1]) <= 0.5 * T[i, 2] + 5:
                used.add(i); tp += 1; break
    f1 = 2 * tp / max(len(keep) + W, 1)
    return len(keep), tp, W, round(f1, 3)


if __name__ == "__main__":
    which = [int(a) for a in sys.argv[1:]] or [302, 66, 413]
    for seed in which:
        D = pickle.load(open(LAB + "b1_truth_%d.pkl" % seed, "rb"))
        img = np.load(LAB + "b1_img_%d.npy" % seed).astype(np.float64)
        lo, hi = D["params"]["size_nm"]; amin, amax = D["params"]["aspect"]
        elong = amax >= 2.1
        win0 = (0.95, 1.3, 0.7, 1.3) if elong else (0.9, 1.15, 0.85, 1.15)
        print("=== seed", seed, D["params"], "pix", round(D["pix"], 3), flush=True)
        for close_nm in (1.5, 3.0, 4.4, 6.0, 9.0):
            os_ = objs(img, D["pix"], close_nm)
            print("close %.1f nm: n=%d" % (close_nm, len(os_)), "base", score(os_, D, lo, hi, amin, amax, win0, lambda o: True), flush=True)
            if close_nm in (1.5, 4.4):
                for sol in (0.6, 0.7, 0.75, 0.8):
                    print("    sol>=%.2f" % sol, score(os_, D, lo, hi, amin, amax, win0, lambda o: o["sol"] >= sol),
                          " + win hi 1.1:", score(os_, D, lo, hi, amin, amax, (win0[0], 1.1, win0[2], win0[3]), lambda o: o["sol"] >= sol),
                          " + asp lo 0.9:", score(os_, D, lo, hi, amin, amax, (win0[0], win0[1], 0.9, win0[3]), lambda o: o["sol"] >= sol), flush=True)
