"""2D mean unit cell of the pillar lattice: a server run against a local render of the same lattice.

    python scripts/cone_cell.py <server run folder> <pitch> <fill> <cone> <out.png>
"""
import sys, json, glob
import numpy as np
from PIL import Image
from plab import PAGE
from semhunt.pagesim.page import PageSim
from semhunt.harness import local_run
from semhunt.solvers import _metalens as ml
from semhunt import physics as ph

N = 129          # samples across the cell
def cell_of(frames, pitch_um):
    """Mean cell on a fixed grid in nm (center in the middle), from (img, pix_um) frames."""
    acc = np.zeros((N, N)); cnt = np.zeros((N, N))
    half = 0.5 * pitch_um * 1000.0
    for img, pix in frames:
        img = img.astype(np.float64)
        P0 = ml.frame_profile(img.astype(np.float32), pix)["pitch_um"] / pix
        P, ou, ov = ml.lattice_period(img, 0.97 * P0, 1.03 * P0, check_double=False)
        c, _ = ml.fold_cell(img, (P, P), (ou, ov), 1.0)
        uc, vc = ml.symmetric_center(c); nc = c.shape[0]
        ou, ov = ou + (uc - (nc - 1) / 2), ov + (vc - (nc - 1) / 2)
        h, w = img.shape; vv, uu = np.mgrid[:h, :w]
        du = ((uu - ou + 0.5 * P) % P - 0.5 * P) * pix * 1000.0; dv = ((vv - ov + 0.5 * P) % P - 0.5 * P) * pix * 1000.0
        iu = np.clip(np.round((du + half) / (2 * half) * (N - 1)).astype(int), 0, N - 1); iv = np.clip(np.round((dv + half) / (2 * half) * (N - 1)).astype(int), 0, N - 1)
        k = (iv * N + iu).ravel()
        acc += np.bincount(k, img.ravel(), N * N).reshape(N, N); cnt += np.bincount(k, minlength=N * N).reshape(N, N)
    return acc / np.maximum(cnt, 1)

def frames_of(d):
    out = []
    for j in sorted(glob.glob(d + "/frames/*.json")):
        c = json.load(open(j))["controls"]
        if abs(c["mag"] - 31005.86) > 1 or c.get("detector") != "inlens" or abs(c["dwell"] - 1e-5) > 1e-7: continue
        out.append((np.asarray(Image.open(j[:-5] + ".png")), 0.127 / c["mag"] / 1024 * 1e6 * ph.field_scale(c["wd"], c["focus"])))
    return out

if __name__ == "__main__":
    d, pitch, fill, cdeg, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    S = cell_of(frames_of(d), pitch)
    root = out + ".local"
    with PageSim(PAGE) as sim:
        cells = []
        for seed in (21, 22):
            local_run(sim, "cone-angle", seed, root=root, dust=0.0, astig=(0.545, 0.545), opts={"test_pitch": pitch, "test_fill": fill, "cone_deg": cdeg})
            cells.append(cell_of(frames_of(sorted(glob.glob(root + "/*cone-angle"))[-1]), pitch))
    L, L2 = cells
    def scaled(a, b):
        A = np.c_[b.ravel(), np.ones(b.size)]; sol, *_ = np.linalg.lstsq(A, a.ravel(), rcond=None); return a - (sol[0] * b + sol[1]), sol
    D, sol = scaled(S, L); D2, _ = scaled(L2, L)
    np.savez(out + ".npz", S=S, L=L, L2=L2)
    print("server - local rms %.0f (gain %.3f) | local - local rms %.0f" % (D.std(), sol[0], D2.std()))
    # odd / even parts of the difference under mirror in x and z
    for name, X in (("server-local", D), ("local-local", D2)):
        ex = 0.5 * (X + X[:, ::-1]); ox = 0.5 * (X - X[:, ::-1]); ez = 0.5 * (X + X[::-1]); oz = 0.5 * (X - X[::-1])
        t = 0.5 * (X + X.T); a = 0.5 * (X - X.T)
        print("  %s: odd in x %.0f, odd in z %.0f, antisymmetric under x<->z swap %.0f, symmetric %.0f" % (name, ox.std(), oz.std(), a.std(), t.std()))
    def im(a, lo, hi): return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    lo, hi = np.percentile(L, [0.5, 99.5]); m = max(abs(D).max(), 1)
    tiles = [im(S, lo, hi), im(L, lo, hi), im(D, -m, m), im(D2, -m, m)]
    sheet = np.concatenate([np.array(Image.fromarray(t).resize((387, 387), Image.NEAREST)) for t in tiles], axis=1)
    Image.fromarray(sheet).save(out)
