"""1.6 P13: 3D rotation-searched template matching of a high-mag tomogram inside the full medium-mag tomogram.

Data: high = data/et_high/G04_L15_ts_007_11__00Apx.mrc (11 A), medium = data/et_med_full/G04_L15_ts_014_40__00Apx.mrc
(40 A, all 150 planes; streamed from Zenodo 24981332 because data/et_med holds only 33 complete planes).

Method (m-P13L-11):
  1. Both volumes resampled to 80 A, band-passed (DoG sigma 1 and 8 px), high cropped to its central valid box.
  2. Coarse: 3D normalized cross-correlation (FFT) over all positions, in-plane angle 0..357 step 3, with/without mirror.
  3. Fine: 40 A, local crop around the coarse peak, angle +-3 step 0.5.
  4. Confidence: peak NCC as a z-score against the best peaks of all other coarse angles (null of wrong rotations).
Score: the RFI scorer hackathon_alignment.compare.check_correlations_3d (SSIM of CLAHE'd central-third projections),
unchanged, for (a) the baseline 2D match transform, (b) this method, (c) 20 random transforms (chance level).
Usage (from registration/): OMP_NUM_THREADS=4 .venv/bin/python scripts/p13_t16_register.py
"""
import sys, time, numpy as np, mrcfile
from pathlib import Path
from scipy.ndimage import gaussian_filter, zoom, rotate, affine_transform
from skimage.feature import match_template
sys.path.insert(0, str(Path("repo_rfi/src").resolve()))
from hackathon_alignment.compare import check_correlations_3d

t0 = time.time()
H = np.asarray(mrcfile.mmap("data/et_high/G04_L15_ts_007_11__00Apx.mrc", mode="r").data, dtype=np.float32)
Mm = mrcfile.mmap("data/et_med_full/G04_L15_ts_014_40__00Apx.mrc", mode="r").data
assert Mm.shape == (150, 1122, 1122), Mm.shape
M = np.asarray(Mm, dtype=np.float32)
s = 11.0 / 40.0                                   # high voxel -> medium voxel scale


def dog(v, lo, hi):
    return gaussian_filter(v, lo) - gaussian_filter(v, hi)


def prep_high(scale_to, crop_frac=0.78):
    """High volume resampled by scale_to (high voxels per target voxel), DoG, central valid box (z central 40 planes)."""
    v = H[14:54]
    v = gaussian_filter(v, 0.5 / scale_to)
    v = zoom(v, scale_to, order=1)
    v = dog(v, 1, 8)
    n = v.shape[1]; c = int(n * (1 - crop_frac) / 2)
    return v[:, c:n - c, c:n - c]


def tmpl_rot(T, ang, mirror):
    t = T[:, :, ::-1] if mirror else T
    t = rotate(t, ang, axes=(1, 2), reshape=False, order=1, mode="constant")
    r = t.shape[1]; c = int(round(r * 0.15))                  # stay inside the rotated support
    return t[:, c:r - c, c:r - c]


def search(Vol, T, angles, mirrors):
    res = []
    for mirror in mirrors:
        for a in angles:
            t = tmpl_rot(T, a, mirror)
            cc = match_template(Vol, t)
            k = np.unravel_index(np.argmax(cc), cc.shape)
            res.append((float(cc[k]), a, mirror, k, t.shape))
    return res


# ---- coarse at 80 A
M80 = dog(zoom(gaussian_filter(M, 0.7), 0.5, order=1), 1, 8)
T80 = prep_high(11.0 / 80.0)
print("coarse: medium80", M80.shape, "template80", T80.shape, f"t={time.time()-t0:.0f}s", flush=True)
coarse = search(M80, T80, np.arange(0, 360, 3), (False, True))
coarse.sort(key=lambda r: -r[0])
best = coarse[0]
others = np.array([r[0] for r in coarse if abs(((r[1] - best[1] + 180) % 360) - 180) > 9 or r[2] != best[2]])
z = (best[0] - others.mean()) / others.std()
print(f"coarse best NCC={best[0]:.4f} angle={best[1]} mirror={best[2]} pos80={best[3]} | "
      f"wrong-angle peaks mean {others.mean():.4f} sd {others.std():.4f} -> z={z:.2f}", flush=True)
for r in coarse[:5]:
    print("   top:", round(r[0], 4), r[1], r[2], r[3])

# ---- fine at 40 A, local crop
T40 = prep_high(11.0 / 40.0)
M40 = dog(M, 1, 8)
tz, ty, tx = best[4]
cz, cy, cx = [2 * (best[3][i]) + 2 * best[4][i] // 2 for i in range(3)]    # template centre in 40 A voxels
pad = (12, 40, 40)
lo = [max(0, c - (2 * t) // 2 - p) for c, t, p in zip((cz, cy, cx), (tz, ty, tx), pad)]
hi = [min(M40.shape[i], c + (2 * t) // 2 + p) for i, (c, t, p) in enumerate(zip((cz, cy, cx), (tz, ty, tx), pad))]
crop = M40[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
fine = search(crop, T40, best[1] + np.arange(-3, 3.01, 0.5), (best[2],))
fine.sort(key=lambda r: -r[0]); fb = fine[0]
centre_m = np.array([lo[i] + fb[3][i] + (fb[4][i] - 1) / 2 for i in range(3)])
print(f"fine best NCC={fb[0]:.4f} angle={fb[1]} mirror={fb[2]} centre40(z,y,x)={np.round(centre_m, 1)}", flush=True)


def pull_matrix(angle_deg, mirror, centre_med, centre_high):
    """4x4 pull matrix (z,y,x): high voxel q -> medium voxel = centre_med + s*R*(q - centre_high)."""
    th = np.deg2rad(angle_deg)
    R = np.eye(3)
    R[1:, 1:] = [[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]
    Mi = np.eye(3)
    if mirror:
        Mi[2, 2] = -1
    A = s * R @ Mi
    m = np.eye(4); m[:3, :3] = A; m[:3, 3] = centre_med - A @ centre_high
    return m


ch = np.array([(14 + 54 - 1) / 2, (H.shape[1] - 1) / 2, (H.shape[2] - 1) / 2])


def warped_ncc(m):
    w = affine_transform(M, m[:3, :3], offset=m[:3, 3], output_shape=H.shape, order=1)
    a = dog(w[14:54], 4, 30); b = dog(H[14:54], 4, 30)
    a, b = a[:, 80:-80, 80:-80].ravel(), b[:, 80:-80, 80:-80].ravel()
    return float(np.corrcoef(a, b)[0, 1])


# rotation-direction convention check (both signs; the one that reproduces the matched NCC is the right one)
cands = [pull_matrix(sg * fb[1], fb[2], centre_m, ch) for sg in (1, -1)]
nccs = [warped_ncc(m) for m in cands]
m_new = cands[int(np.argmax(nccs))]
print("convention check: warped-volume NCC for angle sign +1/-1:", np.round(nccs, 4))


def official(m, margin=12):
    """Unchanged RFI scorer, fed a crop of the medium volume that covers the warped high box plus a margin
    (identical maths up to spline-prefilter edge effects at the margin; avoids prefiltering 189M voxels)."""
    corners = np.array([[z, y, x, 1] for z in (0, H.shape[0] - 1) for y in (0, H.shape[1] - 1) for x in (0, H.shape[2] - 1)])
    pts = (m @ corners.T)[:3].T
    lo = np.maximum(np.floor(pts.min(0)).astype(int) - margin, 0)
    hi = np.minimum(np.ceil(pts.max(0)).astype(int) + margin, np.array(M.shape))
    if np.any(hi <= lo):
        lo, hi = np.zeros(3, int), np.array([1, 1, 1])
    m2 = m.copy(); m2[:3, 3] -= lo
    return check_correlations_3d(np.ascontiguousarray(M[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]), (H.copy(), m2))


# baseline transform: rfi_match.py 1.6 best NCC = medium z=[0,9) top_left (648,61), 152 px template, rot 0
m_base = pull_matrix(0, False, np.array([4.0, 648 + 75.5, 61 + 75.5]), np.array([33.5, 275.5, 275.5]))
ss_b, df_b = official(m_base); ss_n, df_n = official(m_new)
rng = np.random.default_rng(0); null = []
for _ in range(20):
    c = np.array([rng.uniform(20, 130), rng.uniform(120, 1000), rng.uniform(120, 1000)])
    null.append(official(pull_matrix(rng.uniform(0, 360), bool(rng.integers(2)), c, ch))[0])
null = np.array(null)
print(f"RFI check_correlations_3d SSIM: baseline transform {ss_b:.4f} | P13 {ss_n:.4f} | "
      f"random-transform null mean {null.mean():.4f} sd {null.std():.4f} max {null.max():.4f}")
print(f"RFI difference score (lower better): baseline {df_b:.1f} | P13 {df_n:.1f}")
print(f"warped-volume NCC (DoG 4/30, 11 A grid): baseline {warped_ncc(m_base):.4f} | P13 {max(nccs):.4f}")
np.save("p13_t16_pull_matrix.npy", m_new)
print("pull matrix (z,y,x):\n", np.round(m_new, 4))
print(f"wall {time.time()-t0:.0f}s")
