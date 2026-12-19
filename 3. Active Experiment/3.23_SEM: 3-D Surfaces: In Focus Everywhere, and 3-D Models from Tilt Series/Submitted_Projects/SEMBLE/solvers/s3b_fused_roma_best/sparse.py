"""Sparse stage (Miop / Toeberg style): SIFT features, matches between views whose viewing directions are close,
robust filtering by the known affine epipolar geometry, least-squares triangulation with the scaled-orthographic
cameras. Output: a sparse point cloud (corners, edges, texture) in um, region frame."""
import sys, os, time
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from cams import load_series


def sift_all(imgs, n=6000):
    sift = cv2.SIFT_create(nfeatures=n, contrastThreshold=0.02, edgeThreshold=15)
    out = []
    for im in imgs:
        eq = cv2.createCLAHE(2.0, (8, 8)).apply(im)
        kp, ds = sift.detectAndCompute(eq, None)
        out.append((np.array([k.pt for k in kp], np.float32), ds))
    return out


def triangulate(ci, cj, pi, pj):
    """Least squares X of  K[:2] X = pix - k[:2]  in both views. Returns X (N,3), reprojection error (N,) px."""
    A = np.concatenate([np.broadcast_to(ci.K[:2], (len(pi), 2, 3)), np.broadcast_to(cj.K[:2], (len(pi), 2, 3))], 1)
    b = np.concatenate([pi - ci.k[:2], pj - cj.k[:2]], 1)
    AtA = np.einsum("nki,nkj->nij", A, A)
    Atb = np.einsum("nki,nk->ni", A, b)
    X = np.linalg.solve(AtA + 1e-9 * np.eye(3), Atb[..., None])[..., 0]
    res = np.einsum("nki,ni->nk", A, X) - b
    return X, np.sqrt((res ** 2).sum(1) / 2)


def view_angle(ci, cj):
    a, b = ci.dir / np.linalg.norm(ci.dir), cj.dir / np.linalg.norm(cj.dir)
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def sparse_cloud(cams, imgs, max_angle=35.0, ratio=0.8, reproj_px=1.0, zlim=(-3.0, 30.0), half=None, verbose=True):
    feats = sift_all(imgs)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pts, info = [], []
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            ang = view_angle(cams[i], cams[j])
            if ang > max_angle or ang < 1.0:
                continue
            (pi, di), (pj, dj) = feats[i], feats[j]
            if di is None or dj is None:
                continue
            m = bf.knnMatch(di, dj, k=2)
            good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < ratio * b.distance]
            if len(good) < 8:
                continue
            ia = np.array([g.queryIdx for g in good]); ib = np.array([g.trainIdx for g in good])
            X, e = triangulate(cams[i], cams[j], pi[ia], pj[ib])
            ok = (e < reproj_px) & (X[:, 2] > zlim[0]) & (X[:, 2] < zlim[1])
            if half is not None:
                ok &= (np.abs(X[:, 0]) < half) & (np.abs(X[:, 1]) < half)
            pts.append(X[ok]); info.append((cams[i].name, cams[j].name, round(ang, 1), len(good), int(ok.sum())))
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    if verbose:
        print("%d pairs, %d sparse points" % (len(info), len(P)))
    return P, info


if __name__ == "__main__":
    D = Path(__file__).parent / "data" / "S3-b_seed3"
    meta, cams, imgs = load_series(D)
    t0 = time.time()
    P, info = sparse_cloud(cams, imgs, half=meta["roi_size_um"] / 2 * 1.1)
    print("%.0f s" % (time.time() - t0))
    np.save(D / "sparse_points.npy", P)
