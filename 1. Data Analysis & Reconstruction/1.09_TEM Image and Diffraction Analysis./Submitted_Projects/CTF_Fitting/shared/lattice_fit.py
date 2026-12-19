"""2D reciprocal-lattice fit of a diffraction pattern -> (specimen, a).
1. spots (c3_analysis/diff_baseline.spots) -> pixel vectors from the centre
2. best 2D lattice by RANSAC-like search over spot pairs, inliers refined by least squares
3. Gauss-reduce the basis; match (|g2|/|g1|, angle) against zone-axis planes of au/si/sto; a from all indexed spots
"""
import itertools, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "c3_analysis"))
from diff_baseline import spots, NOMINAL

TOL_PX = 1.2


def allowed_hkl(spec, hmax=4):
    out = []
    for h, k, l in itertools.product(range(-hmax, hmax + 1), repeat=3):
        if (h, k, l) == (0, 0, 0):
            continue
        hk = (h % 2, k % 2, l % 2)
        if spec in ("au", "si") and len(set(hk)) != 1:
            continue
        if spec == "si" and hk == (0, 0, 0) and (h + k + l) % 4 != 0:
            continue
        out.append((h, k, l))
    return np.array(out)


ALL_HKL = np.array([h for h in itertools.product(range(-4, 5), repeat=3) if h != (0, 0, 0)])


def is_allowed(spec, hkl):
    h, k, l = hkl
    hk = (h % 2, k % 2, l % 2)
    if spec in ("au", "si") and len(set(hk)) != 1:
        return False
    if spec == "si" and hk == (0, 0, 0) and (h + k + l) % 4 != 0:
        return False
    return True


def gauss_reduce(a, b):
    a, b = np.array(a, float), np.array(b, float)
    for _ in range(50):
        if a @ a > b @ b:
            a, b = b, a
        m = round((a @ b) / (a @ a))
        if m == 0:
            break
        b = b - m * a
    return a, b


def find_lattice(pts, minr=10):
    """pts: (n,2) pixel vectors. Returns basis (2,2) and inlier count (RANSAC over short pairs)."""
    r = np.hypot(pts[:, 0], pts[:, 1])
    order = np.argsort(r)[:25]
    best = None
    for i, j in itertools.combinations(order, 2):
        a, b = pts[i], pts[j]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) < 0.25 * (np.hypot(*a) * np.hypot(*b)):
            continue
        B = np.array([a, b]).T
        mn = np.linalg.solve(B, pts.T).T
        ri = np.round(mn)
        res = np.hypot(*(pts - ri @ np.array([a, b])).T)
        inl = (res < TOL_PX) & (np.abs(ri).sum(1) > 0)
        # penalise huge cells (they explain anything): prefer many inliers, then small area
        sc = inl.sum() - 0.002 * abs(det)
        if best is None or sc > best[0]:
            best = (sc, a, b, inl)
    if best is None:
        return None
    _, a, b, inl = best
    for _ in range(3):  # least-squares refinement of the basis from inliers
        B = np.array([a, b]).T
        mn = np.round(np.linalg.solve(B, pts[inl].T).T)
        sol, *_ = np.linalg.lstsq(mn, pts[inl], rcond=None)
        a, b = sol
        mn_all = np.linalg.solve(np.array([a, b]).T, pts.T).T
        ri = np.round(mn_all)
        inl = (np.hypot(*(pts - ri @ np.array([a, b])).T) < TOL_PX) & (np.abs(ri).sum(1) > 0)
    return a, b, inl


def fit(img, kppx, prior_w=1.0):
    sp = spots(img)
    if len(sp) < 3:
        return None
    pts = sp[:, :2]
    inten = np.maximum(sp[:, 2], 1e-9)
    L = find_lattice(pts)
    if L is None:
        return None
    a_px, b_px, inl = L
    a_px, b_px = gauss_reduce(a_px, b_px)
    g1, g2 = a_px * kppx, b_px * kppx
    n1, n2 = np.hypot(*g1), np.hypot(*g2)
    cosang = abs(g1 @ g2) / (n1 * n2)
    ang = np.degrees(np.arccos(np.clip(cosang, 0, 1)))  # 0..90 after reduction (|cos|)
    # indexed measured spots (in reduced basis) for refinement
    mn = np.round(np.linalg.solve(np.array([a_px, b_px]).T, pts.T).T)
    sel = (np.hypot(*(pts - mn @ np.array([a_px, b_px])).T) < TOL_PX) & (np.abs(mn).sum(1) > 0)
    best = None
    for spec, a0 in NOMINAL.items():
        H = ALL_HKL
        seen = set()
        for A, B in itertools.combinations(H, 2):
            if (A @ A) > (B @ B):
                A, B = B, A
            cross = np.cross(A, B)
            if not cross.any():
                continue
            # reduced-basis candidate: B must be shortest independent -> require |A.B| <= |A|^2/2 (Gauss)
            if abs(A @ B) * 2 > (A @ A) or (A @ A) > (B @ B):
                continue
            # lattice in plane must be primitive in the allowed lattice; skip if a combination is shorter
            key = (tuple(A), tuple(B))
            if key in seen:
                continue
            seen.add(key)
            ca = abs(A @ B) / np.sqrt((A @ A) * (B @ B))
            angc = np.degrees(np.arccos(np.clip(ca, 0, 1)))
            ratio_c = np.sqrt(B @ B) / np.sqrt(A @ A)
            a_est = np.sqrt(A @ A) / n1
            a_est2 = np.sqrt(B @ B) / n2
            e = abs(angc - ang) / 3.0 + abs(np.log(ratio_c / (n2 / n1))) / 0.03 + abs(a_est - a_est2) / (0.01 * a_est)
            if abs(a_est / a0 - 1) > 0.08:
                continue
            e += prior_w * abs(a_est / a0 - 1) / 0.02
            hk_c = mn[sel][:, :1] * A + mn[sel][:, 1:2] * B
            forb = np.array([not is_allowed(spec, tuple(int(round(x)) for x in h)) for h in hk_c])
            if len(forb):
                e += 4.0 * (inten[sel] * forb).sum() / inten[sel].sum()
            if best is None or e < best[0]:
                best = (e, spec, A, B, a_est)
    if best is None:
        return None
    e, spec, A, B, a_est = best
    # refine a using all indexed spots: |g| = |hkl|/a, hkl = m*A + n*B
    hk = mn[sel][:, :1] * A + mn[sel][:, 1:2] * B
    gl = np.hypot(*((mn[sel] @ np.array([a_px, b_px])) * kppx).T)
    ok = np.array([is_allowed(spec, tuple(int(round(x)) for x in h)) for h in hk]) if len(hk) else np.array([])
    hl = np.sqrt((hk ** 2).sum(1))
    w = gl ** 2  # high-g spots carry more precision
    a_ref = float((w * hl / gl).sum() / w.sum()) if len(w) else a_est
    return dict(specimen=spec, a_A=a_ref, a0=a_est, err=float(e), n_spots=len(pts), n_inl=int(sel.sum()),
                zone_forbidden=int((~ok).sum()) if len(ok) else 0, hkl=(tuple(A), tuple(B)))
