"""Find objects in the fast images. The same steps run on every field; which finder is used follows from the images, never from the name.

1. sample area   one compact body that does not touch the border, against surroundings at least three times brighter or darker
2. composition   element maps that carry structure -> composition classes -> large regions
3. spacing test  do neighbours sit at a regular distance (radial autocorrelation)? yes: packed grains, network; no: blobs, classical
4. big bodies, long straight lines (scratches), small blobs, element hot spots
"""

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation, filters
from sklearn.cluster import KMeans, AgglomerativeClustering
import blobs

G = ndi.gaussian_filter
WORK = 1000


def mad(a):
    return 1.4826 * float(np.median(np.abs(a - np.median(a)))) + 1e-12


def stretch(a, m=None, lo=0.5, hi=99.5):
    l, h = np.percentile(a if m is None else a[m], [lo, hi])
    return np.clip((a - l) / (h - l + 1e-12), 0, 1)


# ---------- 1. sample area
def sample_area(I):
    """Brightness plus local roughness: a rough mount stays apart from a polished sample also where it lies in the shadow."""
    m1 = G(I, 4)
    rough = np.sqrt(np.maximum(G(I * I, 4) - m1 * m1, 0))
    s = np.log(np.maximum(m1 + 2 * rough, 1e-6))
    t = filters.threshold_otsu(s)
    for body in (s < t, s >= t):
        a, b = np.median(I[body]), np.median(I[~body])
        if max(a, b) < 2 * max(min(a, b), 1e-9):
            continue
        L, n = ndi.label(body)
        if not n:
            continue
        k = 1 + np.argmax(np.bincount(L.ravel())[1:])
        m = morphology.opening(np.pad(ndi.binary_fill_holes(L == k), 20), morphology.disk(15, decomposition="sequence"))[
            20:-20, 20:-20
        ]
        r = measure.regionprops(m.astype(int))[0]
        edge = np.r_[m[0], m[-1], m[:, 0], m[:, -1]].mean()
        if m.mean() > 0.2 and r.solidity > 0.95 and edge < 0.02:
            return ndi.binary_erosion(m, iterations=6), True
    return np.ones(I.shape, bool), False


# ---------- 2. composition
def native(a):
    """How many image pixels one EDS pixel covers: an enlarged map has no detail finer than its own pixels."""
    b = np.abs(np.fft.fft2((a - a.mean()) * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])))) ** 2
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij"))
    b[f < 0.015] = 0
    tot = b.sum()
    k = 1
    while k < 16 and b[f > 0.9 / (2 * k)].sum() < 0.1 * tot:
        k *= 2
    return k


def structured(a, mask, k):
    """Correlation between EDS pixels three steps apart inside the sample, after a smooth trend (fourth order) is removed. Counting noise gives 0."""
    a, m = a[k // 2 :: k, k // 2 :: k].astype(float), mask[k // 2 :: k, k // 2 :: k]
    y, x = np.mgrid[: a.shape[0], : a.shape[1]] / a.shape[0] - 0.5
    A = np.stack([x**i * y**j for i in range(5) for j in range(5 - i)], -1)
    a = np.where(m, a - A @ np.linalg.lstsq(A[m], a[m], rcond=None)[0], 0)
    v = (a[m] ** 2).mean()
    c = lambda p, q, mp, mq: (p * q)[mp & mq].mean()
    return float((c(a[3:], a[:-3], m[3:], m[:-3]) + c(a[:, 3:], a[:, :-3], m[:, 3:], m[:, :-3])) / 2 / v) if v > 0 else 0.0


def composition(eds, mask, limit=0.05, near=0.45, thin=2.5):
    """Classes of composition: many small clusters, those closer than `near` (in units of the range of each map) joined; then thin
    seams whose composition lies between two other classes (blur of the border) are given to the nearer of the two."""
    if not eds:
        return None
    k = min(native(a) for a in eds.values())
    score = {e: structured(a, mask, k) for e, a in eds.items()}
    tot = sum(float(a[mask].mean()) for a in eds.values())
    share = {e: float(a[mask].mean()) / tot for e, a in eds.items()}
    use = [
        e for e in eds if score[e] > limit and share[e] > 0.05
    ]  # an element that is rare in the sample makes spots, not regions
    if not use:
        return dict(use=[], score=score, step=k, share=share)
    s = max(2.0, 1.0 * k)
    M = {e: G(eds[e], s) for e in use}
    X = np.stack([(M[e] - np.percentile(M[e][mask], 2)) / (np.ptp(np.percentile(M[e][mask], [2, 98])) + 1e-12) for e in use], -1)
    Y = X[mask]
    I = np.random.default_rng(0).choice(len(Y), min(20000, len(Y)), replace=False)
    km = KMeans(12, n_init=4, random_state=0).fit(Y[I])
    g = AgglomerativeClustering(None, distance_threshold=near * np.sqrt(len(use) / 2), linkage="complete").fit_predict(
        km.cluster_centers_
    )
    L = np.zeros(mask.shape, int)
    L[mask] = 1 + g[km.predict(Y)]
    while True:
        ids = [i for i in np.unique(L) if i]
        C = {i: X[L == i].mean(0) for i in ids}
        n = {i: (L == i).sum() for i in ids}
        done = True
        for i in sorted(ids, key=n.get):
            if len(ids) < 3:
                break
            thick = ndi.distance_transform_edt(L == i)
            thick = np.percentile(thick[L == i], 90)
            best = 9.0
            for a in ids:
                for b in ids:
                    if a < b and i not in (a, b) and min(n[a], n[b]) > 0.003 * mask.sum():
                        t = np.clip(((C[i] - C[a]) @ (C[b] - C[a])) / ((C[b] - C[a]) ** 2).sum(), 0, 1)
                        best = min(best, float(np.linalg.norm(C[i] - C[a] - t * (C[b] - C[a]))))
            if thick < thin * s and best < 0.3 * np.sqrt(len(use) / 2) or n[i] < 0.0005 * mask.sum():
                o = [j for j in ids if j != i]
                q = L == i
                L[q] = np.array(o)[((X[q][:, None] - np.array([C[j] for j in o])[None]) ** 2).sum(-1).argmin(1)]
                done = False
                break
        if done:
            break
    return dict(
        use=use,
        score=score,
        step=k,
        share=share,
        maps=M,
        X=X,
        classes=L,
        centres={int(i): {e: float(M[e][L == i].mean()) for e in use} for i in np.unique(L) if i},
        rel={int(i): dict(zip(use, X[L == i].mean(0).round(2).tolist())) for i in np.unique(L) if i},
    )


# ---------- 3. spacing
def spacing_one(a, m, reach):
    """Radial autocorrelation in one window. Packed grains: it falls below zero (the gap) and rises again soon (the next neighbour)."""
    l, h = np.percentile(a[m], [1, 99])
    a = np.clip(a, l, h)
    m = m.astype(float)
    a = (a - a[m > 0].mean()) * m
    n = 2 ** int(np.ceil(np.log2(max(a.shape) + reach)))
    f = lambda x: np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(x, s=(n, n))) ** 2, s=(n, n)))[
        n // 2 - reach : n // 2 + reach + 1, n // 2 - reach : n // 2 + reach + 1
    ]
    c = f(a) / np.maximum(f(m), 1)
    y, x = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    r = np.hypot(y, x).round().astype(int).ravel()
    v = np.bincount(r, c.ravel()) / np.bincount(r)
    v = ndi.gaussian_filter1d(v[:reach] / v[0], 1.5)
    lo = next((i for i in range(3, reach - 1) if v[i] < 0 and v[i] <= v[i + 1] and v[i] < v[i - 1]), None)
    hi = (
        None
        if lo is None
        else next((i for i in range(lo + 1, reach - 1) if v[i] > v[i - 1] and v[i] >= v[i + 1] and v[i] > 0), None)
    )
    return (
        dict(
            gap=float(v[lo]),
            rise=float(v[hi] - v[lo]),
            lo=lo,
            hi=hi,
            tails=float((a[m > 0] ** 4).mean() / (a[m > 0] ** 2).mean() ** 2),
        )
        if hi
        else None
    )


def spacing(I, mask, win=300, reach=130, trend=20):
    """The test in windows of 30 % of the field, half overlapping. A window is packed when the gap is below -0.03, the rise above 0.05, the next
    neighbour nearer than 2.2 times the gap, and the brightness has no long tails (kurtosis below 4: no empty ground with a few objects on it).
    """
    m = ndi.binary_erosion(mask, iterations=8, border_value=1)
    w = G(m.astype(float), trend) + 1e-6
    a = G(I, 1.5)
    a = np.where(m, a - G(np.where(m, a, 0), trend) / w, 0)
    W = []
    area = np.zeros(I.shape, bool)
    seen = 0
    for y in range(0, I.shape[0] - win + 1, 140):
        for x in range(0, I.shape[1] - win + 1, 140):
            s = np.s_[y : y + win, x : x + win]
            if m[s].mean() < 0.7:
                continue
            seen += 1
            r = spacing_one(a[s], m[s], reach)
            if r and r["gap"] < -0.03 and r["rise"] > 0.05 and r["hi"] < 2.2 * r["lo"] and r["tails"] < 4:
                W.append(r)
                area[s] = True
    ok = len(W) > 0.5 * seen
    return dict(
        packed=ok,
        windows=f"{len(W)} of {seen}",
        spacing=float(np.median([r["hi"] for r in W])) if ok else None,
        area=area & mask if ok else np.zeros(I.shape, bool),
    )


def flat(I, mask, sp):
    """Contrast set inside the sample: slow changes over more than two spacings removed, then stretched."""
    m = mask.astype(float)
    w = G(m, 2 * sp) + 1e-6
    a = G(I, sp / 60)
    return np.where(mask, stretch(np.where(mask, a - G(np.where(mask, a, 0), 2 * sp) / w, 0), mask), 0.5)


def cells(a, area, sp):
    """Packed grains without a network: bright bodies split at their necks (watershed), gaps left out."""
    s = G(a, sp / 12)
    t = filters.threshold_local(s, int(sp * 1.5) | 1, method="gaussian")
    m = (s > t) & area
    m = morphology.remove_small_objects(m, max_size=int(0.05 * sp**2))
    D = G(ndi.distance_transform_edt(m), sp / 25)
    mk = measure.label(morphology.h_maxima(D, 0.02 * sp))
    return segmentation.watershed(-D, mk, mask=m)


# ---------- 4. the rest
def ground(a):
    """Centre and scatter of the most common brightness: the shortest interval that holds half of the pixels."""
    v = np.sort(a.ravel()[::7])
    h = len(v) // 2
    i = int(np.argmin(v[h:] - v[:-h]))
    return (v[i] + v[i + h]) / 2, (v[i + h] - v[i]) / 1.349 + 1e-12


def big_bodies(I, mask, s=6, k=6, least=0.004):
    """Regions larger than 0.4 % of the field, darker or brighter than the ground by k times its scatter (smoothed image)."""
    a = G(I, s)
    c, sd = ground(a[mask])
    out = []
    for sg in (1, -1):
        m = (sg * (a - c) > k * sd) & mask
        m = morphology.opening(morphology.closing(m, morphology.disk(5)), morphology.disk(5))
        L, n = ndi.label(m)
        for r in measure.regionprops(L):
            if r.area > least * I.size:
                out.append((sg, ndi.binary_fill_holes(L == r.label)))
    return out


def lines(I, mask, skip, half=30, width=1.6, n=60, low=2.5, high=6.0, least=0.12, border=14):
    """Long straight scratches: a ridge filter averaged along a short line, at 60 directions; then, from the strongest place on, each line is followed
    both ways while the response and the direction hold. Kept when longer than 12 % of the field."""
    H, W = I.shape
    ok = ndi.binary_erosion(mask, iterations=border, border_value=0) & ~ndi.binary_dilation(skip, iterations=8)
    a = G(I, 0.7) - ndi.median_filter(I, 21)
    q = 4 * mad(a[ok])
    a = np.where(ok, np.clip(a, -q, q), 0)
    t, w = np.arange(-half, half + 1), np.arange(-7, 8)
    prof = (1 - (w / width) ** 2) * np.exp(-((w / width) ** 2) / 2)
    prof -= prof.mean()
    T, Wd = np.meshgrid(t, w, indexing="ij")
    shp = (H + 128, W + 128)
    F = np.fft.rfft2(a, s=shp)
    best = np.zeros(I.shape, "f4")
    ang = np.zeros(I.shape, "f4")
    for i in range(n):
        th = np.pi * i / n
        K = np.zeros((129, 129))
        np.add.at(
            K,
            (
                (64 + T * np.sin(th) + Wd * np.cos(th)).round().astype(int).ravel(),
                (64 + T * np.cos(th) - Wd * np.sin(th)).round().astype(int).ravel(),
            ),
            np.tile(prof, len(t)),
        )
        R = np.fft.irfft2(F * np.fft.rfft2(K, s=shp), s=shp)[64 : 64 + H, 64 : 64 + W]
        R = np.abs(R) / mad(R[ok])
        up = R > best
        best[up] = R[up]
        ang[up] = th
    best[~ok] = 0
    out = np.zeros(I.shape, int)
    used = np.zeros(I.shape, bool)
    k = 0
    seeds = np.argwhere((best == ndi.maximum_filter(best, 9)) & (best > high))
    seeds = seeds[np.argsort(-best[seeds[:, 0], seeds[:, 1]])]
    turn = lambda p, r: abs((p - r + np.pi / 2) % np.pi - np.pi / 2)
    for y0, x0 in seeds:
        if used[y0, x0]:
            continue
        path = [(y0, x0)]
        for way in (1, -1):
            y, x, th, gap = float(y0), float(x0), float(ang[y0, x0]), 0
            while gap < 25:
                y += way * np.sin(th)
                x += way * np.cos(th)
                c = [(int(round(y + j * np.cos(th))), int(round(x - j * np.sin(th)))) for j in (-1, 0, 1)]
                if not all(0 <= r < H and 0 <= q < W for r, q in c):
                    break
                v = [best[p] for p in c]
                j = int(np.argmax(v))
                good = v[j] > low and turn(ang[c[j]], th) < 0.16
                if good:
                    y += 0.3 * (j - 1) * np.cos(th)
                    x -= 0.3 * (j - 1) * np.sin(th)
                    d = (ang[c[j]] - th + np.pi / 2) % np.pi - np.pi / 2
                    th += 0.05 * d
                    gap = 0
                else:
                    gap += 1
                path.append((c[1], good))
        pts = [path[0]] + [p[0] for p in path[1:] if p[1]]
        P = np.array(pts)
        length = np.hypot(*np.ptp(P, 0))
        m = np.zeros(I.shape, bool)
        m[P[:, 0], P[:, 1]] = True
        new = ~used[P[:, 0], P[:, 1]]
        near = ndi.binary_dilation(m, iterations=5)
        used |= near & ((np.abs((ang - ang[y0, x0] + np.pi / 2) % np.pi - np.pi / 2) < 0.25) | (best < high))
        if length < least * H or new.mean() < 0.6 or len(P) < 0.7 * length:
            continue
        k += 1
        out[m & (out == 0)] = k
        if k >= 60:
            break
    return out, best


def hot_spots(a, mask, s=2.5, k=7):
    """Small places where an element map is brighter than its surroundings by k times the scatter."""
    d = G(a, s) - G(a, 4 * s)
    sd = np.std(d[mask])
    L, n = ndi.label((d > k * sd) & mask)
    out = []
    for r in measure.regionprops(L):
        if r.area >= 12:
            out.append(L == r.label)
    return out


# ---------- all together
SMALL = dict(T=5, C=2.5, level=0.4, split=0.4, relief=False)  # chosen on the left half of one polymer field


def one_piece(m):
    L, n = ndi.label(m)
    if n > 1:
        m = L == 1 + np.argmax(np.bincount(L.ravel())[1:])
    return ndi.binary_fill_holes(m)


def groups(grain, mask, sp):
    """Do the grains themselves sit in packed groups? The density of grains, at a quarter of the resolution, goes through the same spacing idea."""
    D = G(grain.astype(float), 0.45 * sp)
    a = D[2::4, 2::4] - D[mask].mean()
    m = mask[2::4, 2::4]
    r = spacing_one(a, m, min(a.shape) // 2)
    if not r or r["gap"] > -0.03 or r["rise"] < 0.05 or r["hi"] > 2.2 * r["lo"] or 4 * r["hi"] < 2.5 * sp:
        return None, r
    S = G(grain.astype(float), 0.16 * 4 * r["hi"])
    mk = measure.label(morphology.h_maxima(S, 0.03))
    zone = morphology.closing(grain, morphology.disk(int(0.12 * sp)))
    return segmentation.watershed(-S, mk, mask=zone), r


def objects(d, network=True):
    """Every object found, as dict(mask, kind, how). kinds: mount, region, body, group, grain, small, line, spot."""
    import network as net

    I = d["I"]
    mask, separate = sample_area(I)
    seen = (
        mask if d.get("eds_ok") is None or not d["eds"] else mask & ndi.binary_erosion(d["eds_ok"], iterations=2, border_value=1)
    )
    C = composition(d["eds"], seen)
    sp = spacing(I, mask)
    O = []
    has = bool(C and C["use"])
    n_px = mask.sum()
    notes = dict(
        sample_separate=separate,
        sample_share=float(mask.mean()),
        packed=sp["packed"],
        windows=sp["windows"],
        spacing_px=sp["spacing"],
        element_maps_with_structure=C["use"] if C else [],
        element_map_scores={k: round(v, 3) for k, v in C["score"].items()} if C else {},
    )

    def add(m, kind, how, **k):
        O.append(dict(mask=m, kind=kind, how=how, **k))

    if separate:
        add(~ndi.binary_dilation(mask, iterations=6), "mount", "sample area")
    grain = np.zeros(I.shape, bool)
    solid = np.zeros(I.shape, bool)
    V = (
        voids(d["se"], ndi.binary_erosion(mask, iterations=14, border_value=1) if separate else mask, sp["spacing"])
        if has
        else np.zeros(I.shape, bool)
    )
    # packed grains, and groups of grains
    if sp["packed"]:
        a = flat(I, mask, sp["spacing"])
        lab = None
        if network:
            try:
                lab, how = net.grains(a, sp["area"], sp["spacing"])
            except (ImportError, RuntimeError, FileNotFoundError) as e:
                print("   network not available, watershed used instead:", type(e).__name__)
        if lab is None:
            lab, how = cells(a, sp["area"], sp["spacing"]), "watershed"
        notes["packed_finder"] = how
        for r in measure.regionprops(lab):
            m = np.zeros(I.shape, bool)
            m[r.slice] = one_piece(r.image)
            if V[m].mean() > 0.4:
                continue  # a hole between grains is no grain
            if m.sum() > 0.04 * sp["spacing"] ** 2 and measure.regionprops(m.astype("u1"))[0].solidity > 0.6:
                add(m, "grain", how, comp=(nearest_region(m, C) or None) if has else None)
                grain |= m
        good = np.zeros(I.shape, bool)
        common = [o["comp"] for o in O if o["kind"] == "grain" and o["comp"]]
        main = max(set(common), key=common.count) if common else None
        for o in O:
            if o["kind"] == "grain" and (main is None or o["comp"] == main):
                good |= o["mask"]
        gl, gr = groups(good, mask, sp["spacing"])
        notes["groups_test"] = gr and {k: round(v, 3) for k, v in gr.items()}
        if gl is not None:
            for r in measure.regionprops(gl):
                if r.area > 3 * sp["spacing"] ** 2 * 0.6:
                    m = np.zeros(I.shape, bool)
                    m[r.slice] = r.image
                    add(m, "group", "density of the grains")
        else:
            z = morphology.closing(np.pad(good, 40), morphology.disk(int(0.6 * sp["spacing"]), decomposition="sequence"))[
                40:-40, 40:-40
            ]
            z = one_piece(morphology.opening(z, morphology.disk(int(0.6 * sp["spacing"]), decomposition="sequence")))
            if z.sum() > 0.02 * n_px:
                add(z & mask, "region", "zone of packed grains", comp=main, zone=True)
    # large bodies by brightness, large regions by composition
    bodies = [] if sp["packed"] else big_bodies(I, mask)
    if has:
        cl = C["classes"].copy()
        big = [i for i in C["centres"] if (cl == i).sum() > 0.1 * n_px]
        for sg, m in bodies:
            q = np.bincount(cl[m], minlength=cl.max() + 1)
            odd = [i for i in C["centres"] if i not in big and q[i] > 0.3 * (cl == i).sum()]
            add(
                m,
                "body",
                "brightness over large areas" + (" and element maps" if odd else ""),
                sign=sg,
                comp=odd[0] if odd else None,
            )
            solid |= m
            for i in odd:
                cl[ndi.binary_dilation(m, iterations=12) & (cl == i)] = 0
            cl[m] = 0
        zone = next((o["mask"] for o in O if o.get("zone")), np.zeros(I.shape, bool))
        for i in C["centres"]:
            q = cl == i
            q = (
                ndi.binary_opening(q, iterations=1) if i in big else morphology.closing(q, morphology.disk(7)) & ~zone
            )  # a thin ring may be broken by noise
            L, n = ndi.label(q)
            for r in measure.regionprops(L):
                m = L == r.label
                if r.area > 0.004 * n_px and zone[m].mean() < 0.5 and grain[m].mean() < 0.5:
                    add(m, "region", "element maps", comp=i)
    else:
        for sg, m in bodies:
            add(m, "body", "brightness over large areas", sign=sg)
            solid |= m if m.mean() < 0.05 else False
    for r in measure.regionprops(ndi.label(V & ~solid)[0]):
        m = np.zeros(I.shape, bool)
        m[r.slice] = r.image
        if r.area >= 8:
            add(m, "void", "SE darkness")
    # scratches; thin rings of another material are no scratches
    thin = np.zeros(I.shape, bool)
    zone = np.zeros(I.shape, bool)
    for o in O:
        if (
            o["kind"] == "region"
            and not o.get("zone")
            and np.percentile(ndi.distance_transform_edt(o["mask"])[o["mask"]], 95) < 12
        ):
            thin |= o["mask"]
        if o.get("zone"):
            zone |= o["mask"]
    if sp["packed"] and not zone.any():
        zone = sp["area"].copy()
    ln, _ = lines(I, mask, solid | zone | ndi.binary_dilation(thin, iterations=4))
    near_line = ndi.binary_dilation(ln > 0, iterations=4)
    for i in range(1, ln.max() + 1):
        yy, xx = np.nonzero(ln == i)
        add(
            ndi.binary_dilation(ln == i, iterations=2), "line", "line filter", along_scan=bool(np.ptp(yy) < 0.012 * np.ptp(xx))
        )  # exactly along the scan: may come from the scan itself
    # small objects
    sm = G(I, 1)
    gy, gx = np.gradient(G(I, 1.5))
    grad = np.hypot(gx, gy)
    g0 = np.median(grad[mask])
    taken = solid | grain | V
    S = []
    inner = ndi.binary_erosion(mask, iterations=10, border_value=1) if separate else mask
    lo, hi = np.percentile(sm[zone], [0.5, 99.5]) if zone.any() else (0, 0)
    soft = G(I, 2.5)
    blob = blobs.detect(dict(sum=np.where(mask, I, np.median(I[mask])), dx=None), **SMALL)
    ring_of = lambda m: ndi.binary_dilation(m, iterations=10) & ~ndi.binary_dilation(m, iterations=3) & mask
    for r in measure.regionprops(blob):
        if taken[r.slice][r.image].mean() > 0.3 or not inner[r.slice][r.image].all():
            continue
        m = np.zeros(I.shape, bool)
        m[r.slice] = r.image
        ring = ring_of(m)
        c = float(np.median(sm[m]) - np.median(sm[ring]))
        if zone[m].mean() > 0.5 and lo < np.median(sm[m]) < hi:
            continue  # texture of the gaps between packed grains
        if r.area > 0.0008 * I.size:  # large: take the level at which the outline is sharpest
            near = ndi.binary_dilation(m, iterations=15) & mask
            top = np.percentile(soft[m], 95 if c > 0 else 5)
            bg = np.median(soft[ring])
            best = (0, None)
            for lev in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                q = one_piece((np.sign(c) * (soft - (bg + lev * (top - bg))) > 0) & near)
                rim = q ^ ndi.binary_erosion(q)
                if q.sum() < 0.15 * r.area or not rim.any():
                    continue
                e = float(np.mean(np.minimum(grad[rim], 20 * g0)))
                if e > best[0]:
                    best = (e, q)
            if best[1] is None or best[0] < 2 * g0:
                continue  # slow shading without an edge
            m = best[1]
            c = float(np.median(sm[m]) - np.median(sm[ring_of(m)]))
        elif near_line[m].mean() > 0.5 and r.axis_major_length > 1.8 * r.axis_minor_length:
            continue  # a piece of a scratch
        S.append((m, c))
    dark = [(m, c) for m, c in S if c < 0]
    D = np.zeros(I.shape)
    for m, c in dark:
        q = ndi.binary_dilation(m, iterations=6)
        D[q] = np.maximum(D[q], -c)
    for m, c in S:
        if (
            c > 0
            and m.sum() < 0.0015 * I.size
            and (c < 0.5 * np.median(D[m ^ ndi.binary_erosion(m)]) or ndi.binary_dilation(solid, iterations=10)[m].mean() > 0.3)
        ):
            continue  # bright edge of a darker neighbour
        add(m, "small", "blobs at many sizes")
    if has and C["step"] == 1:
        for e in d["eds"]:
            if C["share"][e] < 0.05 and e not in ("C", "N", "O"):  # an element that is rare in the sample
                for m in hot_spots(
                    d["eds"][e],
                    ndi.binary_erosion(mask, iterations=8, border_value=1)
                    & ndi.binary_erosion(seen, iterations=4, border_value=1)
                    & ~ndi.binary_dilation(thin, iterations=14),
                ):
                    add(
                        m,
                        "spot",
                        f"element map {e}",
                        element=e,
                        in_void=bool(V[ndi.binary_dilation(m, iterations=2)].mean() > 0.25),
                    )
    return O, dict(mask=mask, seen=seen if has else np.zeros(I.shape, bool), voids=V, comp=C, spacing=sp, lines=ln, notes=notes)


def nearest_region(m, C):
    q = np.bincount(C["classes"][m])
    q[0] = 0
    return int(q.argmax()) if q.sum() else 0


def voids(se, mask, sp):
    """Pores, voids and cracks of a solid: places much darker than the material around them in the SE image (below 0.65 of the local median, grown to 0.75),
    and thicker than the dark gaps between packed grains."""
    a = G(se, 1.2)
    loc = ndi.median_filter(a[::4, ::4], 31).repeat(4, 0).repeat(4, 1)[: a.shape[0], : a.shape[1]]
    r = a / np.maximum(loc, 1e-9)
    L, n = ndi.label((r < 0.75) & mask)
    T = ndi.distance_transform_edt(r < 0.7)
    s = sp or 40.0
    t, least = max(1.4, 0.06 * s), 0.02 * s * s
    out = np.zeros(se.shape, bool)
    for q in measure.regionprops(
        ndi.label(ndi.binary_dilation((T >= t) & (r < 0.65) & mask, iterations=int(round(t))) & (r < 0.75))[0]
    ):
        if q.area >= least:
            out[q.slice] |= q.image
    return out


def load(stage, eds=True):
    """Fast images of one field from the stage: working image (BSD sum, or SE when there is no BSD), slopes, element maps."""
    f = stage.fast(eds=eds)

    def fill(a):
        bad = ~np.isfinite(a)
        return a[tuple(ndi.distance_transform_edt(bad, return_indices=True)[1])] if bad.any() else a

    ok = f.get("eds_ok")
    e = {k[4:]: fill(v.astype("f4")) for k, v in f.items() if k.startswith("eds_") and k != "eds_ok" and not k.endswith("counts")}
    q = {k: fill(f["bsd_" + k].astype("f4")) for k in ("ne", "nw", "se", "sw")} if "bsd_ne" in f else None
    return dict(
        I=sum(q.values()) if q else fill(f["se"].astype("f4")),
        se=fill(f[next(k for k in f if k.startswith("se"))].astype("f4")),
        q=q,
        eds=e,
        hsaved=fill(f["bsd_height_saved"].astype("f4")) if "bsd_height_saved" in f else None,
        eds_ok=None if ok is None else ok.astype(bool),
        px=stage.px,
        keys=sorted(f),
    )
