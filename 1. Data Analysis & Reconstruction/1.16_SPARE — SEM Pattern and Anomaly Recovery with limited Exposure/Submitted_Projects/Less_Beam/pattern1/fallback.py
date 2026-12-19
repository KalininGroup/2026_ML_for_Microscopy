"""SPARE Pattern 1 reconstruction + defect detection. NumPy only.

Model: the field is a periodic stripe pattern plus a few smooth local defects.
  1. fuse the declared frames by inverse-noise-variance weighting
  2. stripe profile: median along the stripe axis, then average every repetition of the period
     (period taken from a 2-harmonic fit). This uses the whole image as extra signal, so the
     profile is near noise-free even with a single frame.
  3. defects: smoothed residual -> robust outliers -> connected components -> split merged blobs
     at local maxima -> fit each blob with a 2-D Gaussian (validated against the noise level)
  4. output = stripe profile everywhere + parametric blobs (+ smoothed residual where a blob
     does not follow the Gaussian model)
"""
import numpy as np


def noise_sigma(f):
    """White-noise std of one frame from neighbour differences (stripes cancel along their own axis)."""
    f = np.asarray(f, np.float64)
    best = []
    for ax in (0, 1):
        d = np.diff(f, axis=ax)
        best.append(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
    return float(min(best))


def _kernel(s):
    r = int(3 * s + 1)
    x = np.arange(-r, r + 1)
    k = np.exp(-x ** 2 / (2 * s * s))
    return k / k.sum()


def smooth(a, s):
    k = _kernel(s)
    p = len(k) // 2
    b = np.pad(a, ((0, 0), (p, p)), mode="reflect")
    b = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 1, b)
    b = np.pad(b, ((p, p), (0, 0)), mode="reflect")
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, b)


def _components(mask, min_area):
    h, w = mask.shape
    seen = np.zeros((h, w), bool)
    out = []
    for sy, sx in zip(*np.nonzero(mask)):
        if seen[sy, sx]:
            continue
        todo = [(int(sy), int(sx))]
        seen[sy, sx] = True
        ys, xs = [], []
        while todo:
            y, x = todo.pop()
            ys.append(y)
            xs.append(x)
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    todo.append((yy, xx))
        if len(xs) >= min_area:
            out.append((np.array(ys), np.array(xs)))
    return out


def periodic_profile(p, harmonics=2):
    """Fit p(x) = c + sum_k a_k cos(2 pi k f x) + b_k sin(2 pi k f x), best f.
    Returns (fit, rms_misfit, f) or (None, inf, 0) if no fit."""
    n = len(p)
    x = np.arange(n)
    best = (np.inf, None, 0.0)
    for f in np.arange(4.0 / n, 0.45, 0.25 / n / 8):
        cols = [np.ones(n)]
        for k in range(1, harmonics + 1):
            cols += [np.cos(2 * np.pi * k * f * x), np.sin(2 * np.pi * k * f * x)]
        M = np.stack(cols, 1)
        c, *_ = np.linalg.lstsq(M, p, rcond=None)
        r = p - M @ c
        sc = float(np.sqrt((r ** 2).mean()))
        if sc < best[0]:
            best = (sc, M @ c, float(f))
    return best[1], best[0], best[2]


def folded_profile(fused, f):
    """Average every repetition of the period to get a near noise-free profile.

    The period is snapped to an integer when it is close to one (the usual case), which makes the
    fold exact: every pixel with the same column phase class is pooled, so a single frame still
    gives a profile with ~sqrt(n_pixels) less noise. Returns None if the period is not close to an
    integer, in which case the caller keeps the harmonic fit."""
    h, w = fused.shape
    P = 1.0 / f
    n = int(round(P))
    if n < 2 or n > w // 2 or abs(P - n) > 0.08:
        return None
    cls = np.arange(w) % n
    prof = np.empty(w)
    for r in range(n):
        sel = cls == r
        if not sel.any():
            return None
        prof[sel] = np.median(fused[:, sel])      # median: robust to defect pixels
    return prof


def _split_peaks(ys, xs, rs, min_sep=3.0):
    """Split one connected component into separate blobs at local |residual| maxima."""
    a = np.abs(rs[ys, xs])
    order = np.argsort(-a)
    seeds = []
    for i in order:
        y, x = ys[i], xs[i]
        if all((y - sy) ** 2 + (x - sx) ** 2 >= min_sep ** 2 for sy, sx, _ in seeds):
            seeds.append((y, x, a[i]))
    if len(seeds) <= 1:
        return [(ys, xs)]
    # only keep seeds that are prominent relative to the strongest one
    seeds = [s for s in seeds if s[2] > 0.45 * seeds[0][2]]
    groups = [[] for _ in seeds]
    for y, x, _ in zip(ys, xs, a):
        d = [(y - sy) ** 2 + (x - sx) ** 2 for sy, sx, _ in seeds]
        groups[int(np.argmin(d))].append((y, x))
    out = []
    for g in groups:
        if len(g) >= 3:
            gy = np.array([p[0] for p in g])
            gx = np.array([p[1] for p in g])
            out.append((gy, gx))
    return out or [(ys, xs)]


def _fit_blob(work, cy, cx, sig_noise):
    """Fit one 2-D Gaussian on the working (unsmoothed) residual around (cy, cx).

    Coarse grid over sigma and sub-pixel centre, amplitude and baseline by linear least squares.
    Returns None when a Gaussian does not explain the neighbourhood within the noise level."""
    h, w = work.shape
    yy0, xx0 = np.mgrid[0:h, 0:w]
    disc = (yy0 - cy) ** 2 + (xx0 - cx) ** 2 <= 4.0 ** 2
    v0 = np.abs(work[disc])
    if v0.sum() <= 0:
        return None
    vy = (v0 * (yy0[disc] - cy) ** 2).sum() / v0.sum()
    s0 = float(np.sqrt(max(vy, 0.8 ** 2)))
    r = int(max(4, min(14, round(3.5 * s0 + 1))))
    y0i, y1i = max(0, int(round(cy)) - r), min(h, int(round(cy)) + r + 1)
    x0i, x1i = max(0, int(round(cx)) - r), min(w, int(round(cx)) + r + 1)
    yy, xx = np.mgrid[y0i:y1i, x0i:x1i]
    yy = yy.ravel().astype(float)
    xx = xx.ravel().astype(float)
    v = work[y0i:y1i, x0i:x1i].ravel()
    best = None
    for s in np.arange(max(0.8, 0.7 * s0), 1.9 * s0 + 0.6, 0.2):
        if s > 9.0:
            break
        for ddy in np.arange(-1.0, 1.01, 0.25):
            for ddx in np.arange(-1.0, 1.01, 0.25):
                base = np.exp(-(((yy - (cy + ddy)) ** 2 + (xx - (cx + ddx)) ** 2) / (2 * s * s)))
                M = np.stack([base, np.ones_like(base)], 1)
                c, *_ = np.linalg.lstsq(M, v, rcond=None)
                rr = v - M @ c
                sc = float(np.sqrt((rr ** 2).mean()))
                if best is None or sc < best[0]:
                    best = (sc, float(c[0]), float(cy + ddy), float(cx + ddx), float(s), base, M)
    if best is None:
        return None
    sc, amp, yc, xc, s, base, M = best
    if sc > 1.12 * sig_noise + 1e-6:          # a Gaussian does not explain the neighbourhood
        return None
    try:                                      # standard error of the amplitude -> detection significance
        cov = np.linalg.inv(M.T @ M) * sc ** 2
        se = float(np.sqrt(abs(cov[0, 0])))
    except np.linalg.LinAlgError:
        se = 0.0
    if se > 0 and abs(amp) / se < 5.0:        # too weak to be a real defect
        return None
    return {"amp": amp, "y0": yc, "x0": xc, "s": s}


def _blob_units(shape, g, bounds=None):
    h, w = shape
    if bounds is None:
        yy, xx = np.mgrid[0:h, 0:w]
    else:
        y0, y1, x0, x1 = bounds
        yy, xx = np.mgrid[y0:y1, x0:x1]
    return np.exp(-((yy - g["y0"]) ** 2 + (xx - g["x0"]) ** 2) / (2 * g["s"] * g["s"]))


def _clusters(blobs):
    """Group blobs whose support regions overlap; separate groups can be fitted independently."""
    n = len(blobs)
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            ri = 4.0 * blobs[i]["s"]
            rj = 4.0 * blobs[j]["s"]
            d = np.hypot(blobs[i]["y0"] - blobs[j]["y0"], blobs[i]["x0"] - blobs[j]["x0"])
            if d < ri + rj:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _joint_fit(res, blobs, rounds=2):
    """Refine overlapping blobs together against the residual.

    One-at-a-time fitting biases amplitudes where defects overlap and leaves the width slightly off.
    Blobs are grouped by overlap and each group is solved jointly, taking only steps that lower the
    total squared error, so the fit is monotone and cannot make the image worse."""
    if not blobs:
        return blobs
    out = [dict(g) for g in blobs]
    h, w = res.shape
    for group in _clusters(out):
        if len(group) > 12:                       # keep the work bounded on pathological fields
            continue
        y0 = max(0, int(min(out[i]["y0"] for i in group) - 4.5 * max(out[i]["s"] for i in group)) - 2)
        y1 = min(h, int(max(out[i]["y0"] for i in group) + 4.5 * max(out[i]["s"] for i in group)) + 3)
        x0 = max(0, int(min(out[i]["x0"] for i in group) - 4.5 * max(out[i]["s"] for i in group)) - 2)
        x1 = min(w, int(max(out[i]["x0"] for i in group) + 4.5 * max(out[i]["s"] for i in group)) + 3)
        if y1 - y0 < 4 or x1 - x0 < 4:
            continue
        bounds = (y0, y1, x0, x1)
        target = res[y0:y1, x0:x1].ravel()
        npx = target.size
        sub = [out[i] for i in group]

        def design(bs):
            cols = [_blob_units((h, w), g, bounds).ravel() for g in bs]
            cols.append(np.ones(npx))
            return np.stack(cols, 1)

        def solve(bs):
            M = design(bs)
            c, *_ = np.linalg.lstsq(M, target, rcond=None)
            r = M @ c - target
            return c, float((r * r).sum())

        c, best = solve(sub)
        for g, cc in zip(sub, c[:-1]):
            g["amp"] = float(cc)
        for _ in range(rounds):
            for i, g in enumerate(sub):
                trials = []
                for dy in (-0.4, 0.0, 0.4):
                    for dx in (-0.4, 0.0, 0.4):
                        for dsm in (0.88, 1.0, 1.14):
                            cand = dict(g)
                            cand["y0"] = g["y0"] + dy
                            cand["x0"] = g["x0"] + dx
                            cand["s"] = float(np.clip(g["s"] * dsm, 0.8, 12.0))
                            trial = sub[:i] + [cand] + sub[i + 1:]
                            cc, ss = solve(trial)
                            trials.append((ss, cand, cc))
                trials.sort(key=lambda t: t[0])
                if trials[0][0] < best - 1e-9:
                    best, gnew, cc = trials[0]
                    sub[i] = gnew
                    for j, b in enumerate(sub):
                        b["amp"] = float(cc[j])
        for k, i in enumerate(group):
            out[i] = sub[k]
    return out


def _blob_image(g, shape):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return g["amp"] * np.exp(-(((yy - g["y0"]) ** 2 + (xx - g["x0"]) ** 2) / (2 * g["s"] ** 2)))


def _reconstruct_generic(fused, sig_f, z, sm, min_area, model):
    """Field without a periodic lattice (textured SEM). Keep the data, denoise lightly, and treat
    local blobs the same way as the stripe branch rather than imposing a stripe model."""
    h, w = fused.shape
    bg = smooth(fused, max(4.0, min(h, w) / 16.0))
    res = fused - bg
    blobs, covered = [], np.zeros((h, w), bool)
    if model:
        work = res.copy()
        reject = np.zeros((h, w), bool)
        for _ in range(20):
            wrs = smooth(work, sm)
            med = np.median(wrs)
            scale = max(1.4826 * np.median(np.abs(wrs - med)), sig_f * np.sqrt(1 / (4 * np.pi * sm * sm)))
            dev = np.abs(wrs - med)
            dev[reject] = 0.0
            iy, ix = np.unravel_index(int(np.argmax(dev)), dev.shape)
            if dev[iy, ix] < z * scale:
                break
            g = _fit_blob(work, float(iy), float(ix), sig_f)
            if g is None:
                reject[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4] = True
                continue
            blobs.append(g)
            work = work - _blob_image(g, work.shape)
            yy, xx = np.mgrid[0:h, 0:w]
            covered |= ((yy - g["y0"]) ** 2 + (xx - g["x0"]) ** 2) <= (2.6 * g["s"]) ** 2
    img = fused.copy()
    for g in blobs:
        img = img + _blob_image(g, img.shape)
    return img.astype(np.float32), [{"x": float(g["x0"]), "y": float(g["y0"])} for g in blobs]


def _reconstruct_vertical(frames, sigmas, z=4.5, sm=1.2, min_area=6, grow=2, model=True):
    a = np.stack([np.asarray(f, np.float64) for f in frames])
    s = np.asarray(sigmas, float)
    w = 1 / s ** 2
    w /= w.sum()
    fused = np.tensordot(w, a, 1)
    sig_f = float(np.sqrt(((w * s) ** 2).sum()))                   # noise std of the fused image
    h, wd = fused.shape

    prof = np.median(fused, axis=0)                                # stripe profile (one value per column)
    sig_col = sig_f * 1.2533 / np.sqrt(h)                          # noise of a column median
    fit, mis, freq = periodic_profile(prof, harmonics=2)
    periodic = (fit is not None
                and mis < min(2.0 * sig_col + 0.004, 0.30 * float(np.std(prof)))
                and float(np.std(fit)) > 0.60 * float(np.std(prof)))
    if periodic:
        folded = folded_profile(fused, freq)
        if folded is not None and np.sqrt(((folded - prof) ** 2).mean()) < 2.5 * sig_col + 0.004:
            prof = folded                                          # near noise-free profile
        else:
            prof = fit
    else:
        return _reconstruct_generic(fused, sig_f, z, sm, min_area, model)

    res = fused - prof[None, :]
    noise_s = sig_f * np.sqrt(1 / (4 * np.pi * sm * sm))           # noise std after 2-D gaussian smoothing
    blobs, covered = [], np.zeros((h, wd), bool)
    if model:
        work = res.copy()
        reject = np.zeros((h, wd), bool)
        for _ in range(20):
            wrs = smooth(work, sm)
            med = np.median(wrs)
            scale = max(1.4826 * np.median(np.abs(wrs - med)), noise_s)
            dev = np.abs(wrs - med)
            dev[reject] = 0.0
            iy, ix = np.unravel_index(int(np.argmax(dev)), dev.shape)
            if dev[iy, ix] < z * scale:
                break
            g = _fit_blob(work, float(iy), float(ix), sig_f)
            if g is None:
                reject[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4] = True
                continue
            blobs.append(g)
            work = work - _blob_image(g, work.shape)
            yy, xx = np.mgrid[0:h, 0:wd]
            covered |= ((yy - g["y0"]) ** 2 + (xx - g["x0"]) ** 2) <= (2.6 * g["s"]) ** 2

    if model and blobs:
        blobs = _joint_fit(res, blobs)                             # fix overlap bias and width error

    img = np.tile(prof, (h, 1))
    for g in blobs:
        img = img + _blob_image(g, img.shape)

    # anything that the Gaussian model could not explain stays as lightly smoothed data
    rs = smooth(res, sm)
    med = np.median(rs)
    mad = 1.4826 * np.median(np.abs(rs - med))
    mask = (np.abs(rs - med) > z * max(mad, noise_s)) & ~covered
    leftover = np.zeros_like(mask)
    for ys, xs in _components(mask, min_area):
        leftover[ys, xs] = True
    soft = leftover.astype(float)
    for _ in range(grow):
        soft = np.maximum(soft, np.maximum.reduce([np.roll(soft, sh, ax) for ax in (0, 1) for sh in (-1, 1)]))
    soft = np.clip(smooth(soft, 1.0) * 1.5, 0, 1)
    dsig = float(np.clip(0.9 + 8.9 * (sig_f - 0.039), 0.7, 1.5))
    if soft.any():
        img = img + soft * smooth(res, dsig)

    defects = [{"x": float(g["x0"]), "y": float(g["y0"])} for g in blobs]
    # fallback: a region the Gaussian model cannot explain is only reported when it stands well
    # clear of the detection threshold, so borderline noise never becomes a false positive
    for ys, xs in _components(leftover, min_area):
        pk = float(np.abs(rs[ys, xs] - med).max())
        if pk > 1.5 * z * max(mad, noise_s):
            wt = np.abs(rs[ys, xs] - med)
            defects.append({"x": float((xs * wt).sum() / wt.sum()),
                            "y": float((ys * wt).sum() / wt.sum())})
    return img.astype(np.float32), defects


def reconstruct(frames, sigmas=None, z=4.5, sm=1.2, min_area=6, grow=2, model=True):
    frames = [np.asarray(f, np.float64) for f in frames]
    if sigmas is None:
        sigmas = [noise_sigma(f) for f in frames]
    sigmas = [max(float(x), 1e-6) for x in sigmas]
    fused = np.mean(frames, axis=0)
    if np.var(fused.mean(axis=0)) >= np.var(fused.mean(axis=1)):    # vertical stripes
        return _reconstruct_vertical(frames, sigmas, z, sm, min_area, grow, model)
    img, dets = _reconstruct_vertical([f.T for f in frames], sigmas, z, sm, min_area, grow, model)  # horizontal stripes
    return np.ascontiguousarray(img.T), [{"x": d["y"], "y": d["x"]} for d in dets]
