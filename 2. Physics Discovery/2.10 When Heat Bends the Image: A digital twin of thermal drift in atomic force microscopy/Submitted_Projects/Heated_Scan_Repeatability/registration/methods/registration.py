"""Offline registration of ordered height-only AFM repeats.

Input axes are frame, row, column. Positions are field origins, in (x, y)
order along *increasing array indices*. For H_i(r) = S(r + p_i), align
H_i(r + d_ij) to H_j(r), so d_ij = p_j - p_i. Never supply an overview.
Only translation is modeled. A declined estimate is diagnostic only.
"""
import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import gaussian_filter


def _size(field_um):
    size = np.broadcast_to(np.asarray(field_um, float), (2,))
    if not np.isfinite(size).all() or np.any(size <= 0.):
        raise ValueError("Both scan widths must be finite and positive")
    return size


def _input(height, field_um):
    size = _size(field_um)
    z = np.asarray(height, dtype=float)
    if (z.ndim != 3 or len(z) < 2 or min(z.shape[1:]) < 64
            or not np.isfinite(z).all()):
        raise ValueError("Expected at least two complete finite height maps, each >=64 x 64")
    return z, size, size / np.array(z.shape[1:][::-1])


def _geometry(origins, size):
    """Exact vertical interval merging on successive x slabs."""
    w, h = size
    x, y = origins.T
    limits = np.unique(np.r_[x, x+w])
    area = mx = my = 0.
    # All y intervals have the same height. Each contributes only above
    # the previous interval's top, unless there is a gap.
    order = np.argsort(y)
    x, y = x[order], y[order]
    for lo, hi in zip(limits[:-1], limits[1:]):
        bottom = y[(x < hi) & (x+w > lo)]
        if not len(bottom):
            continue
        top = bottom + h
        bottom[1:] = np.maximum(bottom[1:], top[:-1])
        contribution = (hi-lo)*(top-bottom)
        slab = contribution.sum()
        area += slab
        mx += .5*(lo+hi)*slab
        my += .5*np.dot(contribution, bottom+top)
    return float(area), np.array([mx, my])/area


def rectangle_union(origins_um, field_um=(2., 2.)):
    """Area in µm² of the union of equal axis-aligned fields at supplied origins."""
    p = np.asarray(origins_um, float)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite (x, y) field origins in µm")
    return _geometry(p, _size(field_um))[0]


def _report(shifts, size, pixel, reasons, diagnostics, variants=()):
    origins = shifts*pixel
    area, centroid = _geometry(origins, size)
    areas = [area]
    excursions = [0.]
    for alternative in variants:
        areas.append(_geometry(alternative*pixel, size)[0])
        excursions.append(float(np.linalg.norm(alternative-shifts, axis=1).max()))
    span = (max(areas)-min(areas))/area
    diagnostics.update(sensitivity_paths=len(areas)-1,
                       max_sensitivity_px=max(excursions), relative_area_span=span)
    if len(areas) > 1 and (max(excursions) > 3. or span > .12):
        reasons.append("unstable_with_region_or_link_omitted")
    # Conditional geometric envelope only. Each translated rectangle must
    # contain the inset field and be contained in the outset field *if*
    # coordinate errors are <=1 pixel independently along each axis.
    bounds = [_geometry(origins+pixel, size-2*pixel)[0],
              _geometry(origins-pixel, size+2*pixel)[0]]
    end = origins[-1] - origins[0]
    steps = np.diff(origins, axis=0)
    step_dist = np.linalg.norm(steps, axis=1)
    return dict(accepted=not reasons, reasons=reasons,
                shifts_px=shifts.tolist(), origins_um=origins.tolist(),
                area_um2=area, area_sensitivity_um2=[min(areas), max(areas)],
                one_pixel_envelope_um2=bounds,
                path=dict(net_vector_um=end.tolist(), net_um=float(np.linalg.norm(end)),
                          length_um=float(step_dist.sum()),
                          steps_um=steps.tolist(),
                          footprint_centroid_um=(centroid-origins[0]-.5*size).tolist(),
                          first_last_overlap=float(np.maximum(0., size-abs(end)).prod()/size.prod())),
                diagnostics=diagnostics)


def _phase(z):
    """Unfiltered adjacent phase correlation with a taper and subpixel peaks."""
    n, h, w = z.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    shifts, peaks = np.zeros((n, 2)), []
    for i, frame in enumerate(z):
        transform = rfft2(((frame-frame.mean())*window).astype(np.float32), workers=1)
        if i:
            cross = previous * transform.conj()
            mag = np.abs(cross)
            if mag.max() == 0.:
                peaks.append(0.)
                shifts[i] = shifts[i-1]
            else:
                cross /= np.maximum(mag, mag.max()*1.e-7)
                corr = np.abs(irfft2(cross, s=(h, w), workers=1))
                y, x = divmod(int(corr.argmax()), w)
                value = float(corr[y, x])
                peaks.append(value)
                def shift(k, samples):
                    left, right = float(samples[k-1]), float(samples[(k+1) % len(samples)])
                    den = 2*value - left - right
                    fraction = .5*(right-left)/den if den > 0. else 0.
                    return (k if k <= len(samples)//2 else k-len(samples)) + fraction
                shifts[i] = shifts[i-1] + [shift(x, corr[y]), shift(y, corr[:, x])]
        previous = transform
    return shifts, peaks


def phase_baseline(height, field_um=(2., 2.)):
    """Neighboring phase-only chain. No confidence check except missing contrast."""
    z, size, pixel = _input(height, field_um)
    shifts, peaks = _phase(z)
    reasons = ["empty_phase_spectrum"] if min(peaks) <= 0. else []
    return _report(shifts, size, pixel, reasons,
                   dict(method="adjacent_phase", peak=peaks, reliability_checked=False))


def _features(frame):
    """Bounded terrace contrast and gradient features in two spatial bands."""
    z = frame - frame.mean()
    scale = np.max(np.abs(z))
    if scale > 0.:
        z = z/scale
    z = z.astype(np.float32)
    smooth = gaussian_filter(z, 1.3)
    gy, gx = np.gradient(smooth)
    band = smooth - gaussian_filter(z, 6.5)
    # A nuisance height offset varying by scanline is not a height landmark.
    for a in (gx, gy, band):
        a -= np.median(a, axis=1, keepdims=True)
    grad2 = gx*gx + gy*gy
    g = max(float(np.quantile(grad2, .75)), .0004*float(grad2.max()), 1.e-14)
    normal = np.sqrt(grad2 + g)
    level = abs(band)
    b = max(float(np.quantile(level, .75)), .02*float(level.max()), 1.e-7)
    return np.stack([np.tanh(band/b), gx/normal, gy/normal])


def _grid(h, w):
    """Nonwrapping shifts for the half-resolution inner field."""
    dy = np.arange(-int(.58*h), int(.58*h)+1)
    dx = np.arange(-int(.58*w), int(.58*w)+1)
    overlap = np.outer(1.-abs(dy)/h, 1.-abs(dx)/w)
    return dy, dx, overlap, np.where(overlap >= .38, overlap**.10, 0.)


def _prepare(feature, grid):
    # Discard reflection boundaries and reserve odd samples for verification.
    coarse = feature[:, 6:-6:2, 6:-6:2]
    h, w = coarse.shape[1:]
    spectrum = rfft2(coarse, s=(2*h, 2*w), workers=1)
    energy = np.sum(coarse*coarse, axis=0, dtype=float)
    summed = np.pad(energy, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    dy, dx = grid[:2]
    a, b = np.maximum(dy, 0)[:, None], (h + np.minimum(dy, 0))[:, None]
    c, d = np.maximum(dx, 0)[None, :], (w + np.minimum(dx, 0))[None, :]
    norm = summed[b, d] - summed[a, d] - summed[b, c] + summed[a, c]
    return spectrum, np.maximum(0., norm)


def _peak(first, second, grid):
    dy, dx, overlap, penalty = grid
    f, e = first
    g, s = second
    corr = irfft2(np.sum(f*g.conj(), axis=0), workers=1)
    raw = corr[np.ix_(dy, dx)]
    den = np.sqrt(e*s[::-1, ::-1])
    score = np.zeros_like(den)
    np.divide(abs(raw), den, out=score, where=den > max(1.e-9, den.max()*1.e-5))
    score *= penalty
    iy, ix = divmod(int(score.argmax()), len(dx))
    top = float(score[iy, ix])
    y, x = int(dy[iy]), int(dx[ix])
    score[(dy[:, None]-y)**2 + (dx[None, :]-x)**2 <= 9] = 0.
    edge = (iy in (0, len(dy)-1) or ix in (0, len(dx)-1) or overlap[iy, ix] < .40)
    polarity = 1 if raw[iy, ix] >= 0. else -1
    return 2*y, 2*x, top, top-float(score.max()), polarity, edge


def _tiles(f, g, dy, dx, sign):
    """Full image coordinates, disjoint 4x4 tiles, odd lattice, nine offsets."""
    h, w = f.shape[1:]
    i0 = 7 + max(-dy, 0)
    j0 = 7 + max(-dx, 0)
    ny = (h - abs(dy) - 14)//8
    nx = (w - abs(dx) - 14)//8
    def samples(feature, i, j):
        a = feature[:, i:i+8*ny:2, j:j+8*nx:2]
        return a.reshape(3, 4, ny, 4, nx)
    def dot(a, b):
        return np.einsum("iaybx,iaybx->ab", a, b)
    target = samples(g, i0, j0)
    energy = dot(target, target)
    result = np.empty((4, 4, 3, 3))
    for iy, y in enumerate((-2, 0, 2)):
        for ix, x in enumerate((-2, 0, 2)):
            source = samples(f, i0+dy+y, j0+dx+x)
            scale = np.sqrt(energy*dot(source, source))
            result[:, :, iy, ix] = sign*dot(source, target)/np.maximum(scale, 1.e-8)
    return result


def _refine(table):
    """Subpixel paraboloid, once complete and once excluding each quadrant."""
    pooled = table.sum(axis=(0, 1))
    quadrants = table.reshape(2, 2, 2, 2, 3, 3).sum(axis=(1, 3)).reshape(4, 3, 3)
    q = np.concatenate((pooled[None]/16., (pooled - quadrants)/12.))
    # Samples are at -2, 0 and +2 native pixels along each axis.
    center = q[:, 1, 1]
    gx = (q[:, 1, 2] - q[:, 1, 0])/4.
    gy = (q[:, 2, 1] - q[:, 0, 1])/4.
    a = (2*center - q[:, 1, 2] - q[:, 1, 0])/4.
    c = (2*center - q[:, 2, 1] - q[:, 0, 1])/4.
    b = (q[:, 0, 2] + q[:, 2, 0] - q[:, 2, 2] - q[:, 0, 0])/16.
    radius = np.hypot(a-c, 2*b)
    lo, hi = (a+c-radius)/2, (a+c+radius)/2
    if np.any(lo <= 1.e-4) or np.any(lo < .035*hi):
        return None
    det = a*c - b*b
    offset = np.column_stack(((c*gx - b*gy)/det, (a*gy - b*gx)/det))
    return offset, float(min(lo/hi))


def _match(i, j, features, prepared, grid):
    dy, dx, peak, gap, polarity, boundary = _peak(prepared[i], prepared[j], grid)
    info = dict(i=i, j=j, peak=peak, gap=gap, polarity=polarity, coarse_px=[dx, dy])
    def reject(reason):
        info.update(used=False, rejection=reason)
        return info, None
    if peak < .20:
        return reject("low_correlation")
    if boundary:
        return reject("limit_of_overlap")
    if gap < max(.025, .05*peak):
        return reject("competing_shift")
    table = _tiles(features[i], features[j], dy, dx, polarity)
    scores = table[:, :, 1, 1]
    support = int(np.count_nonzero(scores >= .12))
    median = float(np.median(scores))
    info.update(supported_tiles=support, median_tile=median)
    if support < 8 or median < .16:
        return reject("regional_disagreement")
    subpixel = _refine(table)
    if subpixel is None:
        return reject("unresolved_axis")
    correction, ratio = subpixel
    spread = float(np.linalg.norm(correction[1:]-correction[0], axis=1).max())
    info.update(curvature_ratio=ratio, spread_px=spread)
    if np.any(abs(correction) > 2.25) or spread > 1.5:
        return reject("unstable_subpixel_peak")
    estimates = correction + [dx, dy]
    strength = max(.10, min(1., median)*support/16.*min(1., gap/.10)/(1.+spread**2))
    info.update(used=True, weight=strength, shift_px=estimates[0].tolist())
    return info, estimates


def _links(n, pairs):
    """Identify only the bridges needed to display a disconnected estimate."""
    groups = np.arange(n)
    for i, j in pairs:
        groups[groups == groups[j]] = groups[i]
    missing = []
    for i in range(n-1):
        if groups[i] != groups[i+1]:
            missing.append((i, i+1))
            groups[groups == groups[i+1]] = groups[i]
    return missing


def _fit(A, estimates, weights):
    """Cauchy reweighted graph with a graduated initial scale in pixels."""
    y = estimates[:, 0, :]
    w = weights.copy()
    for scale in (6., 3., 1.5, 1., 1., 1., 1.):
        weighted = A.T*w
        fitted = np.linalg.solve(weighted @ A, weighted @ y)
        r2 = np.sum((A @ fitted - y)**2, axis=1)
        w = weights*np.maximum(1.e-5, 1./(1.+r2/scale**2))
    weighted = A.T*w
    P = np.linalg.solve(weighted @ A, weighted)
    paths = (P @ estimates.reshape(len(A), -1)).reshape(A.shape[1], 5, 2)
    paths = np.concatenate((np.zeros((1, 5, 2)), paths))
    residual = A @ paths[1:, 0] - y
    return paths, residual, P


def _redundant(A, mask):
    B = A[mask]
    if len(B) < A.shape[1] or np.linalg.matrix_rank(B) < A.shape[1]:
        return False, False
    P = np.linalg.solve(B.T @ B, B.T)
    leverage = np.einsum("ij,ji->i", B, P)
    return True, bool(np.max(leverage) < 1.-1.e-7)


def _variants(paths, A, residual, P, count):
    """Fixed robust weights. Exact link deletion for that weighted graph."""
    yield from paths[:, 1:].transpose(1, 0, 2)
    leverage = np.einsum("ij,ji->i", A, P)
    for j in range(count):
        if leverage[j] < 1.-1.e-7:
            v = paths[:, 0].copy()
            v[1:] += np.outer(P[:, j], residual[j])/(1.-leverage[j])
            yield v


def _chain(audit, central, size, pixel):
    """Descriptor-only ablation. Never fill a locally declined neighbor."""
    neighbors = [v for v in audit if v["j"]-v["i"] == 1]
    missing = [v["i"] for v in neighbors if not v["used"]]
    if missing:
        return dict(complete=False, missing_after=missing, area_um2=None)
    delta = np.asarray([v["shift_px"] for v in neighbors])
    chain = np.vstack(([0., 0.], delta.cumsum(0)))
    return dict(complete=True, missing_after=[], shifts_px=chain.tolist(),
                area_um2=_geometry(chain*pixel, size)[0],
                max_difference_px=float(np.linalg.norm(chain-central, axis=1).max()))


def register(height, field_um=(2., 2.)):
    """Infer the scan union using height frames only, without an endpoint map.

    Always inspect 'accepted'. If false, 'area_um2' and 'shifts_px' are
    non-operational sensitivity estimates. A phase-only link may then
    connect components for visualization and is never accepted as evidence.
    """
    z, size, pixel = _input(height, field_um)
    n = len(z)
    features = [_features(x) for x in z]
    grid = _grid(*features[0][0, 6:-6:2, 6:-6:2].shape)
    prepared = [_prepare(f, grid) for f in features]
    candidates = sorted({(i, i+lag) for lag in (1, 2, 4, 8, 16)
                         for i in range(n-lag)} | {(0, n-1)})
    pairs, estimates, quality, audit = [], [], [], []
    for i, j in candidates:
        info, change = _match(i, j, features, prepared, grid)
        audit.append(info)
        if change is not None:
            pairs.append((i, j))
            estimates.append(change)
            quality.append(info["weight"])
    real = len(pairs)
    fallback = _links(n, pairs)
    reasons = []
    if fallback:
        reasons.append("disconnected_texture_matches")
        phase = _phase(z)[0]
        for i, j in fallback:
            pairs.append((i, j))
            estimates.append(np.tile(phase[j]-phase[i], (5, 1)))
            quality.append(.1)
    A = np.zeros((len(pairs), n))
    rows = np.arange(len(pairs))
    A[rows, [i for i, j in pairs]] = -1.
    A[rows, [j for i, j in pairs]] = 1.
    A = A[:, 1:]  # first field origin is the sole positional gauge
    paths, residual, P = _fit(A, np.asarray(estimates), np.asarray(quality))
    error = np.linalg.norm(residual[:real], axis=1)
    supported = error <= 1.5
    connected, redundant = _redundant(A[:real], supported)
    if not connected and not fallback:
        reasons.append("inconsistent_texture_links")
    if connected and not redundant:
        reasons.append("single_link_dependency")
    if real and np.mean(~supported) > .10:
        reasons.append("excess_link_disagreement")
    degree = abs(A[:real][supported]).sum(axis=0)
    first_degree = sum(i == 0 and bool(ok) for (i, _), ok in zip(pairs, supported))
    for item, err in zip((v for v in audit if v["used"]), error):
        item.update(residual_px=float(err), consistent=bool(err <= 1.5))
    direct = next((v for v in audit if v["i"] == 0 and v["j"] == n-1), None)
    details = dict(method="multiscale_translation_graph", reliability_checked=True,
                   attempted_links=len(audit), used_links=real,
                   consistent_links=int(supported.sum()), redundant=redundant,
                   fallback_links=[list(pair) for pair in fallback],
                   degree=[int(first_degree), *degree.astype(int).tolist()],
                   residual_p90_px=float(np.quantile(error, .90)) if real else None,
                   direct_end_residual_px=direct.get("residual_px") if direct else None,
                   adjacent_only=_chain(audit, paths[:, 0], size, pixel),
                   link_audit=audit)
    return _report(paths[:, 0], size, pixel, reasons, details,
                   _variants(paths, A, residual, P, real))
