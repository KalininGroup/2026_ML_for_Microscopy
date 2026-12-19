"""Frozen repeat-only line-time correction for translational AFM drift.

Requires the unmodified Study 12 registration.py alongside this file.
No file access, observed endpoint, sample identity or target area. Field
origins refer to scan centers and preserve native (column, row) axes.
"""
import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import map_coordinates

import registration as r12


def _inputs(height, directions, field_um):
    z, size, pixel = r12._input(height, field_um)
    if len(directions) != len(z) or any(x not in ("Up", "Down") for x in directions):
        raise ValueError("Supply Up or Down for each frame in acquisition order")
    sign = np.array([1 if x == "Up" else -1 for x in directions])
    # Same row-wise linear leveling as the development phase control.
    x = np.arange(z.shape[2]) - .5*(z.shape[2]-1)
    leveled = z-z.mean(2, keepdims=True) - ((z @ x)/(x @ x))[:, :, None]*x
    return leveled, sign, size, pixel


def _anchors(z, sign):
    """Only nearest equal-direction visits at lag one or two are eligible."""
    features = [r12._features(frame) for frame in z]
    grid = r12._grid(*features[0][0, 6:-6:2, 6:-6:2].shape)
    prep = [r12._prepare(f, grid) for f in features]
    audit, pairs, shifts, previous = [], [], [], {}
    for j, s in enumerate(sign):
        i = previous.get(s)
        previous[s] = j
        if i is None or j-i > 2:
            continue
        info, estimate = r12._match(i, j, features, prep, grid)
        audit.append(info)
        if estimate is not None:
            pairs.append((i, j))
            shifts.append(estimate[0])
    return pairs, np.asarray(shifts, float).reshape(-1, 2), audit


def _increments(n, pairs, shifts):
    """Split each displacement evenly, averaging any overlapping estimates."""
    steps = np.zeros((n-1, 2))
    votes = np.zeros(n-1, dtype=int)
    for (i, j), delta in zip(pairs, shifts):
        steps[i:j] += delta/(j-i)
        votes[i:j] += 1
    seen = np.flatnonzero(votes)
    if len(seen):
        steps[seen] /= votes[seen, None]
        missing = np.flatnonzero(votes == 0)
        for k in range(2):
            # Linear interpolation. At each end continue the nearest velocity.
            steps[missing, k] = np.interp(missing, seen, steps[seen, k])
    return steps, votes


def _path(steps):
    return np.vstack(([0., 0.], np.cumsum(steps, axis=0)))


def _simple(n, seeds, size, pixel):
    pairs, shifts, audit = seeds
    steps, votes = _increments(n, pairs, shifts)
    reasons = [] if pairs else ["no_equal_direction_match"]
    return r12._report(_path(steps), size, pixel, reasons,
        dict(method="equal_direction_midpoints", reliability_checked=False,
             seed_count=len(pairs), step_votes=votes.tolist(),
             interpolated_or_extrapolated_after=np.flatnonzero(votes == 0).tolist(),
             anchor_audit=audit))


def _clock(sign, seeds, shape):
    """Infer motion per raster from line-time-separated equal-direction anchors.

    A feature at row y of j appears at y+dy of i. Their elapsed time in
    raster periods is (j-i) - s_i*dy/H when s_j == s_i. This correction
    would be missed by treating the two rasters as instantaneous images.
    """
    pairs, shifts, _ = seeds
    n = len(sign)
    h, w = shape
    mids, rates = [], []
    alternating = np.mean(np.diff(sign) != 0) > .5
    for (i, j), delta in zip(pairs, shifts):
        # In an alternating series, consecutive equal directions may
        # straddle an unsaved reverse pass. Do not assume a one-frame gap.
        if alternating and j-i == 1:
            continue
        elapsed = j-i - sign[i]*delta[1]/h
        if elapsed > .30:
            rates.append(delta/elapsed)
            mids.append((i+j)/2)
    velocity = np.zeros((n, 2))
    distance = []
    if mids:
        t, v = np.asarray(mids), np.asarray(rates)
        for k in range(n):
            nearest = np.argsort(abs(t-k), kind="stable")[:5]
            distance.append(float(min(abs(t-k))))
            u, y = t[nearest], v[nearest]
            # Local Theil-Sen velocity slope. Never extend a trend beyond
            # the supporting midpoints. Tiny samples use a constant median.
            a, b = np.triu_indices(len(u), 1)
            distinct = u[a] != u[b]
            a, b = a[distinct], b[distinct]
            if len(a) >= 3:
                rate = np.median((y[b]-y[a])/(u[b]-u[a])[:, None], axis=0)
                rate = np.clip(rate, [-.02*w, -.02*h], [.02*w, .02*h])
                y = y + (np.clip(k, u.min(), u.max())-u)[:, None]*rate
            velocity[k] = np.median(y, axis=0)
    limit = .4*np.array([w, h])
    clipped = bool(np.any(abs(velocity) > limit))
    return np.clip(velocity, -limit, limit), dict(
        count=len(mids), midpoint=mids, rates_px_per_scan=np.asarray(rates).tolist(),
        max_distance_frames=max(distance) if distance else None,
        saturated=clipped, alternating=bool(alternating))


def _rectify(frame, sign, velocity):
    """Reverse the affine warp about mid-scan, retaining a validity mask."""
    h, w = frame.shape
    center = .5*(h-1)
    y, x = np.indices((h, w), dtype=float)
    tau = (y-center)/(h + sign*velocity[1])
    source_y = center + h*tau
    source_x = x - sign*velocity[0]*tau
    valid = ((source_y >= 5) & (source_y <= h-6)
             & (source_x >= 5) & (source_x <= w-6))
    valid[:5] = valid[-5:] = False
    valid[:, :5] = valid[:, -5:] = False
    warped = map_coordinates(frame, (source_y, source_x), order=1,
                             mode="nearest", prefilter=False)
    return warped, valid


def _transforms(frame, sign, velocity):
    warped, valid = _rectify(frame, sign, velocity)
    features = r12._features(warped)[:, ::2, ::2]
    mask = valid[::2, ::2].astype(np.float32)
    h, w = mask.shape
    features *= mask
    stack = np.concatenate((features, np.sum(features**2, axis=0, keepdims=True),
                            mask[None]))
    # Alternate eighths of the rectified slow axis. In each fit the
    # *query* uses only its own four strips, the search map is common.
    strips = ((np.arange(h)*8//h) % 2 == 0)[:, None]
    whole = rfft2(stack, s=(2*h, 2*w), workers=1)
    even = rfft2(stack*strips, s=(2*h, 2*w), workers=1)
    return whole, even, (int(mask[strips[:, 0]].sum()), int(mask[~strips[:, 0]].sum()))


def _lags(shape):
    v = []
    for length in shape:
        half = int(.55*((length+1)//2))
        v.append(np.arange(-half, half+1))
    return v


def _surface(search, query, lags):
    """Nonwrapping dot product, two overlap energies and shared pixel count."""
    y, x = lags
    other = query.conj()
    product = np.stack((np.sum(search[:3]*other[:3], axis=0),
                        search[3]*other[4], search[4]*other[3], search[4]*other[4]))
    corr = irfft2(product, workers=1)
    return corr[:, y[:, None], x[None, :]]


def _peak(surface, count, lags):
    """Fit a signed contrast match and check curvature in both directions."""
    corr, e1, e2, shared = surface
    overlap = np.clip(shared/max(count, 1), 0., 1.)
    denom = np.sqrt(np.maximum(e1, 0.)*np.maximum(e2, 0.))
    score = np.zeros_like(denom)
    np.divide(abs(corr), denom, out=score,
              where=(denom > max(1.e-6, denom.max()*1.e-5)) & (overlap >= .36))
    score *= overlap**.10
    y, x = divmod(int(score.argmax()), score.shape[1])
    top = float(score[y, x])
    data = dict(peak=top, overlap=float(overlap[y, x]))
    if (top < .12 or x in (0, score.shape[1]-1) or y in (0, score.shape[0]-1)
            or overlap[y, x] < .40):
        return data, None
    q = score[y-1:y+2, x-1:x+2].astype(float)
    dy, dx = lags
    score[(dy[:, None]-dy[y])**2 + (dx[None, :]-dx[x])**2 <= 9] = 0.
    gap = top-float(score.max())
    polarity = 1 if corr[y, x] >= 0. else -1
    data.update(gap=gap, polarity=polarity)
    if gap < .01:
        return data, None
    # Native spacing of this stencil is two pixels.
    a = (2*top-q[1, 2]-q[1, 0])/4
    c = (2*top-q[2, 1]-q[0, 1])/4
    b = (q[0, 2]+q[2, 0]-q[0, 0]-q[2, 2])/16
    radius = np.hypot(a-c, 2*b)
    lo, hi = .5*(a+c-radius), .5*(a+c+radius)
    if lo < 1.e-4 or lo < .035*hi:
        return data, None
    gx, gy = (q[1, 2]-q[1, 0])/4, (q[2, 1]-q[0, 1])/4
    delta = np.array([c*gx-b*gy, a*gy-b*gx])/(a*c-b*b)
    if np.max(abs(delta)) > 2.25:
        return data, None
    shift = 2*np.array([dx[x], dy[y]]) + delta
    data.update(curvature_ratio=float(lo/hi), shift_px=shift.tolist())
    return data, shift


def _match(search, target, lags):
    whole, even, counts = target
    first = _surface(search, even, lags)
    second = _surface(search, whole-even, lags)
    full, shift = _peak(first+second, sum(counts), lags)
    a, u = _peak(first, counts[0], lags)
    b, v = _peak(second, counts[1], lags)
    info = dict(full=full, even=a, odd=b, used=False)
    if shift is None or full["peak"] < .17 or full["gap"] < .02:
        info["reason"] = "insufficient_full_match"
    elif u is None or v is None:
        info["reason"] = "ambiguous_strips"
    elif a["polarity"] != b["polarity"] or a["polarity"] != full["polarity"]:
        info["reason"] = "incompatible_polarity"
    else:
        separation = float(np.linalg.norm(u-v))
        info["strip_difference_px"] = separation
        if max(separation, np.linalg.norm(u-shift), np.linalg.norm(v-shift)) > 4.:
            info["reason"] = "incompatible_strips"
        else:
            info.update(used=True, weight=full["peak"]/(1.+.25*separation**2))
            return info, np.stack((shift, u, v))
    return info, None


def _solve(n, pairs, observations, quality, prior):
    """Fit increments. The prior fills only null directions if disconnected."""
    A = np.zeros((len(pairs), n-1))
    for k, (i, j) in enumerate(pairs):
        A[k, i:j] = 1.
    if not pairs:
        return np.repeat(_path(prior)[:, None], 3, axis=1), np.zeros(0), 0
    target = np.asarray(observations).reshape(len(pairs), 6)
    base = np.tile(prior, (1, 3))
    centered = target-A @ base
    weights = np.asarray(quality)
    robust = weights.copy()
    for scale in (6., 3., 2., 2., 2.):
        root = np.sqrt(robust)[:, None]
        solution = base + np.linalg.lstsq(root*A, root*centered, rcond=None)[0]
        residual = np.linalg.norm(A @ solution[:, :2]-target[:, :2], axis=1)
        robust = weights*np.maximum(1.e-4, 1./(1.+(residual/scale)**2))
    paths = np.zeros((n, 3, 2))
    paths[1:] = np.cumsum(solution.reshape(n-1, 3, 2), axis=0)
    inliers = residual <= 3.
    rank = int(np.linalg.matrix_rank(A[inliers])) if inliers.any() else 0
    return paths, residual, rank


def _candidate(z, sign, size, pixel, seeds):
    n, h, w = z.shape
    velocity, clock = _clock(sign, seeds, (h, w))
    lags = _lags((h, w))
    audit, pairs, estimates, quality = [], [], [], []
    memory = []
    for j in range(n):
        target = _transforms(z[j], sign[j], velocity[j])
        for i, search in memory:
            info, observation = _match(search, target, lags)
            info.update(i=i, j=j)
            audit.append(info)
            if observation is not None:
                pairs.append((i, j))
                estimates.append(observation)
                quality.append(info["weight"])
        memory = memory[-1:] + [(j, target[0])]

    seed_pairs, seed_shifts, anchor_audit = seeds
    # For disconnected diagnostic paths only, approximately move each
    # same-direction raw shift to mid-scan, and interpolate in time.
    center_shifts = seed_shifts.copy()
    for k, (i, j) in enumerate(seed_pairs):
        center_shifts[k] += sign[i]*velocity[i]*seed_shifts[k, 1]/h
    fallback, _ = _increments(n, seed_pairs, center_shifts)
    paths, residual, rank = _solve(n, pairs, estimates, quality, fallback)
    for item, err in zip((v for v in audit if v["used"]), residual):
        item.update(residual_px=float(err), consistent=bool(err <= 3.))
    switches = int(np.count_nonzero(np.diff(sign)))
    witnessed = sum(j == i+1 and sign[i] != sign[j] and err <= 3.
                    for (i, j), err in zip(pairs, residual))
    delta = np.linalg.norm(paths[:, 1]-paths[:, 2], axis=1)
    areas = [r12.rectangle_union(p*pixel, size) for p in paths.transpose(1, 0, 2)]
    span = (max(areas)-min(areas))/areas[0]
    reasons = []
    if clock["count"] < 3 or clock["max_distance_frames"] > 5.:
        reasons.append("insufficient_line_velocity_anchors")
    if clock["saturated"]:
        reasons.append("line_velocity_out_of_range")
    if rank < n-1:
        reasons.append("unresolved_frame_positions")
    if len(pairs) and np.mean(residual > 3.) > .15:
        reasons.append("inconsistent_graph")
    if 2*witnessed < switches:
        reasons.append("insufficient_opposite_direction_support")
    if max(delta) > .08*min(h, w) or span > .12:
        reasons.append("unstable_strip_paths")
    details = dict(method="line_time_strips", reliability_checked=True,
                   direction_convention="Up=+row, Down=-row",
                   clock=clock, line_velocity_px_per_scan=velocity.tolist(),
                   attempted_links=len(audit), used_links=len(pairs),
                   consistent_links=int(np.count_nonzero(residual <= 3.)),
                   rank=rank, required_rank=n-1, switches=switches,
                   consistent_switch_links=int(witnessed), area_variants_um2=areas,
                   max_strip_path_difference_px=float(max(delta)),
                   relative_area_span=float(span),
                   strip_origins_um=[(paths[:, k]*pixel).tolist() for k in (1, 2)],
                   anchor_audit=anchor_audit, link_audit=audit)
    result = r12._report(paths[:, 0], size, pixel, reasons, details)
    # The generic report has no graph-deletion variants. Use the two
    # conditional strip fits for this reader's stated sensitivity check.
    details.update(sensitivity_paths=2, relative_area_span=float(span),
                   max_sensitivity_px=float(np.linalg.norm(
                       paths[:, 1:]-paths[:, :1], axis=2).max()))
    result["area_sensitivity_um2"] = [min(areas), max(areas)]
    return result


def run_all(height, directions, field_um=(2., 2.)):
    """Paired primary and controls. Each receives only ordered small rasters."""
    z, sign, size, pixel = _inputs(height, directions, field_um)
    seeds = _anchors(z, sign)
    return dict(candidate=_candidate(z, sign, size, pixel, seeds),
                equal_direction=_simple(len(z), seeds, size, pixel),
                leveled_phase=r12.phase_baseline(z, size))


def register(height, directions, field_um=(2., 2.)):
    """Return the primary candidate including any reason to abstain."""
    z, sign, size, pixel = _inputs(height, directions, field_um)
    return _candidate(z, sign, size, pixel, _anchors(z, sign))


def equal_direction(height, directions, field_um=(2., 2.)):
    """Same-direction midpoint interpolation without within-frame correction."""
    z, sign, size, pixel = _inputs(height, directions, field_um)
    return _simple(len(z), _anchors(z, sign), size, pixel)


def leveled_phase(height, directions, field_um=(2., 2.)):
    """Unchanged Study 12 row-leveled adjacent phase correlation."""
    z, _, size, _ = _inputs(height, directions, field_um)
    return r12.phase_baseline(z, size)
