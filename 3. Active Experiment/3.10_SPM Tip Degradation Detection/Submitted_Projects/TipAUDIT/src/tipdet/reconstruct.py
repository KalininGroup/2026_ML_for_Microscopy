"""Phase 4 reconstruction: tip radius per line and an estimate of the true surface.

Both are produced once, after the last line (the detector's finalize()), from lines the
detector has already been handed. Nothing here is used to raise the alarm.

    radius = fit_radius_curve(log_radius_per_line, alarm_line, first_possible_onset)
    surface = reconstruct_surface(trace, retrace, radius, pixel_size_nm)
"""

import numpy as np

NOMINAL_RADIUS_NM = 2.0
RAMP_LENGTHS = (1, 16, 32, 64, 128, 224, 400)      # lines from sharp to fully blunt; 1 = a step
RADIUS_GRID = np.geomspace(NOMINAL_RADIUS_NM, 45.0, 28)


def fit_radius_curve(log_radius, alarm_line, first_onset, context=33, nominal=NOMINAL_RADIUS_NM):
    """Turn the network's noisy per-line radius guesses into one simple curve.

    Model: the radius is nominal up to some line y0, grows linearly over L lines to a
    final value R, and stays there. L = 1 is an abrupt fracture, a long L is gradual
    blunting. y0 (anywhere between the first possible onset and the alarm), L and R are
    chosen to fit the per-line guesses with the smallest mean absolute error.
    Without an alarm the radius stays nominal.
    """
    n = len(log_radius)
    out = np.full(n, nominal, dtype=np.float64)
    if alarm_line is None or alarm_line < 0:
        return out
    guess = np.exp(np.asarray(log_radius, dtype=np.float64))
    if first_onset > context + 5:
        # Each scan is its own control: the start-up lines must read as the nominal radius.
        guess = guess * np.clip(nominal / np.median(guess[context:first_onset]), 0.3, 1.5)
    guess = np.clip(guess, nominal, RADIUS_GRID[-1])
    lines = np.arange(first_onset, n)
    target = guess[first_onset:]
    best = (np.inf, None)
    starts = sorted(set(range(first_onset, alarm_line + 1, 8)) | {alarm_line, max(first_onset, alarm_line - 1)})
    for y0 in starts:
        for length in RAMP_LENGTHS:
            shape = np.clip((lines - y0 + 1) / length, 0.0, 1.0)          # 0 before y0, 1 once blunt
            model = nominal + (RADIUS_GRID[:, None] - nominal) * shape[None, :]
            cost = np.abs(model - target[None, :]).mean(axis=1)
            j = int(cost.argmin())
            if cost[j] < best[0]:
                best = (float(cost[j]), nominal + (RADIUS_GRID[j] - nominal) * shape)
    out[first_onset:] = best[1]
    return out


# --- surface ------------------------------------------------------------------------------

def combine_channels(trace, retrace):
    """One height image from both scan directions.

    After a steep drop the feedback lags and leaves a tail, in opposite directions for
    trace and retrace. The pointwise minimum (after aligning the two lines) drops the tail.
    """
    trace = np.asarray(trace, dtype=np.float64)
    retrace = np.asarray(retrace, dtype=np.float64)
    offset = np.median(trace - retrace, axis=1, keepdims=True)
    return np.minimum(trace, retrace + offset)


def flatten(image, rounds=2):
    """Remove what the microscope adds to every scan: a height offset per line (drift,
    line noise, tilt and bow down the image) and a tilt and bow across the image.

    1. Line offsets from line-to-line differences: neighbouring lines see almost the same
       scene, so the median difference between them (over flat pixels) is the change in
       offset.
    2. Tilt and bow across the image: a parabola fitted to the per-column medians.
    3. Line offsets again, now anchored on the pixels at the most common height (the
       substrate), which removes the slow random walk left by step 1.
    """
    z = np.array(image, dtype=np.float64)
    # Use flat pixels only (substrate, terraces): on a slope the height legitimately
    # changes from line to line and would be mistaken for an offset.
    slope = np.abs(np.gradient(z, axis=1))
    noise = 1.4826 * np.median(np.abs(np.diff(z, axis=1))) / np.sqrt(2.0) + 1e-6
    flat = slope < 2.0 * noise
    flat = flat[1:] & flat[:-1]
    change = np.diff(z, axis=0)
    usable = flat.sum(axis=1) > 0.05 * z.shape[1]
    steps = np.median(change, axis=1)
    steps[usable] = np.nanmedian(np.where(flat, change, np.nan)[usable], axis=1)
    z -= np.concatenate([[0.0], np.cumsum(steps)])[:, None]
    across = np.linspace(-1.0, 1.0, z.shape[1])
    design = np.stack([np.ones_like(across), across, across ** 2], axis=1)
    for _ in range(rounds):
        columns = np.median(z, axis=0)
        keep = np.ones(columns.size, dtype=bool)
        for _ in range(3):                                   # trimmed fit: ignore columns on features
            coefficients = np.linalg.lstsq(design[keep], columns[keep], rcond=None)[0]
            residual = columns - design @ coefficients
            spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep]))) + 1e-6
            keep = np.abs(residual - np.median(residual[keep])) < 3.0 * spread
            if keep.sum() < 0.3 * columns.size:
                keep = np.abs(residual - np.median(residual)) <= np.quantile(np.abs(residual - np.median(residual)), 0.5)
        z -= (design @ coefficients)[None, :]
        # substrate level = most common height; lines are re-anchored on pixels close to it
        noise = 1.4826 * np.median(np.abs(np.diff(z, axis=1))) / np.sqrt(2.0) + 1e-6
        lo, hi = np.quantile(z, [0.01, 0.99])
        counts, edges = np.histogram(z, bins=max(50, int((hi - lo) / noise)), range=(lo, hi))
        smooth = np.convolve(counts, np.ones(5) / 5.0, mode="same")
        level = 0.5 * (edges[smooth.argmax()] + edges[smooth.argmax() + 1])
        near = np.abs(z - level) < 4.0 * noise
        enough = near.sum(axis=1) > 0.15 * z.shape[1]
        offsets = np.zeros(z.shape[0])
        masked = np.where(near, z, np.nan)
        offsets[enough] = np.nanmedian(masked[enough], axis=1) - level
        z -= offsets[:, None]
    return z


def erode_rows(image, radius_per_line, pixel_size_nm, half_angle_deg=15.0, max_half_width=48):
    """Undo tip broadening: the largest surface that, imaged with these tips, would not
    rise above the measured image (Villarrubia's erosion, with one tip per scan line).

    The tip of each line is the organizers' tip model with that line's radius. Radii are
    rounded down to a few levels so that lines sharing a tip are processed together.
    """
    from simulator.tips import TipState, support_radius_nm, tip_kernel
    image = np.asarray(image, dtype=np.float32)
    ny, nx = image.shape
    relief = float(np.ptp(image))
    levels = np.geomspace(NOMINAL_RADIUS_NM, 45.0, 24)
    # Round DOWN: a tip assumed blunter than it is would carve into the true surface.
    which = np.clip(np.searchsorted(levels, np.asarray(radius_per_line, dtype=np.float64) + 1e-9, side="right") - 1,
                    0, levels.size - 1)
    surface = image.copy()
    for level in np.unique(which):
        rows = np.flatnonzero(which == level)
        state = TipState(radius_nm=float(levels[level]), half_angle_deg=half_angle_deg)
        h = int(min(max_half_width, np.ceil(support_radius_nm(state, max(relief, 1e-3)) / pixel_size_nm)))
        kernel = tip_kernel(state, float(pixel_size_nm), h)
        padded = np.pad(image[rows], ((0, 0), (h, h)), constant_values=np.inf)
        for i, j in np.argwhere(kernel >= -relief):
            v, u = i - h, j - h
            if v == 0 and u == 0:
                continue
            target = rows - v                                  # surface line touched by tip point (v, u)
            ok = (target >= 0) & (target < ny)
            if not ok.any():
                continue
            candidate = padded[ok, h + u:h + u + nx] - kernel[i, j]
            surface[target[ok]] = np.minimum(surface[target[ok]], candidate)
    return surface


def reconstruct_surface(trace, retrace, radius_per_line, pixel_size_nm, denoise=True):
    """Levelled, tip-corrected estimate of the true surface (nm)."""
    from scipy.ndimage import median_filter
    z = flatten(combine_channels(trace, retrace))
    if denoise:
        z = median_filter(z, size=3, mode="nearest")           # erosion would otherwise chase noise dips
    return erode_rows(z, radius_per_line, pixel_size_nm).astype(np.float32)


# --- blind tip reconstruction (Villarrubia 1997) -------------------------------------------

def blind_tip(image, half_width, threshold, max_points=1500, iterations=3):
    """Estimate the tip shape from an image alone.

    Idea: no feature in an image can be sharper than the tip that drew it. Every image
    point therefore gives an upper bound on the tip, and the sharpest features give the
    tightest one. Starting from a completely flat (infinitely blunt) tip, each image point
    carves the estimate down until it is consistent with the whole image. The result is
    an outer bound: the true tip is at least this sharp.

    image      2D heights (nm), all lines drawn by the same tip
    half_width tip support in pixels; the estimate is (2 * half_width + 1) square,
               0 at the apex (centre) and negative elsewhere, like simulator.tips.tip_kernel
    threshold  noise allowance in nm (about 3 standard deviations of the image noise)
    """
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.ndimage import maximum_filter
    image = np.asarray(image, dtype=np.float64)
    h, size = int(half_width), 2 * int(half_width) + 1
    tip = np.zeros((size, size))
    # Useful image points: local maxima that stand out of the noise, and the steepest edges.
    inside = np.zeros(image.shape, dtype=bool)
    if min(image.shape) > 4 * h:
        inside[2 * h:image.shape[0] - 2 * h, 2 * h:image.shape[1] - 2 * h] = True
    if not inside.any():
        return tip                      # image too small to say anything about a tip this wide
    peaks = inside & (image == maximum_filter(image, size=3)) & (image > np.median(image) + threshold)
    gy, gx = np.gradient(image)
    steep = np.where(inside, np.hypot(gy, gx), -1.0)
    rng = np.random.default_rng(0)
    peak_points = np.argwhere(peaks)
    if len(peak_points) > max_points // 2:
        peak_points = peak_points[rng.choice(len(peak_points), max_points // 2, replace=False)]
    n_edge = min(max_points - len(peak_points), int(inside.sum()))
    edge_points = np.column_stack(np.unravel_index(np.argsort(-steep, axis=None)[:min(4 * n_edge, int(inside.sum()))],
                                                   image.shape))
    edge_points = edge_points[rng.choice(len(edge_points), n_edge, replace=False)] if len(edge_points) > n_edge else edge_points
    points = np.concatenate([peak_points, edge_points])
    for _ in range(iterations):
        before = tip.copy()
        for y, x in points:
            window = image[y - 2 * h:y + 2 * h + 1, x - 2 * h:x + 2 * h + 1] - image[y, x]
            # Tip point d can be the contact point only if the apex then stays under the image:
            # image(x' - d) - image(x') >= -tip(d).
            behind = window[h:3 * h + 1, h:3 * h + 1][::-1, ::-1]         # image(x' - d) - image(x')
            allowed = behind + tip >= -threshold
            lifted = np.where(allowed, tip, -np.inf)[::-1, ::-1]
            views = sliding_window_view(window, (size, size))            # views[i, j, m, n] = window[i + m, j + n]
            bound = (views + lifted).max(axis=(2, 3)) + threshold
            np.minimum(tip, bound, out=tip)
        tip[h, h] = 0.0
        if np.abs(tip - before).max() < 1e-3:
            break
    return tip
