"""B - cascade features.  OWNER: B.  Nobody else edits this file.

Task 1 asks for pinned windows, resets and branch energies from experiment and theory side by
side; task 2 wants the same numbers as a matching vector that is robust to the distortions A
cannot fully remove. One implementation serves both - that is why this is one person's job.

The output vector must have fixed length and order across every call (C indexes it positionally).
Features must be computable on a real STM map too, not only on a rendered theory cascade, or
task 3 cannot use them.
"""
import numpy as np
from .interfaces import Features


def prepare_real(didv, bias, nu, emax=40.0, numax=3.8, smooth_mV=6.0):
    """Clean a real STM map before feature extraction (log B-11; candidate, not yet validated).

    Real maps carry a broad energy-dependent background and very bright remote-band regions
    near |nu| = 4 that outshine the cascade, so the tracker follows them instead (B-11).
      1. crop to |bias| <= emax mV and |nu| <= numax, sort columns by nu
      2. subtract each row's median over gate (energy-dependent background)
      3. subtract a Gaussian-smoothed copy along bias (keeps peaks narrower than ~smooth_mV)
      4. clip negatives to 0
    For Task 1 the same function must be applied to theory renders too, so both are measured
    identically. Returns (didv, bias, nu).
    """
    from scipy.ndimage import gaussian_filter1d
    didv, bias, nu = np.asarray(didv, float), np.asarray(bias, float), np.asarray(nu, float)
    o = np.argsort(nu)
    didv, nu = didv[:, o], nu[o]
    rows, cols = np.abs(bias) <= emax, np.abs(nu) <= numax
    didv, bias, nu = didv[rows][:, cols], bias[rows], nu[cols]
    didv = didv - np.median(didv, axis=1, keepdims=True)
    didv = didv - gaussian_filter1d(didv, smooth_mV / abs(np.median(np.diff(bias))), axis=0)
    return np.clip(didv, 0, None), bias, nu


def prepare_curvature(didv, bias, nu, emax=40.0, numax=3.8, smooth_mV=2.0):
    """Second, independent cleaning of a map: curvature along bias (log B-19).

    STM papers sharpen peaks with the negative second derivative. Here:
      1. crop to |bias| <= emax mV and |nu| <= numax, sort columns by nu
      2. smooth each column along bias (Gaussian, smooth_mV) and take -d2/dE2
      3. clip negatives to 0 (keeps peaks, drops valleys and slopes)
    No row-median subtraction and no high-pass, so it shares no step with prepare_real beyond
    the crop. Used to check that results do not depend on how the map was cleaned.
    """
    from scipy.ndimage import gaussian_filter1d
    didv, bias, nu = np.asarray(didv, float), np.asarray(bias, float), np.asarray(nu, float)
    o = np.argsort(nu)
    didv, nu = didv[:, o], nu[o]
    rows, cols = np.abs(bias) <= emax, np.abs(nu) <= numax
    didv, bias, nu = didv[rows][:, cols], bias[rows], nu[cols]
    step = abs(np.median(np.diff(bias)))
    curv = -gaussian_filter1d(didv, smooth_mV / step, axis=0, order=2)
    return np.clip(curv, 0, None), bias, nu


def band_energy_per_column(didv, bias, method="track", reset_cost=0.5, slide_cost=0.03,
                           up_cost=0.1, up_tol=3.0):
    """For each column (one filling nu), the energy in mV of the band. (n_gate,) array.

    didv (n_bias, n_gate), bias (n_bias,) in mV.

    method="argmax": v1 (log B-3), the brightest row per column. Flips between two equally
    bright bands where an old branch fades out while a new one comes in.

    method="track" (default, log B-4): follow ONE band through the columns with dynamic
    programming (Viterbi). The path collects each column's brightness (scaled so every
    column's max is 1) and pays for moving between columns:
      * sliding down by x mV costs slide_cost * x          (the normal sawtooth slope)
      * moving up by x <= up_tol mV costs up_cost * x       (small wiggles / noise)
      * moving up by more than up_tol costs reset_cost      (one reset, any size)
    A flip between two bands needs two expensive moves, a real reset only one, so the path
    switches once instead of flickering.
    """
    didv, bias = np.asarray(didv, float), np.asarray(bias, float)
    if method == "argmax":
        return bias[np.argmax(didv, axis=0)]
    if method != "track":
        raise ValueError(f"unknown method {method!r}")

    # brightness per column, scaled to [0, 1] so dim and bright columns count equally
    b = np.clip(didv, 0, None)
    b = b / np.maximum(b.max(axis=0, keepdims=True), 1e-300)

    # cost[i, k] = price of going from energy bias[i] in one column to bias[k] in the next
    step = bias[None, :] - bias[:, None]                 # >0 means moving up
    cost = np.where(step <= 0, slide_cost * -step,
                    np.where(step <= up_tol, up_cost * step, reset_cost))

    n_bias, n_col = b.shape
    score = b[:, 0].copy()                               # best total ending at each energy
    came_from = np.zeros((n_bias, n_col), dtype=int)
    for j in range(1, n_col):
        options = score[:, None] - cost                  # [from, to]
        came_from[:, j] = np.argmax(options, axis=0)
        score = options[came_from[:, j], np.arange(n_bias)] + b[:, j]

    # walk back from the best end point to recover the path
    rows = np.empty(n_col, dtype=int)
    rows[-1] = np.argmax(score)
    for j in range(n_col - 1, 0, -1):
        rows[j - 1] = came_from[rows[j], j]
    return bias[rows]


def _peaks(column, rel_height=0.15, prominence=0.1):
    """Row indices of the visible bands in one column (brightness scaled to max 1)."""
    from scipy.signal import find_peaks
    c = np.clip(column, 0, None)
    c = c / max(c.max(), 1e-300)
    rows, _ = find_peaks(c, height=rel_height, prominence=prominence)
    return rows


def _follow(didv, bias, col, energy, step, lo, hi):
    """Follow a branch column by column (col += step) while a peak exists in [energy+lo, energy+hi].
    Returns (last column where the branch was still visible, its energy there in mV)."""
    while 0 <= col + step < didv.shape[1]:
        rows = _peaks(didv[:, col + step])
        e = bias[rows]
        ok = (e >= energy + lo) & (e <= energy + hi)
        if not ok.any():
            break
        col += step
        energy = e[ok][np.argmin(np.abs(e[ok] - energy))]
    return col, energy


def find_branches(didv, bias, nu, slide_rate=100.0, tol=3.0, max_gap_nu=0.06, min_len_nu=0.15):
    """Every visible branch, not just one tracked path (log B-15).

    Per column, all peaks (_peaks). Peaks are linked into branches column by column: a branch at
    energy E continues to a peak in the next column within [E - slide_rate*dnu - tol, E + tol]
    (branches slide down as nu grows; tol absorbs jitter). Nearest-first, each peak used once.
    A branch may skip columns up to max_gap_nu; branches shorter than min_len_nu are dropped.
    Rates are per unit nu, so the same settings work on 75-column and 500-column maps.
    Returns a list of dicts: cols (int array), energies (mV array), start/end column.
    """
    didv, bias, nu = np.asarray(didv, float), np.asarray(bias, float), np.asarray(nu, float)
    n = didv.shape[1]
    peaks = [bias[_peaks(didv[:, j])] for j in range(n)]
    active, done = [], []                       # each: dict(cols=[...], e=[...])
    for j in range(n):
        dnu = nu[j] - nu[j - 1] if j else 0.0
        free = list(peaks[j])
        # longest-running branches pick first, then nearest peak in their window
        for br in sorted(active, key=lambda b: -len(b["cols"])):
            gap = nu[j] - nu[br["cols"][-1]]
            lo = br["e"][-1] - slide_rate * gap - tol
            hi = br["e"][-1] + tol
            cand = [x for x in free if lo <= x <= hi]
            if cand:
                x = min(cand, key=lambda v: abs(v - br["e"][-1]))
                br["cols"].append(j); br["e"].append(x); free.remove(x)
        still = []
        for br in active:
            if br["cols"][-1] == j or nu[j] - nu[br["cols"][-1]] <= max_gap_nu:
                still.append(br)
            else:
                done.append(br)
        active = still + [dict(cols=[j], e=[x]) for x in free]
    done += active
    out = []
    for br in done:
        c = np.array(br["cols"])
        if nu[c[-1]] - nu[c[0]] >= min_len_nu:
            out.append(dict(cols=c, energies=np.array(br["e"]), start=int(c[0]), end=int(c[-1])))
    return sorted(out, key=lambda b: b["start"])


def _resets_from_branches(didv, bias, nu, min_jump=15.0, max_overlap_nu=0.8, merge_nu=0.1, **kw):
    """Reset = a branch appears ABOVE an existing branch by more than min_jump (log B-15).
    Paired with the branch below it that fades closest; position = midpoint of onset and fade
    (same rule as B-5). Unpaired onsets use the onset alone."""
    nu = np.asarray(nu, float)
    brs = find_branches(didv, bias, nu, **kw)
    out = []
    for b in brs:
        s, es = b["start"], b["energies"][0]
        if s == 0:
            continue                                            # starts at the map edge
        below = [o for o in brs if o is not b and o["start"] < s <= o["end"] + 1]
        below = [o for o in below if es - o["energies"][np.searchsorted(o["cols"], s, side="right") - 1] > min_jump]
        if not below:
            continue
        # the branch being replaced: the one that fades closest after the onset
        old = min(below, key=lambda o: abs(nu[o["end"]] - nu[s]))
        f = old["end"]
        e_old_at_s = old["energies"][np.searchsorted(old["cols"], s, side="right") - 1]
        paired = nu[f] - nu[s] <= max_overlap_nu
        pos = (nu[s] + nu[f]) / 2 if paired else nu[s]
        out.append(dict(nu=pos, onset_nu=nu[s], fade_nu=nu[f] if paired else np.nan,
                        width=nu[f] - nu[s] if paired else np.nan, jump_mV=es - e_old_at_s,
                        top_mV=es, bottom_mV=old["energies"][-1] if paired else np.nan,
                        switch_nu=np.nan, top_switch_mV=np.nan, bottom_switch_mV=np.nan))
    out.sort(key=lambda z: z["nu"])
    merged = []
    for z in out:                                               # one reset per place
        if merged and abs(z["nu"] - merged[-1]["nu"]) < merge_nu:
            if z["jump_mV"] > merged[-1]["jump_mV"]:
                merged[-1] = z
        else:
            merged.append(z)
    return merged


def find_resets(didv, bias, nu, min_jump=15.0, max_slide=10.0, up_tol=3.0, method="track"):
    """Resets: where the band jumps back up. Rule chosen in log B-5.

    method="track" (default): from the single tracked band, as below.
    method="branches" (log B-15, candidate): from every visible branch (find_branches); a reset
    is a branch appearing above another by > min_jump. switch_* fields are NaN for this method.

    1. Track the band (band_energy_per_column, method="track").
    2. Every upward step > min_jump mV between columns j and j+1 is one reset.
    3. Branches can overlap (old one fading below while the new one enters above), so the
       switch column is ambiguous. Measure both ends instead:
         onset = first column where the NEW branch is visible (followed backwards from j+1)
         fade  = last column where the OLD branch is visible (followed forwards from j)
       and place the reset at the midpoint of onset and fade.
    With no overlap, onset = j+1 and fade = j, so the reset sits between the two columns.

    Returns a list of dicts: nu, onset_nu, fade_nu, width (fade - onset, >= 0 when overlapping),
    jump_mV (new minus old energy at the switch), top_mV (new branch's energy at its onset),
    bottom_mV (old branch's energy at its fade), and the B-4 switch-column versions switch_nu,
    top_switch_mV, bottom_switch_mV for comparison.
    """
    didv, bias, nu = np.asarray(didv, float), np.asarray(bias, float), np.asarray(nu, float)
    if method == "branches":
        return _resets_from_branches(didv, bias, nu, min_jump=min_jump)
    if method != "track":
        raise ValueError(f"unknown method {method!r}")
    e = band_energy_per_column(didv, bias)
    out = []
    for j in np.where(np.diff(e) > min_jump)[0]:
        # new branch, walking left: energy goes UP by 0..max_slide per column (small dips allowed)
        onset, top = _follow(didv, bias, j + 1, e[j + 1], -1, -up_tol, max_slide)
        # old branch, walking right: energy goes DOWN by 0..max_slide per column
        fade, bottom = _follow(didv, bias, j, e[j], +1, -max_slide, up_tol)
        if out and out[-1]["onset_nu"] == nu[onset] and out[-1]["fade_nu"] == nu[fade]:
            # same branches found again from a nearby up-step (B-11): one reset, keep bigger jump
            if e[j + 1] - e[j] <= out[-1]["jump_mV"]:
                continue
            out.pop()
        out.append(dict(nu=(nu[onset] + nu[fade]) / 2, onset_nu=nu[onset], fade_nu=nu[fade],
                        width=nu[fade] - nu[onset], jump_mV=e[j + 1] - e[j],
                        top_mV=top, bottom_mV=bottom,             # new branch at onset, old at fade
                        switch_nu=(nu[j] + nu[j + 1]) / 2,        # B-4 rule, kept for comparison
                        top_switch_mV=e[j + 1], bottom_switch_mV=e[j]))
    return out


def branch_energies(didv, bias, nu, use="onset_fade", **reset_kw):
    """Branches = teeth of the sawtooth, the stretches between consecutive resets. Log B-7.

    For each branch: top_mV (where it starts, just after a reset), bottom_mV (where it ends, just
    before the next reset), start_nu / end_nu, drop_mV = top - bottom, complete (bounded by a
    reset on both sides; edge branches cut off by the end of the map have NaN for the missing end).
    use="onset_fade" reads the energies where the branches appear / disappear (B-5's onset and
    fade); use="switch" reads them at the tracker's switch columns (B-4).
    """
    r = find_resets(didv, bias, nu, **reset_kw)
    nu = np.asarray(nu, float)
    t, b = ("top_mV", "bottom_mV") if use == "onset_fade" else ("top_switch_mV", "bottom_switch_mV")
    s, f = ("onset_nu", "fade_nu") if use == "onset_fade" else ("switch_nu", "switch_nu")
    # branch k runs from reset k-1 (its top) to reset k (its bottom); the edges are partial
    starts = [(nu[0], np.nan)] + [(x[s], x[t]) for x in r]
    ends = [(x[f], x[b]) for x in r] + [(nu[-1], np.nan)]
    out = []
    for (s_nu, top), (e_nu, bottom) in zip(starts, ends):
        out.append(dict(start_nu=s_nu, end_nu=e_nu, top_mV=top, bottom_mV=bottom,
                        drop_mV=top - bottom, complete=bool(np.isfinite(top) and np.isfinite(bottom))))
    return out


def find_pinned_windows(didv, bias, nu, tol=5.0, min_cols=2, min_jump=15.0):
    """Pinned windows: runs of >= min_cols columns where the tracked band is within +-tol mV of 0.

    A window never spans a reset (an upward step > min_jump mV). Rule and tol=5 chosen in log B-6.
    Returns a list of dicts: start_nu, end_nu, width, center_nu, slope (mV per unit nu, from a
    straight-line fit; pinned bands are flatter than sliding ones), n_cols.
    """
    bias, nu = np.asarray(bias, float), np.asarray(nu, float)
    e = band_energy_per_column(didv, bias)
    near = np.abs(e) <= tol
    breaks = set(np.where(np.diff(e) > min_jump)[0] + 1)   # a new run must start after a reset

    out, start = [], None
    for j in range(len(e) + 1):
        inside = j < len(e) and near[j] and not (start is not None and j in breaks)
        if inside and start is None:
            start = j
        elif not inside and start is not None:
            idx = np.arange(start, j)
            if len(idx) >= min_cols:
                slope = np.polyfit(nu[idx], e[idx], 1)[0]
                out.append(dict(start_nu=nu[start], end_nu=nu[j - 1], width=nu[j - 1] - nu[start],
                                center_nu=(nu[start] + nu[j - 1]) / 2, slope=slope, n_cols=len(idx)))
            start = j if (j < len(e) and near[j]) else None
    return out


# Where resets cluster across all 86 theory cascades (noise-free renders, log B-8). One vector
# slot per cluster; slot edges halfway between neighbouring centres.
RESET_CENTRES = np.array([-3.4, -2.5, -1.4, 0.0, 1.3, 2.4, 3.3])
_RESET_EDGES = np.r_[-np.inf, (RESET_CENTRES[:-1] + RESET_CENTRES[1:]) / 2, np.inf]
_WINDOW_EDGES = np.r_[-np.inf, RESET_CENTRES, np.inf]      # windows sit between resets: 8 gaps
_RESET_FIELDS = ("nu", "top_mV", "bottom_mV", "width")
_WINDOW_FIELDS = ("center_nu", "width")


def _slot(values, key, edges, score):
    """Put each item in the slot its `key` falls into; on a collision keep the higher `score`.
    Returns (list of item-or-None per slot, number of items dropped by collisions)."""
    slots, dropped = [None] * (len(edges) - 1), 0
    for v in values:
        k = int(np.searchsorted(edges, v[key], side="right") - 1)
        if slots[k] is None or score(v) > score(slots[k]):
            dropped += slots[k] is not None
            slots[k] = v
        else:
            dropped += 1
    return slots, dropped


def feature_names():
    """Labels of Features.vector, in order. Same for every call."""
    names = [f"reset{k}_{f}" for k in range(len(RESET_CENTRES)) for f in _RESET_FIELDS]
    names += [f"window{k}_{f}" for k in range(len(_WINDOW_EDGES) - 1) for f in _WINDOW_FIELDS]
    return tuple(names + ["n_resets", "n_windows"])


def features(didv, bias, nu) -> Features:
    """didv (n_bias, n_gate), bias (n_bias,) in mV, nu (n_gate,) from AxisFit.nu(gate).

    vector: 46 numbers, fixed order (see feature_names()). Layout chosen in log B-8:
      7 reset slots (one per cluster in RESET_CENTRES) x (nu, top_mV, bottom_mV, width)
      8 window slots (gaps between those clusters) x (center_nu, width)
      n_resets, n_windows
    A slot with nothing in it is NaN, so a missing reset never shifts the others. If two resets
    land in one slot the bigger jump is kept; if two windows do, the wider one.
    parts: the full readable lists for task-1 figures, plus how many items collisions dropped.
    """
    resets = find_resets(didv, bias, nu)
    windows = find_pinned_windows(didv, bias, nu)
    branches = branch_energies(didv, bias, nu)

    r_slots, r_drop = _slot(resets, "nu", _RESET_EDGES, lambda z: z["jump_mV"])
    w_slots, w_drop = _slot(windows, "center_nu", _WINDOW_EDGES, lambda z: z["width"])
    vec = [np.nan if z is None else float(z[f]) for z in r_slots for f in _RESET_FIELDS]
    vec += [np.nan if z is None else float(z[f]) for z in w_slots for f in _WINDOW_FIELDS]
    vec += [len(resets), len(windows)]

    parts = dict(resets=resets, pinned_windows=windows, branch_energies=branches,
                 dropped_resets=r_drop, dropped_windows=w_drop)
    return Features(vector=np.array(vec, float), names=feature_names(), parts=parts)


def from_pseudo(pe, axes=None) -> Features:
    """Convenience: features of a loaded pseudo-experiment under a given AxisFit."""
    from .interfaces import AxisFit
    axes = AxisFit() if axes is None else axes
    return features(pe["didv"], pe["bias"], axes.nu(pe["gate"]))


def from_theory(name, axes=None) -> Features:
    """Features of a grid cascade, rendered through the forward model with no distortion.

    Renders with nuisance_off() and no noise on the same grid the pseudo-experiments use, then
    goes through from_pseudo, so theory and experiment are measured by identical code. With the
    default axes the gate->nu map is exact for an undistorted render (checked: max error 0.0).
    """
    import cascade_hunters as ch
    from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
    from .simulate import GRID, MAX_NU_GAP
    pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                     np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
    return from_pseudo(pe, axes)
