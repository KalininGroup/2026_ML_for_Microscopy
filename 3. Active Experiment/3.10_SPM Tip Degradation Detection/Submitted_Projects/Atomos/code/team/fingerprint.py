"""Scan fingerprint for the damage-type classifier.

At the last line the detector has seen every line of the scan, so it can
summarise the whole history of its per-line features (team.features) into a
fixed set of numbers that describe HOW the scan changed. The classifier
(classes 1-4) reads only these numbers. No onset is needed: everything is
measured against the scan's own healthy start (lines 0-96; onset >= 103).

Signals and what their change says (from Eryn's damage notes):
  log_radius, log_bump_R  bumps get blunter   -> blunting / fracture / debris
  ghost_u (+ its shift)   copies at a fixed   -> double tip (steady shift),
                          offset                 debris (several, varied)
  roughness, mismatch     fine detail / parachuting tails disappear on steep
                          samples after blunting or fracture
  n_bumps                 holes and small bumps vanish (fracture / debris on pores)
Shape of the change: a STEP (fracture, double tip, debris) versus a RAMP
(gradual blunting), from the radius signals.

NumPy only, deterministic. fingerprint(F, pitch) takes the (lines, features)
array that the detector stores, in team.features.FEATURE_NAMES order.
"""

import warnings

import numpy as np

from team.features import FEATURE_NAMES

REF_END = 97          # healthy reference lines 0..96
SMOOTH = 31           # running-median window (lines)
LATE = 200            # "end of scan" = last 200 lines
STEP_SPAN = 20        # a step happens within this many lines
Z_CAP = 5.0

LEVEL_SIGNALS = ("log_radius", "log_bump_R", "ghost_u", "roughness", "mismatch", "n_bumps")
SHAPE_SIGNALS = ("log_radius", "log_bump_R")

FINGERPRINT_NAMES = (
    [f"{s}_{stat}" for s in LEVEL_SIGNALS for stat in ("late", "high", "low")]
    + [f"{s}_{stat}" for s in SHAPE_SIGNALS for stat in ("step_share", "ramp_lines")]
    + ["ghost_shift_steady", "is_5nm"]
)


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():            # all-nan slices are expected (smooth samples)
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(*args, **kwargs)


def robust_z(values):
    """(value - median) / spread against lines 0..96, capped at +-5; nan stays nan."""
    v = np.asarray(values, dtype=np.float64)
    ref = v[:REF_END][np.isfinite(v[:REF_END])]
    if ref.size < 10:
        return np.full(v.size, np.nan)
    med = np.median(ref)
    spread = max(1.4826 * np.median(np.abs(ref - med)), 0.05 * abs(med), 1e-3)
    return np.clip((v - med) / spread, -Z_CAP, Z_CAP)


def running_median(z, window=SMOOTH):
    """Median of the last `window` lines at every line (causal), ignoring nan."""
    pad = np.concatenate([np.full(window - 1, np.nan), z])
    view = np.lib.stride_tricks.sliding_window_view(pad, window)
    return _quiet(np.nanmedian, view, axis=1)


def _step_and_ramp(smooth):
    """step_share: largest rise within STEP_SPAN lines / total rise by the end.
    ramp_lines: lines between first reaching 20% and 80% of the end level."""
    s = smooth[REF_END:]
    late = _quiet(np.nanmedian, s[-LATE:])
    if not np.isfinite(late) or late < 1.0:          # no clear rise: no shape to measure
        return 0.0, 0.0
    jumps = s[STEP_SPAN:] - s[:-STEP_SPAN]
    step = _quiet(np.nanmax, jumps) if np.isfinite(jumps).any() else 0.0
    above20 = np.flatnonzero(s >= 0.2 * late)
    above80 = np.flatnonzero(s >= 0.8 * late)
    ramp = float(above80[0] - above20[0]) if above20.size and above80.size else 0.0
    return float(np.clip(step / late, 0.0, 2.0)), max(ramp, 0.0)


def fingerprint(F, pitch):
    """F: (lines, len(FEATURE_NAMES)) per-line features of one scan -> 1-D array."""
    F = np.asarray(F, dtype=np.float64)
    out = []
    smooth_of = {}
    for name in LEVEL_SIGNALS:
        sm = running_median(robust_z(F[:, FEATURE_NAMES.index(name)]))
        smooth_of[name] = sm
        after = sm[REF_END + 6:]
        late = _quiet(np.nanmedian, sm[-LATE:])
        high = _quiet(np.nanpercentile, after, 95) if np.isfinite(after).any() else np.nan
        low = _quiet(np.nanpercentile, after, 5) if np.isfinite(after).any() else np.nan
        out += [late, high, low]
    for name in SHAPE_SIGNALS:
        out += list(_step_and_ramp(smooth_of[name]))
    shifts = F[:, FEATURE_NAMES.index("ghost_u_shift")]
    def steadiness(seg):
        seg = seg[np.isfinite(seg)].astype(int)
        return np.bincount(seg).max() / seg.size if seg.size else 0.0
    out.append(steadiness(shifts[-300:]) - steadiness(shifts[:REF_END]))
    half = (a0 + a1) // 2
    for name in ("log_radius", "log_bump_R"):          # still growing inside the window?
        col = F[:, FEATURE_NAMES.index(name)]
        out.append(_trend(col, col[:REF_END], col[a0:half], col[half:a1]))
    for name in ("log_radius", "log_bump_R"):          # ... and from the alarm to the end of the scan
        col = F[:, FEATURE_NAMES.index(name)]
        out.append(_trend(col, col[:REF_END], col[a0:a0 + 100], col[max(n - 100, a0 + 100):n]))
    out.append(1.0 if float(pitch) >= 5 else 0.0)
    return np.nan_to_num(np.array(out, dtype=np.float64), nan=0.0)


# ---------------------------------------------------------------------------
# Local fingerprint: compare just before vs just after a change line.
# Comparing nearby windows (instead of the scan start vs the scan end) keeps
# slow sample changes out of the numbers. Where the change line comes from is
# decided separately (true onset for the ceiling test; later the alarm line or
# an offline change-point search).

BEFORE = 100      # lines before the change used as "normal"
GAP = 3           # skip a few lines right at the change
SOON = 20         # "immediately after" window (step vs ramp)
AFTER = 120       # main "after" window
FAR = (150, 400)  # "well after" window, relative to the change
D_CAP = 10.0

LOCAL_NAMES = (
    [f"{s}_{w}" for s in LEVEL_SIGNALS for w in ("soon", "after", "far")]
    + [f"{s}_step_share" for s in SHAPE_SIGNALS]
    + ["ghost_shift_steady", "ghost_shift_nm", "is_5nm"]
)


def _delta(values, ref_med, ref_spread):
    v = values[np.isfinite(values)]
    if v.size < 3 or not np.isfinite(ref_med):
        return 0.0
    return float(np.clip((np.median(v) - ref_med) / ref_spread, -D_CAP, D_CAP))


def fingerprint_local(F, pitch, change_line):
    """F: (lines, features) of one scan; change_line: where the change is
    assumed to start. Returns len(LOCAL_NAMES) numbers."""
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[0]
    a = int(np.clip(change_line, 10, n - 30))
    out, deltas = [], {}
    for name in LEVEL_SIGNALS:
        col = F[:, FEATURE_NAMES.index(name)]
        ref = col[max(0, a - BEFORE):a]
        ref = ref[np.isfinite(ref)]
        if ref.size >= 5:
            med = np.median(ref)
            spread = max(1.4826 * np.median(np.abs(ref - med)), 0.05 * abs(med), 1e-3)
        else:
            med, spread = np.nan, 1.0
        soon = _delta(col[a + GAP:a + GAP + SOON], med, spread)
        after = _delta(col[a + GAP:a + GAP + AFTER], med, spread)
        far = _delta(col[min(a + FAR[0], n - 20):a + FAR[1]], med, spread)
        deltas[name] = (soon, after, far)
        out += [soon, after, far]
    for name in SHAPE_SIGNALS:
        soon, after, far = deltas[name]
        final = max(abs(after), abs(far))
        out.append(float(np.clip(soon / final, -2, 2)) if final >= 1.0 else 0.0)
    shifts = F[:, FEATURE_NAMES.index("ghost_u_shift")]

    def mode_share(seg):
        seg = seg[np.isfinite(seg)].astype(int)
        if not seg.size:
            return 0.0, 0.0
        counts = np.bincount(seg)
        return counts.max() / seg.size, float(counts.argmax())
    steady_after, mode_after = mode_share(shifts[a + GAP:a + GAP + AFTER])
    steady_before, _ = mode_share(shifts[max(0, a - BEFORE):a])
    out += [steady_after - steady_before, mode_after * float(pitch),
            1.0 if float(pitch) >= 5 else 0.0]
    return np.nan_to_num(np.array(out, dtype=np.float64), nan=0.0)


# ---------------------------------------------------------------------------
# Fingerprint v2 (17 Dec): healthy lines 0-96 vs a window after the alarm line,
# with Eryn's window tests (team.shape_tests). Used at the last line only.

V2_WINDOW = 200
V2_SIGNALS = ("log_radius", "log_bump_R", "roughness", "mismatch", "n_bumps")
V2_NAMES = (
    [f"{s}_rise" for s in V2_SIGNALS]
    + ["t5_lopsided"]
    + ["is_grating", "t7_left", "t7_right", "t7_moved", "t7_one_sided", "t7_depth"]
    + ["t8_same_change", "t8_same_after", "t8_aspect_after", "t8_holes_ratio"]
    + ["log_radius_trend", "log_bump_R_trend", "log_radius_trend_end", "log_bump_R_trend_end"]
    + ["is_5nm"]
)


def _trend(col, ref, early, late):
    """(median of `late` lines - median of `early` lines) / spread of the healthy
    reference: is the radius still growing after the alarm? Blunting ramps last
    32-224 lines, so an early alarm often sees it still rising; a fracture jumps
    once and stays flat."""
    ref = ref[np.isfinite(ref)]; e = early[np.isfinite(early)]; l = late[np.isfinite(late)]
    if ref.size < 10 or e.size < 5 or l.size < 5:
        return 0.0
    med = np.median(ref)
    spread = max(1.4826 * np.median(np.abs(ref - med)), 0.05 * abs(med), 1e-3)
    return float(np.clip((np.median(l) - np.median(e)) / spread, -10, 10))


def fingerprint_v2(trace, retrace, F, pitch, alarm_line):
    """trace, retrace: (lines, columns) raw heights; F: (lines, features) per-line
    features (team.features order); alarm_line: where the alarm fired."""
    from team.shape_tests import averaged, is_grating, t5_lopsided, t7_grating, t8_pores
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[0]
    a0 = int(np.clip(alarm_line, REF_END, n - 60))
    a1 = min(a0 + V2_WINDOW, n)
    out = []
    for name in V2_SIGNALS:                      # per-line features: after vs lines 0-96
        col = F[:, FEATURE_NAMES.index(name)]
        ref = col[:REF_END][np.isfinite(col[:REF_END])]
        after = col[a0:a1][np.isfinite(col[a0:a1])]
        if ref.size < 10 or after.size < 5:
            out.append(0.0); continue
        med = np.median(ref)
        spread = max(1.4826 * np.median(np.abs(ref - med)), 0.05 * abs(med), 1e-3)
        out.append(float(np.clip((np.median(after) - med) / spread, -10, 10)))
    z = averaged(trace, retrace)
    after_lines = list(range(a0, a1, 3))
    out.append(t5_lopsided(z, float(pitch), after_lines))
    if is_grating(z):
        L, R, dep = t7_grating(z, after_lines)
        L, R = (0.0 if not np.isfinite(v) else float(v) for v in (L, R))
        moved = abs(L) + abs(R)
        out += [1.0, L, R, moved, abs(L + R) / moved if moved > 0 else 0.0,
                float(dep) if np.isfinite(dep) else 1.0]
    else:
        out += [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    sb, sa, ab, aa, hr = t8_pores(z, a0, a1)
    out += [(sa - sb) if np.isfinite(sa) and np.isfinite(sb) else 0.0,
            sa if np.isfinite(sa) else 0.5,
            aa if np.isfinite(aa) else 1.0,
            hr if np.isfinite(hr) else 1.0]
    half = (a0 + a1) // 2
    for name in ("log_radius", "log_bump_R"):          # still growing inside the window?
        col = F[:, FEATURE_NAMES.index(name)]
        out.append(_trend(col, col[:REF_END], col[a0:half], col[half:a1]))
    for name in ("log_radius", "log_bump_R"):          # ... and from the alarm to the end of the scan
        col = F[:, FEATURE_NAMES.index(name)]
        out.append(_trend(col, col[:REF_END], col[a0:a0 + 100], col[max(n - 100, a0 + 100):n]))
    out.append(1.0 if float(pitch) >= 5 else 0.0)
    return np.nan_to_num(np.array(out, dtype=np.float64), nan=0.0)


# ---------------------------------------------------------------- fingerprint v3
# v2 + Eryn's newer tests (all whole-scan, at the last line; never sample type):
#   t9_flat        T9 flat tops (flat-ended fracture), z vs lines 0-96
#   t9_band_ratio  T9 trust: top band / height (thin features fool T9)
#   t4b_rise/_bias weaker-partner rate change and side bias (added points)
#   t5c_after/_chg top/bottom lopsidedness (up/down double tip on beads)
#   t7b_rise       grating change speed in lines (ramp = blunting), 0 if no grating

V3_NAMES = tuple(V2_NAMES) + ("t9_flat", "t9_band_ratio", "t4b_rise", "t4b_bias",
                       "t5c_after", "t5c_change", "t7b_rise")


def fingerprint_v3(trace, retrace, F, pitch, alarm_line):
    from team.shape_tests import (averaged, is_grating, t9_flat_tops, t9_band_ratio,
                                  t4b_partners, t5c_columns, t7b_speed)
    v2 = fingerprint_v2(trace, retrace, F, pitch, alarm_line)
    z = averaged(trace, retrace)
    n = z.shape[0]
    a0 = int(np.clip(alarm_line, REF_END, n - 60))
    a1 = min(a0 + V2_WINDOW, n)
    pitch = float(pitch)
    t9 = t9_flat_tops(z, pitch, range(a0, a1, 3), context_lines=range(max(REF_END, a0 - 9), a0))
    band = t9_band_ratio(z)
    rb, ra, _, bias_a = t4b_partners(z, pitch, a0, a1)
    cb, ca = t5c_columns(z, pitch, a0, a1)
    rise = np.nan
    if v2[V2_NAMES.index("is_grating")] > 0:
        rise = t7b_speed(z)[0]

    def ok(v, default=0.0):
        return float(v) if np.isfinite(v) else default
    extra = [ok(t9), ok(band, 0.05),
             ok(ra - rb) if np.isfinite(ra) and np.isfinite(rb) else 0.0, ok(bias_a),
             ok(ca), ok(ca - cb) if np.isfinite(ca) and np.isfinite(cb) else 0.0,
             ok(rise)]
    return np.concatenate([v2, np.array(extra, dtype=np.float64)])
