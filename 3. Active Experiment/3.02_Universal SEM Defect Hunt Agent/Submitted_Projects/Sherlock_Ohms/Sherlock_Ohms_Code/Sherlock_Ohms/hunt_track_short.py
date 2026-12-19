# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver for try-hunt-track-short ("Short circuit"): find the centre of a metal particle that connects
two neighbouring wires on the third metal layer (M3) in the stepped window of the asic chip. Locate answer (stage x,
y) within 0.6 um; at the answer the target must be in view, >= 15 px across and sharp.

It never starts or answers the scored challenge 'hunt-track-short' (hunt_common.SafeSession refuses it). By default
it locates and verifies only; ``--submit-practice`` sends ONE practice answer when every check passes.

Spyder:
    %run hunt_track_short.py                      (locate only)
    %run hunt_track_short.py --submit-practice
    %run hunt_track_short.py --sandbox --debug-frames
    --no-fine-focus (skip fine_focus.py, brackets only); other flags (asic_nav): --detector {bse,etd,keep} --layer-order {auto,lo,hi} --no-stig --final-stig --seed N
Logs: hunt_runs/track_short/ (log.txt, summary.json with every focus curve, window / final PNGs).

LIVE M3 GEOMETRY (measured on the user's GUI screenshot hunt_runs/track_short/particle_spotted_on_wire_from_eyes.png:
642x, HFW 198 um, BSE 6 kV; image area display x 18..714 = 0.284 um per display px, scale bar 71 px = 20 um):
  * band C (horizontal wires, next to the coarse vertical band D and the featureless band) = M3, ~46 um wide.
    Wire pitch 3.54 display px = ~1.0 um (wire ~ gap ~ 0.5 um; the profile is nearly sinusoidal at that resolution).
    The sandbox estimate "pitch 9.5 um, gaps 4.5 um" came from 100x frames (1.24 um/px) and was an ALIAS.
  * band D (vertical) pitch 7.19 display px = ~2.0 um, 50 % duty.
  * the defect: a compact bright dot at display (409.5, 150), FWHM ~6 display px (~1.5-1.8 um with blur), peak ~170
    on wires ~85 / gaps ~65 (8-bit display levels): MUCH brighter than the metal in BSE.
The detector therefore does not assume a pitch: it measures it per frame and works from 0.5 um to several um.

Navigation, column set-up, focus brackets, zoom ladder, final lock, photo and answer: asic_nav.AsicHunt (shared with
hunt_track_crack.py). Task-specific here: layer M3, a fine scan pixel (SCAN_PIXEL), ``detect_shorts`` and the final
focus on the particle itself.

``detect_shorts(wf, lay, pixel)`` on de-skewed wire frames (wires along axis 0; ``lay`` from asic_nav is NOT needed -
its Otsu split fails on fine-pitch / moire frames - the geometry is re-measured by ``fine_geometry``):
  1. background = per-column median along the wires (the periodic wire pattern) + per-row trend; residual R.
  2. bright-blob prefilter: difference of Gaussians of R (sigma ~0.3 um and 4x that), local maxima > K_SIG x noise.
  3. each peak: blob mask (absolute level above metal when the particle is brighter than the wires, else on the
     residual), connected component, moments -> centre (binary centroid), equivalent minor / major diameters.
  4. checks: DoG peak >= 10 x its noise, compact (0.35 um and 2.5 px <= minor, major <= 3.6 um), round enough (aspect <= 2.6: scratches across / strips along
     fail), level at least metal-like, BRIDGE: for the gap(s) under the blob, rows where the blob covers the gap are
     bright in every gap column (no dark sliver next to either wire; dust touching one wire or floating in the gap
     fails), not at the frame edge, not a chain of bridges lined up across 3+ gaps (scratch).
     Wires not resolved (pitch < 5 px, e.g. the 0.28 um/px screenshot): bridge = blob across extent >= one pitch and
     level >= metal (``resolved`` False in the candidate). Overlapping a wire is never a rejection by itself.
Missing-pillars lessons used: competing candidates block the answer (``no_competing``), strict re-detection at zoom,
measure the centre only after the final focus.
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

if __name__ == '__main__':                               # fresh helper modules on every %run (Spyder caches them)
    for _n in list(sys.modules):
        if _n.split('.')[0] in ('hunt_common', 'asic_nav', 'hunt_particle_find', 'proposals', 'hunt_track_crack'):
            sys.modules.pop(_n, None)

import numpy as np  # noqa: E402

import asic_nav as AN  # noqa: E402

try:
    from scipy import ndimage as _ndi  # noqa: E402
except ImportError:                                      # pragma: no cover - box-filter fallback
    _ndi = None

PRACTICE_ID = 'try-hunt-track-short'      # hard-coded; the scored 'hunt-track-short' is refused by hunt_common
TASK_DIR = 'track_short'
TOLERANCE = 0.6e-6
USE_FINE_FOCUS = True                     # try fine_focus.py first (verified); --no-fine-focus disables it
COMPETE_RATIO = 0.6                       # another passing short with score >= this x the target's = competing
SCAN_PIXEL = 0.15e-6                      # review: 1.5 um particle ~10 px, 1 um pitch ~6.7 px (resolved);
#                                           768 px = 115 um along -> 4 tiles over 400 um (90 nm: 7, 60 nm floor: 10)
SCAN_DOSE = 2.0e-4                        # detection frames: 2.5x SAFE_DOSE (live charging began ~4e-4) = slower scan
SLOW_FRAME_S = 2.5                        # detection / verify frames: up to 2.5 s per frame (operator: slow scan)
FOCUS_FRAME_S = 0.8                       # focus-bracket / navigation frames ~0.8 s (operator: never < 0.4 s)
MIN_FRAME_S = 0.4
FINAL_PIXEL_MIN = 35e-9                   # review: never zoom past ~3500x (7751x charged live)
PARTICLE_D = (0.35e-6, 3.6e-6)            # accepted particle diameters (minor >= lo, major <= hi)
RESOLVED_PITCH_PX = 5.0                   # below this the wires are not resolved: coarse bridge test


# ---- filters -------------------------------------------------------------------------------------------------------

def gauss(a, s):
    a = np.asarray(a, np.float64)
    if s <= 0.3:
        return a
    if _ndi is not None:
        return _ndi.gaussian_filter(a, s, mode='nearest')
    r = max(1, int(round(math.sqrt(s * s + 0.25) - 0.5)))      # 3 box passes: variance r (r + 1) ~ s^2
    for _ in range(3):
        a = AN.blur2(a, r)
    return a


def _local_max(a, r):
    r = max(1, int(r))
    if _ndi is not None:
        return a >= _ndi.maximum_filter(a, size=2 * r + 1, mode='nearest')
    m = a.copy()
    for ax in (0, 1):
        sh = [np.roll(m, k, axis=ax) for k in range(-r, r + 1)]
        m = np.max(sh, axis=0)
    return a >= m


def _label_at(mask, p):
    """Connected component (8-neighbour) of ``mask`` that contains pixel ``p`` (else the nearest mask pixel within
    2 px). Returns a bool array or None."""
    if not mask.any():
        return None
    a0, c0 = int(p[0]), int(p[1])
    if not mask[a0, c0]:
        lo0, lo1 = max(0, a0 - 2), max(0, c0 - 2)
        sub = mask[lo0:a0 + 3, lo1:c0 + 3]
        idx = np.argwhere(sub)
        if not len(idx):
            return None
        k = np.argmin(np.hypot(idx[:, 0] + lo0 - a0, idx[:, 1] + lo1 - c0))
        a0, c0 = int(idx[k, 0] + lo0), int(idx[k, 1] + lo1)
    if _ndi is not None:
        lab, _ = _ndi.label(mask, structure=np.ones((3, 3)))
        return lab == lab[a0, c0]
    out = np.zeros_like(mask)
    st = [(a0, c0)]
    out[a0, c0] = True
    while st:
        i, j = st.pop()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                y, x = i + di, j + dj
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x] and not out[y, x]:
                    out[y, x] = True
                    st.append((y, x))
    return out


def profile_pitch(p, lo=2.2):
    """Dominant period [px] of a 1-D profile (Hann-windowed, zero-padded FFT peak); None if too short / flat."""
    p = np.asarray(p, np.float64)
    n = len(p)
    if n < 12:
        return None
    s = (p - p.mean()) * np.hanning(n)
    N = max(4096, 8 * n)
    F = np.abs(np.fft.rfft(s, N))
    f = np.fft.rfftfreq(N)
    ok = (f > 3.0 / n) & (f < 1.0 / lo)
    if not ok.any() or F[ok].max() <= 0:
        return None
    i = int(np.argmax(np.where(ok, F, 0)))
    return float(1.0 / f[i])


def fine_geometry(W, margin, pixel=None):
    """Wire geometry of a de-skewed wire frame W (wires along axis 0) without assuming a pitch: profile P (median
    along), pitch (FFT), metal mask by a LOCAL mid-level threshold (robust to moire / slow level changes), wires,
    gaps, metal / gap levels. Returns dict or None."""
    na, nc = W.shape
    m = int(margin)
    if nc - 2 * m < 8 or na < 8:
        return None
    P = np.median(W, axis=0)
    core = P[m:nc - m]
    pitch = profile_pitch(core)
    if pitch is None:
        return None
    win = max(3, int(round(pitch)))
    pad = np.pad(core, win, mode='reflect')
    hi = np.array([pad[i:i + 2 * win + 1].max() for i in range(len(core))])
    lo = np.array([pad[i:i + 2 * win + 1].min() for i in range(len(core))])
    thr = AN.box1(0.5 * (hi + lo), win, 0)
    metal = np.zeros(nc, bool)
    metal[m:nc - m] = core > thr
    resolved = pitch >= RESOLVED_PITCH_PX
    wires = [dict(s=s, e=e, c=(s + e - 1) / 2.0, w=e - s, partial=bool(s <= m or e >= nc - m))
             for s, e in AN.runs(metal)]
    gaps = [dict(s=wires[i]['e'], e=wires[i + 1]['s'], c=(wires[i]['e'] + wires[i + 1]['s'] - 1) / 2.0,
                 w=wires[i + 1]['s'] - wires[i]['e'], left=i, right=i + 1) for i in range(len(wires) - 1)]
    if resolved and len(wires) >= 2:
        def inner(s, e):
            k = 1 if e - s > 3 else 0
            return P[s + k:e - k]
        full = [w for w in wires if not w['partial']] or wires
        m_lvl = float(np.median(np.concatenate([inner(w['s'], w['e']) for w in full])))
        g_lvl = float(np.median(np.concatenate([inner(g['s'], g['e']) for g in gaps]))) if gaps else float(lo.min())
        width = float(np.median([w['w'] for w in full]))
    else:
        m_lvl, g_lvl = float(np.percentile(core, 90)), float(np.percentile(core, 10))
        width = 0.5 * pitch
    con = m_lvl - g_lvl
    if con <= 0:
        return None
    noise_px = AN.rsig(np.diff(W[:, m:nc - m], axis=0)) / math.sqrt(2)
    out = dict(P=P, pitch=pitch, width=width, wires=wires, gaps=gaps, m_lvl=m_lvl, g_lvl=g_lvl, contrast=con,
               noise_px=noise_px, snr=con / (noise_px + 1e-9), resolved=bool(resolved and len(gaps) >= 1))
    if pixel:
        out.update(pitch_m=pitch * pixel, width_m=width * pixel, gap_m=(pitch - width) * pixel)
    return out


# ---- the short detector --------------------------------------------------------------------------------------------

def detect_shorts(wf, lay=None, pixel=None, k_sig=5.0, d_range=PARTICLE_D, aspect_max=2.6, z_peak_min=0.8,
                  z_peak_max=12.0, z_on=0.5, z_col=0.45, max_peaks=30, sigma_m=0.3e-6, chain_tol=None, snr_min=10.0,
                  min_px=2.5):
    """Compact bright particles bridging two neighbouring wires in a WireFrame (see the module doc). Returns
    candidate dicts in wire-frame coordinates (a = along, c = across) with checks; ``ok`` = every check passed.
    ``lay`` (asic_nav.wire_layout) is accepted for the AsicHunt detector signature but not required."""
    pixel = float(pixel or 0.1e-6)
    W = np.asarray(wf.W, np.float64)
    na, nc = W.shape
    mg = int(getattr(wf, 'margin', 0))
    geo = fine_geometry(W, mg, pixel)
    if geo is None:
        return []
    g_lvl, m_lvl, con = geo['g_lvl'], geo['m_lvl'], geo['contrast']
    pitch = geo['pitch']
    # 1. residual after the periodic background (column median) and the along trend (row median)
    R = W - geo['P'][None, :]
    core = slice(mg, nc - mg)
    R -= np.median(R[:, core], axis=1)[:, None]
    # 2. DoG prefilter at the particle scale
    s1 = float(min(max(0.8, sigma_m / pixel), 12.0))
    D = gauss(R, s1) - gauss(R, 4 * s1)
    Dc = D[:, core]
    nd = AN.rsig(Dc)
    pk = _local_max(D, max(2, int(round(1.5 * s1)))) & (D > k_sig * nd)
    pk[:, :mg + 1] = False
    pk[:, nc - mg - 1:] = False
    pk[:2] = False
    pk[-2:] = False
    pts = np.argwhere(pk)
    if not len(pts):
        return []
    pts = pts[np.argsort(-D[pts[:, 0], pts[:, 1]])][:max_peaks]
    s_sm = max(0.7, 0.35 * s1)
    Ws = gauss(W, s_sm)
    Rs = gauss(R, s_sm)
    half = int(math.ceil(1.6 * d_range[1] / pixel)) + 4
    out = []
    taken = np.zeros_like(pk)
    for a0, c0 in pts:
        a0, c0 = int(a0), int(c0)
        if taken[a0, c0]:
            continue
        la, ha = max(0, a0 - half), min(na, a0 + half + 1)
        lc, hc = max(0, c0 - half), min(nc, c0 + half + 1)
        ws, rs = Ws[la:ha, lc:hc], Rs[la:ha, lc:hc]
        r_pk = max(1, int(round(s1)))
        sa, sc_ = slice(max(0, a0 - la - r_pk), a0 - la + r_pk + 1), slice(max(0, c0 - lc - r_pk), c0 - lc + r_pk + 1)
        peak_w = float(ws[sa, sc_].max())
        peak_r = float(rs[sa, sc_].max())
        z_peak = (peak_w - g_lvl) / con
        if peak_w > m_lvl + 0.35 * con:          # brighter than the wires: absolute half level above metal
            thr = m_lvl + 0.5 * (peak_w - m_lvl)
            mask = ws > thr
            method = 'level above metal'
        else:                                    # metal-like: half of the residual peak
            mask = rs > 0.5 * peak_r
            method = 'residual'
        comp = _label_at(mask, (a0 - la, c0 - lc))
        if comp is None or comp.sum() < 3:
            continue
        aa, cc = np.nonzero(comp)
        taken[la:ha, lc:hc] |= comp
        A, C = aa + la, cc + lc
        a_c, c_c = float(A.mean()), float(C.mean())
        cov = np.cov(np.vstack([A, C])) if len(A) > 2 else np.eye(2) * 0.25
        ev = np.sort(np.linalg.eigvalsh(cov + np.eye(2) / 12.0))[::-1]
        major, minor = 4 * math.sqrt(max(ev[0], 1e-9)), 4 * math.sqrt(max(ev[1], 1e-9))
        aspect = math.sqrt(ev[0] / max(ev[1], 1e-9))
        len_a = float(A.max() - A.min() + 1)
        len_c = float(C.max() - C.min() + 1)
        hits_box = A.min() <= la or A.max() >= ha - 1 or C.min() <= lc or C.max() >= hc - 1
        checks = {}
        snr = float(D[a0, c0] / (nd + 1e-12))
        checks['strong_enough'] = snr >= snr_min
        checks['not_a_thin_line'] = minor * pixel >= d_range[0] and minor >= min_px
        checks['compact'] = (major * pixel <= d_range[1]) and not hits_box
        checks['round_enough'] = aspect <= aspect_max
        checks['not_a_strip_along_gap'] = len_a * pixel <= d_range[1] * 1.2 and not hits_box
        checks['metal_like_level'] = z_peak_min <= z_peak <= z_peak_max
        rad = 0.5 * max(len_a, len_c)
        checks['not_at_frame_edge'] = (a_c - rad > 1 and a_c + rad < na - 2 and c_c - rad > mg and
                                       c_c + rad < nc - mg - 1)
        # bridge test
        gap_idx, n_rows, col_min, best_g = None, 0, -1.0, None
        Zs = (Ws - g_lvl) / con
        if geo['resolved']:
            for gi, g in enumerate(geo['gaps']):
                s, e = int(g['s']), int(g['e'])
                if e <= s or C.max() < s or C.min() > e - 1:
                    continue
                cover = comp[:, max(0, s - lc):max(0, e - lc)]
                if cover.shape[1] == 0:
                    continue
                rows = np.nonzero(cover.mean(axis=1) >= 0.5)[0] + la
                if not len(rows):
                    continue
                zr = Zs[rows][:, s:e]
                colm = zr.mean(axis=0)
                nr = int(np.sum(np.all(zr > z_on, axis=1)))
                if (nr, float(colm.min())) > (n_rows, col_min):
                    gap_idx, n_rows, col_min, best_g = gi, nr, float(colm.min()), (g, colm)
            min_rows = max(3, int(math.ceil(0.4 * minor)))
            if best_g is not None:
                colm = best_g[1]
                checks['spans_gap'] = bool(n_rows >= min_rows and col_min > z_col)
                checks['touches_left_wire'] = bool(colm[0] > z_col)
                checks['touches_right_wire'] = bool(colm[-1] > z_col)
            else:
                checks['spans_gap'] = checks['touches_left_wire'] = checks['touches_right_wire'] = False
        else:
            span = len_c >= 0.95 * pitch and z_peak >= 1.0
            checks['spans_gap'] = checks['touches_left_wire'] = checks['touches_right_wire'] = bool(span)
            gap_idx = int(round(c_c / max(pitch, 1e-6)))
            col_min = float(z_peak)
        ok = all(checks.values())
        score = snr * (1.0 if ok else 0.3)
        out.append(dict(a=a_c, c=c_c, gap=gap_idx if gap_idx is not None else -1, size_px=float(minor),
                        extent_px=float(major), len_px=len_a, across_px=len_c, diam_px=float(math.sqrt(major * minor)),
                        aspect=float(aspect), area_px=int(len(A)), z_peak=float(z_peak), mean_z=float(z_peak),
                        col_min_z=float(col_min), bridged_rows=int(n_rows), centre_method=f'blob centroid ({method})',
                        resolved=bool(geo['resolved']), score=score, snr=snr, ok=bool(ok), checks=checks,
                        why=','.join(k for k, v in checks.items() if not v), len_m=len_a * pixel,
                        diam_m=float(math.sqrt(major * minor)) * pixel, gap_m=geo.get('gap_m'),
                        pitch_px=float(pitch), pitch_m=pitch * pixel))
    _reject_chains(out, pitch, chain_tol)
    out.sort(key=lambda d: -d['score'])
    return out


def _reject_chains(cands, pitch, tol=None):
    """A scratch crossing the wires can show up as 'bridges' lined up across 3+ consecutive gaps: reject them all."""
    tol = tol if tol is not None else max(2.0, 0.25 * pitch)
    by_gap = {}
    for c in cands:
        by_gap.setdefault(c['gap'], []).append(c)
    bad = set()
    for c in cands:
        for p in by_gap.get(c['gap'] - 1, []):
            for n in by_gap.get(c['gap'] + 1, []):
                da, dc = n['a'] - p['a'], n['c'] - p['c']
                if abs(dc) < 1e-6:
                    continue
                t = (c['c'] - p['c']) / dc
                a_pred = p['a'] + t * da
                if abs(a_pred - c['a']) <= tol + 0.5 * max(c['len_px'], 2):
                    bad.update({id(p), id(c), id(n)})
    for c in cands:
        if id(c) in bad:
            c['checks']['not_a_scratch_chain'] = False
            c['ok'] = False
            c['score'] *= 0.3
            c['why'] = ','.join(k for k, v in c['checks'].items() if not v)
        else:
            c['checks'].setdefault('not_a_scratch_chain', True)


# ---- focus metrics on the particle ---------------------------------------------------------------------------------

def _roi_box(uv, size_px, shape, k=1.5, min_half=12.0):
    s = max(min_half, k * float(size_px))
    h, w = shape
    u, v = float(uv[0]), float(uv[1])
    return int(max(0, u - s)), int(max(0, v - s)), int(min(w, u + s)), int(min(h, v + s))


def _grad_energies(a, top=0.1):
    """Mean of the top ``top`` fraction of squared x and y gradients of a 5x5-smoothed patch, / mean^2."""
    a = AN.blur2(np.asarray(a, np.float64), 2)              # 5x5 box smoothing (noise)
    gx = np.diff(a, axis=1)[:-1, :] ** 2
    gy = np.diff(a, axis=0)[:, :-1] ** 2
    n = max(4, int(top * gx.size))
    ex = float(np.mean(np.partition(gx.ravel(), -n)[-n:]))
    ey = float(np.mean(np.partition(gy.ravel(), -n)[-n:]))
    mu2 = float(np.mean(a)) ** 2 + 1e-9
    return ex / mu2, ey / mu2


def particle_metric(uv, size_px, top=0.1):
    """Focus / stig metric fn (img, ro) -> float on the particle ROI: geometric mean of the x and y gradient
    energies (top-10 % gradients, 5x5 smoothing). Blur in EITHER direction (astigmatic line focus) lowers it, unlike
    the wire-profile metric which only sees blur across the wires."""
    def m(img, ro=None):
        x0, y0, x1, y1 = _roi_box(uv, size_px, np.shape(img))
        a = np.asarray(img, np.float64)[y0:y1, x0:x1]
        if a.shape[0] < 10 or a.shape[1] < 10:
            return None
        ex, ey = _grad_energies(a, top)
        return float(math.sqrt(max(ex, 0.0) * max(ey, 0.0)))
    return m


def along_edge_metric(uv, size_px, orient, top=0.1):
    """Particle-ROI gradient energy ALONG the wires only (top-10 %, 5x5 smoothing): the wires have no along-gradient,
    so this sees exactly the blur direction the wire profile metric is blind to."""
    def m(img, ro=None):
        x0, y0, x1, y1 = _roi_box(uv, size_px, np.shape(img))
        a = np.asarray(img, np.float64)[y0:y1, x0:x1]
        if a.shape[0] < 10 or a.shape[1] < 10:
            return None
        ex, ey = _grad_energies(a, top)
        return ex if orient == 'h' else ey
    return m


def astig_focus_sweep(scope, m_along, m_across, step, log, n_each_side=3, max_extra=4):
    """Through-focus sweep recording TWO directional sharpness curves: across the wires (wire profile) and along
    the wires (particle edges). With astigmatism they peak at different focus values (the two line foci); the
    circle of least confusion is their midpoint, where a stigmator bracket is unimodal. One-axis-at-a-time
    brackets on a combined metric get stuck on a line focus (seen on the fake: wires perfectly sharp, particle
    blurred 5 px along). The sweep extends (up to ``max_extra`` points) towards an edge peak of either curve.
    Leaves focus at the midpoint; returns dict(best, f_along, f_across, astig_focus, curve, status, frames)."""
    HC = AN.HC
    f0 = float(scope.cur.get('focus'))
    frames0 = scope.frames
    pts = {}

    def measure(f):
        f = scope.clip('focus', f)
        if any(abs(f - q) < 1e-12 for q in pts):
            return
        scope.set(focus=float(f))
        img, ro = scope.frame()
        pts[float(f)] = ((m_along(img, ro) or 0.0), (m_across(img, ro) or 0.0))
    for k in range(-n_each_side, n_each_side + 1):
        measure(f0 + k * step)
    extra = 0
    res = {}
    while True:
        xs = sorted(pts)
        a = [pts[x][0] for x in xs]
        c = [pts[x][1] for x in xs]
        ra, rc = HC.analyse_curve(xs, a), HC.analyse_curve(xs, c)
        d = ra['direction'] if ra['status'] == 'edge' else (rc['direction'] if rc['status'] == 'edge' else 0)
        if d == 0 or extra >= max_extra:
            break
        extra += 1
        measure((xs[-1] if d > 0 else xs[0]) + d * step)
    res = dict(f_along=ra['best'], f_across=rc['best'], status_along=ra['status'], status_across=rc['status'])
    ok_a, ok_c = ra['status'] in ('fit', 'argmax'), rc['status'] in ('fit', 'argmax')
    if ok_a and ok_c:
        best = 0.5 * (ra['best'] + rc['best'])
    elif ok_c or ok_a:
        best = rc['best'] if ok_c else ra['best']
    else:
        best = f0
    best = scope.clip('focus', float(min(max(best, min(pts)), max(pts))))
    scope.set(focus=best)
    curve = [dict(x=x, along=pts[x][0], across=pts[x][1]) for x in sorted(pts)]
    res.update(key='focus', best=best, astig_focus=(None if not (ok_a and ok_c) else ra['best'] - rc['best']),
               status='fit' if (ok_a and ok_c) else ('argmax' if (ok_a or ok_c) else 'flat'), curve=curve,
               frames=scope.frames - frames0, step=step)
    log(f"  astig focus sweep: along-peak {ra['best']:.7g} ({ra['status']}), across-peak {rc['best']:.7g} "
        f"({rc['status']}) -> focus {best:.7g}; curve " + ' '.join(f"{p['x']:.7g}:{p['along']:.3g}/{p['across']:.3g}"
                                                             for p in curve))
    return res


def final_focus(scope, sess, uv, size_px, log, orient='h', wire_part=None, stig_step=0.05, ro=None,
                use_fine_focus=None):
    """The WHOLE final high-magnification focus + stigmator step, in one call. ``uv``, ``size_px``: the particle.

    1. ``fine_focus.fine_focus`` (fast one-call focus/stig) when importable, enabled (``use_fine_focus`` /
       USE_FINE_FOCUS) and it reports status 'ok' - then VERIFIED with ``particle_metric`` (geometric mean of the x and
       y gradient energies on the particle ROI) on frames before and after: if it dropped by > 10 % the controls are
       restored and the fallback runs.
    2. Fallback: ``astig_focus_sweep`` (along-the-wires particle edges vs the wire profile across: two line foci ->
       midpoint), then stigX / stigY brackets and a fine focus bracket, all on ``particle_metric``.
    Returns dict(method, status ('fit' | 'argmax' | ...), focus, stigX, stigY, steps=[bracket results]).
    """
    HC = AN.HC
    use_ff = USE_FINE_FOCUS if use_fine_focus is None else use_fine_focus
    img0, ro0 = scope.frame()
    ro = ro0 or ro or scope.last_ro
    metric = particle_metric(uv, size_px)
    keys = [k for k in ('focus', 'stigX', 'stigY') if scope.has(k)]
    ff_info = None
    if use_ff:
        try:
            import fine_focus as FF                      # noqa: WPS433 (optional, built by another agent)
        except ImportError:
            FF = None
        if FF is not None:
            before = {k: float(scope.cur.get(k)) for k in keys}
            m0 = float(np.mean([metric(img0) or 0.0, metric(scope.frame()[0]) or 0.0]))
            try:
                r = FF.fine_focus(scope, sess, roi_uv=tuple(uv), roi_size_px=float(max(size_px, 24.0)), log=log)
            except HC.Stop:
                raise
            except Exception as e:                       # noqa: BLE001
                r = dict(status=f'error {type(e).__name__}: {e}')
            st_ff = r.get('status') if isinstance(r, dict) else repr(r)
            if st_ff == 'ok':
                m1 = float(np.mean([metric(scope.frame()[0]) or 0.0 for _ in range(2)]))
                ff_info = dict(status=st_ff, metric_before=m0, metric_after=m1,
                               controls={k: scope.cur.get(k) for k in keys})
                log(f'  fine_focus ok: particle metric {m0:.4g} -> {m1:.4g}')
                if m1 >= 0.9 * m0:
                    out = {k: v for k, v in r.items() if k not in ('img', 'ro')}
                    out.update(method='fine_focus', ff=ff_info, status='fit')
                    return out
                log('  fine_focus made the particle metric worse: restoring and using the sweep + brackets')
            else:
                log(f'  fine_focus status {st_ff!r}: restoring and using the sweep + brackets')
                ff_info = dict(status=st_ff)
            scope.set(**before)
            img0, ro0 = scope.frame()
    st = AN.focus_step(ro, 0.4)
    steps = []
    m_across = AN.wire_metric([wire_part]) if wire_part else None
    # review caps (live gap run: 126 writes here): sweep <= 6, stig <= 2 x 4 only if astigmatic, fine 3 -> <= 17
    if m_across is not None:
        steps.append(astig_focus_sweep(scope, along_edge_metric(uv, size_px, orient), m_across, st, log,
                                       n_each_side=2, max_extra=1))
        a_f = steps[0].get('astig_focus')
        do_stig = a_f is None or abs(a_f) > st          # two line foci > 1 step apart (or unknown) -> stig
    else:
        steps.append(HC.focus_bracket(scope, metric, step=st, n_each_side=2, n_avg=1, log=log, max_extend=1,
                                      max_widen=0, max_frames=6))
        do_stig = steps[0]['status'] not in ('fit',)
    m_ref = max((p['mean'] for p in steps[0].get('curve', []) if p.get('mean') is not None), default=None)
    for ax in ('stigX', 'stigY'):
        if do_stig and scope.has(ax):
            r = HC.control_bracket(scope, ax, metric, float(scope.cur.get(ax) or 0.0), stig_step,
                                   n_each_side=1, n_avg=1, max_extend=1, max_widen=0, max_frames=4, log=log,
                                   label=ax)
            steps.append(r)
            pk = max((p['mean'] for p in r['curve'] if p['mean'] is not None), default=None)
            if r['status'] == 'flat' or (m_ref and pk is not None and pk < 1.03 * m_ref):
                log(f'  {ax}: no gain >= 3 % -> stop stig')
                break
            m_ref = pk
    fine = HC.focus_bracket(scope, metric, step=0.5 * st, n_each_side=1, n_avg=1, log=log, max_extend=0, max_widen=0)
    steps.append(fine)
    status = fine['status'] if fine['status'] in ('fit', 'argmax') else steps[0]['status']
    peak = max((p['mean'] for p in fine['curve'] if p['mean'] is not None), default=None)
    log(f"  final focus (sweep + brackets): focus {scope.cur.get('focus')}, stig ({scope.cur.get('stigX')}, "
        f"{scope.cur.get('stigY')}), status {status}, {sum(s_['frames'] for s_ in steps)} frames")
    return dict(method='brackets', status=status, focus=scope.cur.get('focus'), stigX=scope.cur.get('stigX'),
                stigY=scope.cur.get('stigY'), peak=peak, depth_step=st, steps=steps, curve=fine['curve'], ff=ff_info)


class TrackShort(AN.AsicHunt):
    layer = 'M3'
    final_px = 28.0                  # the particle (minor diameter) spans ~28 px at the end (18-40 px)
    scan_pixel_range = (0.10e-6, 0.20e-6)
    scan_frame_s = 2.5                 # slow scan tiles by frame time (asic_nav), one back-off on charging
    final_pixel_min = FINAL_PIXEL_MIN

    def detector(self, wf, lay, pixel):
        return detect_shorts(wf, lay, pixel)
    detector.accepts_no_layout = True  # asic_nav.detect_in_roi still calls it when wire_layout fails

    def scan_pixel(self, band):
        """Fixed scan pixel: the band pitch measured in the ~0.3 um/px window frame is an alias for the ~1 um
        live M3 pitch, so it must not set the scan pixel. SCAN_PIXEL (150 nm) makes a 1.5 um particle ~10 px."""
        return float(min(max(SCAN_PIXEL, self.scan_pixel_range[0]), self.scan_pixel_range[1]))

    # -- review overrides: slow detection frames, capped focus effort, no zoom-in in measure_band ---------------------
    def _kw(self, scope, mag, frame_s, dose=None, **extra):
        base = getattr(self, '_orig_scan_kw', None) or AN.scan_kw
        d = getattr(self, '_dose', SCAN_DOSE)
        d = min(d, float(dose)) if dose else d                    # a caller's lower dose (charging) wins
        kw = base(scope, mag, dose=d, max_frame_s=frame_s, **{k: v for k, v in extra.items() if k == 'res'})
        t = float(kw['dwell']) * 1024 * 768 * 1.1
        if t < MIN_FRAME_S:
            self.log(f'  note: dose limit gives {t:.2f} s frames at {float(mag):.0f}x (< {MIN_FRAME_S} s)')
        return kw

    def _slow_kw(self, scope, mag, **kw):
        """Detection / verify / confirm frames: SLOW (dose up to self._dose, frame <= SLOW_FRAME_S). One back-off to
        SAFE_DOSE after a charging read-out (``frame``)."""
        kw.pop('max_frame_s', None)
        # live track-crack 17:54: a dose cap (2.5e-4) gave 0.35 s frames and snr 1.2 -> noise everywhere. Set the
        # dwell by FRAME TIME (asic_nav.slow_scan_kw); only after a charging read-out fall back to the dose cap.
        if hasattr(AN, 'slow_scan_kw'):
            # after a charging read-out ONE notch back (0.6x frame time), not the dose cap: at ~3500x the SAFE_DOSE
            # cap gives < 0.4 s frames (noise blobs, target lost)
            back = getattr(self, '_dose', SCAN_DOSE) < SCAN_DOSE
            return AN.slow_scan_kw(scope, 0.6 * SLOW_FRAME_S if back else SLOW_FRAME_S)
        return self._kw(scope, mag, SLOW_FRAME_S, **kw)

    def _fast_kw(self, scope, mag):
        """Focus / navigation frames: ~FOCUS_FRAME_S (never the 0.05 s frames of the failed live run)."""
        if hasattr(AN, 'slow_scan_kw'):
            back = getattr(self, '_dose', SCAN_DOSE) < SCAN_DOSE          # one notch back after charging
            return AN.slow_scan_kw(scope, max(MIN_FRAME_S, 0.6 * FOCUS_FRAME_S) if back else FOCUS_FRAME_S)
        return self._kw(scope, mag, FOCUS_FRAME_S)

    def frame(self):
        img, ro = super().frame()
        if ro.get('charging') and getattr(self, '_dose', SCAN_DOSE) > AN.HC.SAFE_DOSE:
            self._dose = AN.HC.SAFE_DOSE
            self.log.warn(f'charging: detection dose {SCAN_DOSE:.1e} -> {self._dose:.1e} C/m^2 (one back-off)')
        return img, ro

    def _with_slow(self, fn, *a):
        """Run ``fn`` with asic_nav.scan_kw -> the slow detection settings (asic_nav is not edited)."""
        self._orig_scan_kw = AN.scan_kw
        AN.scan_kw = self._slow_kw
        try:
            return fn(*a)
        finally:
            AN.scan_kw = self._orig_scan_kw
            self._orig_scan_kw = None

    def measure_band(self, band, pixel, min_pitch_px=12.0, tries=3):
        """ONE frame at the scan pixel, never zoom in (asic_nav zooms to 60 nm when the 1 um pitch is < 12 px: 2.5x
        the tiles). detect_shorts measures the pitch per frame; only the slope is taken from here."""
        sc, log = self.sc, self.log
        mag = AN.mag_for_pixel(sc, pixel)
        al = self.model['along_stage']
        c = list(band['centre'])
        c[1 if self.model['axis'] == 'x' else 0] = (al[0] + al[1]) / 2
        sc.set(stageX=float(c[0]), stageY=float(c[1]), mag=mag, **self._fast_kw(sc, mag))
        img, ro = self.frame()
        roi = AN.roi_for_band(ro, band, self.Jn, img.shape, shrink_px=3)
        if roi[2] - roi[0] >= 16 and roi[3] - roi[1] >= 16:
            slope, q = AN.estimate_slope(img, roi, band['orient'])
            band['slope'] = slope
            log(f"  {band.get('layer')} at {float(ro['pixel']) * 1e9:.0f} nm/px: slope {slope:.4f} (no zoom-in)")
        return float(pixel)

    def column_tune(self, band_i, pixel):
        """Pre-scan focus: ONE bracket, <= 9 frames, extend once, no widening; no stig here (flat curves live; the
        final fine_focus / fallback handles stig on the particle)."""
        sc, log = self.sc, self.log
        bands = self.model['bands']
        b = bands[band_i]
        mag = AN.mag_for_pixel(sc, pixel)
        tgt = list(b['centre'])
        al = self.model['along_stage']
        tgt[1 if self.model['axis'] == 'x' else 0] = (al[0] + al[1]) / 2
        sc.set(stageX=float(tgt[0]), stageY=float(tgt[1]), mag=mag, **self._fast_kw(sc, mag))
        img, ro = self.frame()
        roi = AN.roi_for_band(ro, b, self.Jn, img.shape)
        metric = (AN.wire_metric([(roi, b['orient'], b['slope'])]) if roi[2] - roi[0] > 16 and roi[3] - roi[1] > 16
                  else AN.HC.make_metric('hf', r_lo=1, r_hi=4))
        out = dict(focus=AN.HC.focus_bracket(sc, metric, step=AN.focus_step(ro, 0.4), n_each_side=3, n_avg=1, log=log,
                                             max_extend=1, max_widen=0, max_frames=9))
        self.S['column_tune'] = out
        self.phase('column tune')
        return out

    def refocus_fn(self, band):
        """Zoom-ladder refocus: <= 6 frames per step, extend once, never widen (asic_nav: max_extend 2, widen 2)."""
        def f(scope, img, ro, d):
            slope = (self.state.get('last_wf') or {}).get('slope', band['slope'])
            m = AN.wire_metric([(self._band_roi(ro, band, img.shape), band['orient'], slope)])
            mag = float(ro['mag'])
            scope.set(**self._fast_kw(scope, mag))                  # faster (~0.8 s) frames to focus
            r = AN.HC.focus_bracket(scope, m, step=AN.focus_step(ro, 0.4), n_each_side=2, n_avg=1, log=self.log,
                                    max_extend=1, max_widen=0, max_frames=6)
            scope.set(**self._slow_kw(scope, mag))                  # slow again to (re)detect
            self.S.setdefault('ladder_focus', []).append(dict(mag=float(ro['mag']), best=r['best'],
                                                               status=r['status'], curve=r['curve']))
            return None
        return f

    def verify(self, cand):
        return self._with_slow(super().verify, cand)        # zoom-ladder detection on slow frames

    def final_focus(self, band):
        """Overrides AsicHunt.final_focus: one call to the module-level ``final_focus`` (fine_focus if present)."""
        img, ro = self.frame()
        d = self.state.get('last_det') or {}
        if d:
            uv, size = (d['u'], d['v']), float(d.get('diam_px') or d.get('size_px') or 20)
        else:
            uv, size = AN.HC.image_centre(img.shape), 40.0
        slope = (self.state.get('last_wf') or {}).get('slope', band.get('slope', 0.0))
        part = (self._band_roi(ro, band, img.shape), band['orient'], slope)
        step = 2.5 * float(getattr(self.args, 'stig_step', 0.02))
        mag = float(ro['mag'])
        self.sc.set(**self._fast_kw(self.sc, mag))               # ~0.8 s frames for focus / stig
        try:
            fb = self._final_focus_call(uv, size, band, part, step, ro)
        finally:
            self.sc.set(**self._slow_kw(self.sc, mag))           # slow frames for the final lock / confirm
        self.S['final_focus'] = fb
        return fb

    def _final_focus_call(self, uv, size, band, part, step, ro):
        return final_focus(self.sc, self.sess, uv, size, self.log, orient=band['orient'], wire_part=part,
                           stig_step=step, ro=ro, use_fine_focus=not getattr(self.args, 'no_fine_focus', False))

    def scan(self):
        merged = self._with_slow(super().scan)              # tiles: slow frames (measure / tune stay fast)
        self.scan_good = [c for c in merged if c.get('ok')]
        self.S['shorts_passing'] = [dict(sx=c['sx'], sy=c['sy'], score=c['score'], diam_m=c.get('diam_m'),
                                         pitch_m=c.get('pitch_m'), resolved=c.get('resolved'),
                                         centre=c.get('centre_method')) for c in self.scan_good]
        return merged

    def final_checks(self, img, ro, det, last, lock, fb):
        c = super().final_checks(img, ro, det, last, lock, fb)
        ch = last.get('checks') or {}
        c['bridges_two_wires'] = bool(ch.get('spans_gap') and ch.get('touches_left_wire')
                                      and ch.get('touches_right_wire'))
        c['not_a_scratch'] = bool(ch.get('not_a_thin_line') and ch.get('round_enough')
                                  and ch.get('not_a_scratch_chain', True) and ch.get('not_a_strip_along_gap'))
        c['wires_resolved'] = bool(last.get('resolved', False))
        if det is not None:
            h, w = img.shape
            off = math.hypot(det[0] - (w - 1) / 2, det[1] - (h - 1) / 2) * float(ro['pixel'])
            c['centred<=0.3um'] = off <= 0.3e-6
        good = getattr(self, 'scan_good', [])
        x, y = lock.get('x'), lock.get('y')
        if good and x is not None:
            mine = [g for g in good if math.hypot(g['sx'] - x, g['sy'] - y) <= 2e-6]
            ref = max([g['score'] for g in mine] or [max(g['score'] for g in good)])
            comp = [g for g in good if math.hypot(g['sx'] - x, g['sy'] - y) > 2e-6 and g['score'] >= COMPETE_RATIO * ref]
            self.S['competing'] = [dict(sx=g['sx'], sy=g['sy'], score=g['score']) for g in comp]
            c['no_competing'] = not comp
        return c


def solve(client, submit=False, sandbox=False, root=None, debug_frames=False, seed=None, echo=print, extra=()):
    """Programmatic entry (tests / fakes): one run; logs to ``root``/track_short (default hunt_runs/track_short).
    Returns the summary dict (``summary['final']`` holds the answer and checks, ``summary['verdict']`` the reply)."""
    import argparse
    if submit and sandbox:
        raise AN.HC.SafetyError('submit and sandbox exclude each other')
    HC = AN.HC
    argv = list(extra) + (['--debug-frames'] if debug_frames else [])
    no_ff = '--no-fine-focus' in argv
    args = AN.add_common_args(argparse.ArgumentParser()).parse_args([a for a in argv if a != '--no-fine-focus'])
    args.no_fine_focus = no_ff
    args.submit_practice, args.sandbox, args.seed = bool(submit), bool(sandbox), seed
    log = HC.RunLog(TASK_DIR, root=root, echo=echo)
    log.summary.update(practice_id=PRACTICE_ID, args=vars(args))
    if sandbox:
        sess = HC.open_sandbox(client, PRACTICE_ID, log=log, seed=seed)
    else:
        sess = HC.open_practice(client, PRACTICE_ID, log=log, allow_submit=bool(submit), max_submits=1)
    if sess is None:
        log.save(result='not started')
        return log.summary
    hunt = TrackShort(sess, HC.Scope(sess, log), log, args, PRACTICE_ID)
    hunt.run(submit=bool(submit) and not sandbox)
    return log.summary


def main(argv=None, client=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    no_ff = '--no-fine-focus' in argv
    argv = [a for a in argv if a != '--no-fine-focus']

    class _Hunt(TrackShort):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.args.no_fine_focus = no_ff
    return AN.run_main(PRACTICE_ID, TASK_DIR, _Hunt, argv=argv, client=client,
                       description='PRACTICE-ONLY short-circuit (M3 bridge) finder for ' + PRACTICE_ID)


def _in_ipython():
    try:
        return __IPYTHON__                               # noqa: F821
    except NameError:
        return False


if __name__ == '__main__':
    res = main()
    if not _in_ipython():
        sys.exit(0 if res and res.get('ok') else 1)
