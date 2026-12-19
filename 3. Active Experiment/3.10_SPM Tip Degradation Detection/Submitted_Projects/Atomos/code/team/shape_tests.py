"""Eryn's window-based tip tests, ported for the classifier (NumPy only).

Each test compares the healthy lines 0-96 (onset is always >= 103) with a
window of lines after a change line, on the AVERAGE of trace and retrace with
each line's median removed (parachuting cancels; noise peaks shrink).
They run once per scan, at the last line, so per-bump Python loops are fine.

  t5_lopsided   T5 v2 (notebooks/lopsided_v2_test.py): left/right width
                asymmetry 30% below the top of strong bumps, measured from
                the CENTRE of the top -> debris / merged double-tip copies
  t9_flat_tops  T9 (notebooks/flat_top_test.py): flat plateau tops -> flat-ended
                fracture (same peaks and baseline as T5, different number)
  t5c_columns   T5c (notebooks/lopsided_columns_test.py): T5 run down the
                columns of a block -> up/down double-tip offsets on beads
  t4b_*         T4b (notebooks/ghost_side_test.py): rate of strong peaks with
                a weaker partner 5-45 nm away -> added points (double/debris)
                on thin features. Per-line counts, so it can also run causally.
  t7b_speed     T7b (notebooks/grating_speed_test.py): grating change speed,
                ramp (blunting) vs step (fracture / debris), whole scan
  t9_band_ratio Eryn's T9 trust check: top band / height of strong peaks
  sample_type   Eryn's recogniser (notebooks/sample_type_test.py), lines 0-96 only
  t7_grating    T7 (notebooks/grating_edge_test.py): shift of left and right
                ridge edges and the ridge depth on gratings; gated by
                is_grating() (periodic, deep, every early line = their average),
                decided from the data, never from sample_category
  t8_pores      T8 (notebooks/pore_shape_test.py): hole cross-sections whose
                centre slides the same way every line (a tilted lens = double
                tip), and hole width / height

All by Eryn (materials); ported by Adry with Claude. The port is checked
against her scripts' output (tools/check_shape_tests.py).
"""

import numpy as np

REF = 97


def averaged(trace, retrace):
    z = (np.asarray(trace, dtype=np.float64) + np.asarray(retrace, dtype=np.float64)) / 2
    return z - np.median(z, axis=1, keepdims=True)


def base_noise(z):
    noise = 1.4826 * np.median(np.abs(np.diff(z[:REF], axis=1))) / np.sqrt(2)
    return noise, max(5 * noise, 0.3)


# ------------------------------------------------------------------ T5 v2
def _peak_stats(z, P, noise):
    """Strong peaks as (prominence, T5 asymmetry from centre of top, T9 flatness,
    signed asymmetry in px: + = wider on the low-index side)."""
    s = np.convolve(z, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom < P:
            continue
        lv = h - 0.3 * prom
        lb = np.where(s[:k] < lv)[0]; rb = np.where(s[k + 1:] < lv)[0]
        if not lb.size or not rb.size:
            continue
        xl = lb[-1]; xr = k + 1 + rb[0]
        top = h - max(3 * noise, 0.02 * prom)
        j0 = k
        while j0 > xl and s[j0 - 1] >= top:
            j0 -= 1
        j1 = k
        while j1 < xr and s[j1 + 1] >= top:
            j1 += 1
        c = (j0 + j1) / 2
        out.append((prom, abs((c - xl) - (xr - c)) / (xr - xl), (j1 - j0 + 1) / (xr - xl),
                    (c - xl) - (xr - c)))
    return out


def _t5_peaks(z, P, noise):
    return [(p[0], p[1]) for p in _peak_stats(z, P, noise)]


def _window_rise(z, pitch, after_lines, col, context_lines=(), per_line=False):
    """Median robust z over after_lines (vs lines 0-96, capped +-5) of the
    prominence-weighted mean over the last W lines of per-peak number `col`
    (1 = T5 asymmetry, 2 = T9 flatness). context_lines: extra lines (>= 97)
    the windows may look back into but that are not scored. nan if no baseline.
    per_line=True returns the array of capped z values instead (analysis)."""
    noise, P = base_noise(z)
    W = 8 if pitch == 1 else 4
    base_lines = list(range(0, REF))
    after_lines = [y for y in after_lines if y >= REF]
    win_lines = sorted(set(after_lines) | {y for y in context_lines if y >= REF})
    pk = {y: _peak_stats(z[y], P, noise) for y in base_lines + win_lines}
    allp = [p[0] for y in base_lines for p in pk[y]]
    pbig = max(3 * P, 0.3 * np.percentile(allp, 95)) if allp else 3 * P
    lines = base_lines + win_lines

    def value(y):
        st = [p for yy in lines if y - W < yy <= y for p in pk[yy] if p[0] >= pbig]
        if len(st) < 2:
            return np.nan
        w = np.array([p[0] for p in st])
        return float(np.sum(w * np.array([p[col] for p in st])) / w.sum())
    base = np.array([value(y) for y in base_lines if y >= W])
    base = base[np.isfinite(base)]
    if base.size < 8:
        return np.array([]) if per_line else np.nan
    med = np.median(base); mad = max(1.4826 * np.median(np.abs(base - med)), 0.02)
    after = np.array([value(y) for y in after_lines])
    after = after[np.isfinite(after)]
    zs = np.clip((after - med) / mad, -5, 5)
    if per_line:
        return zs
    if not after.size:
        return np.nan
    return float(np.median(zs))


def t5_lopsided(z, pitch, after_lines):
    """T5 v2 median robust z over after_lines (Eryn uses every 3rd line)."""
    return _window_rise(z, pitch, after_lines, 1)


def t9_flat_tops(z, pitch, after_lines, context_lines=()):
    """T9 (notebooks/flat_top_test.py): width within max(3*noise, 2% of height)
    of the top / width 30% below the top. Up = flat-ended fracture. Classifier
    only; meaningless on gratings and pores."""
    return _window_rise(z, pitch, after_lines, 2, context_lines)


def t5c_block(zb, P, pbig, noise, step):
    """T5c on a block of lines zb: (size, signed, n_peaks). size = prominence-
    weighted mean top/bottom asymmetry of strong column-peaks (every step-th column)."""
    pk = []
    for x in range(0, zb.shape[1], step):
        pk += [p for p in _peak_stats(zb[:, x], P, noise) if p[0] >= pbig]
    if len(pk) < 5:
        return np.nan, np.nan, len(pk)
    w = np.array([p[0] for p in pk])
    return (float(np.sum(w * np.array([p[1] for p in pk])) / w.sum()),
            float(np.sum(w * np.array([p[3] for p in pk])) / w.sum()), len(pk))


def t5c_columns(z, pitch, a0, a1):
    """T5c (size_before, size_after): lines 0-96 vs lines a0..a1-1. Eryn: use the
    absolute after-value at 1 nm/px (beads ~100 lines tall don't fit in 0-96)."""
    noise, P = base_noise(z)
    pbig = max(3 * P, 0.3 * np.percentile(z[:REF], 99.5))
    step = 2 if pitch == 1 else 1
    return t5c_block(z[:REF], P, pbig, noise, step)[0], t5c_block(z[a0:a1], P, pbig, noise, step)[0]


# ------------------------------------------------------------------ T4b
def _t4b_peaks(line, P):
    s = np.convolve(line, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    xs, ps = [], []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        prom = h - max(s[l0:k + 1].min(), s[k:r0 + 1].min())
        if prom >= P:
            xs.append(k); ps.append(prom)
    return np.array(xs), np.array(ps)


def t4b_setup(z):
    """(P, pbig) from lines 0-96 (every 2nd line), as in Eryn's script."""
    noise, P = base_noise(z)
    allp = np.concatenate([_t4b_peaks(z[y], P)[1] for y in range(0, REF, 2)])
    return P, (max(3 * P, 0.3 * np.percentile(allp, 95)) if allp.size else 3 * P)


def t4b_line_counts(line, P, pbig, pitch):
    """One line -> (n_strong, n_left_partners, n_right_partners). A partner is the
    nearest peak with prominence 20-85% of the strong one, 5-45 nm away."""
    xs, ps = _t4b_peaks(line, P)
    dmin, dmax = 5 / pitch, 45 / pitch
    ns = nl = nr = 0
    for x, p in zip(xs, ps):
        if p < pbig:
            continue
        ns += 1
        d = xs - x
        weak = (ps >= 0.2 * p) & (ps <= 0.85 * p) & (np.abs(d) >= dmin) & (np.abs(d) <= dmax)
        if not weak.any():
            continue
        dl = d[weak & (d < 0)]; dr = d[weak & (d > 0)]
        if dl.size and (not dr.size or -dl.max() < dr.min()):
            nl += 1
        elif dr.size:
            nr += 1
    return ns, nl, nr


def t4b_block(counts):
    """counts: array (lines, 3) from t4b_line_counts -> (partner_rate, side_bias, n_strong)."""
    ns, nl, nr = np.asarray(counts).reshape(-1, 3).sum(0)
    if ns < 10:
        return np.nan, np.nan, int(ns)
    return (nl + nr) / ns, abs(nl - nr) / max(nl + nr, 1), int(ns)


def t4b_partners(z, pitch, a0, a1):
    """T4b block test: (rate_before, rate_after, bias_before, bias_after)."""
    P, pbig = t4b_setup(z)
    b = t4b_block([t4b_line_counts(z[y], P, pbig, pitch) for y in range(0, REF)])
    a = t4b_block([t4b_line_counts(z[y], P, pbig, pitch) for y in range(a0, a1)])
    return b[0], a[0], b[1], a[1]


# ------------------------------------------------------------------ T7
def is_grating(z):
    """Grating = every early line matches the average line (corr > 0.95), and the
    average line is periodic (>= 6 midpoint crossings, spacing varies < 10%) and
    deep (10-90% range > 10 x noise). Tested: 32/32 gratings, 0/168 others."""
    base = z[:REF]
    m = np.median(base, axis=0)
    a = base - base.mean(axis=1, keepdims=True); b = m - m.mean()
    corr = np.median(np.sum(a * b, 1) / np.sqrt(np.sum(a ** 2, 1) * np.sum(b ** 2) + 1e-12))
    s = np.convolve(m, np.ones(3) / 3, 'same')
    x = s - (np.percentile(s, 10) + np.percentile(s, 90)) / 2
    i = np.where(np.sign(x[:-1]) != np.sign(x[1:]))[0]; i = i[(i > 2) & (i < s.size - 3)]
    gaps = np.diff(i[::2]) if i.size >= 6 else np.array([])
    regular = np.std(gaps) / np.mean(gaps) if gaps.size >= 3 else 9.9
    noise = 1.4826 * np.median(np.abs(np.diff(base, axis=1))) / np.sqrt(2)
    depth = (np.percentile(s, 90) - np.percentile(s, 10)) / max(noise, 1e-6)
    return bool(corr > 0.95 and i.size >= 6 and regular < 0.1 and depth > 10)


def _crossings(line, mid):
    s = np.convolve(line, np.ones(3) / 3, 'same'); a = s - mid
    i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]; i = i[(i > 2) & (i < s.size - 3)]
    x = i + a[i] / (a[i] - a[i + 1]); rising = a[i + 1] > a[i]
    return x[rising], x[~rising]


def t7_grating(z, after_lines):
    """(L, R, depth_ratio): median shift of left / right ridge edges (px) and
    ridge depth after vs before. Call only if is_grating(z)."""
    base = z[:REF]
    mid0 = (np.percentile(base, 10) + np.percentile(base, 90)) / 2
    ref_r, ref_f = _crossings(np.median(base, 0), mid0)

    def match(x, ref):
        if not x.size or not ref.size:
            return np.nan
        dd = x[:, None] - ref[None, :]; j = np.argmin(np.abs(dd), 1)
        m = dd[np.arange(x.size), j]
        period = np.median(np.diff(ref)) if ref.size > 2 else 50
        m = m[np.abs(m) < period / 2]
        return np.median(m) if m.size else np.nan

    def summary(ys):
        sr, sf, dep = [], [], []
        for y in ys:
            lo, hi = np.percentile(z[y], 10), np.percentile(z[y], 90)
            rr, ff = _crossings(z[y], (lo + hi) / 2)
            sr.append(match(rr, ref_r)); sf.append(match(ff, ref_f)); dep.append(hi - lo)
        return [np.nanmedian(v) if np.isfinite(v).any() else np.nan for v in (np.array(sr), np.array(sf), np.array(dep))]
    b = summary(range(10, REF, 3))
    a = summary(after_lines)
    return a[0] - b[0], a[1] - b[1], a[2] / b[2] if b[2] else np.nan


def _t7b_crossings(s, mid):
    a = s - mid
    i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    i = i[(i > 2) & (i < s.size - 3)]
    x = i + a[i] / (a[i] - a[i + 1]); up = a[i + 1] > a[i]
    return x[up], x[~up]


def _t7b_match(x, ref):
    if not x.size or not ref.size:
        return np.nan
    dd = x[:, None] - ref[None, :]; j = np.argmin(np.abs(dd), 1); m = dd[np.arange(x.size), j]
    period = np.median(np.diff(ref)) if ref.size > 2 else 50
    m = m[np.abs(m) < period / 2]
    return np.median(m) if m.size else np.nan


def t7b_speed(z):
    """T7b (notebooks/grating_speed_test.py), whole scan seen so far (class decided
    at the last line). Change c(y) = |L| + |R| + 20(1 - depth), 9-line running median;
    final = median of the last 100 lines; rise = lines from 10% to 90% of final.
    Returns (rise, final, L, R, depth, asym); rise = nan if final < 1 (no clear change).
    Call only if is_grating(z)."""
    n = z.shape[0]
    S = np.apply_along_axis(lambda v: np.convolve(v, np.ones(3) / 3, 'same'), 1, z)
    base = np.median(S[:REF], 0); lo, hi = np.percentile(base, 10), np.percentile(base, 90)
    ref_r, ref_f = _t7b_crossings(base, (lo + hi) / 2); depth0 = hi - lo
    Ls, Rs, D = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for y in range(REF, n):
        l, h = np.percentile(S[y], 10), np.percentile(S[y], 90)
        rr, ff = _t7b_crossings(S[y], (l + h) / 2)
        Ls[y], Rs[y], D[y] = _t7b_match(rr, ref_r), _t7b_match(ff, ref_f), (h - l) / depth0
    c = np.nan_to_num(np.abs(Ls)) + np.nan_to_num(np.abs(Rs)) + 20 * (1 - np.nan_to_num(D, nan=1))
    c[:REF] = 0
    cs = np.array([np.median(c[max(REF, y - 4):y + 5]) for y in range(n)]); cs[:REF] = 0
    final = np.median(cs[-100:])
    Lf, Rf, Df = np.nanmedian(Ls[-100:]), np.nanmedian(Rs[-100:]), np.nanmedian(D[-100:])
    asym = abs(Lf + Rf) / (abs(Lf) + abs(Rf) + 1e-9)
    if final < 1:
        return np.nan, float(final), Lf, Rf, Df, asym
    y10 = int(np.argmax(cs >= 0.1 * final)); y90 = int(np.argmax(cs >= 0.9 * final))
    return float(y90 - y10), float(final), Lf, Rf, Df, asym


# ------------------------------------------------------------------ T9 trust
def t9_band_ratio(z):
    """Eryn's T9 trust check: median over strong peaks of lines 0-96 of
    band / height, band = max(3*noise, 2% of height). < ~0.05 = tall features,
    T9 reliable alone; thin features (rings 1-2 nm) reach 0.11-0.15. nan if no peaks."""
    noise, P = base_noise(z)
    pk = [p for y in range(REF) for p in _peak_stats(z[y], P, noise)]
    if not pk:
        return np.nan
    prom = np.array([p[0] for p in pk])
    strong = prom[prom >= max(3 * P, 0.3 * np.percentile(prom, 95))]
    return float(np.median(np.maximum(3 * noise, 0.02 * strong) / strong))


# ------------------------------------------------------------------ sample type
def _flanks(line, P, pbig, pitch):
    """T11 lower-flank slopes (nm/nm) of strong bumps on one line (both sides)."""
    s = np.convolve(line, np.ones(3) / 3, 'same'); n = s.size
    idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
    out = []
    for k in idx:
        h = s[k]; L = np.where(s[:k] > h)[0]; R = np.where(s[k + 1:] > h)[0]
        l0 = L[-1] if L.size else 0; r0 = k + 1 + R[0] if R.size else n - 1
        lo = max(s[l0:k + 1].min(), s[k:r0 + 1].min()); prom = h - lo
        if prom < pbig:
            continue
        for side in (-1, 1):
            seg = s[l0:k + 1][::-1] if side < 0 else s[k:r0 + 1]
            a45 = np.where(seg < lo + 0.45 * prom)[0]; a05 = np.where(seg < lo + 0.05 * prom)[0]
            if a45.size and a05.size and a05[0] > a45[0]:
                out.append((a05[0] - a45[0]) * pitch / (0.4 * prom))
    return out


def sample_type(z, pitch):
    """Eryn's recogniser (notebooks/sample_type_test.py) from lines 0-96 only:
    'GRATING', 'PORES', 'TALL-ROUND' (steep consistent lower flanks: beads, calm
    bacteria) or 'THIN' (fibres, DNA, ...). Never uses sample_category."""
    zb = z[:REF]
    noise = 1.4826 * np.median(np.abs(np.diff(zb, axis=1))) / np.sqrt(2)
    med = np.median(zb, 0)
    corr = np.median([np.corrcoef(zb[y], med)[0, 1] for y in range(zb.shape[0])])
    s = np.convolve(med, np.ones(3) / 3, 'same'); lo, hi = np.percentile(s, 10), np.percentile(s, 90)
    a = s - (lo + hi) / 2; i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    xi = i[a[i + 1] > a[i]]; sp = np.diff(xi)
    if corr > 0.95 and xi.size >= 6 and sp.size > 2 and sp.std() / sp.mean() < 0.10 \
            and (hi - lo) / max(noise, 1e-6) > 10:
        return 'GRATING'
    down = -np.percentile(zb, 0.5); up = np.percentile(zb, 99.5)
    if down > 2.0 and down > 5 * max(up, 0.1):
        return 'PORES'
    P = max(5 * noise, 0.3); pbig = max(3 * P, 0.3 * up)
    f = [v for y in range(zb.shape[0]) for v in _flanks(zb[y], P, pbig, float(pitch))]
    if len(f) >= 30:
        m = np.median(f); spread = np.percentile(f, 90) / max(np.percentile(f, 10), 1e-6)
        if m < 1.2 and spread < 2.5:
            return 'TALL-ROUND'
    return 'THIN'


def tall_bumps_per_line(z, pitch):
    """Mean number of tall bumps (T11 strong peaks) per line in lines 0-96
    (beads are dense, bacteria sparse: Eryn's T5c gate idea)."""
    zb = z[:REF]
    noise = 1.4826 * np.median(np.abs(np.diff(zb, axis=1))) / np.sqrt(2)
    P = max(5 * noise, 0.3); pbig = max(3 * P, 0.3 * np.percentile(zb, 99.5))
    return float(np.mean([len(_flanks(zb[y], P, pbig, float(pitch))) / 2 for y in range(zb.shape[0])]))


# ------------------------------------------------------------------ T8
def _runs(row, thr):
    m = np.concatenate([[0], (row < -thr).astype(int), [0]]); dd = np.diff(m)
    s = np.where(dd == 1)[0]; e = np.where(dd == -1)[0]
    keep = (e - s) >= 2
    return s[keep], e[keep]


def _block_shifts(z, y0, y1, thr):
    sh = []; nrun = 0
    prev = _runs(z[y0], thr)
    for y in range(y0 + 1, y1):
        cur = _runs(z[y], thr); nrun += len(cur[0])
        for s1, e1 in zip(*cur):
            for s0, e0 in zip(*prev):
                if s1 < e0 and s0 < e1:
                    if min(e1 - s1, e0 - s0) >= 0.5 * max(e1 - s1, e0 - s0):
                        sh.append((s1 + e1) / 2 - (s0 + e0) / 2)
                    break
        prev = cur
    sh = np.array(sh)
    if sh.size < 20:
        return np.nan, nrun / max(y1 - y0, 1)
    med = float(np.median(sh))
    same = float(np.mean(np.sign(sh[sh != 0]) == np.sign(med))) if med != 0 and (sh != 0).any() else 0.5
    return same, nrun / (y1 - y0)


def _block_aspect(z, y0, y1, thr):
    open_ = []; done = []
    for y in range(y0, y1):
        s_, e_ = _runs(z[y], thr); new = []
        for s1, e1 in zip(s_, e_):
            hit = None
            for h in open_:
                if s1 < h['e'] and h['s'] < e1:
                    hit = h; break
            if hit is None:
                new.append({'s': s1, 'e': e1, 'top': y, 'w': e1 - s1, 'cut': y == y0})
            else:
                open_.remove(hit); hit.update(s=s1, e=e1, w=max(hit['w'], e1 - s1)); new.append(hit)
        for h in open_:
            if not h['cut'] and h['w'] >= 3:
                done.append(h['w'] / max(y - h['top'], 1))
        open_ = new
    return float(np.median(done)) if len(done) >= 3 else np.nan


def t8_pores(z, a0, a1):
    """(same_before, same_after, aspect_before, aspect_after, holes_ratio)."""
    thr = max(0.25 * abs(np.percentile(z[:REF], 0.5)), 1.0)
    sb, nb = _block_shifts(z, 0, REF, thr)
    sa, na = _block_shifts(z, a0, a1, thr)
    ab = _block_aspect(z, 0, REF, thr); aa = _block_aspect(z, a0, a1, thr)
    return sb, sa, ab, aa, (na / nb if nb > 0 else np.nan)
