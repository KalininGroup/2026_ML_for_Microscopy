"""Helpers for the two asic tasks (track-crack, track-short): layout of the deprocessed window and line-profile detectors.

Layout (public simulator page, ``buildASIC``; fixed, not drawn from the seed or the options):
the window spans x 300..540 um, z -250..150 um and is cut into five bands of 48 um. From the left: M1 (x 300..348,
lines along x), M2 (348..396, along z), M3 (396..444, along x), M4 (444..492, along z), then bare dielectric.
Line i of a level along z (M2, M4) is centered at x = band_start + 2 + (i + 0.5) * pitch and runs z -250..150; line i
of a level along x (M1, M3) is centered at z = -249 + (i + 0.5) * pitch and runs from 1 um inside the band's left edge
to 1 um inside its right edge. Heights above the substrate: M3 2.4..3.25 um, M4 4.0..4.85 um.

Drawn per seed (and overridable by the task's options): line widths and spaces (M3 0.30..0.60 / 0.30..0.60 um,
M4 0.60..1.20 / 0.60..1.20 um), the crack width (0.3..0.6 um), the short particle's diameter (1.2..2.2 um).

Where the flaws go (generator, flaw stream): the M4 crack is on line floor(n * (0.3 .. 0.7)) of the n M4 lines, with
its center in z -150..50 um; the short particle sits on the M3 band, centered on the space after M3 line i = 2..21,
x 404..436 um. The solvers search those regions first and widen the search if they come up empty.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

WIN_X0, WIN_X1, WIN_Z0, WIN_Z1 = 300.0, 540.0, -250.0, 150.0
BAND_W = 48.0
M3_X0, M3_X1 = WIN_X0 + 2 * BAND_W, WIN_X0 + 3 * BAND_W      # 396 .. 444
M4_X0, M4_X1 = WIN_X0 + 3 * BAND_W, WIN_X0 + 4 * BAND_W      # 444 .. 492
M3_TOP, M4_TOP = 3.25, 4.85


def robust_sigma(a: np.ndarray, axis=None) -> np.ndarray:
    med = np.median(a, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(a - med), axis=axis) + 1e-9


# ---- column ------------------------------------------------------------------------------------------------------------

def stig_setting(sc, st: dict, tr=None, edge: float = 0.7, max_cost: float = 13.0, a_max: float = 1.2) -> dict:
    """Stigmator setting from ``sc.stigmate(apply=False)``'s result, refitted over a wider range when needed.

    The shared fit (vision.astig_fit) searches |A0| <= 0.75. With a larger hidden astigmatism it lands in a false
    minimum near zero whose misfit is large (seen: cost 53 and 78 against 5.4 to 9.2 for good fits on these
    scenes), or near the edge. Then the same three frames are fitted again over |A0| <= a_max: no new frames, about
    0.7 s more client time, and only in that case.

    ``max_cost`` was 20 until Dec 16: false minima with a misfit of 16 to 19 slipped under it (hidden 0.85 to 1.0,
    estimates 0.23 to 0.56; track-short seeds 4130 and 4168 and track-crack 4026 ended "not sharp" or 83 nm off).
    Good fits: 5.4 to 9.2 locally, median 6.4 on the server, where 7 of 389 practice fits lie above 13.
    """
    a = np.asarray(st.get("A0", (0.0, 0.0)), float)
    if st.get("ok") and np.hypot(*a) < edge and float(st.get("cost", 0.0)) < max_cost:
        return dict(st["set"])
    from .. import vision as vi
    from .. import physics as ph
    c = sc.t.controls
    f0 = st["frames"][0]
    spot_px = 0.5 * ph.probe_m(float(c["spot"]), float(c["wd"]), float(c["hv"])) * 1e6 / f0.pix
    r = vi.astig_fit([f.img for f in st["frames"]], st["stigs"], st["c_px"], spot_px, a_max=a_max, n_modes=1500)
    if not r.get("ok"):
        return dict(st["set"])
    if st.get("ok") and np.hypot(*a) < edge and float(np.hypot(*(np.array(r["A0"]) - a))) < 0.05:
        # the wider search confirms the first fit: that one stands (it used more modes; on stored server frames
        # the two differ by 0.02 at most where the first was right, 8 fits with a misfit of 17 to 52)
        if tr is not None:
            tr.decision("stigmate", "large misfit: the wider fit confirms the first", first=[float(q) for q in a], wide=r["A0"],
                        cost=st.get("cost"), wide_cost=r.get("cost"))
        return dict(st["set"])
    b = np.clip(np.array(r["A0"]), -1.0, 1.0)                        # the stigmators' range
    out = {"stigX": float(-b[0]), "stigY": float(-b[1])}
    if tr is not None:
        tr.decision("stigmate", "astigmatism near the edge of the shared fit's range: refitted wider",
                    first=[float(q) for q in a], wide=r["A0"], cost=r.get("cost"), set=out)
    return out


# ---- lines in a frame ---------------------------------------------------------------------------------------------------

def pitch_px(prof: np.ndarray, p_min: float, p_max: float, nb: int = 10) -> float:
    """Period [px] of a line grating seen in a 1-D profile, between p_min and p_max.

    Epoch folding: for each trial period the profile is folded into ``nb`` phase bins and the share of its variance
    that the folded mean explains is computed. The true period and its multiples explain nearly the same share; the
    shortest trial period that reaches 85 % of the best is taken (fractional periods are handled, unlike a lag search).
    """
    a = prof.astype(np.float64)
    a = a - ndi.uniform_filter1d(a, size=int(max(3, 2 * p_max)) | 1, mode="nearest")
    tot = float((a * a).sum()) + 1e-12
    x = np.arange(len(a), dtype=np.float64)
    lo_T = max(2.0, p_min)
    Ts = lo_T * np.exp(np.arange(0.0, np.log(max(p_max, lo_T * 1.01) / lo_T), 0.0015))    # steps of 0.15 %
    if len(Ts) < 3 or len(a) < 2 * p_min:
        return float("nan")
    R = np.empty(len(Ts))
    for i, T in enumerate(Ts):
        ph = ((x / T) % 1.0 * nb).astype(np.int64)
        sm = np.bincount(ph, a, nb)
        ct = np.bincount(ph, minlength=nb)
        R[i] = float((sm * sm / np.maximum(ct, 1)).sum()) / tot
    best = float(R.max())
    loc = [i for i in range(1, len(R) - 1) if R[i] >= R[i - 1] and R[i] >= R[i + 1] and R[i] >= 0.85 * best]
    i = loc[0] if loc else int(np.argmax(R))
    if 0 < i < len(R) - 1:
        den = R[i - 1] - 2 * R[i] + R[i + 1]
        if den < 0:
            return float(Ts[i] * np.exp(0.0015 * 0.5 * (R[i - 1] - R[i + 1]) / den))
    return float(Ts[i])


def grating_lines(prof: np.ndarray, lo: int, hi: int, pix: float, p_um: tuple[float, float] = (0.8, 4.0)) -> dict:
    """Lines of a grating seen in a 1-D profile across them (indices lo..hi): centers [px], widths [px], pitch [px].

    The pitch comes from the autocorrelation; the profile is then smoothed with a sixth of the pitch, which merges a
    line's bright edges (secondary-electron edge effect) with its top, and each line is a local maximum. Its width is
    measured at the level halfway between its maximum and the darker of the two neighboring minima. The bright
    edges are clipped first (at the 75th percentile), so that the profile is a plain line / space wave whose half
    period does not fold onto itself.
    """
    seg = prof[lo:hi].astype(np.float64)
    seg = np.minimum(seg, np.percentile(seg, 75))      # flatten the bright edges: a plain line / space wave
    if len(seg) < 12:
        return {"c": np.array([]), "w": np.array([]), "pitch": float("nan")}
    P = pitch_px(seg, p_um[0] / pix, p_um[1] / pix)
    if not np.isfinite(P):
        return {"c": np.array([]), "w": np.array([]), "pitch": float("nan")}
    g = ndi.gaussian_filter1d(seg, max(0.7, P / 6.0))
    mx = ndi.maximum_filter1d(g, size=int(max(3, 0.6 * P)) | 1)
    pk = np.nonzero((g == mx))[0]
    pk = pk[(pk > 0.3 * P) & (pk < len(g) - 1 - 0.3 * P)]
    if len(pk) > 1:                      # a flat top can give two equal maxima: keep one per line
        keep = [pk[0]]
        for k in pk[1:]:
            if k - keep[-1] < 0.5 * P:
                if g[k] > g[keep[-1]]:
                    keep[-1] = k
            else:
                keep.append(k)
        pk = np.array(keep)
    cs, ws = [], []
    raw = g                              # the smoothed profile: one bump per line, its top free of the edge peaks
    for k in pk:
        a, b = int(max(0, k - 0.7 * P)), int(min(len(g) - 1, k + 0.7 * P))
        left_min = a + int(np.argmin(raw[a:k + 1])) if k > a else a
        right_min = k + int(np.argmin(raw[k:b + 1]))
        top = float(raw[k])
        level = 0.5 * (top + max(raw[left_min], raw[right_min]))
        # half-level crossings around the peak (sub-pixel)
        i = k
        while i > left_min and raw[i] > level:
            i -= 1
        ul = i + (level - raw[i]) / (raw[i + 1] - raw[i]) if raw[i + 1] != raw[i] else i
        j = k
        while j < right_min and raw[j] > level:
            j += 1
        ur = j - 1 + (raw[j - 1] - level) / (raw[j - 1] - raw[j]) if raw[j - 1] != raw[j] else j
        cs.append(lo + 0.5 * (ul + ur))
        ws.append(max(1.0, ur - ul))
    cs, ws = np.array(cs), np.array(ws)
    if len(ws) >= 3:                     # a line cut by the end of the band is narrower: leave it out
        ok = ws >= 0.7 * np.median(ws)
        cs, ws = cs[ok], ws[ok]
    return {"c": cs, "w": ws, "pitch": float(P)}


def pitch_range(p_um: float, tol: float = 0.06) -> tuple[float, float]:
    """Search range for a pitch already measured [um] (+- tol), or the full range when it is unknown."""
    return (p_um * (1 - tol), p_um * (1 + tol)) if np.isfinite(p_um) and p_um > 0 else (0.8, 4.0)


def detrend(p: np.ndarray, win: int) -> np.ndarray:
    """Profile minus its running median (removes slow shading along a line)."""
    win = int(max(5, win)) | 1
    return p - ndi.median_filter(p, size=win, mode="reflect")


def box_mean(z: np.ndarray, k: int) -> np.ndarray:
    """Running mean of width k (k >= 1), edges padded with the nearest value. For an even k the window of
    sample i is centered at i - 0.5 (scipy's convention)."""
    k = int(max(1, k))
    return z.copy() if k == 1 else ndi.uniform_filter1d(z, size=k, mode="nearest")


# ---- M4: a gap in one line ------------------------------------------------------------------------------------------------

def m4_lines(f, x_lo: float = M4_X0 + 1.0, x_hi: float = M4_X1 - 1.0, p_um: tuple[float, float] = (0.8, 4.0)) -> dict:
    """M4 lines (they run along z, image columns) in frame ``f``: centers and widths [px], pitch [px].
    ``p_um``: the range of the pitch search [um] (narrow it when the pitch is known: the search is most of the time)."""
    img = f.img
    w = img.shape[1]
    u_lo, _ = f.uv(x_lo, 0.0)
    u_hi, _ = f.uv(x_hi, 0.0)
    lo, hi = int(max(1, np.ceil(u_lo))), int(min(w - 2, np.floor(u_hi)))
    if hi - lo < 12:
        return {"c": np.array([]), "w": np.array([]), "pitch": float("nan"), "lo": lo, "hi": hi}
    col = np.median(img[::2], axis=0)                 # every other row: the median is as good, in half the time
    G = grating_lines(col, lo, hi + 1, f.pix, p_um)
    G.update(lo=lo, hi=hi, col=col)
    return G


def line_profile(img: np.ndarray, c: float, w: float, axis: int = 0) -> np.ndarray:
    """Mean along a line over its inner part (center +- a quarter of its width, at least the nearest column or two),
    which leaves out the bright edges. ``axis=0``: the line runs down the image (columns c); 1: across (rows c)."""
    half = max(0.5, 0.25 * w)
    a, b = int(np.floor(c - half + 0.5)), int(np.ceil(c + half - 0.5))
    a, b = max(a, 0), min(b, img.shape[1 - axis] - 1)
    if b < a:
        b = a
    return img[:, a:b + 1].mean(axis=1) if axis == 0 else img[a:b + 1, :].mean(axis=0)


def gap_scores(prof: np.ndarray, pix: float, w_lo: float = 0.12, w_hi: float = 1.2, trend_um: float = 5.0):
    """Dip statistic along a line profile: for each row, the most negative matched-filter z-score over gap widths
    w_lo..w_hi [um] (and at least 1 px). Returns (score >= 0 where dark, best width [px], noise sigma)."""
    d = detrend(prof.astype(np.float64), int(round(trend_um / pix)))
    sig = float(robust_sigma(d))
    z = d / sig
    best = np.zeros_like(z)
    kbest = np.ones_like(z)
    # every width from 1 px up to 6 px (a narrow gap is bracketed by bright edges: a wider window would take one
    # of them in), then geometric steps up to w_hi
    k_lo, k_hi = max(1, int(np.floor(w_lo / pix))), max(1, int(np.ceil(w_hi / pix)))
    ks = sorted(set(range(k_lo, min(6, k_hi) + 1)) | {int(k) for k in np.round(np.geomspace(min(6, k_hi), k_hi, 5))})
    for k in ks:
        s = -box_mean(z, k) * np.sqrt(k)
        upd = s > best
        best[upd] = s[upd]
        kbest[upd] = k
    return best, kbest, sig


def crack_candidates(f, z_lo: float = -1e9, z_hi: float = 1e9, x_lo: float = M4_X0 + 1.0, x_hi: float = M4_X1 - 1.0,
                     edge_px: int = 6, per_line: int = 2, p_um: tuple[float, float] = (0.8, 4.0)) -> tuple[list[dict], dict]:
    """Dark dips along the M4 lines of frame ``f``, strongest first. Each: x, z [um], score, line index, neighbors."""
    L = m4_lines(f, x_lo, x_hi, p_um)
    runs = list(zip(L["c"], L["w"]))
    img = f.img
    h = img.shape[0]
    _, v_lo = f.uv(0.0, z_lo)
    _, v_hi = f.uv(0.0, z_hi)
    v0, v1 = int(max(edge_px, np.floor(v_lo))), int(min(h - 1 - edge_px, np.ceil(v_hi)))
    scores = []
    for r in runs:
        s, k, sig = gap_scores(line_profile(img, r[0], r[1]), f.pix)
        scores.append((s, k, sig))
    out = []
    for i, (r, (s, k, sig)) in enumerate(zip(runs, scores)):
        ss = s.copy()
        ss[:v0] = 0
        ss[v1 + 1:] = 0
        for _ in range(per_line):
            v = int(np.argmax(ss))
            if ss[v] <= 0:
                break
            kk = int(k[v])
            # neighbors' dip at the same rows (a scratch crosses several lines)
            nb = []
            for j in (i - 1, i + 1):
                if 0 <= j < len(runs):
                    sj = scores[j][0]
                    nb.append(float(sj[max(0, v - 3 * kk):v + 3 * kk + 1].max()))
            u = float(r[0])
            x, z = f.xz(u, v - (0.5 if kk % 2 == 0 else 0.0))
            out.append({"x": float(x), "z": float(z), "u": float(u), "v": float(v), "score": float(ss[v]), "k": kk,
                        "line": i, "w_px": float(r[1]), "nb": nb, "sig": sig})
            ss[max(0, v - 4 * kk - 4):v + 4 * kk + 5] = 0
    out.sort(key=lambda c: -c["score"])
    return out, L


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [a, b] (inclusive) of the True runs of a 1-D mask."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def _cross(p: np.ndarray, i: int, j: int, level: float) -> float:
    """Sub-pixel position between samples i and j (adjacent) where p crosses level."""
    a, b = float(p[i]), float(p[j])
    return i + (j - i) * ((a - level) / (a - b) if a != b else 0.5)


def gap_at(f, x0: float, z0: float, search_um: float = 2.0, p_um: tuple[float, float] = (0.8, 4.0)) -> dict:
    """Measure a break in the vertical M4 line nearest (x0, z0) in a high-magnification frame ``f``.

    Returns the break's center (x, z) [um], its length along the line [um], and the checks that make it a complete
    break of one line: the whole width of the line is dark over the gap, darker than the open spaces (a trench), and
    the neighboring lines and the spaces beside it are unchanged at the same rows. ``ok``: every check passed;
    ``hard`` and ``n_soft`` rank candidates when none passes them all.
    """
    img = f.img.astype(np.float64)
    H, W = img.shape
    u0, v0 = (float(q) for q in f.uv(x0, z0))
    out: dict = {"ok": False}
    # lines from the columns, using the rows away from the expected gap
    rows = np.ones(H, bool)
    rows[int(max(0, v0 - search_um / f.pix)):int(min(H, v0 + search_um / f.pix + 1))] = False
    if rows.sum() < 40:
        rows[:] = True
    col = np.median(img[rows], axis=0)
    G = grating_lines(col, 2, W - 2, f.pix, p_um)
    if len(G["c"]) < 2:
        out["why"] = "no lines"
        return out
    i = int(np.argmin(np.abs(G["c"] - u0)))
    c, w, P = float(G["c"][i]), float(G["w"][i]), float(G["pitch"])
    if abs(c - u0) > 0.5 * P:
        out["why"] = "no line at the candidate"
        return out
    # levels: line top (inner columns, rows away from the gap) and floor (the spaces beside the line)
    prof = ndi.gaussian_filter1d(line_profile(img, c, w), 1.0)
    top = float(np.median(prof[rows]))
    sp_cols = [int(round(c + sgn * 0.5 * P)) for sgn in (-1, 1)]
    sp_cols = [q for q in sp_cols if 1 <= q < W - 1]
    sp = img[:, [q + d for q in sp_cols for d in (-1, 0, 1)]].mean(axis=1) if sp_cols else None
    floor = float(np.median(sp[rows])) if sp is not None else float(np.percentile(col, 5))
    if top - floor <= 0:
        out["why"] = "no contrast"
        return out
    level = 0.5 * (top + floor)
    dark = prof < level
    lo_v, hi_v = int(max(0, v0 - search_um / f.pix)), int(min(H - 1, v0 + search_um / f.pix))
    rs = [(a, b) for a, b in _runs(dark) if b >= lo_v and a <= hi_v and a > 0 and b < H - 1]
    if not rs:
        out["why"] = "no dark run on the line"
        return out
    long_ = [r for r in rs if (r[1] - r[0] + 1) * f.pix >= 0.1]      # hairline cracks of the metal film are 0.04 um
    a, b = min(long_ or rs, key=lambda r: abs(0.5 * (r[0] + r[1]) - v0) - 0.1 * (r[1] - r[0]))
    va = _cross(prof, a - 1, a, level)
    vb = _cross(prof, b, b + 1, level)
    vc = 0.5 * (va + vb)
    length = (vb - va) * f.pix
    x, z = (float(q) for q in f.xz(c, vc))
    g0, g1 = int(np.floor(va + 0.25 * (vb - va))), int(np.ceil(vb - 0.25 * (vb - va)))
    g1 = max(g1, g0)
    span = slice(g0, g1 + 1)
    full = img[span, int(np.floor(c - 0.5 * w)):int(np.ceil(c + 0.5 * w)) + 1].mean()
    depth_full = float((top - full) / (top - floor))                # 1: as dark as the floor over the whole width
    nb = []
    for j in (i - 1, i + 1):
        if 0 <= j < len(G["c"]):
            pj = line_profile(img, float(G["c"][j]), float(G["w"][j]))
            tj = float(np.median(pj[rows]))
            nb.append(float((tj - pj[span].mean()) / (top - floor)))    # 0: unchanged, 1: cut too (the grain texture alone gives +-0.4)
    sp_dev = float(np.max(np.abs(sp[span].mean() - floor)) / (top - floor)) if sp is not None else 0.0
    # the strips of space right beside the line's edges (a mark lying across the line overhangs into them)
    edge_dev = []
    for sgn in (-1, 1):
        q0 = c + sgn * (0.5 * w + max(2.0, 0.08 / f.pix))
        q1 = c + sgn * (0.5 * w + max(4.0, 0.2 / f.pix))
        lo_q, hi_q = int(round(min(q0, q1))), int(round(max(q0, q1)))
        if 0 <= lo_q and hi_q < W and hi_q - lo_q >= 1:
            strip = img[:, lo_q:hi_q + 1].mean(axis=1)
            edge_dev.append(float((strip[span].mean() - np.median(strip[rows])) / (top - floor)))   # signed
    edge_dev_max = max(edge_dev) if edge_dev else 0.0
    out.update(x=x, z=z, u=c, v=vc, length=length, width=w * f.pix, pitch=P * f.pix, depth_full=depth_full,
               nb=nb, sp_dev=sp_dev, edge_dev=edge_dev_max, edge_devs=edge_dev, top=top, floor=floor)
    # hard: a gap of plausible length through the whole width of the line (the upper bound catches a measurement
    # without contrast). soft: the neighbors and the spaces beside are unchanged at those rows (a scratch crosses
    # them), and the gap is darker than the open spaces: the floor of a narrow trench is shaded by its walls
    # (real breaks of 0.2 to 0.8 um: 1.36 to 1.99; dark marks lying on the line: 1.11 at most).
    hard = {"length": 0.12 <= length <= 1.8, "through": 0.55 <= depth_full <= 3.0}
    soft = {"neighbors": all(q < 0.6 for q in nb), "spaces": sp_dev < 0.35, "deep": depth_full >= 1.25}
    out["checks"] = {**hard, **soft}
    out["hard"] = all(hard.values())
    out["n_soft"] = int(sum(soft.values()))
    out["ok"] = out["hard"] and out["n_soft"] == len(soft)
    out["why"] = ",".join(k for k, v in out["checks"].items() if not v) or "ok"
    return out


# ---- M3: a particle across two lines ------------------------------------------------------------------------------------

def row_residual(f, x_lo: float, x_hi: float) -> tuple[np.ndarray, int, int]:
    """Frame minus the median of each row over columns x_lo..x_hi: removes a grating of lines along x (the M3 lines,
    the window's edge) and leaves what breaks the rows' uniformity. Returns (residual over all columns, u_lo, u_hi)."""
    img = f.img.astype(np.float64)
    W = img.shape[1]
    u_lo = int(max(0, np.ceil(float(f.uv(x_lo, 0.0)[0]))))
    u_hi = int(min(W - 1, np.floor(float(f.uv(x_hi, 0.0)[0]))))
    if u_hi - u_lo < 8:
        return np.zeros_like(img), u_lo, u_hi
    med = np.median(img[:, u_lo:u_hi + 1], axis=1)
    return img - med[:, None], u_lo, u_hi


def short_candidates(f, x_lo: float = M3_X0 + 1.5, x_hi: float = M3_X1 - 1.5, z_lo: float = WIN_Z0 + 0.5,
                     z_hi: float = WIN_Z1 - 0.5, d_min: float = 0.8, d_max: float = 3.5, n: int = 8,
                     edge_um: float = 0.8) -> list[dict]:
    """Compact objects on the M3 band of frame ``f``, strongest first: x, z [um], score (noise units), d [um]."""
    res, u_lo, u_hi = row_residual(f, x_lo, x_hi)
    H, W = res.shape
    e = int(np.ceil(edge_um / f.pix))
    u_lo, u_hi = max(u_lo, e), min(u_hi, W - 1 - e)
    _, v_lo = f.uv(0.0, z_lo)
    _, v_hi = f.uv(0.0, z_hi)
    v_lo, v_hi = int(max(e, np.ceil(v_lo))), int(min(H - 1 - e, np.floor(v_hi)))
    if u_hi - u_lo < 8 or v_hi - v_lo < 8:
        return []
    sub = res[v_lo:v_hi + 1, u_lo:u_hi + 1]
    sig = float(robust_sigma(sub))
    r = max(1.0, 0.25 * d_min / f.pix)
    g = ndi.gaussian_filter(np.abs(sub), r) / sig          # the rim is bright, the body can be either: use |residual|
    pk = (g == ndi.maximum_filter(g, size=int(2 * np.ceil(0.5 * d_min / f.pix)) + 1)) & (g > 2.0)
    vs, us = np.nonzero(pk)
    out = []
    for v, u in sorted(zip(vs, us), key=lambda q: -g[q])[:4 * n]:
        # extent: the region around the peak where |residual| stays high
        R = int(np.ceil(0.6 * d_max / f.pix))
        a0, a1 = max(0, v - R), min(g.shape[0], v + R + 1)
        b0, b1 = max(0, u - R), min(g.shape[1], u + R + 1)
        m = g[a0:a1, b0:b1] > 0.35 * g[v, u]
        lab, _ = ndi.label(m)
        k = lab[v - a0, u - b0]
        if k == 0:
            continue
        reg = lab == k
        area = float(reg.sum())
        d = 2 * np.sqrt(area / np.pi) * f.pix
        yy, xx = np.nonzero(reg)
        cu, cv = float(xx.mean() + b0 + u_lo), float(yy.mean() + a0 + v_lo)
        hh, ww = (yy.max() - yy.min() + 1) * f.pix, (xx.max() - xx.min() + 1) * f.pix
        x, z = (float(q) for q in f.xz(cu, cv))
        out.append({"x": x, "z": z, "u": cu, "v": cv, "score": float(g[v, u]), "d": d, "h": hh, "w": ww,
                    "fits": bool(d_min <= d <= d_max and max(hh, ww) <= 1.6 * d_max)})
    out = [o for i, o in enumerate(out) if all(np.hypot(o["x"] - p["x"], o["z"] - p["z"]) > 0.5 * d_min for p in out[:i])]
    out.sort(key=lambda c: (not c["fits"], -c["score"]))
    return out[:n]


def particle_fit(f, x0: float, z0: float, d_guess: float, x_lo: float = M3_X0 + 1.0, x_hi: float = M3_X1 - 1.0,
                 n_ang: int = 180) -> dict | None:
    """Outline of a particle lying on the M3 lines near (x0, z0): a circle through the outermost points of high
    positive residual (the bright rim of the silhouette; the shadow beside it is dark and does not count) along rays
    from the first guess. Returns x, z [um], d [um], rms [px], on (share of rays on the circle).

    Work is limited to a window around the guess (rows' medians over every fourth column of the band, noise from
    every fourth row of the frame, smoothing in the window only).
    """
    from .. import vision as vi
    img = f.img
    H, W = img.shape
    ua = int(max(0, np.ceil(float(f.uv(x_lo, 0.0)[0]))))
    ub = int(min(W - 1, np.floor(float(f.uv(x_hi, 0.0)[0]))))
    if ub - ua < 8:
        return None
    med = np.median(img[:, ua:ub + 1:4], axis=1).astype(np.float64)       # background of each row (the M3 lines)
    sig = float(robust_sigma(img[::4].astype(np.float64) - med[::4, None]))
    u0, v0 = (float(q) for q in f.uv(x0, z0))
    r_guess = 0.5 * d_guess / f.pix
    fit = None
    for _ in range(3):
        r_max = min(1.8 * r_guess + 6, 0.45 * min(H, W))
        R = int(np.ceil(r_max + 8))
        a0, a1 = int(max(0, np.floor(v0 - R))), int(min(H, np.ceil(v0 + R) + 1))
        b0, b1 = int(max(0, np.floor(u0 - R))), int(min(W, np.ceil(u0 + R) + 1))
        if a1 - a0 < 8 or b1 - b0 < 8:
            return fit
        g = ndi.gaussian_filter(img[a0:a1, b0:b1].astype(np.float64) - med[a0:a1, None], 1.0) / sig
        ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
        rr = np.arange(0.0, r_max, 0.5)
        uu = u0 - b0 + np.outer(np.cos(ang), rr)
        vv = v0 - a0 + np.outer(np.sin(ang), rr)
        prof = ndi.map_coordinates(g, [vv, uu], order=1, mode="nearest")
        peak = np.percentile(prof[:, : max(2, int(len(rr) * 0.75))].max(axis=1), 50)
        level = max(4.0, 0.4 * peak)
        above = prof > level
        has = above.any(axis=1)
        last = np.where(has, len(rr) - 1 - np.argmax(above[:, ::-1], axis=1), -1)     # outermost crossing per ray
        radii = np.full(n_ang, np.nan)
        okr = has & (last < len(rr) - 1)
        i = np.nonzero(okr)[0]
        j = last[i]
        pa, pb = prof[i, j], prof[i, j + 1]
        radii[i] = np.where(pa != pb, rr[j] + 0.5 * (pa - level) / np.where(pa != pb, pa - pb, 1.0), rr[j])
        if np.isfinite(radii).sum() < 30:
            return fit
        cu, cv, r, rms, on = vi.fit_circle(ang, radii, u0, v0, iters=4, full=True)
        fit = {"u": cu, "v": cv, "r": r, "rms": rms, "on": on}
        u0, v0, r_guess = cu, cv, r
    x, z = (float(q) for q in f.xz(fit["u"], fit["v"]))
    fit.update(x=x, z=z, d=2 * fit["r"] * f.pix)
    return fit


def mirror_point(prof: np.ndarray, v0: float, half_px: float, search_px: float = 4.0, step: float = 0.1) -> dict | None:
    """The point of mirror symmetry of ``prof`` nearest to index ``v0``: where prof(s + t) = prof(s - t) holds best
    for t up to ``half_px``. Returns ``s`` (sub-sample, parabola through the cost's minimum), ``cost`` (rms of the
    odd part over the rms of the profile's variation: 0 = symmetric) and ``edge`` (the minimum is at the end of the
    search: not found). A line grating is symmetric about every line center and every space center, and a flaw that
    the generator centers on one of them is found there to a nanometer, whatever its own outline looks like."""
    p = np.asarray(prof, np.float64)
    n = len(p)
    T = int(half_px)
    if T < 8 or v0 - search_px - T < 1 or v0 + search_px + T > n - 2:
        return None
    t = np.arange(1, T + 1, dtype=np.float64)
    ss = v0 + np.arange(-search_px, search_px + 0.5 * step, step)
    idx = np.arange(n, dtype=np.float64)
    a = np.interp((ss[:, None] + t[None, :]).ravel(), idx, p).reshape(len(ss), T)
    b = np.interp((ss[:, None] - t[None, :]).ravel(), idx, p).reshape(len(ss), T)
    cost = ((a - b) ** 2).mean(axis=1)
    k = int(np.argmin(cost))
    var = float(np.var(np.concatenate([a[k], b[k]]))) + 1e-12
    if k == 0 or k == len(ss) - 1:
        return {"s": float(ss[k]), "cost": float(np.sqrt(cost[k] / (2 * var))), "edge": True}
    den = cost[k - 1] - 2 * cost[k] + cost[k + 1]
    off = 0.5 * (cost[k - 1] - cost[k + 1]) / den if den > 0 else 0.0
    return {"s": float(ss[k] + step * off), "cost": float(np.sqrt(cost[k] / (2 * var))), "edge": False}


def grating_point(f, x: float, z: float, along: str, p_um: tuple[float, float], keep_out_um: float, max_move: float = 0.03) -> dict | None:
    """The line center or space center of the grating in frame ``f`` nearest to (x, z), across lines that run along
    ``along`` ("x": the M3 lines, the point's z is returned; "z": the M4 lines, its x). The profile across the lines
    is the median along them, without the stretch within ``keep_out_um`` of the point (the flaw itself); the pitch is
    looked for in ``p_um`` [um] and symmetry is asked for over 2.25 pitches either side. None when the frame does not
    hold that, or the point is further than ``max_move`` from what was measured (then the measurement is not on this
    grating as assumed).

    Why: a line's edge is drawn displaced by the instrument's edge roughness (a few nm on this chip) and a flaw's
    outline too; over the length of the lines in a frame the roughness averages out."""
    img = f.img
    H, W = img.shape
    u0, v0 = (float(q) for q in f.uv(x, z))
    k = keep_out_um / f.pix
    if along == "x":
        cols = np.r_[np.arange(4, max(4, int(u0 - k))), np.arange(min(W - 4, int(u0 + k) + 1), W - 4)]
        if len(cols) < 60:
            return None
        prof = np.median(img[:, cols[:: max(1, len(cols) // 400)]], axis=1)
        c0 = v0
    else:
        rows = np.r_[np.arange(4, max(4, int(v0 - k))), np.arange(min(H - 4, int(v0 + k) + 1), H - 4)]
        if len(rows) < 60:
            return None
        prof = np.median(img[rows[:: max(1, len(rows) // 400)]], axis=0)
        c0 = u0
    prof = ndi.gaussian_filter1d(prof.astype(np.float64), 1.0)
    P = pitch_px(prof - prof.mean(), p_um[0] / f.pix, p_um[1] / f.pix)
    if not np.isfinite(P):
        return None
    m = mirror_point(prof, c0, 2.25 * P)
    if m is None or m["edge"]:
        return None
    val = float(f.xz(u0, m["s"])[1]) if along == "x" else float(f.xz(m["s"], v0)[0])
    move = val - (z if along == "x" else x)
    if abs(move) > max_move:
        return None
    return {"value": val, "move": move, "cost": m["cost"], "pitch": float(P * f.pix)}
