"""h6: build try3/skill.py from try2/skill.py with explicit replacements."""
R2 = "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try2/skill.py"
R3 = "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try3/skill.py"
s = open(R2).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:60])
    s = s.replace(old, new)


# ---- docstring: add rod paragraph
rep('''- Size tolerance: the edge position of a blob is known to +-0.5 px, so the window is widened by that amount.''',
'''- Rods (elongated blobs) are NOT corrected like compact blobs. Measured on the twin (truth-matched blobs at -2 um,
  50-60 rods per seed): the outline width of a rod is inflated by +15 nm (IQR 5 nm) while its length is nearly
  unchanged (-4 nm), because the fringes of the two long edges overlap and the smoothing + closing of the detector
  widens a bar of 4-8 px by about 2 px per side, while the ends of a bar are only a small part of its length. A
  single additive e (measured on tiny compact blobs, 9 nm) subtracted from both gave widths 6 nm too large and
  lengths 9 nm too short, i.e. an aspect far below the truth, so nearly all rods were rejected (F1 0.13-0.20).
  The width inflation is therefore measured on ROD pairs: the fringe offset of an edge grows like sqrt(lambda |df|)
  and vanishes at focus, so from the outline width at the working defocus (df_w) and at the near-focus reference
  (df_r) the inflation at df_w is  (W_work - W_ref) x sqrt(df_w) / (sqrt(df_w) - sqrt(df_r))  (extrapolation to zero
  defocus). The length is used as measured (the near-focus reference loses the weak ends of the bars, so it is not
  a usable edge reference for the length, and an end error of ~1 px is small against L >= 5 W). A rod whose width
  is at or below the blur-limited minimum of the outline is not resolved: its width is then an upper bound and the
  size / aspect test accepts it when ANY width between one pixel and that bound fits the query (interval test).
- Size tolerance: the edge position of a blob is known to +-0.5 px (compact blobs) and +-1.5 px (rods: the width
  scatter between rods of equal width is ~5 nm, 1.7 px), so the window is widened by that amount.''')

rep('''EDGE_PX = 0.5               # edge localisation error of a blob outline (px)''',
    '''EDGE_PX = 0.5               # edge localisation error of a compact blob outline (px)
ROD_EDGE_PX = 1.5           # edge localisation error of a rod outline (px): scatter of the width between equal rods''')

# ---- calibration returns rod pair stats too
rep('''def _calibrate_e(work, ref, pxn):
    """e (nm) = median (blob diameter at working defocus - blob diameter near focus) over blobs found in both
    images at the same place (same stage position). Returns (e_all, e_dark, n_all, n_dark)."""
    if not work or not ref:
        return None, None, 0, 0''',
'''def _calibrate_rod(work, ref):
    """median outline width growth (nm) of ELONGATED blobs found in both images at the same place:
    returns (dW, n_pairs)."""
    if not work or not ref:
        return None, 0
    W = np.array([[d[0], d[1], d[3], d[4], d[7]] for d in work])
    dws = []
    for q in ref:
        if q[3] / max(q[4], 1e-6) <= ROD_ASP:
            continue
        dist = np.hypot(W[:, 0] - q[0], W[:, 1] - q[1])
        j = int(np.argmin(dist))
        if dist[j] > 1.5 or W[j, 2] / max(W[j, 3], 1e-6) <= ROD_ASP:
            continue
        dws.append(W[j, 4] - q[7])
    if not dws:
        return None, 0
    return float(np.median(dws)), len(dws)


def _calibrate_e(work, ref, pxn):
    """e (nm) = median (blob diameter at working defocus - blob diameter near focus) over blobs found in both
    images at the same place (same stage position). Returns (e_all, e_dark, n_all, n_dark)."""
    if not work or not ref:
        return None, None, 0, 0''')

# ---- estimate: rod branch
rep('''def _estimate(det, e_all, e_dark, pxn):
    """(eqd, aspect, eqd_lo, eqd_hi, a_lo, a_hi) from one blob; the lo / hi values cover the +-EDGE_PX edge
    localisation error."""
    r0, c0, dA, L, W, dark, Lx, Wx = det
    e = e_dark if (e_dark is not None and dark < -1.5) else e_all
    t = EDGE_PX * pxn
    floor = 1.0 * pxn
    asp_blob = L / max(W, 1e-6)
    if asp_blob > ROD_ASP:
        d = max(Wx - e, floor); Ll = max(Lx - e, d)
        eq = (1.5 * d * d * Ll) ** (1.0 / 3.0)
        d_lo, d_hi = max(d - t, floor), d + t
        L_lo, L_hi = max(Ll - t, d_lo), Ll + t
        eq_lo = (1.5 * d_lo * d_lo * L_lo) ** (1.0 / 3.0)
        eq_hi = (1.5 * d_hi * d_hi * L_hi) ** (1.0 / 3.0)
        return eq, Ll / d, eq_lo, eq_hi, L_lo / d_hi, L_hi / d_lo''',
'''def _estimate(det, e_all, e_dark, pxn, infl_w=None):
    """(eqd, aspect, eqd_lo, eqd_hi, a_lo, a_hi) from one blob; the lo / hi values cover the edge localisation
    error (EDGE_PX for compact blobs, ROD_EDGE_PX for rods). infl_w = outline width inflation of rods (nm)."""
    r0, c0, dA, L, W, dark, Lx, Wx = det
    e = e_dark if (e_dark is not None and dark < -1.5) else e_all
    t = EDGE_PX * pxn
    floor = 1.0 * pxn
    asp_blob = L / max(W, 1e-6)
    if asp_blob > ROD_ASP:
        tr = ROD_EDGE_PX * pxn
        iw = e if infl_w is None else infl_w
        d = max(Wx - iw, floor); Ll = max(Lx, d)
        eq = (1.5 * d * d * Ll) ** (1.0 / 3.0)
        d_lo, d_hi = max(d - tr, floor), d + tr
        L_lo, L_hi = max(Ll - t, d_lo), Ll + t
        eq_lo = (1.5 * d_lo * d_lo * L_lo) ** (1.0 / 3.0)
        eq_hi = (1.5 * d_hi * d_hi * L_hi) ** (1.0 / 3.0)
        return eq, Ll / d, eq_lo, eq_hi, L_lo / d_hi, L_hi / d_lo''')

# ---- run(): compute infl_w
rep('''    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, e_all, e_dark, debug)''',
'''    # rod width inflation: extrapolate the width growth between reference and working defocus to zero defocus
    infl_w = None
    infl_source = "compact-blob e (no rod pairs)"
    dw, n_rod_pairs = (None, 0)
    if tiles and ref_img is not None and tiles[0]["ij"] == (0, 0):
        try:
            dw, n_rod_pairs = _calibrate_rod(_detect(tiles[0]["x"], px), _detect(ref_img, px))
        except Exception:
            dw, n_rod_pairs = None, 0
    if dw is not None and n_rod_pairs >= MIN_PAIRS and dw > 0:
        sw, sr = math.sqrt(abs(work_defocus_um)), math.sqrt(abs(ref_defocus_um))
        infl_w = float(dw * sw / max(sw - sr, 1e-6))
        infl_source = "measured rod pairs, Fresnel sqrt(df) extrapolation to focus"
    else:
        notes.append("rod width inflation not measured (%d rod pairs)" % n_rod_pairs)

    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, e_all, e_dark, debug, infl_w)''')
rep('''                "inflation_pairs": n_pairs, "inflation_dark_pairs": n_dark_pairs, "pixel_nm": pxn,''',
    '''                "inflation_pairs": n_pairs, "inflation_dark_pairs": n_dark_pairs, "pixel_nm": pxn,
                "rod_width_pair_growth_nm": dw, "rod_pairs": n_rod_pairs, "rod_width_inflation_nm": infl_w,
                "rod_inflation_source": infl_source,''')
rep('''def _analyse(tiles, px, n, x0, y0, size_nm, aspect, e_all, e_dark, debug=False):''',
    '''def _analyse(tiles, px, n, x0, y0, size_nm, aspect, e_all, e_dark, debug=False, infl_w=None):''')
rep('''            est = _estimate(det, e_all, e_dark, pxn)''', '''            est = _estimate(det, e_all, e_dark, pxn, infl_w)''')
open(R3, "w").write(s)
print("written", len(s))
