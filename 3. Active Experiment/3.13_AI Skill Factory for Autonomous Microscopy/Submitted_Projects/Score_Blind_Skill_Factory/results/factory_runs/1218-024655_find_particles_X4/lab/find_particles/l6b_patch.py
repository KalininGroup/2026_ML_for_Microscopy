"""Build loop6/try2/skill.py from loop6/try1/skill.py: rods get their own halo (width and length slopes measured from
the same two under-focus images), and compact blobs get a halo-corrected aspect interval."""
SRC = "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try1/skill.py"
DST = "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try2/skill.py"
s = open(SRC).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:70])
    s = s.replace(old, new)


# ---- docstring
rep('''  fallback slope) and "low_confidence" is set.
''', '''  fallback slope) and "low_confidence" is set.
- Rods are NOT sized with the compact-blob halo: a thin rod is only a few pixels wide, so its thresholded width and
  length grow with under-focus differently from a 30-80 nm blob. From the same two images the elongated blobs
  (second-moment aspect > ROD_ASP in both views) are paired too, and the slopes of the second-moment width kW and
  length kL against under-focus are measured. The zero-defocus values are W0 = W - kW u and L0 = L - kL u
  (u = working under-focus), and with the second-moment factor of a rectangle (1.155) d = W0 / 1.155,
  l = L0 / 1.155. If fewer than MIN_ROD_PAIRS rod pairs exist the compact halo is used and the result says so
  ("rod_halo_measured": False, a note).
''')
rep('''- Rod length: the skill uses l = L - h with L the second-moment length. For an ideal rectangle L is 1.155 x its
  length, so l may be biased by up to 15 %; the sign depends on how the fringe ends behave and is not measured here.
''', '''- Rod sizes are linear extrapolations of two defocus values to zero defocus; a defocus-independent bias of the
  thresholded mask (smoothing, closing; about one pixel = 2.9 nm on a width) is not measured and matters most for
  rods thinner than about 15 nm.
''')
rep('''- Compact blobs get aspect 1.0; a short rod whose halo-dilated aspect is below ROD_ASP is returned as round.
''', '''- Compact blobs (moment aspect <= ROD_ASP) are reported with aspect 1.0, but a blob whose halo-corrected aspect
  (L - h) / (W - h), taken at the favourable end of the +-0.5 px interval, is still above the requested maximum is
  not returned for a round query. They are never promoted to rods.
''')

# ---- constants
rep('''MIN_PAIRS = 15         # compact pairs needed for a halo measurement
''', '''MIN_PAIRS = 15         # compact pairs needed for a halo measurement
MIN_ROD_PAIRS = 12     # elongated pairs needed for a separate rod halo (width and length slopes)
''')

# ---- _classify
rep('''def _classify(dA, L, W, h):''', '''def _classify(dA, L, W, h, hw=None, hl=None):''')
rep('''    if asp > ROD_ASP:
        dr = max(W / RECT_W - h, 4.0)
        lr = max(L - h, dr)
        return (1.5 * dr * dr * lr) ** (1.0 / 3.0), lr / dr
    return max(dA - h, 1.0), 1.0


def _interval(dA, L, W, h, m):''', '''    if asp > ROD_ASP:
        if hw is not None and hl is not None:
            # own halo of rods (measured): zero-defocus second-moment width / length, rectangle factor on both
            dr = max((W - hw) / RECT_W, 3.0)
            lr = max((L - hl) / RECT_W, dr)
        else:
            dr = max(W / RECT_W - h, 4.0)
            lr = max(L - h, dr)
        return (1.5 * dr * dr * lr) ** (1.0 / 3.0), lr / dr
    return max(dA - h, 1.0), 1.0


def _interval(dA, L, W, h, m, hw=None, hl=None):''')
rep('''    if asp > ROD_ASP:
        d_lo = max((W - m) / RECT_W - h, 4.0)
        d_hi = max((W + m) / RECT_W - h, 4.0)
        l_lo = max(L - m - h, d_lo)
        l_hi = max(L + m - h, d_hi)
        return ((1.5 * d_lo * d_lo * l_lo) ** (1.0 / 3.0), (1.5 * d_hi * d_hi * l_hi) ** (1.0 / 3.0),
                l_lo / d_hi, l_hi / d_lo)
    return max(dA - m - h, 1.0), max(dA + m - h, 1.0), 1.0, 1.0
''', '''    if asp > ROD_ASP:
        if hw is not None and hl is not None:
            d_lo = max((W - m - hw) / RECT_W, 3.0)
            d_hi = max((W + m - hw) / RECT_W, 3.0)
            l_lo = max((L - m - hl) / RECT_W, d_lo)
            l_hi = max((L + m - hl) / RECT_W, d_hi)
        else:
            d_lo = max((W - m) / RECT_W - h, 4.0)
            d_hi = max((W + m) / RECT_W - h, 4.0)
            l_lo = max(L - m - h, d_lo)
            l_hi = max(L + m - h, d_hi)
        return ((1.5 * d_lo * d_lo * l_lo) ** (1.0 / 3.0), (1.5 * d_hi * d_hi * l_hi) ** (1.0 / 3.0),
                l_lo / d_hi, l_hi / d_lo)
    # compact blob: reported aspect 1.0, but the halo-corrected aspect (L - h) / (W - h) at the favourable end of
    # the interval tells whether it can still be as round as the query asks (a short rod is not round)
    a_lo = max(1.0, (L - m - h) / max(W + m - h, 3.0))
    return max(dA - m - h, 1.0), max(dA + m - h, 1.0), a_lo, 1.0
''')

# ---- _measure_halo: rod pairs
rep('''    out = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None, "shift_px": [0.0, 0.0]}''',
    '''    out = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None, "shift_px": [0.0, 0.0],
           "rod_measured": False, "kW": None, "kL": None, "n_rod_pairs": 0}''')
rep('''        diffs = []
        for i in range(len(pa)):''', '''        diffs = []
        dW, dL = [], []
        du = under_a_um - under_b_um
        for i in range(len(pa)):''')
rep('''            if (ta[3] / max(ta[4], 1e-6) < 1.4 and tb[3] / max(tb[4], 1e-6) < 1.4 and ta[2] < 80.0 and tb[2] < 80.0):
                diffs.append(ta[2] - tb[2])
        out["n_pairs"] = len(diffs)
        if len(diffs) < MIN_PAIRS:
            return out
''', '''            if (ta[3] / max(ta[4], 1e-6) < 1.4 and tb[3] / max(tb[4], 1e-6) < 1.4 and ta[2] < 80.0 and tb[2] < 80.0):
                diffs.append(ta[2] - tb[2])
            elif (ta[3] / max(ta[4], 1e-6) > ROD_ASP and tb[3] / max(tb[4], 1e-6) > ROD_ASP
                  and ta[3] < 400.0 and tb[3] < 400.0):
                dW.append(ta[4] - tb[4])
                dL.append(ta[3] - tb[3])
        out["n_rod_pairs"] = len(dW)
        if len(dW) >= MIN_ROD_PAIRS:
            kW = float(np.median(dW)) / du
            kL = float(np.median(dL)) / du
            out["kW"], out["kL"] = kW, kL
            out["rod_measured"] = bool(0.0 <= kW <= 15.0 and 0.0 <= kL <= 15.0)
        out["n_pairs"] = len(diffs)
        if len(diffs) < MIN_PAIRS:
            return out
''')

# ---- _analyse: use the rod halo
rep('''    halo = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None}''',
    '''    halo = {"measured": False, "k_nm_per_um": None, "n_pairs": 0, "diff_nm": None,
            "rod_measured": False, "kW": None, "kL": None, "n_rod_pairs": 0}''')
rep('''    h = k_halo * under_work

''', '''    h = k_halo * under_work
    hw = hl = None
    if halo["rod_measured"] and halo["measured"]:
        hw = float(halo["kW"]) * under_work
        hl = float(halo["kL"]) * under_work
    else:
        notes.append("rod halo not measured (%d rod pairs); rods use the compact-blob halo" % halo["n_rod_pairs"])

''')
rep('''            ca = _classify(det[2], det[3], det[4], h)''', '''            ca = _classify(det[2], det[3], det[4], h, hw, hl)''')
rep('''        e_lo, e_hi, a_lo, a_hi = _interval(f[5], f[6], f[7], h, m_nm)''',
    '''        e_lo, e_hi, a_lo, a_hi = _interval(f[5], f[6], f[7], h, m_nm, hw, hl)''')
rep('''           "halo_measured": bool(halo["measured"]), "halo_k_nm_per_um": float(k_halo),''',
    '''           "rod_halo_measured": bool(hw is not None), "rod_pairs": int(halo["n_rod_pairs"]),
           "rod_k_width_nm_per_um": halo["kW"], "rod_k_length_nm_per_um": halo["kL"],
           "rod_halo_width_nm": hw, "rod_halo_length_nm": hl,
           "halo_measured": bool(halo["measured"]), "halo_k_nm_per_um": float(k_halo),''')
rep('''    if share < 0.08:''', '''    if hw is None:
        flags.append("rod halo not measured: rods are sized with the compact-blob halo")
    if share < 0.08:''')
rep('''        res["px"] = px; res["x0y0"] = (x0, y0)
    return res''', '''        res["px"] = px; res["x0y0"] = (x0, y0)
        res["x_cal"] = None if x_cal is None else x_cal.astype(np.float32)
    return res''')
open(DST, "w").write(s)
print("written", DST, len(s))
