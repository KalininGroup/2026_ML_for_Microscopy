"""Build try2/skill.py from try0/skill.py: same detection and classification, less analysis time (development helper)."""
B = "<repo>/results/factory_runs/1218-044718_find_particles_X16/loop1/find_particles/"
s = open(B + "try0/skill.py").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:60])
    s = s.replace(old, new)


# 1) one FFT per tile instead of one per pair
rep('''def _shift(a, b):
    """displacement (drow, dcol) of image b relative to image a (feature at p in a is at p + shift in b).
    Phase correlation; the shift is only known modulo the image size, so the aliases are tested on the overlap."""
    fa = np.fft.fft2(a - a.mean()); fb = np.fft.fft2(b - b.mean())
''', '''def _fft(a):
    return np.fft.fft2(a - a.mean())


def _shift(a, b, fa=None, fb=None):
    """displacement (drow, dcol) of image b relative to image a (feature at p in a is at p + shift in b).
    Phase correlation; the shift is only known modulo the image size, so the aliases are tested on the overlap.
    fa / fb: the Fourier transforms of a / b when they are already known (one transform per tile, not per pair)."""
    fa = _fft(a) if fa is None else fa
    fb = _fft(b) if fb is None else fb
''')

# 2) vectorised minimum-area rectangle (same angles, same result)
rep('''    pts = np.vstack([rr - rr.mean(), cc - cc.mean()]).astype(np.float64)
    best = None
    for ang in np.arange(0.0, 90.0, 6.0):
        t = math.radians(ang)
        u = pts[0] * math.cos(t) + pts[1] * math.sin(t)
        v = -pts[0] * math.sin(t) + pts[1] * math.cos(t)
        eu, ev = u.max() - u.min() + 1.0, v.max() - v.min() + 1.0
        if best is None or eu * ev < best[0]:
            best = (eu * ev, eu, ev)
    _, eu, ev = best
    l, w = max(eu, ev), min(eu, ev)
''', '''    pts = np.vstack([rr - rr.mean(), cc - cc.mean()]).astype(np.float64)
    u = _COS[:, None] * pts[0][None, :] + _SIN[:, None] * pts[1][None, :]       # all trial angles at once
    v = -_SIN[:, None] * pts[0][None, :] + _COS[:, None] * pts[1][None, :]
    eu_all = u.max(axis=1) - u.min(axis=1) + 1.0
    ev_all = v.max(axis=1) - v.min(axis=1) + 1.0
    kbest = int(np.argmin(eu_all * ev_all))
    eu, ev = float(eu_all[kbest]), float(ev_all[kbest])
    l, w = max(eu, ev), min(eu, ev)
''')
rep('''OUTLINE_MIN_AREA_FRAC = 0.4 ''', '''_ANG = np.radians(np.arange(0.0, 90.0, 6.0))             # trial angles of the minimum-area rectangle
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)
OUTLINE_MIN_AREA_FRAC = 0.4 ''')

# 3) no registration inside the acquisition loop: the stage-step report comes from the analysis registrations
rep('''    tiles = []
    px = 0.0
    gain = {"x": [], "y": []}          # achieved / commanded step of each pure-axis move (reported, not corrected:
    prev = None                        # the travel error differs from move to move and with the direction)
''', '''    tiles = []
    px = 0.0
''')
rep('''        xk = _prep(d)
        if prev is not None:
            di, dj = i - prev["ij"][0], j - prev["ij"][1]
            axis = "x" if (di != 0 and dj == 0) else ("y" if (dj != 0 and di == 0) else None)
            if axis is not None:
                try:
                    s, pk, ncc = _shift(prev["x"], xk)
                    if pk > 8 and ncc > 0.1:
                        gain[axis].append(round(float(np.hypot(*s)) * px * 1e9 / (abs(di + dj) * step_nm), 3))
                except Exception:
                    notes.append("step registration failed at %s" % ((i, j),))
        tiles.append(dict(ij=(i, j), x=xk))
        prev = tiles[-1]
''', '''        tiles.append(dict(ij=(i, j), x=_prep(d)))
''')
rep('''    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug)''', '''    res = _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug, step_nm)''')
rep('''    res["stage_step_ratio_x"] = gain["x"]
    res["stage_step_ratio_y"] = gain["y"]
''', '')

# 4) analysis: one FFT per tile, stage-step report from the same registrations
rep('''def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False):''',
    '''def _analyse(tiles, px, n, x0, y0, size_nm, aspect, debug=False, step_nm=None):''')
rep('''    eqs = []
    for k, t in enumerate(tiles):
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s, pk, ncc = _shift(t["x"], tiles[idx[nb]]["x"])
                if pk > 8 and ncc > 0.1:
                    # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                    eqs.append((k, idx[nb], -s, ncc))
''', '''    eqs = []
    ffts = [_fft(t["x"]) for t in tiles]
    steps = []                       # achieved / commanded step of each pure-axis move (reported, not corrected: the
    for k, t in enumerate(tiles):    # travel error differs from move to move and with the direction)
        i, j = t["ij"]
        for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
            if nb in idx:
                s, pk, ncc = _shift(t["x"], tiles[idx[nb]]["x"], ffts[k], ffts[idx[nb]])
                if pk > 8 and ncc > 0.1:
                    # feature at p in tile k is at p+s in tile nb -> origin of nb = origin of k - s
                    eqs.append((k, idx[nb], -s, ncc))
                    di, dj = nb[0] - i, nb[1] - j
                    if step_nm and abs(idx[nb] - k) == 1 and (di != 0) != (dj != 0):
                        steps.append((min(k, idx[nb]), "x" if di != 0 else "y",
                                      round(float(np.hypot(*s)) * pxn / (abs(di + dj) * step_nm), 3)))
    steps.sort()
    step_x = [r for _, a, r in steps if a == "x"]
    step_y = [r for _, a, r in steps if a == "y"]
''')
rep('''                "notes": notes, "n_tiles": N, "n_tiles_used": len(linked), "links": len(eqs), "axes_measured": False,
                "pixel_nm": pxn}''', '''                "notes": notes, "n_tiles": N, "n_tiles_used": len(linked), "links": len(eqs), "axes_measured": False,
                "pixel_nm": pxn, "stage_step_ratio_x": step_x, "stage_step_ratio_y": step_y}''')
rep('''           "notes": notes}
    if debug:
        res["detections"] = dbg''', '''           "stage_step_ratio_x": step_x, "stage_step_ratio_y": step_y, "notes": notes}
    if debug:
        res["detections"] = dbg''')

# 5) docstring: what changed
rep('''- The return value reports the measured quantities:''', '''- Speed: the instrument time is dominated by the nine 1024 x 1024 tiles (about 2 s each on the twin, proportional to the
  pixel count), which the pixel-size rule above fixes; the focus series is kept at 7 points (cutting it to 5 changed the
  focus estimate by 0.15 um and cost a pass on one seed). The offline analysis was made cheaper without changing a
  number: one Fourier transform per tile for the registrations (not one per pair), the stage-step report taken from
  those same registrations (no extra correlation between images), and a vectorised bounding-rectangle fit.
- The return value reports the measured quantities:''')
open(B + "try2/skill.py", "w").write(s)
print("written", len(s.splitlines()), "lines")
