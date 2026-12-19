"""Build loop2/try3/skill.py from loop2/try1/skill.py with string patches (each patch must match exactly once)."""
SRC = 'results/factory_runs/1218-025155_find_particles_X6/loop2/find_particles/try1/skill.py'
DST = 'results/factory_runs/1218-025155_find_particles_X6/loop2/find_particles/try3/skill.py'
s = open(SRC).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


# ---- docstring
rep('''- The contrast of a particle is small (a few 0.1 % of the background for a thin crystal) and the beam is spread over
  the whole window, so the electron dose per nm2 is low. The camera output clips at about 3 x 10^4 counts: a frame
  that reaches the clip level has no contrast at all, so the exposure is set from the measured median of a first
  frame (counts grow linearly with time) to reach about 80 % of the range, and two such frames are registered to each''',
    '''- The contrast of a particle is small (a few 0.1 % of the background for a thin crystal) and the beam is spread over
  the whole window, so the electron dose per nm2 is low. The camera output saturates at long exposure (seen as a frame
  with no contrast at all, so the full range is not usable): the exposure is set from the measured median of a first
  frame (counts grow linearly with time) to reach a target level, and two such frames are registered to each''')
rep('''  damage / charging (dose above) are small. Spherical aberration and defocus: the pixel (about 2 nm) is much larger than
  the Fresnel fringe width sqrt(lambda dz) ~ 1.6 nm at dz = 1 um (200 kV), and the phase shift of the contrast transfer
  at 10 nm detail is below 0.1 rad at 1 um, so neither changes a blob area by more than about a pixel; the focus is
  therefore not changed.''',
    '''  damage / charging (dose above) are small. Spherical aberration and defocus: the pixel (about 2 nm) is much larger than
  the Fresnel fringe width sqrt(lambda dz) ~ 1.6 nm at dz = 1 um (200 kV), and the phase shift of the contrast transfer
  at 10 nm detail is below 0.1 rad at 1 um, so neither changes a blob area by more than about a pixel; the focus is
  therefore not changed. (A focus scan of the start view during development showed that the pixel-to-pixel roughness
  of the film, i.e. its phase contrast, is smallest near true focus and grows 15-50 % at +-1 um; that is a modest
  change of the clutter, so the focus is left alone and its effect is not corrected.)''')
rep('''Procedure
1. Remember''', '''Selection and duplicates (changed in this version)
- A request whose lower size limit is below the resolution of the coarse smoothing (about 10 pixels, 20 nm here) is
  answered too: the coarse scale keeps blobs down to 0.8 x the lower limit and the fine scale keeps small ELONGATED
  blobs (thin rods are only seen at the fine scale), before this version both were thrown away.
- The same particle seen at two scales, or a rod broken into two fragments by noise, gives several detections: they are
  merged by greedy non-maximum suppression (a detection is dropped when its centre is closer than half the sum of the
  major axes of the two blobs to a kept one; coarse scales first).
- For a round request the blob aspect must lie below 1.15 x the requested maximum (the earlier gate of 2.0 let any
  compact blob through).
- `log` in the return value lists the number of blobs per scale, and how many each cut removed.

Procedure
1. Remember''')

# ---- detect_multi
i0 = s.index('def _detect_multi(a, px):')
i1 = s.rfind(chr(10), 0, s.index('- the skill' + chr(10), i0)) + 1
new_dm = '''def _nms(cands):
    """Greedy suppression of duplicates (same particle at two scales, a rod broken into fragments). cands are dicts with
    row, col, maj (blob major axis in pixels) in priority order. A candidate is dropped when its centre is closer than half
    the sum of the two major axes to a kept one (a rod of length L is one object over L)."""
    kept = []
    for c in cands:
        dup = False
        for k in kept:
            if math.hypot(k["row"] - c["row"], k["col"] - c["col"]) < 0.5 * (k["maj"] + c["maj"]) * 0.8 + 1.0:
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


def _detect_multi(a, px, size_lo_nm=20.0, elongated=False):
    """Three smoothing scales. Small blobs (spheres, a few pixels, thin rods) need light smoothing; large faint objects
    (crystals with a weak interior) need heavy smoothing to stay in one piece against the noise of the spread beam.
    Coarse scales: blobs with d_eq >= 20 nm (down to 0.8 x the requested lower limit when that is smaller). Fine scale:
    d_eq < 20 nm, compact ones, and elongated ones when rods are wanted. Duplicates are merged by _nms.
    Returns (list of dict(row, col, deq, asp, border, sm), noise sigma, counts per scale)."""
    ds, sig = _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25)
    dl, _ = _detect(a, k_lo=2.5, k_hi=4.5, smooth=3.0, frac=0.30)
    dxl, _ = _detect(a, k_lo=2.5, k_hi=4.0, smooth=5.0, frac=0.35)       # coarsest scale: large faint crystals
    dmin = min(20.0, 0.8 * float(size_lo_nm))
    cands = []
    counts = {"coarsest": len(dxl), "coarse": len(dl), "fine": len(ds)}
    for d in dxl:                                                        # the specimen texture, not the shot noise, is the
        deq, asp = _size_aspect(d, px, 5.0, 0.35)                        # noise floor: a blob of 15 px is found best with
        if deq >= 30.0 and asp < 2.0:                                    # a kernel of the size of the blob
            cands.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=5.0, maj=d["major"]))
    for d in dl:
        deq, asp = _size_aspect(d, px, 3.0, 0.30)
        if deq >= dmin:
            cands.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=3.0, maj=d["major"]))
    for d in ds:
        deq, asp = _size_aspect(d, px, 2.0, 0.25)
        if deq >= 20.0 or (asp >= 2.0 and not elongated):
            continue
        cands.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=2.0, maj=d["major"]))
    counts["candidates"] = len(cands)
    out = _nms(cands)
    counts["after_merge"] = len(out)
    return out, sig, counts


'''
s = s[:i0] + new_dm + s[i1:]

# ---- run(): detection + selection block
j0 = s.index('            dets, sig = _detect_multi(big, px)')
j1 = s.index('            info.update(ok=bool(lit2 and q >= REG_MIN_Q')
new_sel = '''            elongated = float(aspect[0]) >= 2.0
            dets, sig, counts = _detect_multi(big, px, float(size_nm[0]), elongated)
            found = []
            n_border = 0
            for det in dets:
                if det["border"]:
                    n_border += 1
                    continue
                w = px * (Minv @ (np.array([det["row"], det["col"]]) - cb))
                found.append(dict(x=float(w[0]), y=float(w[1]), deq=det["deq"], asp=det["asp"], sm=det["sm"]))
            # Selection: the requested range widened by the edge uncertainty of the blob (0.75 smoothing sigma in pixels,
            # on both sides). Round and elongated are separated at a measured blob aspect of 2.0: a requested rod (aspect
            # >= 3) of length/width 3 blurred by the smoothing (adds about 2.35 sigma_s pixels to both) measures about 2.
            lo_a = 2.0 if elongated else 0.0
            hi_a = 1e9 if elongated else min(2.0, 1.15 * float(aspect[1]))
            n_in = n_out_window = n_cut_size = n_cut_aspect = 0
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    n_out_window += 1
                    continue
                n_in += 1
                u = 0.75 * f["sm"] * px
                if not (f["deq"] + u >= float(size_nm[0]) and f["deq"] - u <= float(size_nm[1])):
                    n_cut_size += 1
                    continue
                if not (lo_a <= f["asp"] <= hi_a):
                    n_cut_aspect += 1
                    continue
                positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
            deqs = np.array([f["deq"] for f in found]) if found else np.zeros(0)
            hist = np.histogram(deqs, bins=[0, 10, 15, 20, 30, 45, 60, 90, 130, 1e9])[0].tolist() if len(deqs) else []
            info["log"] = ["blobs per scale %s" % counts, "removed: border %d, outside window %d, size %d, aspect %d"
                           % (n_border, n_out_window, n_cut_size, n_cut_aspect),
                           "d_eq histogram of detections (edges 0 10 15 20 30 45 60 90 130 nm): %s" % hist]
'''
s = s[:j0] + new_sel + s[j1:]
# the old elongated/lo_a block is inside the replaced region; make sure it is gone
assert s.count('elongated = float(aspect[0]) >= 2.0') == 1, s.count('elongated = float(aspect[0]) >= 2.0')
open(DST, 'w').write(s)
print('written', len(s))
