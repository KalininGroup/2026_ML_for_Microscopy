"""Build loop3/try2/skill.py from the best skill (loop3/try0) with targeted edits."""
B = 'results/factory_runs/1218-025155_find_particles_X6/'
s = open(B + 'loop3/find_particles/try0/skill.py').read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)


# 1. detector: matched coarse scales when the requested size is large
i0 = s.index('def _detect_multi(a, px):')
i1 = s.index('# ---------------------------------------------------------------------------------------------------- the skill'.replace('-' * 100, '-' * 104)) if False else s.index('# -----', i0)
new_det = '''def _detect_multi(a, px, size_nm=(20.0, 60.0)):
    """Several smoothing scales. Small blobs (spheres, a few pixels) need light smoothing; large faint objects (crystals
    with a weak interior, rods) need heavy smoothing to stay in one piece against the noise of the spread beam and the film
    texture. When the requested size is large (lower limit >= 14 px) one or two MATCHED scales are added first: a Gaussian
    kernel of sigma = 0.3 x the requested diameter in pixels (derived from size_nm and the camera pixel size; a disc of
    radius r is found with the best signal-to-noise by a kernel of the order of r / sqrt(2), and the film texture, which is
    correlated over a few pixels, is averaged down by the area of the kernel). Their blobs are measured with the same
    forward model as the others and take precedence over smaller-scale blobs inside them.
    Large-scale detections with d_eq >= 20 nm are kept; fine-scale detections below 20 nm are added if they are not
    inside a large one. Returns (list of dict(row, col, deq, asp, border, sm, scale), noise sigma)."""
    out = []
    big_pos = []

    def inside(d):
        bp = np.array(big_pos) if big_pos else np.zeros((0, 3))
        return bool(len(bp)) and bool(np.any(np.hypot(bp[:, 0] - d["row"], bp[:, 1] - d["col"]) < bp[:, 2]))

    d_lo = float(size_nm[0]) / px
    d_hi = float(size_nm[1]) / px
    matched = []
    if d_lo >= 14.0:
        s_a = float(np.clip(0.3 * math.sqrt(d_lo * d_hi), 6.0, 16.0))
        s_b = float(np.clip(0.3 * d_lo, 5.0, 16.0))
        matched = [s_a] if abs(s_a - s_b) < 1.0 else [s_a, s_b]
    sig = 1e-4
    for sm_m in matched:
        dm, sg = _detect(a, k_lo=2.5, k_hi=4.0, smooth=sm_m, frac=0.35)
        sig = max(sig, sg)
        for d in dm:
            deq, asp = _size_aspect(d, px, sm_m, 0.35)
            # the edge uncertainty after the forward-model correction is set by noise, not by the kernel width: use the
            # margin of the 3 px scale (sm = 3.0) for the selection
            if asp < 2.0 and deq >= 0.6 * float(size_nm[0]) and not inside(d):
                out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=3.0,
                                scale="matched%.1f" % sm_m))
                big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    ds, sg = _detect(a, k_lo=3.0, k_hi=5.0, smooth=2.0, frac=0.25)
    sig = max(sig, sg) if matched else sg
    dl, _ = _detect(a, k_lo=2.5, k_hi=4.5, smooth=3.0, frac=0.30)
    dxl, _ = _detect(a, k_lo=2.5, k_hi=4.0, smooth=5.0, frac=0.35)       # coarsest fixed scale: large faint crystals
    for d in dxl:                                                        # the specimen texture, not the shot noise, is the
        deq, asp = _size_aspect(d, px, 5.0, 0.35)                        # noise floor: a blob of 15 px is found best with
        if deq >= 30.0 and asp < 2.0 and not inside(d):                  # a kernel of the size of the blob
            out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=5.0, scale="coarsest5"))
            big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    n_big0 = len(big_pos)
    for d in dl:
        deq, asp = _size_aspect(d, px, 3.0, 0.30)
        if deq >= 20.0:
            if asp < 2.0 and inside(d):
                continue
            out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=3.0, scale="coarse3"))
            big_pos.append((d["row"], d["col"], math.sqrt(d["area"] / math.pi) + 3.0))
    for d in ds:
        deq, asp = _size_aspect(d, px, 2.0, 0.25)
        if deq >= 20.0 or asp >= 2.0:
            continue
        if inside(d):
            continue
        out.append(dict(row=d["row"], col=d["col"], deq=deq, asp=asp, border=d["border"], sm=2.0, scale="fine2"))
    return out, sig


'''
s = s[:i0] + new_det + s[i1:]

# 2. call with the requested size
rep('dets, sig = _detect_multi(big, px)', 'dets, sig = _detect_multi(big, px, size_nm)')

# 3. keep the scale in found, and report a funnel
rep('found.append(dict(x=float(w[0]), y=float(w[1]), deq=det["deq"], asp=det["asp"], sm=det["sm"]))',
    'found.append(dict(x=float(w[0]), y=float(w[1]), deq=det["deq"], asp=det["asp"], sm=det["sm"], scale=det["scale"]))')
rep('''            n_in = 0
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    continue
                n_in += 1
                u = 0.75 * f["sm"] * px
                if f["deq"] + u >= float(size_nm[0]) and f["deq"] - u <= float(size_nm[1]) and lo_a <= f["asp"] <= hi_a:
                    positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
''', '''            n_in = 0
            n_cut_size = 0
            n_cut_asp = 0
            per_scale = {}
            n_border = int(sum(1 for det in dets if det["border"]))
            for f in found:
                if abs(f["x"]) > HALF_WINDOW_NM or abs(f["y"]) > HALF_WINDOW_NM:
                    continue
                n_in += 1
                u = 0.75 * f["sm"] * px
                ok_size = f["deq"] + u >= float(size_nm[0]) and f["deq"] - u <= float(size_nm[1])
                ok_asp = lo_a <= f["asp"] <= hi_a
                if ok_size and ok_asp:
                    positions.append([x0 * 1e9 + f["x"], y0 * 1e9 + f["y"]])
                    per_scale[f["scale"]] = per_scale.get(f["scale"], 0) + 1
                elif not ok_size:
                    n_cut_size += 1
                else:
                    n_cut_asp += 1
            info["funnel"] = {"blobs_total": len(dets), "on_border_or_unlit": n_border, "in_window": n_in,
                              "removed_by_size": n_cut_size, "removed_by_aspect": n_cut_asp,
                              "returned_per_scale": per_scale}
''')

# 4. honest self-report: ok only says that the measurement chain worked
rep('''    info["n_images"] = n_images''',
    '''    info["n_images"] = n_images
    info["ok_means"] = ("lighting, axes and registration worked; it does NOT say that the detection found all wanted "
                        "particles: crystals below the film-texture noise are not seen (recall not measured here)")''')

# 5. docstring: describe the matched scale
rep('''Procedure
1. Remember''', '''Matched scales (large requests): when the requested lower size limit is >= 14 px, one or two extra Gaussian smoothing
scales with sigma = 0.3 x the requested diameter in pixels are used first, so that faint large discs are not broken up by
the film texture (a kernel of about the particle radius averages the texture down by the kernel area); the selection
margin of these blobs is that of the 3 px scale because the forward model already removes the blur bias.
The return value carries a `funnel` (blobs, window, removed by size / aspect, returned per scale).
Focus: a focus sweep of +-1.6 um during development did not change the film-texture noise (std of the band-passed
flat-fielded frame within 5 %) and did not raise the dark-tail statistic at the true focus, so the focus is not touched.

Procedure
1. Remember''')

import os
os.makedirs(B + 'loop3/find_particles/try2', exist_ok=True)
open(B + 'loop3/find_particles/try2/skill.py', 'w').write(s)
print('written', len(s))
