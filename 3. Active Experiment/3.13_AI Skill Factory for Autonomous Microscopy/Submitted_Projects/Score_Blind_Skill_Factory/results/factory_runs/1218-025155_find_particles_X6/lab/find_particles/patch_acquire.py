p = 'results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py'
s = open(p).read()
i = s.index('    step = 0.55 * n')
j = s.index('    return tiles, C, px, M, n, info')
new = '''    step = 0.55 * n                                             # 45 % overlap between neighbouring targets
    order = sorted([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)],
                   key=lambda ab: (abs(ab[0]) + abs(ab[1]), ab))
    # Registered tiles: raw image, band image, centre C in tile-0 pixels, commanded stage position S (nm from start).
    # The two test-move images are tiles as well (registered by the cross-correlation above).
    tiles, bands = [ref_raw], [ref]
    C, S, valid, quals = [np.zeros(2)], [np.zeros(2)], [True], []
    dS, dD = [np.array([cal, 0.0]), np.array([0.0, cal])], [P[:, 0] * cal, P[:, 1] * cal]   # incremental pairs
    for j, (vec, q) in enumerate(((np.array([cal, 0.0]), cal_q[0]), (np.array([0.0, cal]), cal_q[1]))):
        tiles.append(tile_imgs[j])
        bands.append(tile_bands[j])
        C.append(-P[:, j] * cal)
        S.append(vec)
        valid.append(q >= 0.4)
        quals.append(q)
    n_failed, n_max = 0, 22
    for a_i, b_i in order:
        aim = np.array([a_i * step, b_i * step])                # wanted centre (tile-0 px)
        if any(valid[k] and max(abs(aim[0] - C[k][0]), abs(aim[1] - C[k][1])) <= 0.12 * n for k in range(len(C))):
            continue
        shrink = 1.0
        for attempt in range(4):
            if len(tiles) + n_failed >= n_max:
                break
            reg = [k for k in range(len(C)) if valid[k]]
            kref = min(reg, key=lambda k: float(np.hypot(*(aim - C[k]))))
            delta = (aim - C[kref]) * shrink                    # wanted displacement of the view centre (tile-0 px)
            Pf = P
            if len(dS) >= 3:
                Pl = np.linalg.lstsq(np.array(dS), np.array(dD), rcond=None)[0].T
                if np.all(np.isfinite(Pl)) and abs(np.linalg.det(Pl)) > 1e-9:
                    Pf = Pl
            ds = np.linalg.solve(Pf, -delta)                    # commanded step: features shift by -delta
            s = np.clip(S[kref] + ds, -4500.0, 4500.0)
            move(float(s[0]), float(s[1]))
            a, _ = _grab(m)
            bnd = _band(a)
            expected = C[kref] + delta
            cand = sorted(reg, key=lambda k: float(np.hypot(*(expected - C[k]))))
            done, bestq, Cn, q = False, 0.0, None, 0.0
            for search in (150, 300):                           # landing errors of 30-100 % of a step were seen
                for kn in cand[:3]:
                    guess = C[kn] - expected                    # feature displacement of the new tile vs tile kn
                    if max(abs(guess[0]), abs(guess[1])) > 0.85 * n:
                        continue
                    d, q, ratio = _local_shift(bands[kn], bnd, guess, search)
                    bestq = max(bestq, q)
                    if q >= 0.4:                                # a real match (false peaks stay below ~0.4)
                        Cn, done = C[kn] - d, True
                        break
                if done:
                    break
            if not done:                                        # not registered: drop the image, take a shorter step
                n_failed += 1
                shrink *= 0.5
                continue
            tiles.append(a)
            bands.append(bnd)
            C.append(Cn)
            S.append(s)
            valid.append(True)
            quals.append(round(float(q), 2))
            dS.append(s - S[kref])
            dD.append(-(Cn - C[kref]))
            shrink = 1.0
            if max(abs(aim[0] - Cn[0]), abs(aim[1] - Cn[1])) <= 0.12 * n:
                break                                           # landed close enough to the aim
    move(0.0, 0.0)
    info["reg_quality"] = [float(q) for q in quals]
    info["reg_ok"] = [bool(v) for v in valid[1:]]
    info["n_images_failed"] = n_failed
    if len(dS) >= 4:                                            # diagnostic only: fit of the axes from all steps
        Pfit = np.linalg.lstsq(np.array(dS), np.array(dD), rcond=None)[0].T
        if np.all(np.isfinite(Pfit)) and abs(np.linalg.det(Pfit)) > 1e-9:
            Mf = _axes_matrix(Pfit[:, 0], Pfit[:, 1])
            info["axes_fit_px_per_nm"] = Pfit.tolist()
            info["axes_angle_deg_longfit"] = float(math.degrees(math.atan2(Mf[1, 0], Mf[0, 0])))
    info["axes_angle_deg"] = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
    info["axes_mirror"] = bool(np.linalg.det(M) < 0)
    info["stage_gain_x"] = float(np.linalg.norm(P[:, 0]) * px)
    info["stage_gain_y"] = float(np.linalg.norm(P[:, 1]) * px)
    info["n_tiles"] = len(tiles)
    info["tile_centres_px"] = [[round(float(v), 1) for v in c] for c in C]
'''
s = s[:i] + new + s[j:]
old = '''    cal_q = []
    for j, (dx, dy) in enumerate(((cal, 0.0), (0.0, cal))):
        move(dx, dy)
        a, _ = _grab(m)
        d, q = _axes_shift(ref, _band(a))
        P[:, j] = d / cal
        cal_q.append(round(q, 2))'''
assert old in s
s = s.replace(old, '''    cal_q, tile_imgs, tile_bands = [], [], []
    for j, (dx, dy) in enumerate(((cal, 0.0), (0.0, cal))):
        move(dx, dy)
        a, _ = _grab(m)
        b = _band(a)
        d, q = _axes_shift(ref, b)
        P[:, j] = d / cal
        cal_q.append(round(q, 2))
        tile_imgs.append(a)
        tile_bands.append(b)''')
# run(): valid flags and image count
s = s.replace('info["n_images"] = len(ilog) + 1 + 2 + (len(tiles) - 1)', 'info["n_images"] = len(ilog) + len(tiles) + int(ainfo.get("n_images_failed", 0))')
open(p, 'w').write(s)
print('patched')
