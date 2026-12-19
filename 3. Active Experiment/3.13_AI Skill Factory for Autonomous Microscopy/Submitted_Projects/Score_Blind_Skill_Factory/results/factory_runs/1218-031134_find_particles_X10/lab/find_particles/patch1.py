p = "results/factory_runs/1218-031134_find_particles_X10/loop1/find_particles/try1/skill.py"
s = open(p).read()
a = s.index("        # 2. start view and choice of magnification")
b = s.index("        # 5. merge duplicates, classify, filter")
new = '''        # 2. start view and choice of magnification ------------------------------------------------------
        # (the twin, like a real camera, resolves small particles only with fine pixels: every image used for
        # registration is therefore a 1024 px image, binned 2 x 2 afterwards)
        s0raw, p_s0raw = _grab(m, 1024, 0.5)
        n_img += 1
        s0 = _bin2(s0raw)
        p_s0 = 2.0 * p_s0raw
        nom0 = float(mag0.calibrated) if mag0.calibrated else float(mag0.nominal)
        pix1024_start = p_s0raw
        target = float(np.clip(lo / 6.0, 1.6, 4.3))
        span = 2 * HALF_BOX_NM + 2 * MARGIN_NM
        cands = []
        for mg in list(mag_ctl.available_values):
            cal = float(mg.calibrated) if mg.calibrated else float(mg.nominal)
            if mg.nominal < 7000 or mg.nominal > 60000:
                continue
            pix = pix1024_start * nom0 / cal
            fov = pix * 1024.0
            n = max(2, int(math.ceil((span - fov) / (0.78 * fov))) + 1)
            cands.append((n, pix, mg))
        fine = [c for c in cands if c[1] <= target * 1.02] or [min(cands, key=lambda c: c[1])]
        nmin = min(c[0] for c in fine)
        n_t, pix_w, mag_w = max([c for c in fine if c[0] == nmin], key=lambda c: c[1])
        texp = float(np.clip(0.5 * (pix1024_start / pix_w) ** 2, 0.5, 1.5))
        mag_ctl.value = mag_w
        log["magnification"] = float(mag_w.nominal)
        log["tiles_per_axis"] = n_t
        log["exposure_s"] = texp

        # 3. tile grid; the first three tiles (nearest the centre, its +x and +y neighbours) also calibrate the axes
        fov_t = pix_w * 1024.0
        half = max((span - fov_t) / 2.0, 0.2 * fov_t)
        offs = [float(v) for v in np.linspace(-half, half, n_t)]
        ix0 = min(range(n_t), key=lambda i: abs(offs[i]))
        ix1 = ix0 + 1 if ix0 + 1 < n_t else ix0 - 1
        first = [(ix0, ix0), (ix1, ix0), (ix0, ix1)]                       # (ix, iy)
        rest = [(i, j) for j in range(n_t) for i in range(n_t) if (i, j) not in first]
        rest.sort(key=lambda g: (math.hypot(offs[g[0]] - offs[ix0], offs[g[1]] - offs[ix0]), g[1], g[0]))
        order = first + rest
        tiles = []
        dets = []
        reg_scores = []
        min_d = max(lo * 0.8, 3.0)
        A = Q = None
        p_reg = 2.0 * pix_w

        def process(t):
            ds, _sig = _detect(t["img"], t["pix"], min_d)
            for o in ds:
                off = np.array([o["x"] - 511.5, o["y"] - 511.5]) * t["pix"]
                o["pos"] = t["pos"] + Q @ off
                o["pix"] = t["pix"]
                dets.append(o)
            t["img"] = None

        for k, (ix, iy) in enumerate(order):
            nom = np.array([offs[ix], offs[iy]])
            goto(nom[0], nom[1])
            img, p_img = _grab(m, 1024, texp)
            n_img += 1
            b = _bin2(img)
            t = {"nom": nom, "pos": None, "reg": _prep(b), "img": img, "pix": p_img}
            if k == 0:
                t["bin"] = b
                tiles.append(t)
                continue
            if k in (1, 2):
                sh, sc = _reg(tiles[0]["reg"], t["reg"], (0.0, 0.0))
                t["sh"], t["sc"] = sh, sc
                tiles.append(t)
                if k == 1:
                    continue
                # axes: stage nm -> image px, from the two moves away from the first tile
                D = np.array([tiles[1]["nom"] - tiles[0]["nom"], tiles[2]["nom"] - tiles[0]["nom"]]).T
                Sg = np.array([tiles[1]["sh"], tiles[2]["sh"]]).T
                log["axes_scores"] = [round(tiles[1]["sc"], 3), round(tiles[2]["sc"], 3)]
                if abs(np.linalg.det(D)) < 1e-6 or abs(np.linalg.det(Sg)) < 1e-6 or \\
                        min(tiles[1]["sc"], tiles[2]["sc"]) < 0.15:
                    log["axes_failed"] = True
                    return dict(result, **log)
                A = Sg @ np.linalg.inv(D)
                U, sv, Vt = np.linalg.svd(np.linalg.inv(A))
                Q = U @ Vt                                                # image px -> stage direction (orthogonal)
                log["stage_scale"] = [round(float(v / p_reg), 4) for v in sv]
                log["image_to_stage"] = [[round(float(v), 4) for v in row] for row in Q]
                log["det_Q"] = round(float(np.linalg.det(Q)), 2)
                # first tile <-> start view (removes stage error and the magnification-dependent image offset)
                pc = max(p_s0, p_reg)
                S_z, pS = _resample(s0, p_s0, pc)
                T_z, pT = _resample(tiles[0]["bin"], p_reg, pc)
                cS = np.array([(S_z.shape[1] - 1) / 2.0, (S_z.shape[0] - 1) / 2.0])
                cT = np.array([(T_z.shape[1] - 1) / 2.0, (T_z.shape[0] - 1) / 2.0])
                pred = (cS - cT) + (A @ tiles[0]["nom"]) * (p_reg / pc)
                shift_st, sc_st = _reg(_prep(S_z), _prep(T_z), tuple(pred))
                d_px = np.array(shift_st) - (cS - cT)
                pos0 = Q @ d_px * 0.5 * (pS + pT)
                log["view_offset_score"] = round(sc_st, 3)
                if sc_st < 0.3:
                    # could not tie the tiles to the start view: fall back on the commanded stage position
                    pos0 = tiles[0]["nom"].copy()
                    log["start_registration_failed"] = True
                log["first_tile_pos_nm"] = [round(float(v), 1) for v in pos0]
                tiles[0]["pos"] = pos0
                for j in (1, 2):
                    tiles[j]["pos"] = pos0 + Q @ np.array(tiles[j]["sh"]) * p_reg
                for j in (0, 1, 2):
                    process(tiles[j])
                continue
            near = sorted(range(len(tiles)), key=lambda j: float(np.hypot(*(tiles[j]["nom"] - nom))))
            est = []
            for j in near[:3]:
                dn = nom - tiles[j]["nom"]
                if np.hypot(*dn) > 0.85 * fov_t and j != near[0]:
                    continue
                sh, sc = _reg(tiles[j]["reg"], t["reg"], tuple(A @ dn))
                reg_scores.append(round(sc, 2))
                if sc > 0.15:
                    est.append(tiles[j]["pos"] + Q @ np.array(sh) * p_reg)
                elif j == near[0]:
                    est.append(tiles[j]["pos"] + dn)
            t["pos"] = np.mean(est, axis=0) if est else tiles[near[0]]["pos"] + (nom - tiles[near[0]]["nom"])
            tiles.append(t)
            process(t)
        log["n_registrations"] = len(reg_scores)
        log["min_registration_score"] = float(min(reg_scores)) if reg_scores else None
        log["n_weak_registrations"] = int(sum(1 for v in reg_scores if v <= 0.15))

'''
s = s[:a] + new + s[b:]
open(p, "w").write(s)
print("patched")
