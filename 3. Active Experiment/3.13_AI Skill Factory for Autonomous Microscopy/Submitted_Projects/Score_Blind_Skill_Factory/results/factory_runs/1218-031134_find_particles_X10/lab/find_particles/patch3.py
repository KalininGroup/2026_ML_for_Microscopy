p = "results/factory_runs/1218-031134_find_particles_X10/loop1/find_particles/try1/skill.py"
s = open(p).read()
a = s.index("        # 3. tile grid.")
b = s.index("        # 5. merge duplicates, classify, filter")
new = '''        # 3. tile grid. The first tile (nearest the centre) is followed by two short calibration moves (0.3 field of
        #    view, ~70 % overlap) that give a first guess of the axes (used only to predict where overlaps are).
        fov_t = pix_w * 1024.0
        half = max((span - fov_t) / 2.0, 0.2 * fov_t)
        offs = [float(v) for v in np.linspace(-half, half, n_t)]
        ix0 = min(range(n_t), key=lambda i: abs(offs[i]))
        rest = [(i, j) for j in range(n_t) for i in range(n_t) if (i, j) != (ix0, ix0)]
        rest.sort(key=lambda g: (math.hypot(offs[g[0]] - offs[ix0], offs[g[1]] - offs[ix0]), g[1], g[0]))
        order = [(ix0, ix0)] + rest
        tiles = []
        pairs = []                 # (j, k, commanded stage move k - j in nm, image shift px, score)
        reg_scores = []
        A = None
        p_reg = 2.0 * pix_w
        for k, (ix, iy) in enumerate(order):
            nom = np.array([offs[ix], offs[iy]])
            goto(nom[0], nom[1])
            img, p_img = _grab(m, 1024, texp)
            n_img += 1
            b = _bin2(img)
            t = {"nom": nom, "reg": _prep(b), "img": img.astype(np.float32), "pix": p_img}
            if k == 0:
                tiles.append(t)
                S = 0.3 * fov_t
                shs = []
                for dv in ((S, 0.0), (0.0, S)):
                    goto(nom[0] + dv[0], nom[1] + dv[1])
                    ci, _ = _grab(m, 1024, texp)
                    n_img += 1
                    sh, sc = _reg(t["reg"], _prep(_bin2(ci)), (0.0, 0.0))
                    shs.append((sh, sc, np.array(dv)))
                    if sc > 0.15:
                        pairs.append((0, -1, np.array(dv), np.array(sh), sc))
                log["axes_scores"] = [round(shs[0][1], 3), round(shs[1][1], 3)]
                Sg = np.array([shs[0][0], shs[1][0]]).T
                if abs(np.linalg.det(Sg)) < 1e-6 or min(shs[0][1], shs[1][1]) < 0.15:
                    log["axes_failed"] = True
                    return dict(result, **log)
                A = Sg / S                                                # stage nm -> image px (cols, rows)
                t0b = b
                continue
            near = sorted(range(len(tiles)), key=lambda j: float(np.hypot(*(tiles[j]["nom"] - nom))))
            for j in near[:3]:
                dn = nom - tiles[j]["nom"]
                if np.hypot(*dn) > 0.85 * fov_t and j != near[0]:
                    continue
                sh, sc = _reg(tiles[j]["reg"], t["reg"], tuple(A @ dn))
                reg_scores.append(round(sc, 2))
                if sc > 0.15:
                    pairs.append((j, k, dn, np.array(sh), sc))
            tiles.append(t)
        log["n_registrations"] = len(reg_scores)
        log["min_registration_score"] = float(min(reg_scores)) if reg_scores else None
        log["n_weak_registrations"] = int(sum(1 for v in reg_scores if v <= 0.15))

        # 4. axes from ALL registrations (the stage adds a random error to every move; a least-squares fit over
        #    many moves averages it out), then global least-squares stitching in pixel space.
        DN = np.array([pr[2] for pr in pairs]).T                          # 2 x n  commanded moves (nm)
        SH = np.array([pr[3] for pr in pairs]).T                          # 2 x n  image shifts (px)
        W = np.array([pr[4] for pr in pairs])
        A_ls = (SH * W) @ DN.T @ np.linalg.inv((DN * W) @ DN.T)
        if abs(np.linalg.det(A_ls)) < 1e-12:
            log["axes_failed"] = True
            return dict(result, **log)
        U, sv, Vt = np.linalg.svd(np.linalg.inv(A_ls))
        Q = U @ Vt                                                        # image px -> stage direction (orthogonal)
        resid = SH - A_ls @ DN
        log["n_pairs"] = len(pairs)
        log["stage_scale"] = [round(float(v / p_reg), 4) for v in sv]
        log["image_to_stage"] = [[round(float(v), 4) for v in row] for row in Q]
        log["det_Q"] = round(float(np.linalg.det(Q)), 2)
        log["axes_fit_residual_px"] = round(float(np.sqrt((resid ** 2).sum(axis=0).mean())), 1)
        # positions of all tiles in px relative to tile 0 (tile index -1 in a pair = a calibration image, not kept)
        rows, rhs, wts = [], [], []
        nt = len(tiles)
        for (j, kk, dn, sh, sc) in pairs:
            if kk < 0:
                continue
            for ax in range(2):
                r = np.zeros(nt)
                r[kk], r[j] = 1.0, -1.0
                rows.append(r)
                rhs.append(sh[ax])
                wts.append(sc)
        U_px = np.zeros((nt, 2))
        connected = set([0])
        if rows:
            Mx = np.array(rows) * np.array(wts)[:, None]
            Mx = np.vstack([Mx, np.eye(nt)[0:1] * 10.0])
            for ax in range(2):
                y = np.concatenate([np.array(rhs)[[i for i in range(len(rhs)) if i % 2 == ax]] * 0, [0.0]])
            ys = [np.concatenate([np.array(rhs)[ax::2] * 0 + 0, [0.0]]) for ax in range(2)]
            R2 = np.array(rows)[0::2]
            wv = np.array(wts)[0::2]
            Mw = np.vstack([R2 * wv[:, None], np.eye(nt)[0:1] * 10.0])
            for ax in range(2):
                yv = np.concatenate([np.array(rhs)[ax::2] * wv, [0.0]])
                sol, *_ = np.linalg.lstsq(Mw, yv, rcond=None)
                U_px[:, ax] = sol
            adj = {i: set() for i in range(nt)}
            for (j, kk, dn, sh, sc) in pairs:
                if kk >= 0:
                    adj[j].add(kk)
                    adj[kk].add(j)
            stack = [0]
            while stack:
                v = stack.pop()
                for w_ in adj[v]:
                    if w_ not in connected:
                        connected.add(w_)
                        stack.append(w_)
        log["tiles_connected"] = len(connected)
        log["tiles_total"] = nt
        # first tile <-> start view (removes stage error and the magnification-dependent image offset)
        pc = max(p_s0, p_reg)
        S_z, pS = _resample(s0, p_s0, pc)
        T_z, pT = _resample(t0b, p_reg, pc)
        cS = np.array([(S_z.shape[1] - 1) / 2.0, (S_z.shape[0] - 1) / 2.0])
        cT = np.array([(T_z.shape[1] - 1) / 2.0, (T_z.shape[0] - 1) / 2.0])
        pred = (cS - cT) + (A_ls @ tiles[0]["nom"]) * (p_reg / pc)
        shift_st, sc_st = _reg(_prep(S_z), _prep(T_z), tuple(pred))
        d_px = np.array(shift_st) - (cS - cT)
        pos0 = Q @ d_px * 0.5 * (pS + pT)
        log["view_offset_score"] = round(sc_st, 3)
        if sc_st < 0.3:
            # could not tie the tiles to the start view: fall back on the commanded stage position
            pos0 = tiles[0]["nom"].copy()
            log["start_registration_failed"] = True
        log["first_tile_pos_nm"] = [round(float(v), 1) for v in pos0]

        # 5. detection in every tile, positions through the stitched tile centres
        dets = []
        min_d = max(lo * 0.8, 3.0)
        for kk, t in enumerate(tiles):
            if kk not in connected:
                pos = tiles[0]["nom"] * 0.0 + t["nom"]                      # not registered: commanded position
                if kk != 0:
                    pos = pos0 + (t["nom"] - tiles[0]["nom"])
            else:
                pos = pos0 + Q @ U_px[kk] * p_reg
            ds, _sig = _detect(t["img"].astype(np.float64), t["pix"], min_d)
            for o in ds:
                off = np.array([o["x"] - 511.5, o["y"] - 511.5]) * t["pix"]
                o["pos"] = pos + Q @ off
                o["pix"] = t["pix"]
                o["tile"] = (float(t["nom"][0]), float(t["nom"][1]))  # DEBUG-HOOK
                dets.append(o)
            t["img"] = None

'''
s = s[:a] + new + s[b:]
open(p, "w").write(s)
print("patched")
