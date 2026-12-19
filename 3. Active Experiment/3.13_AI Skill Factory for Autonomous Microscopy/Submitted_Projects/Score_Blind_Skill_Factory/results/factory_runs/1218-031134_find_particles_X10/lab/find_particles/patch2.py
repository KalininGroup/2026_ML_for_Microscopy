p = "results/factory_runs/1218-031134_find_particles_X10/loop1/find_particles/try1/skill.py"
s = open(p).read()
a = s.index("        # 3. tile grid;")
b = s.index("        # 5. merge duplicates, classify, filter")
new = '''        # 3. tile grid. The first tile (nearest the centre) is followed by two short calibration moves (0.3 field of
        #    view, ~70 % overlap) that give the axes; then the first tile is tied to the start view.
        fov_t = pix_w * 1024.0
        half = max((span - fov_t) / 2.0, 0.2 * fov_t)
        offs = [float(v) for v in np.linspace(-half, half, n_t)]
        ix0 = min(range(n_t), key=lambda i: abs(offs[i]))
        rest = [(i, j) for j in range(n_t) for i in range(n_t) if (i, j) != (ix0, ix0)]
        rest.sort(key=lambda g: (math.hypot(offs[g[0]] - offs[ix0], offs[g[1]] - offs[ix0]), g[1], g[0]))
        order = [(ix0, ix0)] + rest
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
                tiles.append(t)
                S = 0.3 * fov_t
                shs = []
                for dv in ((S, 0.0), (0.0, S)):
                    goto(nom[0] + dv[0], nom[1] + dv[1])
                    ci, _ = _grab(m, 1024, texp)
                    n_img += 1
                    shs.append(_reg(t["reg"], _prep(_bin2(ci)), (0.0, 0.0)))
                log["axes_scores"] = [round(shs[0][1], 3), round(shs[1][1], 3)]
                Sg = np.array([shs[0][0], shs[1][0]]).T
                if abs(np.linalg.det(Sg)) < 1e-6 or min(shs[0][1], shs[1][1]) < 0.15:
                    log["axes_failed"] = True
                    return dict(result, **log)
                A = Sg / S                                                # stage nm -> image px (cols, rows)
                U, sv, Vt = np.linalg.svd(np.linalg.inv(A))
                Q = U @ Vt                                                # image px -> stage direction (orthogonal)
                log["stage_scale"] = [round(float(v / p_reg), 4) for v in sv]
                log["image_to_stage"] = [[round(float(v), 4) for v in row] for row in Q]
                log["det_Q"] = round(float(np.linalg.det(Q)), 2)
                # first tile <-> start view (removes stage error and the magnification-dependent image offset)
                pc = max(p_s0, p_reg)
                S_z, pS = _resample(s0, p_s0, pc)
                T_z, pT = _resample(b, p_reg, pc)
                cS = np.array([(S_z.shape[1] - 1) / 2.0, (S_z.shape[0] - 1) / 2.0])
                cT = np.array([(T_z.shape[1] - 1) / 2.0, (T_z.shape[0] - 1) / 2.0])
                pred = (cS - cT) + (A @ nom) * (p_reg / pc)
                shift_st, sc_st = _reg(_prep(S_z), _prep(T_z), tuple(pred))
                d_px = np.array(shift_st) - (cS - cT)
                pos0 = Q @ d_px * 0.5 * (pS + pT)
                log["view_offset_score"] = round(sc_st, 3)
                if sc_st < 0.3:
                    # could not tie the tiles to the start view: fall back on the commanded stage position
                    pos0 = nom.copy()
                    log["start_registration_failed"] = True
                log["first_tile_pos_nm"] = [round(float(v), 1) for v in pos0]
                t["pos"] = pos0
                process(t)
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
