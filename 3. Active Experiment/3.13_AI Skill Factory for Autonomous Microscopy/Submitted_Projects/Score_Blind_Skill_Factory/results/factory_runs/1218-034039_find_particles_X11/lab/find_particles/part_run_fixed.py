

# ----------------------------------------------------------------------------------------------------------------------
# new helpers: binning, flooding at a new magnification, frame link, calibration, tile records
# ----------------------------------------------------------------------------------------------------------------------
def _bin2(x):
    n = x.shape[0] // 2 * 2
    return x[:n, :n].reshape(n // 2, 2, n // 2, 2).mean(axis=(1, 3))


def _flood_up(m, I_start, log):
    """After a magnification change: step the condenser intensity up (finer steps) until the larger field is flat."""
    o = m.optics
    I = float(I_start)
    o.intensity = I
    u, med = _uniformity(_grab(m, 128, 0.05)[0])
    log.append("new magnification, I=%.3f uniformity %.2f median %.0f" % (I, u, med))
    k = 0
    while u < 0.85 and k < 14 and I + 0.025 <= 0.98:
        I += 0.025
        k += 1
        o.intensity = float(I)
        u, med = _uniformity(_grab(m, 128, 0.05)[0])
        log.append("I=%.3f uniformity %.2f median %.0f" % (I, u, med))
    return float(I), float(u), float(med)


def _calibrate(m, move, xr, yr, ref_small, px_small, field, steps, texp, log):
    """Two stage moves (x, then y) registered against the reference view.  Returns (G, ok, qualities) with the feature
    shift S = -G * (stage displacement), both in nm."""
    cal_ref = _prep(ref_small)
    cols = []
    cal_ok = True
    for ax in (0, 1):
        best = None
        for step_f in steps:
            step = step_f * field
            tx, ty = (step, 0.0) if ax == 0 else (0.0, step)
            rx, ry = move(xr + tx, yr + ty)
            im, _ = _grab(m, 512, texp)
            t_read = np.array([rx - xr, ry - yr])
            d, q = _xcorr_shift(cal_ref, _prep(im), max_shift=int(0.45 * 512))
            s_nm = np.array([d[1], d[0]]) * px_small
            gain = float(np.linalg.norm(s_nm) / max(float(np.linalg.norm(t_read)), 1e-9))
            good = bool(q >= _Q_MIN and 0.5 < gain < 1.6)
            if best is None or (good, q) > (best[3], best[2]):
                best = (s_nm, t_read, float(q), good)
            if good:
                break
        cols.append(best[:3])
        cal_ok = cal_ok and best[3]
    move(xr, yr)
    T = np.array([cols[0][1], cols[1][1]]).T
    S = np.array([cols[0][0], cols[1][0]]).T
    try:
        G = -S @ np.linalg.inv(T)
    except Exception:
        G = np.eye(2)
        cal_ok = False
    return G, bool(cal_ok), [float(cols[0][2]), float(cols[1][2])]


def _link(img20, px20, Gn20, img11, px11, Gn11):
    """Where is the centre of the start-magnification tile inside the low-magnification image?
    Returns (u_nm (x, y) relative to the image centre, NCC peak, NCC second peak)."""
    L = Gn11 @ np.linalg.inv(Gn20)              # nm in the anchor image -> nm in the low-magnification image
    Linv = np.linalg.inv(L)
    n20 = img20.shape[0]
    n11 = img11.shape[0]
    M = int(0.8 * n20 * px20 / px11)
    M -= M % 2
    c20 = (n20 - 1) / 2.0
    rr, cc = np.mgrid[0:M, 0:M]
    q = np.stack([((cc - (M - 1) / 2.0) * px11).ravel(), ((rr - (M - 1) / 2.0) * px11).ravel()])
    q20 = Linv @ q
    g20 = np.where(_lit_mask(img20), _prep(img20), 0.0)
    T = ndi.map_coordinates(g20, [q20[1] / px20 + c20, q20[0] / px20 + c20], order=1, mode="constant",
                            cval=0.0).reshape(M, M)
    A = np.where(_lit_mask(img11), _prep(img11), 0.0)

    def bp(x):
        return ndi.gaussian_filter(x - ndi.gaussian_filter(x, 8.0), 0.8)
    A2 = bp(_bin2(A))
    T2 = bp(_bin2(T))
    ncc = feature.match_template(A2, T2)
    i = int(np.argmax(ncc))
    pr, pc = divmod(i, ncc.shape[1])
    peak = float(ncc[pr, pc])
    mk = np.ones_like(ncc, dtype=bool)
    mk[max(0, pr - 15):pr + 16, max(0, pc - 15):pc + 16] = False
    second = float(ncc[mk].max()) if mk.any() else 0.0

    def sub(vm, v0, vp):
        den = vm - 2 * v0 + vp
        return 0.0 if abs(den) < 1e-12 else 0.5 * (vm - vp) / den
    dr = sub(ncc[max(pr - 1, 0), pc], peak, ncc[min(pr + 1, ncc.shape[0] - 1), pc]) if 0 < pr < ncc.shape[0] - 1 else 0.0
    dc = sub(ncc[pr, max(pc - 1, 0)], peak, ncc[pr, min(pc + 1, ncc.shape[1] - 1)]) if 0 < pc < ncc.shape[1] - 1 else 0.0
    row_c = 2.0 * (pr + dr) + (M - 1) / 2.0 + 0.5
    col_c = 2.0 * (pc + dc) + (M - 1) / 2.0 + 0.5
    u = np.array([(col_c - (n11 - 1) / 2.0) * px11, (row_c - (n11 - 1) / 2.0) * px11])
    return u, peak, second


def _make_tile(img, px, read, Gn):
    p = _prep(img)
    return dict(img=img, prep=p, prep2=_bin2(p), small=_small(p, img), px=px, read=np.array(read, float),
                pose=None, q=0.0, ok=True, nref=0, Gn=Gn)


def _pick_mag(mags, cur, field_cur, target_field):
    """Largest available magnification (same objective-lens mode) whose field is still >= target_field."""
    lim = float(cur.nominal) * field_cur / target_field
    best = None
    for v in mags:
        try:
            if v.objective_lens_mode != cur.objective_lens_mode:
                continue
            nom = float(v.nominal)
        except Exception:
            continue
        if nom <= lim and nom < float(cur.nominal) and nom >= float(cur.nominal) / 6.0:
            if best is None or nom > float(best.nominal):
                best = v
    return best


# ----------------------------------------------------------------------------------------------------------------------
def run(microscope, size_nm=(10.0, 30.0), aspect=(1.0, 1.6), half_range_nm=3000.0, **params):
    m = microscope
    log = []
    res = {"positions_nm": [], "ok": False}
    o = m.optics
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = float(p0.x) * 1e9, float(p0.y) * 1e9
    I0 = float(o.intensity)
    f = o.focusing.tem
    d0 = float(f.defocus)
    mag0 = o.magnification.value
    _COUNT[0] = 0
    t_start = time.time()
    lo, hi = float(size_nm[0]), float(size_nm[1])
    a_lo, a_hi = float(aspect[0]), float(aspect[1])
    N0, texp0 = 1024, 1.5
    N1 = 2048
    texp1 = 8.0 if lo <= 15.0 else 5.0

    def move(xn, yn):
        st.absolute_move(StagePosition(x=xn * 1e-9, y=yn * 1e-9))
        p = st.position
        return float(p.x) * 1e9, float(p.y) * 1e9

    tiles = []
    try:
        # --- 1. flood the field at the start magnification ------------------------------------------------------------
        I1, u = _flood(m, I0, log)
        res["intensity_start_mag"] = I1
        res["uniformity"] = u

        # --- 2. defocus for phase contrast ---------------------------------------------------------------------------
        try:
            dz = _defocus_search(m, f, d0, lo, log, res)
        except Exception as ex:
            dz = -3000.0
            log.append("defocus search failed: %r; using a fixed underfocus step" % (ex,))
        _set_defocus(f, d0, dz)
        res["defocus_offset_nm"] = float(dz)

        # --- 3. anchor tile at the start position, before any stage move ---------------------------------------------
        img0, px0 = _grab(m, N0, texp0)
        field0 = px0 * N0
        res["pixel_nm_start_mag"] = float(px0)
        res["field_nm_start_mag"] = float(field0)
        ref512 = img0.reshape(512, N0 // 512, 512, N0 // 512).mean(axis=(1, 3))

        # --- 4. orientation at the start magnification: two small stage moves -----------------------------------------
        G0, cal0_ok, q0 = _calibrate(m, move, x0, y0, ref512, field0 / 512.0, field0, (0.3, 0.4, 0.22), 0.3, log)
        res["calibration_ok"] = bool(cal0_ok)
        res["cal_quality_start_mag"] = q0
        if not cal0_ok:
            log.append("orientation calibration failed")
            raise RuntimeError("orientation calibration (stage axes vs image axes) could not be measured; no positions")
        Gn0, scale0, det0, ang0 = _frame_matrix(G0)
        res["G_matrix_start_mag"] = [[float(v) for v in row] for row in G0]
        res["axes_mirrored"] = bool(det0 < 0)
        res["rotation_deg"] = ang0["x_axis"]
        res["stage_axes_skew_deg"] = ang0["skew"]
        res["stage_gain_xy"] = [float(np.linalg.norm(G0[:, 0])), float(np.linalg.norm(G0[:, 1]))]
        anchor = dict(img=img0, px=px0, pose=np.array([x0, y0]), Gn=Gn0)
        tiles = [dict(img=img0, px=px0, pose=np.array([x0, y0]), Gn=Gn0, q=0.0, ok=True)]   # fallback: the anchor alone

        # --- 5. lower magnification: the box fits in 2 x 2 tiles ------------------------------------------------------
        mags = list(o.magnification.available_values)
        newmag = _pick_mag(mags, mag0, field0, 0.9 * 2.0 * half_range_nm)
        if newmag is None:
            raise RuntimeError("no lower magnification available: only the start tile could be used")
        o.magnification.value = newmag
        I2, u2, med2 = _flood_up(m, I1, log)
        res["magnification_nominal_start"] = float(mag0.nominal)
        res["magnification_nominal_tiles"] = float(newmag.nominal)
        res["intensity_tiles"] = I2
        res["uniformity_tiles"] = u2
        img1, px1 = _grab(m, N1, texp1)
        field1 = px1 * N1
        res["pixel_nm_tiles"] = float(px1)
        res["field_nm_tiles"] = float(field1)
        xr, yr = float(st.position.x) * 1e9, float(st.position.y) * 1e9
        ref512b = img1.reshape(512, N1 // 512, 512, N1 // 512).mean(axis=(1, 3))
        G1, cal1_ok, q1 = _calibrate(m, move, xr, yr, ref512b, field1 / 512.0, field1, (0.2, 0.28, 0.14), 1.0, log)
        res["cal_quality_tile_mag"] = q1
        res["calibration_tile_mag_ok"] = bool(cal1_ok)
        if not cal1_ok:
            raise RuntimeError("orientation calibration at the lower magnification failed: only the start tile used")
        Gn1, scale1, det1, ang1 = _frame_matrix(G1)
        res["G_matrix_tile_mag"] = [[float(v) for v in row] for row in G1]
        res["rotation_deg_tile_mag"] = ang1["x_axis"]
        res["axes_mirrored_tile_mag"] = bool(det1 < 0)
        Ginv = np.linalg.inv(Gn1)
        Gstage_inv = np.linalg.inv(G1)

        # --- 6. link: where is the anchor centre in the first low-magnification image --------------------------------
        link_ok = False
        pose1 = np.array([x0, y0])
        try:
            u_nm, pk, sec = _link(img0, px0, Gn0, img1, px1, Gn1)
            link_ok = bool(pk >= 0.12 and pk >= 1.3 * sec)
            res["link_ncc_peak"] = pk
            res["link_ncc_second"] = sec
            res["link_offset_nm"] = [float(u_nm[0]), float(u_nm[1])]
            if link_ok:
                pose1 = np.array([x0, y0]) - Ginv @ u_nm
        except Exception as ex:
            log.append("link failed: %r" % (ex,))
        res["frame_link_ok"] = bool(link_ok)
        if not link_ok:
            log.append("frame link not established: the first tile is assumed to be at the anchor position")

        # --- 7. closed-loop mosaic of low-magnification tiles ----------------------------------------------------------
        t0_tile = _make_tile(img1, px1, (xr, yr), Gn1)
        t0_tile["pose"] = pose1
        tiles = [t0_tile]
        pxs = 2.0 * px1                                          # pixel of the 2x binned registration images
        FOV = px1 * N1
        half = FOV / 2.0 - 30.0
        step_c = 100.0
        gx = np.arange(-half_range_nm, half_range_nm + 1e-6, step_c)
        CX, CY = np.meshgrid(gx + x0, gx + y0)
        cells = np.stack([CX.ravel(), CY.ravel()], axis=1)
        covered = np.zeros(len(cells), bool)

        def footprint(pose, cells_):
            q = (cells_ - pose) @ Gn1.T
            return (np.abs(q[:, 0]) <= half) & (np.abs(q[:, 1]) <= half)

        covered |= footprint(tiles[0]["pose"], cells)

        def locate(new):
            """Pose of a new tile from the consensus of its registrations against registered tiles."""
            order = sorted(range(len(tiles)), key=lambda ti: float(np.hypot(*(tiles[ti]["read"] - new["read"]))))
            cand = []
            for ti in order[:4]:
                t = tiles[ti]
                for n, d in _shift_candidates(t["small"], new["small"], k=5):
                    if n < 0.045:
                        continue
                    s_nm = np.array([d[1], d[0]]) * pxs
                    cand.append((ti, n, t["pose"] - Ginv @ s_nm, d))
            if not cand:
                return None
            sup = []
            for c in cand:
                best_per_ref = {}
                for c2 in cand:
                    if float(np.hypot(*(c2[2] - c[2]))) < 40.0:
                        best_per_ref[c2[0]] = max(best_per_ref.get(c2[0], 0.0), c2[1])
                sup.append((sum(best_per_ref.values()), len(best_per_ref)))
            k = int(np.argmax([s_[0] for s_ in sup]))
            win = cand[k]
            rival = max([sup[j][0] for j, c in enumerate(cand) if float(np.hypot(*(c[2] - win[2]))) > 80.0] + [0.0])
            s_win, n_win = sup[k]
            if s_win < 0.2 or s_win < 1.5 * rival:
                return None
            poses_, wts_ = [], []
            for c in cand:
                if float(np.hypot(*(c[2] - win[2]))) >= 40.0:
                    continue
                t = tiles[c[0]]
                d2, _q2 = _register_once(t["prep2"], new["prep2"], c[3], 10)
                if d2 is None or float(np.hypot(*(d2 - c[3]))) > 4.0:
                    d2 = c[3]
                s_nm = np.array([d2[1], d2[0]]) * pxs
                poses_.append(t["pose"] - Ginv @ s_nm)
                wts_.append(c[1])
            pose = np.sum([p_ * w_ for p_, w_ in zip(poses_, wts_)], axis=0) / float(np.sum(wts_))
            return pose, n_win, float(s_win), float(rival)

        d_pl = 0.27 * FOV
        planned = [(d_pl, d_pl), (-d_pl, -d_pl), (d_pl, -d_pl), (-d_pl, d_pl)]
        MAX_MOVES = 8
        n_moves = 0
        reg_fail = 0
        failed_targets = []
        order_log = []
        landing = []
        used_planned = []
        while n_moves < MAX_MOVES:
            unc = ~covered
            if unc.sum() <= 0.015 * len(cells):
                break
            reg_idx = [ti for ti in range(len(tiles))]
            best = None
            cand_t = [np.array([x0 + a, y0 + b]) for a, b in planned
                      if not any(float(np.hypot(a - a2, b - b2)) < 1.0 for a2, b2 in used_planned)]
            for Tt in cand_t:
                if any(float(np.hypot(*(Tt - ft))) < 500.0 for ft in failed_targets):
                    continue
                gain = int(np.sum(footprint(Tt, cells[unc])))
                if gain < 0.012 * len(cells):
                    continue
                ds = [float(np.max(np.abs(Gn1 @ (Tt - tiles[ti]["pose"])))) for ti in reg_idx]
                j = int(np.argmin(ds))
                best = (gain, Tt, reg_idx[j], gain)
                used_planned.append((float(Tt[0] - x0), float(Tt[1] - y0)))
                break
            if best is None:
                cg = np.arange(-half_range_nm, half_range_nm + 1e-6, 250.0)
                for cy_ in cg:
                    for cx_ in cg:
                        Tt = np.array([x0 + cx_, y0 + cy_])
                        if any(float(np.hypot(*(Tt - ft))) < 500.0 for ft in failed_targets):
                            continue
                        ds = [float(np.max(np.abs(Gn1 @ (Tt - tiles[ti]["pose"])))) for ti in reg_idx]
                        j = int(np.argmin(ds))
                        if ds[j] > 0.55 * FOV:
                            continue
                        gain = int(np.sum(footprint(Tt, cells[unc])))
                        sc = gain - 0.05 * ds[j] / step_c
                        if best is None or sc > best[0]:
                            best = (sc, Tt, reg_idx[j], gain)
            if best is None or best[3] < 0.012 * len(cells):
                break
            _, Tt, ri, gain_cells = best
            ref = tiles[ri]
            cmd = ref["read"] + Gstage_inv @ (Gn1 @ (Tt - ref["pose"]))
            try:
                rx, ry = move(float(cmd[0]), float(cmd[1]))
                img, pxt = _grab(m, N1, texp1)
            except Exception as ex:
                log.append("tile move/grab failed: %r" % (ex,))
                failed_targets.append(Tt)
                n_moves += 1
                continue
            n_moves += 1
            new = _make_tile(img, pxt, (rx, ry), Gn1)
            loc = None
            try:
                loc = locate(new)
            except Exception as ex:
                log.append("locate failed: %r" % (ex,))
            dup = False
            if loc is not None and min(float(np.hypot(*(loc[0] - t["pose"]))) for t in tiles) < 250.0:
                loc = None
                dup = True
            if loc is None:
                reg_fail += 1
                failed_targets.append(Tt)
                order_log.append([round(float(Tt[0] - x0), 0), round(float(Tt[1] - y0), 0), "duplicate" if dup else None])
                continue
            new["pose"], new["nref"], new["q"] = loc[0], loc[1], loc[2]
            tiles.append(new)
            covered |= footprint(new["pose"], cells)
            landing.append(float(np.hypot(*(new["pose"] - Tt))))
            order_log.append([round(float(Tt[0] - x0), 0), round(float(Tt[1] - y0), 0),
                              [round(float(loc[0][0] - x0), 0), round(float(loc[0][1] - y0), 0), loc[1],
                               round(loc[2], 2), round(loc[3], 2)]])
        res["tile_moves"] = order_log
        res["landing_error_nm"] = [round(v, 0) for v in landing]
        res["covered_fraction"] = float(covered.mean())
        res["registration_failures"] = reg_fail
        res["tile_poses_nm"] = [[round(float(t["pose"][0]), 1), round(float(t["pose"][1]), 1)] for t in tiles]
        res["tile_support"] = [round(float(t["q"]), 3) for t in tiles]
        res["n_tiles"] = len(tiles)
    except Exception as ex:   # never stop on an exception: restore and report; detect on what was obtained
        res["error"] = repr(ex)
    # --- 8. detection and size / aspect selection --------------------------------------------------------------------
    try:
        found = []
        det_info = []
        n_all = 0
        for ti, t in enumerate(tiles):
            dets, info = _detect(t["img"], t["px"], lo)
            H = t["img"].shape[0]
            c0 = (H - 1) / 2.0
            Ginv_t = np.linalg.inv(t["Gn"])
            n_cut = 0
            for dd in dets:
                if dd["cut"]:
                    n_cut += 1
                    continue
                n_all += 1
                d_eq, asp, kind = _measure(dd, t["px"])
                if not (lo * 0.85 <= d_eq <= hi * 1.15):
                    continue
                if dd["area"] >= 30 and dd["solidity"] < 0.7:
                    continue
                if not (a_lo * 0.75 <= asp <= a_hi * 1.15):
                    continue
                q = np.array([(dd["col"] - c0) * t["px"], (dd["row"] - c0) * t["px"]])
                X = t["pose"] + Ginv_t @ q
                if abs(X[0] - x0) > half_range_nm + 60 or abs(X[1] - y0) > half_range_nm + 60:
                    continue
                cheb = [float(np.max(np.abs(tt["Gn"] @ (X - tt["pose"])))) for tt in tiles]
                if int(np.argmin(cheb)) != ti:
                    continue                                 # seen better (farther from the border) in another tile
                cen = math.hypot(dd["col"] - c0, dd["row"] - c0)
                found.append(dict(x=float(X[0]), y=float(X[1]), d=d_eq, asp=asp, cen=cen, z=dd["z"], kind=kind))
            det_info.append([round(info["noise"], 5), info["n_components"], n_cut])
        res["tile_detection_noise_components_cut"] = det_info
        res["n_tiles_used"] = len(tiles)
        found.sort(key=lambda ff: ff["cen"])
        sel = []
        for ff in found:
            dup = False
            for k in sel:
                if math.hypot(ff["x"] - k["x"], ff["y"] - k["y"]) < 0.5 * min(ff["d"], k["d"]) + 5.0:
                    dup = True
                    break
            if not dup:
                sel.append(ff)
        res["n_components_measured"] = n_all
        res["positions_nm"] = [[round(ff["x"], 1), round(ff["y"], 1)] for ff in sel]
        res["n_found"] = len(sel)
        res["selected_d_asp_z"] = [[round(ff["d"], 1), round(ff["asp"], 2), round(ff["z"], 1)] for ff in sel[:30]]
        cov = res.get("covered_fraction", 0.0)
        res["ok"] = bool(len(tiles) >= 1 and cov > 0.9 and res.get("frame_link_ok", False) and "error" not in res)
        if not res["ok"] and "error" not in res:
            res["error"] = "box coverage %.2f or frame link not reliable: the returned list may be incomplete or shifted" % cov
    except Exception as ex:
        res["error"] = repr(ex)
    # --- restore -----------------------------------------------------------------------------------------------------
    try:
        o.magnification.value = mag0
    except Exception:
        pass
    try:
        o.intensity = float(I0)
    except Exception:
        pass
    try:
        f.defocus = float(d0)
    except Exception:
        pass
    try:
        st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
    except Exception:
        pass
    res["n_images"] = _COUNT[0]
    res["seconds_in_skill"] = round(time.time() - t_start, 1)
    res["log"] = log[-12:]
    res["note"] = ("magnification, intensity, defocus and stage x/y restored; beam tilt/shift and apertures untouched; "
                   "positions in the frame stage readout + image position at the start view (tied by the measured link); "
                   "%.1f s per tile at %d px, underfocus phase contrast; unregistered tiles are dropped" % (texp1, N1))
    return res
