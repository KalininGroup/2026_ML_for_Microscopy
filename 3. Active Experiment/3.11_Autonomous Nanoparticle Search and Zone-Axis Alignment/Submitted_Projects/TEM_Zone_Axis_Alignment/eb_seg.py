"""Particle detector from Best_Segmentation_EB.ipynb (Ben's colleague), unchanged except that it returns pixel
positions and clearances (no stage coordinates). Layers: lacey web mask; enclosed faceted crystals (dark walls with a
lighter interior: MgO cubes on the web, prisms, rods); solid particles off the web (multi-scale DoG); faint rods."""
import math
import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter,
                           label, uniform_filter)


def segment_lacey_web(d: np.ndarray, px_nm: float) -> np.ndarray:
    """
    Isolate curved/branched lacey carbon webs while rejecting linear finite needles.
    A linear component (linearity_ratio < 0.048) is accepted ONLY if it crosses
    opposite image borders (top-to-bottom or left-to-right), never if it enters
    one corner and terminates inside the FOV.
    """
    h, w = d.shape
    sm = gaussian_filter(d, sigma=1.0)
    med = float(np.median(sm))
    mad = max(1.4826 * float(np.median(np.abs(sm - med))), 1e-6)

    strong = np.abs(sm - med) > 2.35 * mad
    close_r = max(4, int(round(9.5 / max(px_nm, 0.4))))
    yy, xx = np.ogrid[-close_r:close_r + 1, -close_r:close_r + 1]
    disk = (xx * xx + yy * yy) <= close_r * close_r

    closed = binary_closing(strong, structure=disk)
    closed = binary_fill_holes(closed)

    lbl, n = label(closed)
    web_mask = np.zeros_like(closed, dtype=bool)
    min_span_px = max(85.0, 165.0 / max(px_nm, 0.2))

    for k in range(1, n + 1):
        comp = lbl == k
        if int(comp.sum()) < 220:
            continue
        ii, jj = np.nonzero(comp)
        span = math.hypot(float(ii.max() - ii.min()), float(jj.max() - jj.min()))
        if span < min_span_px:
            continue

        pts = np.column_stack((ii - ii.mean(), jj - jj.mean()))
        svals = np.linalg.svd(pts, compute_uv=False)
        linearity_ratio = float(svals[1] / max(svals[0], 1e-6))

        touches_top = ii.min() <= 3
        touches_bot = ii.max() >= h - 4
        touches_left = jj.min() <= 3
        touches_right = jj.max() >= w - 4
        crosses_opposite = (touches_top and touches_bot) or (touches_left and touches_right)

        is_curved_or_branched = linearity_ratio >= 0.048
        if is_curved_or_branched or crosses_opposite:
            web_mask |= comp

    if np.any(web_mask):
        pad_iter = max(2, int(round(3.5 / max(px_nm, 0.5))))
        web_mask = binary_dilation(web_mask, iterations=pad_iter)
    return web_mask


def detect_enclosed_crystals(
    d: np.ndarray, resid: np.ndarray, mad_raw: float, web_mask: np.ndarray, px_nm: float
):
    """
    Detect faceted/hollow crystals (MgO cubes on lacey carbon, hollow Ag nanoprisms,
    hollow MgO squares, rectangular ZnO rods, and linear hollow needles) without
    over-closing narrow rectangular rod interiors.
    """
    h, w = d.shape
    med_all = float(np.median(d))
    mad_all = max(1.4826 * float(np.median(np.abs(d - med_all))), 1e-6)

    dark_walls = (resid < -2.0 * mad_raw) | (d < (med_all - 2.1 * mad_all))
    walls_closed = binary_closing(dark_walls, structure=np.ones((3, 3)))
    filled = binary_fill_holes(walls_closed)
    interiors = filled & (~walls_closed)

    lbl, n = label(interiors)
    raw_crystals = []
    min_int_px = max(8, int(round(18.0 / max(px_nm ** 2, 0.04))))
    max_int_px = int((150.0 / max(px_nm, 0.3)) ** 2)

    for k in range(1, n + 1):
        comp = lbl == k
        area = int(comp.sum())
        if area < min_int_px or area > max_int_px:
            continue
        ii, jj = np.nonzero(comp)
        if ii.min() <= 2 or ii.max() >= h - 3 or jj.min() <= 2 or jj.max() >= w - 3:
            continue

        h_box = float(ii.max() - ii.min() + 1)
        w_box = float(jj.max() - jj.min() + 1)
        aspect = max(h_box, w_box) / max(min(h_box, w_box), 1.0)
        fill = area / max(h_box * w_box, 1.0)
        if aspect > 25.0 or (aspect <= 2.5 and fill < 0.38):
            continue

        on_web_frac = float((comp & web_mask).sum()) / max(float(area), 1.0)
        if on_web_frac > 0.35 and (aspect > 1.75 or min(h_box, w_box) < 4.0):
            continue

        r0_b, r1_b = max(0, int(ii.min()) - 4), min(h, int(ii.max()) + 5)
        c0_b, c1_b = max(0, int(jj.min()) - 4), min(w, int(jj.max()) + 5)
        sub_comp = comp[r0_b:r1_b, c0_b:c1_b]
        wall_ring = binary_dilation(sub_comp, iterations=2) & (~sub_comp)
        if not np.any(wall_ring):
            continue

        sub_d = d[r0_b:r1_b, c0_b:c1_b]
        int_val = float(np.median(sub_d[sub_comp]))
        wall_val = float(np.median(sub_d[wall_ring]))
        wall_step_snr = (int_val - wall_val) / mad_all
        wall_dark_snr = (med_all - wall_val) / mad_all

        if int_val < med_all - 1.5 * mad_all:
            continue
        if wall_step_snr < 1.85 or wall_dark_snr < 1.75:
            continue

        full_mask = binary_dilation(comp, iterations=max(2, int(round(3.2 / max(px_nm, 0.4)))))
        eq_diam_nm = 2.0 * math.sqrt(float(full_mask.sum()) / math.pi) * px_nm
        if eq_diam_nm < 7.5 or eq_diam_nm > 140.0:
            continue

        raw_crystals.append({
            "r_px": float(ii.mean()),
            "c_px": float(jj.mean()),
            "equiv_diam_nm": eq_diam_nm,
            "snr": 4.5 + wall_step_snr,
            "mask": full_mask,
            "is_needle": aspect > 4.0,
        })

    raw_crystals.sort(key=lambda c: (c["equiv_diam_nm"], c["snr"]), reverse=True)
    crystals = []
    for c in raw_crystals:
        rad_px = 0.5 * c["equiv_diam_nm"] / max(px_nm, 0.1)
        is_dup = any(
            math.hypot(c["r_px"] - k["r_px"], c["c_px"] - k["c_px"])
            < 0.85 * (rad_px + 0.5 * k["equiv_diam_nm"] / max(px_nm, 0.1))
            for k in crystals
        )
        if not is_dup:
            crystals.append(c)
    return crystals


def detect_faint_straight_rods(d: np.ndarray, web_mask: np.ndarray, px_nm: float):
    """
    Detect faint straight nanorods/nanotubes via Hessian dark-ridge filtering + Radon integration.
    """
    h, w = d.shape
    bg = d[~web_mask] if int((~web_mask).sum()) > 500 else d.ravel()
    med = float(np.median(bg))
    mad = max(1.4826 * float(np.median(np.abs(bg - med))), 1e-6)

    sigma_rod = max(1.1, 2.2 / max(px_nm, 0.2))
    sm = gaussian_filter(d, sigma=sigma_rod)
    gy, gx = np.gradient(sm)
    gyy, gyx = np.gradient(gy)
    _, gxx = np.gradient(gx)

    trace = -(gxx + gyy)
    det = gxx * gyy - gyx ** 2
    disc = np.sqrt(np.maximum(0.25 * (trace ** 2) - det, 0.0))
    ridge = np.maximum(0.5 * trace + disc, 0.0)
    ridge[web_mask] = 0.0
    ridge[:4, :] = ridge[-4:, :] = ridge[:, :4] = ridge[:, -4:] = 0.0

    yy, xx = np.indices((h, w))
    cy, cx = h / 2.0, w / 2.0
    dy, dx = yy - cy, xx - cx
    r_max = int(np.hypot(h, w) / 2) + 1
    r_bins = np.arange(-r_max, r_max + 1)

    best_peaks = []
    for theta_deg in np.linspace(0.0, 180.0, 180, endpoint=False):
        th = np.deg2rad(theta_deg)
        rho = dx * np.cos(th) + dy * np.sin(th)
        idx = np.rint(rho - r_bins[0]).astype(int)
        valid = (idx >= 0) & (idx < len(r_bins))
        prof = np.bincount(idx[valid], weights=ridge[valid], minlength=len(r_bins))
        counts = np.maximum(np.bincount(idx[valid] & (~web_mask[valid]), minlength=len(r_bins)), 1)
        prof_norm = gaussian_filter(prof / np.sqrt(counts), sigma=1.0)
        p_idx = int(np.argmax(prof_norm))
        best_peaks.append((float(prof_norm[p_idx]), th, float(r_bins[p_idx])))

    best_peaks.sort(key=lambda t: t[0], reverse=True)
    rods = []
    used_lines = []
    half_w = max(2.0, 4.0 / max(px_nm, 0.3))
    min_len_px = max(16.0, 50.0 / max(px_nm, 0.3))

    darkness = np.maximum(med - gaussian_filter(d, sigma=max(0.9, 1.4 / max(px_nm, 0.3))), 0.0)
    darkness[web_mask] = np.nan

    for _, th, rho0 in best_peaks[:6]:
        if any(abs(math.remainder(th - ut, math.pi)) < 0.18 and abs(rho0 - ur) < 12.0 for ut, ur in used_lines):
            continue
        dist_perp = np.abs(dx * np.cos(th) + dy * np.sin(th) - rho0)
        corridor = (dist_perp <= half_w) & (~web_mask)
        if int(corridor.sum()) < min_len_px:
            continue

        along = -dx * np.sin(th) + dy * np.cos(th)
        s_grid = np.linspace(float(along[corridor].min()), float(along[corridor].max()), 180)
        prof_along = np.array([
            np.nanmedian(darkness[corridor & (np.abs(along - s) <= 2.0)])
            for s in s_grid
        ])
        valid_s = ~np.isnan(prof_along)
        if int(valid_s.sum()) < 10:
            continue
        prof_interp = np.interp(s_grid, s_grid[valid_s], prof_along[valid_s])
        active = prof_interp > 0.55 * mad
        if int(active.sum()) < 12:
            continue

        lbl_s, n_s = label(active)
        best_seg = None
        best_seg_len = 0.0
        for sk in range(1, n_s + 1):
            s_sub = s_grid[lbl_s == sk]
            seg_len = float(s_sub.max() - s_sub.min())
            if seg_len > best_seg_len:
                best_seg_len = seg_len
                best_seg = (float(s_sub.min()), float(s_sub.max()))

        if best_seg is not None and best_seg_len >= min_len_px:
            s_mid = 0.5 * (best_seg[0] + best_seg[1])
            rm = cy + rho0 * np.sin(th) + s_mid * np.cos(th)
            cm = cx + rho0 * np.cos(th) - s_mid * np.sin(th)
            rod_mask = (dist_perp <= half_w) & (along >= best_seg[0]) & (along <= best_seg[1])
            line_snr = (float(np.nanmean(prof_interp[active])) / mad) * math.sqrt(best_seg_len / 4.0)
            if line_snr >= 4.0:
                used_lines.append((th, rho0))
                rods.append((rm, cm, best_seg_len, line_snr, rod_mask))

    return rods


def find_particles_specimen(d, px_nm, snr_thresh: float = 5.0):
    """
    Unified detector across all za.SAMPLES types.
    """
    d = np.asarray(d, dtype=np.float64)
    h, w = d.shape

    web_mask = segment_lacey_web(d, px_nm)
    bg_region = ~web_mask if int((~web_mask).sum()) > 500 else np.ones_like(web_mask, dtype=bool)

    win_bg = max(17, int(round(50.0 / max(px_nm, 0.3))) | 1)
    d_fill = d.copy()
    d_fill[web_mask] = float(np.median(d[bg_region]))
    local_bg = uniform_filter(d_fill, size=win_bg)
    resid = d - local_bg
    mad_raw = max(1.4826 * float(np.median(np.abs(resid[bg_region]))), 1e-6)

    raw_items = []
    occupied_mask = web_mask.copy()
    crystal_mask_all = np.zeros_like(web_mask, dtype=bool)

    # Layer 1: Enclosed faceted/hollow crystals (both on lacey web & off web)
    for cr in detect_enclosed_crystals(d, resid, mad_raw, web_mask, px_nm):
        on_w = bool(np.any(cr["mask"] & web_mask))
        crystal_mask_all |= binary_dilation(cr["mask"], iterations=3)
        occupied_mask |= cr["mask"]
        kind_str = "rod" if cr["is_needle"] else ("cube_on_web" if on_w else "particle")
        raw_items.append({
            "r_px": cr["r_px"],
            "c_px": cr["c_px"],
            "area_px": int(cr["mask"].sum()),
            "equiv_diam_nm": cr["equiv_diam_nm"],
            "snr": cr["snr"],
            "kind": kind_str,
            "mask": cr["mask"],
            "on_web": on_w,
        })

    # Layer 2: Solid nanoparticles off the lacey web
    resid_off = resid.copy()
    resid_off[web_mask | crystal_mask_all] = 0.0
    sigma_core = max(0.9, 1.8 / max(px_nm, 0.2))
    resid_sm = gaussian_filter(resid_off, sigma=sigma_core)
    resid_sm[web_mask | crystal_mask_all] = 0.0
    mad_sm = max(1.4826 * float(np.median(np.abs(resid_sm[bg_region]))), 1e-6)

    dog_stack = []
    for s1_nm, s2_nm in ((1.8, 4.2), (3.4, 8.0), (5.5, 12.5)):
        s1 = max(0.8, s1_nm / max(px_nm, 0.2))
        s2 = max(s1 + 1.0, s2_nm / max(px_nm, 0.2))
        dog_signed = gaussian_filter(resid_off, s2) - gaussian_filter(resid_off, s1)
        band_mad = max(1.4826 * float(np.median(np.abs(dog_signed[bg_region]))), 1e-6)
        dog_stack.append(np.maximum(dog_signed, 0.0) / band_mad)

    response = np.max(np.stack(dog_stack, axis=0), axis=0)
    response[web_mask | crystal_mask_all] = 0.0
    margin = 4
    response[:margin, :] = response[-margin:, :] = response[:, :margin] = response[:, -margin:] = 0.0

    solid_cores = (resid_sm < -4.5 * mad_sm) & (~web_mask) & (~crystal_mask_all)
    cand_mask = ((response > snr_thresh) & (resid_sm < -2.8 * mad_sm)) | solid_cores
    cand_mask = binary_fill_holes(cand_mask)
    cand_mask[web_mask | crystal_mask_all] = False

    lbl, n_comp = label(cand_mask)
    min_area_px = max(7, int(round(22.0 / max(px_nm ** 2, 0.04))))
    max_area_px = int((180.0 / max(px_nm, 0.3)) ** 2)

    for k in range(1, n_comp + 1):
        comp = lbl == k
        area = int(comp.sum())
        if area < min_area_px or area > max_area_px:
            continue
        ii, jj = np.nonzero(comp)
        if ii.min() <= margin or ii.max() >= h - margin or jj.min() <= margin or jj.max() >= w - margin:
            continue

        core_snr = float(-np.min(resid_sm[ii, jj])) / mad_sm
        if core_snr < 4.5:
            continue

        r0_b, r1_b = max(0, int(ii.min()) - 3), min(h, int(ii.max()) + 4)
        c0_b, c1_b = max(0, int(jj.min()) - 3), min(w, int(jj.max()) + 4)
        sub_comp = comp[r0_b:r1_b, c0_b:c1_b]
        ring = binary_dilation(sub_comp, iterations=2) & (~sub_comp) & (~web_mask[r0_b:r1_b, c0_b:c1_b])
        rim_snr = float(np.max(resid_sm[r0_b:r1_b, c0_b:c1_b][ring])) / mad_sm if np.any(ring) else 0.0

        h_box = float(ii.max() - ii.min() + 1)
        w_box = float(jj.max() - jj.min() + 1)
        fill = area / max(h_box * w_box, 1.0)
        if core_snr < 5.3 and (rim_snr < 2.3 or fill < 0.35):
            continue

        peak_dog_snr = float(response[ii, jj].max())
        w_pix = np.maximum(-resid_sm[ii, jj], 0.0) + 0.25 * np.maximum(response[ii, jj], 0.0)
        if float(w_pix.sum()) <= 1e-9:
            w_pix = np.ones_like(ii, dtype=float)
        rc = float(np.sum(ii * w_pix) / w_pix.sum())
        cc = float(np.sum(jj * w_pix) / w_pix.sum())
        eq_diam_nm = 2.0 * math.sqrt(area / math.pi) * px_nm
        occupied_mask |= comp
        raw_items.append({
            "r_px": rc,
            "c_px": cc,
            "area_px": area,
            "equiv_diam_nm": eq_diam_nm,
            "snr": max(core_snr, peak_dog_snr),
            "kind": "particle",
            "mask": comp,
            "on_web": False,
        })

    # Layer 3: Faint straight nanorods/nanotubes
    for rm, cm, seg_len_px, rod_snr, rod_mask in detect_faint_straight_rods(d, web_mask, px_nm):
        overlap = float((rod_mask & occupied_mask).sum()) / max(float(rod_mask.sum()), 1.0)
        if overlap < 0.45:
            occupied_mask |= rod_mask
            raw_items.append({
                "r_px": rm,
                "c_px": cm,
                "area_px": int(rod_mask.sum()),
                "equiv_diam_nm": seg_len_px * px_nm,
                "snr": rod_snr,
                "kind": "rod",
                "mask": rod_mask,
                "on_web": False,
            })

    particles_only_mask = np.zeros_like(web_mask, dtype=bool)
    for item in raw_items:
        particles_only_mask |= item["mask"]

    out = []
    for item in raw_items:
        base_others = particles_only_mask if item["on_web"] else occupied_mask
        others_mask = base_others & (~item["mask"])
        if np.any(others_mask):
            dist_map = distance_transform_edt(~others_mask)
            ri = int(np.clip(round(item["r_px"]), 0, h - 1)); ci = int(np.clip(round(item["c_px"]), 0, w - 1))
            clearance_nm = float(dist_map[ri, ci]) * px_nm
        else:
            clearance_nm = 0.5 * min(h, w) * px_nm
        item = dict(item); item["clearance_nm"] = clearance_nm
        item["score"] = item["snr"] * math.log1p(max(clearance_nm, 1.0))
        out.append(item)
    out.sort(key=lambda c: c["score"], reverse=True)
    return out, web_mask
