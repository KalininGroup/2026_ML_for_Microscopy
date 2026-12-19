"""Balls cut by the border of the task field, from a survey frame of the same centre at a lower magnification.

A ball cut by the border shows only part of its rim in the task frame, too little to fix its radius and centre (on
practice seeds one such ball can carry half of the squared height error). In the survey frame (zoom x the field)
it is whole: its circle is fitted there, mapped into the task frame and rendered as a sphere resting on the
substrate. Everything else of the height map is kept."""
import cv2
import numpy as np
from scipy import ndimage as ndi

import circles

PAR = dict(sg=2.0, frac=0.35, rmin_task_px=20.0, min_area_px=100, edge_sg=1.0, n_cal=15)


def register(ref, wide, zoom):
    """Position (y, x) of the task field's top-left corner in the survey frame, in survey pixels."""
    H, W = ref.shape
    h, w = int(round(H / zoom)), int(round(W / zoom))
    small = cv2.resize(ref.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    Hw, Ww = wide.shape
    y0, x0 = (Hw - h) / 2.0, (Ww - w) / 2.0
    pad = 24
    ya, xa = int(round(y0)) - pad, int(round(x0)) - pad
    crop = wide[ya:ya + h + 2 * pad, xa:xa + w + 2 * pad].astype(np.float32)
    tmpl = cv2.GaussianBlur(small, (0, 0), 0.8)
    crop = cv2.GaussianBlur(crop, (0, 0), 0.8)
    res = cv2.matchTemplate(crop, tmpl, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(res)
    x, y = loc
    dx = dy = 0.0
    if 0 < x < res.shape[1] - 1:
        a, b, c = res[y, x - 1], res[y, x], res[y, x + 1]
        dx = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    if 0 < y < res.shape[0] - 1:
        a, b, c = res[y - 1, x], res[y, x], res[y + 1, x]
        dy = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    # cv2.resize INTER_AREA: task pixel centre i maps to (i + 0.5) / zoom - 0.5 in the small image
    return ya + y + dy, xa + x + dx, float(best)


def threshold(f, frac):
    hist, edges = np.histogram(f, 256)
    cl = edges[np.argmax(hist)]
    tl = np.percentile(f[f > cl], 90)
    return cl + frac * (tl - cl)


def fix_border(height, absd4, ref, wide, zoom, pixel_nm, P=None, shift=(0.0, 0.0)):
    """shift: (dy, dx) task pixels by which the model moved its map after the frames were taken (the stigmator
    shift of S2-b, reconstruction/s2_ball/pipeline.height_map); the survey circles move with it."""
    P = dict(PAR, **(P or {}))
    out = dict(n=0)
    try:
        from reconstruction.s2_ball import ball_model as G
        from reconstruction.s2_ball.pipeline import CFG
        H, W = height.shape
        oy, ox, q = register(ref, wide, zoom)
        out.update(offset=(float(oy), float(ox)), match=q)
        if q < 0.3:
            return height, out
        f = ndi.gaussian_filter(wide.astype(np.float32), P["sg"])
        thr = threshold(f, P["frac"])
        m = ndi.binary_fill_holes(ndi.binary_opening(f > thr, iterations=1))
        lab, n = ndi.label(m)
        idx = np.arange(1, n + 1)
        area = ndi.sum(m, lab, idx)
        # the large balls only: those that reach outside the task field (to be fixed) and the largest inside it
        # (to calibrate the radius offset); fitting every ball of the survey costs seconds of instrument time
        h_s, w_s = H / zoom, W / zoom
        inside = np.zeros(n, bool)
        meets = np.zeros(n, bool)
        for k, sl in enumerate(ndi.find_objects(lab)):
            inside[k] = (sl[0].start > oy + 1 and sl[0].stop < oy + h_s - 1 and sl[1].start > ox + 1 and sl[1].stop < ox + w_s - 1)
            meets[k] = (sl[0].stop > oy - 1 and sl[0].start < oy + h_s + 1 and sl[1].stop > ox - 1 and sl[1].start < ox + w_s + 1)
        big = area >= P["min_area_px"]
        keep = big & meets & ~inside
        cal = np.flatnonzero(big & inside)
        keep[cal[np.argsort(-area[cal])][:P["n_cal"]]] = True
        m = np.isin(lab, idx[keep])
        C = circles.detect2(ndi.gaussian_filter(m.astype(np.float32), P["edge_sg"]), 0.5)
        if not len(C):
            return height, out
        # survey px -> task px: task (i + 0.5) / zoom - 0.5 = survey - offset
        cy = (C[:, 0] - oy + 0.5) * zoom - 0.5 + float(shift[0])
        cx = (C[:, 1] - ox + 0.5) * zoom - 0.5 + float(shift[1])
        r = C[:, 2] * zoom
        cut = ((cy - r < 0) | (cx - r < 0) | (cy + r > H - 1) | (cx + r > W - 1))
        meets = (cy + r > 0) & (cx + r > 0) & (cy - r < H - 1) & (cx - r < W - 1)
        sel = cut & meets & (r >= P["rmin_task_px"])
        if not sel.any():
            return height, out
        tot, _, _ = G.signals(absd4, 1.0)
        est = dict(G.P0, **CFG["ball"]["est"])
        mask = G.ball_mask(tot, est)
        sub = float(np.median(height[~ndi.binary_dilation(mask, iterations=3)]))
        # radius offset of the survey circles, from the balls whole in the task frame: there the model's height
        # at the centre is 2 r (it fits those well); the offset takes up the threshold halo and any scale error
        px_um = pixel_nm * 1e-3
        inner = ~cut & (r >= P["rmin_task_px"]) & (cy > 0) & (cx > 0) & (cy < H - 1) & (cx < W - 1)
        bias = []
        for y, x, rr in zip(cy[inner], cx[inner], r[inner]):
            yi, xi = int(round(y)), int(round(x))
            hc = float(np.median(height[max(yi - 2, 0):yi + 3, max(xi - 2, 0):xi + 3])) - sub
            if hc > 0.5 * rr * px_um:
                bias.append(rr - hc / (2 * px_um))
        b = float(np.median(bias)) if len(bias) >= 3 else 0.0
        out.update(bias_px=b, n_cal=len(bias), bias_spread=float(np.std(bias)) if bias else None)
        Ct = np.c_[cy[sel], cx[sel], np.maximum(r[sel] - b, 1.0)]
        R = circles.render(Ct, (H, W), px_um)
        m = (R > 0) & mask
        new = height.copy()
        new[m] = np.maximum(height[m], sub + R[m])
        out.update(n=int(sel.sum()), circles=Ct, px=int(m.sum()))
        return new, out
    except Exception as e:                      # noqa: BLE001 - the survey is a refinement; keep the model
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return height, out
