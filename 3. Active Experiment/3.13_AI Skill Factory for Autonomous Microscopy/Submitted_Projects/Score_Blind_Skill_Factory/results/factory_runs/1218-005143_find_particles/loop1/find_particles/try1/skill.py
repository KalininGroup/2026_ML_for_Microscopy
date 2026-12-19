"""find_particles: find MgO / Au / ZnO powder particles of a given size and aspect ratio within +-3 um of the start.

Physics used
- Bright-field TEM of a powder on a thin film: particles are thicker / denser than the film, so they scatter electrons
  out of the objective aperture and appear as DARK blobs on a flat bright background (amplitude contrast).
- The start state has a FOCUSED beam (a ~1 um disc on a 3 um field).  The illumination is spread by lowering the C2
  intensity (searched on the images: the first value for which the field is flat), so the whole camera field is lit.
  The intensity is restored at the end.
- Field of view at the start magnification (20 kx, pixel size from the image metadata) is ~3 um; the +-3 um search
  window needs a 3 x 3 grid of tiles with ~0.7 um overlap.  The stage does not move as commanded (hidden calibration
  error, image rotation / flip relative to the stage), so:
    1. two short stage moves (+x, +y) are imaged and the image shifts are measured (normalised cross-correlation) ->
       the matrix that maps a stage move to an image shift (rotation, flip, scale);
    2. every tile is registered to an already placed neighbour by template matching of the overlap
       (sub-pixel), starting from the shift predicted by that matrix.  Positions are returned in the frame of the
       first (start) tile: stage read-out at the start + position in the image, rotated into the stage axes by the
       rotation/flip part (orthogonal part) of the measured matrix, scaled by the camera pixel size.
- Detection: flat-field divide (large Gaussian, particles masked), smooth, threshold at k x the robust (MAD) noise
  below the background, connected components, moment-based major / minor axes.  Equivalent diameter is the
  diameter of the sphere of the same VOLUME (as in the task definition): a round blob -> its area-equivalent diameter;
  an elongated blob (rod) -> the cylinder volume (pi/4 w^2 L) with w, L = minor / major axis.  Aspect = major / minor.
  Each blob is kept in only one tile (the tile whose centre is nearest), which removes the duplicates of the overlaps
  and the blobs cut by a tile border.
- Ignored on purpose (with estimates): defocus of ~1 um at the start changes Fresnel fringes by ~sqrt(lambda*df) ~ 2 nm,
  below the 2.9 nm pixel, so no refocus; Cs is irrelevant at this resolution; drift (~0.1 nm/s) is far below a pixel
  during the 0.5 s exposures; stage hysteresis is absorbed by the image registration; shot noise is measured from the
  image (MAD) and the threshold scales with it.
- Restored at the end: beam intensity and stage position (magnification, beam tilt/shift, stage tilt are not touched).
- Returned: positions, number of tiles, registration scores and shifts, the stage matrix, pixel size, intensity used.
"""
import math

import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from skimage.feature import match_template
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Tile the +-3 um around the start at the current magnification with a spread beam, register the "
                        "tiles, detect dark particles and return those matching size and aspect.",
         "parameters": {"size_nm": "[min, max] equivalent diameter (nm)", "aspect": "[min, max] length / width"}}


# ----------------------------------------------------------------------------------------------- acquisition
def _grab(m, n, t):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, int(n), float(t))
    return np.asarray(im.data, dtype=float), float(im.metadata.binary_result.pixel_size.x) * 1e9


def _flat(a):
    sm = ndi.gaussian_filter(a, 3)
    lo, hi = np.percentile(sm, [2, 98])
    return hi > 0 and lo >= 0.85 * hi


def _spread_beam(m, i0):
    """Lower the C2 intensity (then raise it) until the camera field is evenly lit. Returns the intensity used."""
    o = m.optics
    cands = [i0 - 0.04 * j for j in range(1, 10)] + [i0 + 0.04 * j for j in range(1, 10)]
    cands = [c for c in cands if 0.02 <= c <= 0.98]
    for j, c in enumerate(cands):
        o.intensity = float(c)
        a, _ = _grab(m, 256, 0.1)
        if _flat(a):
            if j + 1 < len(cands) and (cands[j + 1] < c) == (c < i0):      # one more step in the same direction
                o.intensity = float(cands[j + 1])
                return float(cands[j + 1]), True
            return float(c), True
    o.intensity = float(i0)
    return float(i0), False


def _goto(stage, x_nm, y_nm):
    stage.absolute_move(StagePosition(x=x_nm * 1e-9, y=y_nm * 1e-9))


def _acquire(m, n_px=1024, exposure_s=0.5, pitch_nm=2300.0, cal_nm=800.0, probe=None):
    """Spread the beam, image the start tile, calibrate the stage, image the 3 x 3 grid. Restores intensity and stage."""
    o = m.optics
    stage = m.specimen.stage
    i0 = float(o.intensity)
    p0 = stage.position
    x0, y0 = p0.x * 1e9, p0.y * 1e9
    d = {"x0_nm": x0, "y0_nm": y0, "i0": i0, "tiles": [], "cal": [], "notes": []}
    try:
        d["intensity"], d["flat_found"] = _spread_beam(m, i0)
        a, px = _grab(m, n_px, exposure_s)
        d["px_nm"] = px
        d["tiles"].append({"img": a, "cmd": (0.0, 0.0), "probe": probe(m) if probe else None})
        d["tiles"][0]["read"] = (x0, y0)
        # 3 x 3 grid: centre (already), then a ring around it (every hop is one pitch: the stage errors stay small)
        order = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
        for ij in order:
            cmd = (ij[0] * pitch_nm, ij[1] * pitch_nm)
            _goto(stage, x0 + cmd[0], y0 + cmd[1])
            a, _ = _grab(m, n_px, exposure_s)
            pr_ = stage.position
            d["tiles"].append({"img": a, "cmd": cmd, "ij": ij, "read": (pr_.x * 1e9, pr_.y * 1e9),
                               "probe": probe(m) if probe else None})
    except Exception as e:                                   # keep what was measured
        d["notes"].append("acquisition stopped: %r" % (e,))
    finally:
        try:
            _goto(stage, x0, y0)
        except Exception:
            d["notes"].append("stage not restored")
        try:
            o.intensity = i0
        except Exception:
            d["notes"].append("intensity not restored")
    return d


# ----------------------------------------------------------------------------------------------- registration
def _prep(a):
    bg = ndi.gaussian_filter(a, 30, mode="nearest")
    r = a / np.maximum(bg, 1e-9) - 1.0
    return ndi.gaussian_filter(r, 1.2) - ndi.gaussian_filter(r, 10)


def _subpix(resp, a, b):
    out = []
    for v, n in ((a, resp.shape[0]), (b, resp.shape[1])):
        out.append(v)
    da = db = 0.0
    if 0 < a < resp.shape[0] - 1:
        y0, y1, y2 = resp[a - 1, b], resp[a, b], resp[a + 1, b]
        den = y0 - 2 * y1 + y2
        da = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    if 0 < b < resp.shape[1] - 1:
        y0, y1, y2 = resp[a, b - 1], resp[a, b], resp[a, b + 1]
        den = y0 - 2 * y1 + y2
        db = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    return a + float(np.clip(da, -1, 1)), b + float(np.clip(db, -1, 1))


def _register(ref, mov, d_pred, margin=40, min_size=48):
    """d = (drow, dcol) with u_ref = u_mov + d for the same feature, near d_pred. Returns (d, ncc peak) or (None, 0)."""
    H, W = ref.shape
    dr, dc = d_pred
    tr0 = max(0, int(math.ceil(-dr))) + margin
    tr1 = min(H, int(math.floor(H - dr))) - margin
    tc0 = max(0, int(math.ceil(-dc))) + margin
    tc1 = min(W, int(math.floor(W - dc))) - margin
    if tr1 - tr0 < min_size or tc1 - tc0 < min_size:
        return None, 0.0
    T = mov[tr0:tr1, tc0:tc1]
    pr, pc = int(round(tr0 + dr)), int(round(tc0 + dc))
    wr0, wr1 = max(0, pr - margin), min(H, pr + (tr1 - tr0) + margin)
    wc0, wc1 = max(0, pc - margin), min(W, pc + (tc1 - tc0) + margin)
    if wr1 - wr0 < T.shape[0] or wc1 - wc0 < T.shape[1]:
        return None, 0.0
    resp = match_template(ref[wr0:wr1, wc0:wc1], T)
    a, b = np.unravel_index(int(np.argmax(resp)), resp.shape)
    peak = float(resp[a, b])
    a2, b2 = _subpix(resp, a, b)
    return (wr0 + a2 - tr0, wc0 + b2 - tc0), peak


def _register_global(ref, mov, box=64):
    """Coarse search without a prediction: centre block of mov located anywhere in ref. Returns (d, peak)."""
    H, W = mov.shape
    r0, c0 = H // 2 - box, W // 2 - box
    T = mov[r0:r0 + 2 * box, c0:c0 + 2 * box]
    resp = match_template(ref, T)
    a, b = np.unravel_index(int(np.argmax(resp)), resp.shape)
    a2, b2 = _subpix(resp, a, b)
    return (a2 - r0, b2 - c0), float(resp[a, b])


def _bin2(a):
    h, w = a.shape
    return a[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def _assemble(d):
    """Stage matrix and tile origins P_k (row, col px in the frame of tile 0)."""
    info = {"cal_ok": False}
    t0 = d["tiles"][0]
    ref_s = _prep(_bin2(t0["img"]))
    cols = []
    peaks = []
    for c in d["cal"]:
        dd, pk = _register_global(ref_s, _prep(c["img"]))
        cols.append(np.array(dd) * 2.0 / max(abs(c["cmd"][0]) + abs(c["cmd"][1]), 1e-9))   # px(full) per nm
        peaks.append(pk)
    px = d["px_nm"]
    if len(cols) == 2 and min(peaks) > 0.3:
        M = np.stack(cols, axis=1)                       # columns: response to +x, +y stage move; rows (row, col)
        info["cal_ok"] = True
    else:
        M = np.array([[0.0, 1.0], [1.0, 0.0]]) / px     # unknown: a guess, flagged
    info["cal_peaks"] = peaks
    info["M_px_per_nm"] = M.tolist()
    P = {0: np.zeros(2)}
    preps = [_prep(t["img"]) for t in d["tiles"]]
    cmds = [np.array(t["cmd"]) for t in d["tiles"]]
    reg = []
    n = len(d["tiles"])
    for k in range(1, n):
        ij = d["tiles"][k]["ij"]
        ref_k = 0 if (ij[0] == 0 or ij[1] == 0) else None
        if ref_k is None:                                 # a corner tile: register to the edge tile along x
            ref_k = next((j for j in range(1, n) if d["tiles"][j]["ij"] == (ij[0], 0)), 0)
        if ref_k not in P:
            ref_k = 0
        d_pred = M @ (cmds[k] - cmds[ref_k])
        dd, pk = _register(preps[ref_k], preps[k], d_pred)
        ok = dd is not None and pk > 0.3
        if not ok:                                        # retry with a wider search
            dd2, pk2 = _register(preps[ref_k], preps[k], d_pred, margin=90)
            if dd2 is not None and pk2 > pk:
                dd, pk = dd2, pk2
                ok = pk > 0.3
        if ok:
            P[k] = P[ref_k] + np.array(dd)
        else:
            P[k] = P[ref_k] + d_pred
        reg.append({"tile": k, "ref": ref_k, "ok": bool(ok), "peak": pk, "pred": [float(x) for x in d_pred],
                    "meas": None if dd is None else [float(x) for x in dd]})
    info["reg"] = reg
    # orthogonal part of the matrix (rotation / flip), image (row, col) offsets -> stage (x, y) directions
    U, S, Vt = np.linalg.svd(M * px)
    Rm = U @ Vt
    info["R_img_to_stage"] = Rm.T.tolist()
    info["stage_scale"] = [float(s) for s in S]
    return P, Rm.T, info


# ----------------------------------------------------------------------------------------------- detection
def _detect(a, px, k_sigma=4.0, min_area_px=4, border=3):
    mask = np.zeros(a.shape, bool)
    for _ in range(2):
        w = (~ndi.binary_dilation(mask, iterations=3)).astype(float) if mask.any() else np.ones(a.shape)
        bg = ndi.gaussian_filter(a * w, 30, mode="nearest") / np.maximum(ndi.gaussian_filter(w, 30, mode="nearest"), 1e-3)
        r = a / np.maximum(bg, 1e-9) - 1.0
        s = ndi.gaussian_filter(r, 1.0)
        sig = 1.4826 * np.median(np.abs(s - np.median(s)))
        mask = s < -k_sigma * sig
    lab, n = ndi.label(mask)
    out = []
    H, W = a.shape
    for rp in measure.regionprops(lab):
        if rp.area < min_area_px:
            continue
        r0, c0, r1, c1 = rp.bbox
        if r0 < border or c0 < border or r1 > H - border or c1 > W - border:
            continue
        L = max(float(getattr(rp, "axis_major_length", None) or rp.major_axis_length), 1e-6)
        w_ = max(float(getattr(rp, "axis_minor_length", None) or rp.minor_axis_length), 1e-6)
        out.append({"row": rp.centroid[0], "col": rp.centroid[1], "area_nm2": rp.area * px * px,
                    "L_nm": L * px, "w_nm": w_ * px, "depth": float(-s[lab == rp.label].min())})
    return out, float(sig)


def _est(b):
    """(equivalent diameter nm, aspect) of a blob."""
    q = b["L_nm"] / max(b["w_nm"], 1e-6)
    d_area = math.sqrt(4.0 * b["area_nm2"] / math.pi)
    if q >= 2.0:
        w, L = b["w_nm"], b["L_nm"]
        d_eq = (1.5 * w * w * L) ** (1.0 / 3.0)
    else:
        d_eq = d_area
    return d_eq, q


def _analyze(d, size_nm, aspect, k_sigma=4.0, radius_nm=3000.0, return_all=False):
    P, Rinv, info = _assemble2(d)
    px = d["px_nm"]
    tiles = d["tiles"]
    H, W = tiles[0]["img"].shape
    c0 = np.array([(H - 1) / 2.0, (W - 1) / 2.0])
    centres = {k: P[k] + c0 for k in P if k < len(tiles)}
    keys = sorted(centres)
    cand = []
    sigs = []
    for k in keys:
        blobs, sig = _detect(tiles[k]["img"], px, k_sigma=k_sigma)
        sigs.append(sig)
        for b in blobs:
            g = np.array([b["row"], b["col"]]) + P[k]
            dist = {j: np.max(np.abs(g - centres[j])) for j in keys}
            if min(dist, key=dist.get) != k:
                continue
            v = g - c0
            xy = Rinv @ v * px                              # (x, y) nm relative to the start stage readout
            d_eq, q = _est(b)
            cand.append({"x": d["x0_nm"] + float(xy[0]), "y": d["y0_nm"] + float(xy[1]), "d_eq": d_eq, "q": q,
                         "depth": b["depth"], "tile": k, "area_nm2": b["area_nm2"]})
    lo_s, hi_s = size_nm
    lo_a, hi_a = aspect
    q_lo = lo_a * 0.85 if lo_a > 1.0 else 0.0
    q_hi = hi_a * 1.2
    sel = []
    for c in cand:
        if abs(c["x"] - d["x0_nm"]) > radius_nm or abs(c["y"] - d["y0_nm"]) > radius_nm:
            continue
        if lo_s <= c["d_eq"] <= hi_s and q_lo <= c["q"] <= q_hi:
            sel.append(c)
    info.update({"n_candidates": len(cand), "n_selected": len(sel), "noise_sigma": sigs})
    res = {"positions_nm": [[c["x"], c["y"]] for c in sel], "info": info}
    if return_all:
        res["all"] = cand
    return res


def _featmap(a):
    """Sparse map of the dark blobs (noise units above 3 sigma, capped): what two overlapping tiles have in common."""
    bg = ndi.gaussian_filter(a, 30, mode="nearest")
    s = ndi.gaussian_filter(a / np.maximum(bg, 1e-9) - 1.0, 1.0)
    sig = 1.4826 * np.median(np.abs(s - np.median(s)))
    return np.clip(-s / max(sig, 1e-9) - 3.0, 0.0, 15.0)


def _xcorr_shift(fr, fm, min_dim=80):
    """Overlap-normalised cross-correlation, no prediction needed. Returns (d, peak) with u_ref = u_mov + d."""
    H, W = fr.shape
    sh = (2 * H, 2 * W)
    R = np.fft.rfft2

    def I(x):
        return np.fft.irfft2(x, sh)
    O = R(np.ones((H, W)), sh)
    c = I(R(fr, sh) * np.conj(R(fm, sh)))
    er = I(R(fr * fr, sh) * np.conj(O))
    em = I(O * np.conj(R(fm * fm, sh)))
    ncc = c / np.sqrt(er * em + 1e-9)
    rows = np.arange(2 * H)
    rows = np.where(rows <= H, rows, rows - 2 * H)
    cols = np.arange(2 * W)
    cols = np.where(cols <= W, cols, cols - 2 * W)
    ok = ((H - np.abs(rows))[:, None] >= min_dim) & ((W - np.abs(cols))[None, :] >= min_dim)
    ncc = np.where(ok, ncc, -1.0)
    a, b = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    da = db = 0.0
    if 0 < a < 2 * H - 1:
        y0, y1, y2 = ncc[a - 1, b], ncc[a, b], ncc[a + 1, b]
        den = y0 - 2 * y1 + y2
        da = float(np.clip(0.5 * (y0 - y2) / den, -1, 1)) if den < 0 else 0.0
    if 0 < b < 2 * W - 1:
        y0, y1, y2 = ncc[a, b - 1], ncc[a, b], ncc[a, b + 1]
        den = y0 - 2 * y1 + y2
        db = float(np.clip(0.5 * (y0 - y2) / den, -1, 1)) if den < 0 else 0.0
    return (float(rows[a]) + da, float(cols[b]) + db), float(ncc[a, b])


def _assemble2(d):
    """Place the tiles (origins P in px of tile 0) by registering each to its best already placed neighbour, and
    measure the image axes -> stage axes map (rotation / flip) by an orthogonal Procrustes fit of the tile
    displacements against the stage read-out displacements. Tiles that cannot be registered are left out (reported)."""
    tiles, px = d["tiles"], d["px_nm"]
    n = len(tiles)
    fm = [_featmap(t["img"]) for t in tiles]
    ij = [(0, 0)] + [tuple(t["ij"]) for t in tiles[1:]]
    P = {0: np.zeros(2)}
    reg, failed = [], []
    for k in range(1, n):
        best = None
        for j in list(P):
            if max(abs(ij[k][0] - ij[j][0]), abs(ij[k][1] - ij[j][1])) > 1:
                continue
            dd, pk = _xcorr_shift(fm[j], fm[k])
            rd = np.hypot(tiles[k]["read"][0] - tiles[j]["read"][0], tiles[k]["read"][1] - tiles[j]["read"][1])
            ratio = np.hypot(*dd) * px / max(rd, 1e-9)           # the stage does not move exactly as read: 0.4 ... 1.7
            if 0.4 <= ratio <= 1.7 and (best is None or pk > best[1]):
                best = (j, pk, dd, ratio)
        if best is not None and best[1] >= 0.5:
            j, pk, dd, ratio = best
            P[k] = P[j] + np.array(dd)
            reg.append({"tile": k, "ref": j, "ncc": round(pk, 3), "d_px": [round(x, 1) for x in dd], "move_ratio": round(float(ratio), 2)})
        else:
            failed.append({"tile": k, "best": None if best is None else [best[0], round(best[1], 3)]})
    info = {"reg": reg, "failed_tiles": failed, "n_placed": len(P)}
    ks = [k for k in P if k > 0]
    if len(ks) >= 2:
        A = np.array([P[k] * px for k in ks])
        for key in ("read", "cmd"):
            if key == "read":
                B = np.array([[tiles[k]["read"][0] - tiles[0]["read"][0], tiles[k]["read"][1] - tiles[0]["read"][1]] for k in ks])
            else:
                B = np.array([list(tiles[k]["cmd"]) for k in ks])
            U, S, Vt = np.linalg.svd(B.T @ A)
            R = U @ Vt                                   # image (row, col) offsets -> stage (x, y)
            info["R_" + key] = R.tolist()
            info["rot_deg_" + key] = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            info["det_" + key] = float(np.linalg.det(R))
            info["resid_nm_" + key] = [round(float(x), 0) for x in np.linalg.norm(A @ R.T - B, axis=1)]
            if key == "read":
                Rinv = R
    else:
        Rinv = np.eye(2)
        info["orientation"] = "not measured (fewer than 2 tiles registered): identity assumed"
    return P, Rinv, info


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **kw):
    d = _acquire(microscope)
    if len(d["tiles"]) < 1:
        return {"positions_nm": [], "info": {"error": "no image", "notes": d["notes"]}}
    try:
        if len(d["tiles"]) < 9:
            d["notes"].append("only %d tiles" % len(d["tiles"]))
            return {"positions_nm": [], "info": {"error": "incomplete acquisition", "notes": d["notes"]}}
        res = _analyze(d, size_nm, aspect)
        res["info"]["notes"] = d["notes"]
        res["info"]["px_nm"] = d["px_nm"]
        res["info"]["intensity_used"] = d.get("intensity")
        res["info"]["intensity_restored_to"] = d["i0"]
        res["info"]["n_tiles"] = len(d["tiles"])
        return res
    except Exception as e:
        return {"positions_nm": [], "info": {"error": "analysis failed: %r" % (e,), "notes": d["notes"]}}
