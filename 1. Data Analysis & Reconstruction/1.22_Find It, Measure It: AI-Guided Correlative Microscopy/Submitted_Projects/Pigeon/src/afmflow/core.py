"""Processing steps. Every function is sample-agnostic; numbers are in um unless named ``*_nm``."""
import json
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

warnings.filterwarnings("ignore", category=RuntimeWarning)

DECISION = {(1, 0): ("shape", "finer AFM", 3), (0, 1): ("composition", "slower EDS", 2),
            (1, 1): ("mixed", "finer AFM + slower EDS", 1), (0, 0): ("flat or hidden", "check AFM phase, else skip", 4),
            (None, 1): ("not enough data", "AFM scan there", 2), (None, 0): ("outside AFM, no contrast", "skip", 5),
            (1, None): ("outside SEM/BSD field", "SEM/BSD + EDS there", 4), (0, None): ("outside SEM/BSD field", "SEM/BSD + EDS there", 4)}


# ---------------------------------------------------------------- basic filters
def nan_gauss(a, s):
    if s is None or s <= 0:
        return a.astype(float).copy()
    v = np.where(np.isfinite(a), a, 0.0); w = np.isfinite(a).astype(float)
    num, den = ndi.gaussian_filter(v, s, truncate=3), ndi.gaussian_filter(w, s, truncate=3)
    return np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan)


def robust_z(a):
    med = np.nanmedian(a); s = 1.4826 * np.nanmedian(np.abs(a - med))
    return (a - med) / s


def sigm(t):
    return 1 / (1 + np.exp(-t))


def extreme(v):
    """Signed robust extreme (2.5 / 97.5 percentile) of the finite values."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    lo, hi = np.percentile(v, [2.5, 97.5])
    return lo if abs(lo) > abs(hi) else hi


# ---------------------------------------------------------------- AFM levelling and noise
def level(z, order=1, clip=2.5, iters=5):
    """Robust polynomial background (iterative MAD clipping). Returns (levelled, background)."""
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    x, y = (xx - nx / 2) / nx, (yy - ny / 2) / ny
    A = np.stack([(x ** i * y ** j).ravel() for i in range(order + 1) for j in range(order + 1 - i)], 1)
    zf = z.ravel(); use = np.isfinite(zf)
    for _ in range(iters):
        c, *_ = np.linalg.lstsq(A[use], zf[use], rcond=None)
        r = zf - A @ c
        med = np.median(r[use]); s = 1.4826 * np.median(np.abs(r[use] - med))
        use = np.isfinite(zf) & (np.abs(r - med) < clip * s)
    bg = (A @ c).reshape(z.shape)
    out = z - bg
    return out - np.median(out.ravel()[use]), bg


def noise_from_pair(tr_lv, rt_lv, hp_px=None):
    """Noise from two scans of the same area (trace/retrace, or a repeat scan; hp_px removes slow drift between scans)."""
    dd = tr_lv - rt_lv
    if hp_px:
        dd = dd - nan_gauss(dd, hp_px)
    return 1.4826 * np.nanmedian(np.abs(dd - np.nanmedian(dd))) / np.sqrt(2), dd / np.sqrt(2)


def noise_from_rows(lv):
    """Single-scan fallback: adjacent-row differences on the flattest half of the image."""
    d = np.diff(lv, axis=0)
    g = np.hypot(*np.gradient(nan_gauss(lv, 1.0)))[1:]
    ok = np.isfinite(d) & np.isfinite(g)
    sel = ok & (g <= np.nanpercentile(g[ok], 50))
    v = d[sel]
    return 1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(2)


def auto_crop_rows(z, noise_um, max_frac=0.15):
    """Rows at the scan start whose median sits off the body (settling artefact)."""
    lv, _ = level(z, 1, 2.5)
    rm = np.nanmedian(lv, axis=1); n = len(rm); k = int(n * max_frac)
    body = np.nanmedian(rm[k:])
    tol = max(4 * noise_um, 3 * 1.4826 * np.nanmedian(np.abs(rm[k:] - body)))
    bad = np.abs(rm - body) > tol
    idx = [i for i in range(k) if bad[i] and bad[:i + 1].mean() > 0.8]
    return (idx[-1] + 1) if idx else 0


# ---------------------------------------------------------------- features
def feature_maps(z, g, sigma, win, ent_radius=7):
    zs = ndi.gaussian_filter(z, sigma)
    gy, gx = np.gradient(zs, g.dy, g.dx)
    m, m2 = ndi.uniform_filter(z, win), ndi.uniform_filter(z ** 2, win)
    out = dict(height=z, gradient=np.hypot(gx, gy), local_std=np.sqrt(np.clip(m2 - m * m, 0, None)))
    try:
        from skimage.filters.rank import entropy
        from skimage.morphology import disk
        from skimage.util import img_as_ubyte
        lo, hi = np.percentile(z, [1, 99])
        out["entropy"] = entropy(img_as_ubyte(np.clip((z - lo) / (hi - lo), 0, 1)), disk(ent_radius)).astype(float)
    except ImportError:
        warnings.warn("scikit-image not installed: 'entropy' feature map skipped, results will differ "
                      "(pip install scikit-image)")
    return out


def detect(maps, g, noise_um, thr_z, min_px, crop):
    gr = maps["gradient"]; med = np.median(gr[crop:]); s = 1.4826 * np.median(np.abs(gr[crop:] - med))
    zg = (gr - med) / s; zg[:crop + 8] = 0
    mask = ndi.binary_opening(ndi.binary_closing(zg > thr_z, iterations=3), iterations=1)
    lab, n = ndi.label(mask); h = maps["height"]; rows = []
    for i in range(1, n + 1):
        reg = lab == i
        if reg.sum() < min_px:
            continue
        near = ndi.binary_dilation(reg, iterations=5)
        lo, hi = np.percentile(h[near], [5, 95])
        cy, cx = ndi.center_of_mass(reg)
        rows.append(dict(x_um=g.x0 + cx * g.dx, y_um=g.y0 + cy * g.dy, value=hi - lo,
                         confidence=1 - np.exp(-(hi - lo) / noise_um / 3), area_um2=reg.sum() * abs(g.dx * g.dy), row_px=cy, col_px=cx))
    cols = ["x_um", "y_um", "value", "confidence", "area_um2", "row_px", "col_px"]
    df = pd.DataFrame(rows, columns=cols).sort_values("confidence", ascending=False).reset_index(drop=True)
    df.insert(0, "feature_id", np.arange(1, len(df) + 1))
    return df, lab


# ---------------------------------------------------------------- registration
def stage_transform(src, dst, shift_um=(0.0, 0.0)):
    """dst_px = s * src_px + t from saved scan coordinates."""
    return (src.dx / dst.dx, src.dy / dst.dy, (src.x0 + shift_um[0] - dst.x0) / dst.dx, (src.y0 + shift_um[1] - dst.y0) / dst.dy)


def package_transform(path):
    reg = json.loads(open(path, encoding="utf-8").read())["registration_transform"]
    return (reg["native_pixel_scale_ratio_sem_per_afm_x"], reg["native_pixel_scale_ratio_sem_per_afm_y"], *reg["anchor_translation_sem_grid_pixels"])


def to_grid(a, T, shape):
    sx, sy, tx, ty = T
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    return ndi.map_coordinates(a, [(rr - ty) / sy, (cc - tx) / sx], order=1, mode="constant", cval=np.nan)


def px_to_ref_um(T, ref, row, col):
    return ref.x0 + (T[0] * col + T[2]) * ref.dx, ref.y0 + (T[1] * row + T[3]) * ref.dy


def grad_img(a, s_px):
    f = nan_gauss(a, s_px); gy, gx = np.gradient(f); return np.hypot(gx, gy)


def ncc(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 100:
        return np.nan
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def ecc_refine(afm_map, g_ref, s_px, ref):
    """OpenCV ECC translation on gradient images. Returns (moved map, shift_um) or raises ImportError."""
    import cv2
    ga = grad_img(afm_map, s_px); ok = np.isfinite(ga) & np.isfinite(g_ref)
    z = lambda x: np.where(ok, (x - x[ok].mean()) / x[ok].std(), 0).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    _, warp = cv2.findTransformECC(z(g_ref), z(ga), warp, cv2.MOTION_TRANSLATION, crit, ok.astype(np.uint8), 5)
    moved = cv2.warpAffine(afm_map.astype(np.float32), warp, afm_map.shape[::-1],
                           flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderValue=np.nan).astype(float)
    return moved, (float(warp[0, 2] * ref.dx), float(warp[1, 2] * ref.dy))


def relief_stats(afm_map, href, ref, compare_res_um, s_px, g_href):
    sg = compare_res_um / ref.dx / 2
    a, b = nan_gauss(afm_map, sg), nan_gauss(href, sg)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a - a[ok].mean(), b - b[ok].mean()
    av, bv = a[ok], b[ok]
    gain, off = np.polyfit(bv, av, 1)
    stats = dict(overlap_um2=ok.sum() * ref.dx * ref.dy, grad_ncc=ncc(grad_img(afm_map, s_px), g_href),
                 pearson_r=np.corrcoef(av, bv)[0, 1], rmse_nm=np.sqrt(np.mean((av - bv) ** 2)) * 1e3,
                 gain=gain, rmse_after_gain_nm=np.sqrt(np.mean((av - (gain * bv + off)) ** 2)) * 1e3)
    return stats, np.where(ok, a, np.nan), np.where(ok, b, np.nan)


# ---------------------------------------------------------------- material channels and decision table
def material_z(a, ref, ch, P):
    s = ch["smooth_px"] if ch.get("smooth_px") else (ch.get("smooth_um") or P["compare_res_um"] / 2) / ref.dx
    f = nan_gauss(a, s)
    if ch.get("bg_um"):
        f = f - nan_gauss(a, ch["bg_um"] / ref.dx)
    return robust_z(f)


def candidates(feats, zmaps, channels, ref, P, afm_T):
    cand = []
    if feats is not None:
        for r in feats.itertuples():
            x, y = px_to_ref_um(afm_T, ref, r.row_px, r.col_px)
            cand.append(dict(source="AFM", x_sem_um=x, y_sem_um=y, radius_um=max(P["r_min_um"], np.sqrt(r.area_um2 / np.pi)), relief_um=r.value))
    min_px = P["min_comp_px"] or int(np.ceil(P["min_comp_um2"] / (ref.dx * ref.dy)))
    for ch in channels:
        if not ch.get("detect"):
            continue
        z = zmaps[ch["name"]]
        lab, n = ndi.label(np.abs(np.nan_to_num(z)) > ch["z_thr"])
        if n == 0:
            continue
        sizes = ndi.sum(np.ones(lab.shape), lab, np.arange(1, n + 1))
        coms = ndi.center_of_mass(np.ones(lab.shape), lab, np.arange(1, n + 1))
        keep = [(s_, c_) for s_, c_ in zip(sizes, coms) if s_ >= min_px]
        if len(keep) > P["max_comp_per_channel"]:
            keep = sorted(keep, key=lambda t: -t[0])[:P["max_comp_per_channel"]]
        for size, (cy, cx) in keep:
            x, y = ref.x0 + cx * ref.dx, ref.y0 + cy * ref.dy
            if any(np.hypot(x - c["x_sem_um"], y - c["y_sem_um"]) < max(P["merge_um"], c["radius_um"])
                   for c in cand if c["source"] != ch["name"]):
                continue
            cand.append(dict(source=ch["name"], x_sem_um=x, y_sem_um=y, radius_um=max(P["r_min_um"], np.sqrt(size * ref.dx * ref.dy / np.pi))))
    return cand


def measure(c, afm_map, zmaps, ref, noise_um):
    """Threshold-free numbers: relief z, {channel: z}, inside the reference frame."""
    px, py = (c["x_sem_um"] - ref.x0) / ref.dx, (c["y_sem_um"] - ref.y0) / ref.dy
    rx = int(np.ceil(c["radius_um"] / abs(ref.dx))) + 1
    ry = int(np.ceil(c["radius_um"] / abs(ref.dy))) + 1
    y0, y1 = max(int(py) - ry, 0), min(int(py) + ry + 1, ref.ny)
    x0, x1 = max(int(px) - rx, 0), min(int(px) + rx + 1, ref.nx)
    rz_fb = c.get("relief_um", np.nan) / noise_um if noise_um else np.nan
    if not (x1 > x0 and y1 > y0):
        return rz_fb, {k: np.nan for k in zmaps}, False
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = ((xx - px) * ref.dx) ** 2 + ((yy - py) * ref.dy) ** 2 <= c["radius_um"] ** 2
    win = lambda a: a[y0:y1, x0:x1][disk]
    rz = rz_fb
    if afm_map is not None:
        hv = win(afm_map); hv = hv[np.isfinite(hv)]
        if hv.size > 10 and hv.size >= 0.5 * disk.sum():
            rz = np.subtract(*np.percentile(hv, [95, 5])) / noise_um
    return rz, {k: extreme(win(z)) for k, z in zmaps.items()}, True


def conclude(rz, zs, inside, RZ, thr):
    rf = int(rz > RZ) if np.isfinite(rz) else None
    finite = [k for k, v in zs.items() if np.isfinite(v)]
    mf = int(any(abs(zs[k]) > thr[k] for k in finite)) if (inside and finite) else None
    return rf, mf


def decision_table(cand, afm_map, zmaps, channels, ref, noise_um, P):
    thr = {ch["name"]: ch["z_thr"] for ch in channels}
    rows = []
    for c in cand:
        rz, zs, inside = measure(c, afm_map, zmaps, ref, noise_um)
        rf, mf = conclude(rz, zs, inside, P["relief_z"], thr)
        conclusion, next_meas, prio = DECISION.get((rf, mf), ("unknown", "-", 6))
        p_rel = sigm(rz - P["relief_z"]) if rf is not None else np.nan
        pm = [sigm(abs(v) - thr[k]) for k, v in zs.items() if np.isfinite(v)]
        p_mat = max(pm) if pm else np.nan
        conf = (1.0 if rf is None else (p_rel if rf else 1 - p_rel)) * (1.0 if mf is None else (p_mat if mf else 1 - p_mat))
        support = (["AFM"] if rf == 1 else []) + [k for k, v in zs.items() if np.isfinite(v) and abs(v) > thr[k]]
        ev = ("outside AFM field" if rf is None else f"AFM relief {rz * noise_um * 1e3:.0f} nm ({rz:.1f} sigma)")
        ev += "; outside reference frame" if mf is None and not inside else "".join(f"; {k} z {v:+.1f}" for k, v in zs.items() if np.isfinite(v))
        strength = np.nanmax([rz / P["relief_z"]] + [abs(v) / thr[k] for k, v in zs.items()]) if (np.isfinite(rz) or any(np.isfinite(list(zs.values())))) else np.nan
        row = dict(source=c["source"], x_sem_um=c["x_sem_um"], y_sem_um=c["y_sem_um"], radius_um=c["radius_um"],
                   relief_nm=rz * noise_um * 1e3 if np.isfinite(rz) else np.nan, relief_z=rz)
        row.update({f"z_{k}": v for k, v in zs.items()})
        row.update(relief_flag="unknown" if rf is None else rf, material_flag="unknown" if mf is None else mf,
                   conclusion=conclusion, next_measurement=next_meas, confidence=conf,
                   supporting_channels="+".join(support) or "none", evidence=ev, _prio=prio, _strength=strength)
        rows.append(row)
    dec = pd.DataFrame(rows)
    if len(dec):
        dec = dec.sort_values(["_prio", "_strength"], ascending=[True, False]).drop(columns=["_prio", "_strength"]).reset_index(drop=True)
        dec.insert(0, "rank", np.arange(1, len(dec) + 1))
    return dec


def stability(cand, reg_maps, base_name, zmaps, channels, ref, noise_um, P, dec):
    thr = {ch["name"]: ch["z_thr"] for ch in channels}
    lab = lambda rf, mf: DECISION.get((rf, mf), ("unknown",))[0]
    meas = {k: [measure(c, m, zmaps, ref, noise_um) for c in cand] for k, m in reg_maps.items()}
    runs = np.array([[lab(*conclude(rz, zs, ins, P["relief_z"] * fr, {k: v * fm for k, v in thr.items()})) for rz, zs, ins in meas[k]]
                     for k in meas for fr in P["factors"] for fm in P["factors"]])
    base = np.array([lab(*conclude(rz, zs, ins, P["relief_z"], thr)) for rz, zs, ins in meas[base_name]])
    stab = (runs == base).mean(axis=0)
    alt = []
    for j in range(len(cand)):
        others = [x for x in runs[:, j] if x != base[j]]
        alt.append(max(set(others), key=others.count) if others else "")
    st = pd.DataFrame(dict(xk=[round(c["x_sem_um"], 6) for c in cand], yk=[round(c["y_sem_um"], 6) for c in cand],
                           check=base, stability=stab, alternative=alt))
    dec = dec.assign(xk=dec.x_sem_um.round(6), yk=dec.y_sem_um.round(6)).merge(st, on=["xk", "yk"], how="left")
    assert (dec.check == dec.conclusion).all(), "stability baseline does not reproduce the decision table"
    return dec.drop(columns=["xk", "yk", "check"]), runs.shape[0]


# ---------------------------------------------------------------- information map
def entropy_tiles(afm_lv, noise_img, noise_um, g, crop, T, ref, P):
    w = P["ent_bin_sigma"] * noise_um

    def tile_entropy(v, yy, xx):
        ok = np.isfinite(v); v, yy, xx = v[ok], yy[ok], xx[ok]
        if P["tile_detrend"]:
            A = np.c_[np.ones_like(v), xx, yy]; v = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        p = np.bincount(np.floor((v - v.min()) / w).astype(int)) / v.size; p = p[p > 0]
        return -(p * np.log2(p)).sum(), v.std()

    tp = P["tile_px"]; ny, nx = afm_lv.shape; rows = []
    for i, r0 in enumerate(range(crop, ny - tp + 1, tp)):
        for j, c0 in enumerate(range(0, nx - tp + 1, tp)):
            sl = (slice(r0, r0 + tp), slice(c0, c0 + tp))
            if np.isfinite(afm_lv[sl]).mean() < P["min_valid"]:
                continue
            yy, xx = np.mgrid[sl]
            H, rms = tile_entropy(afm_lv[sl], yy, xx); Hn, _ = tile_entropy(noise_img[sl], yy, xx)
            rc = r0 + (tp - 1) / 2
            cc = c0 + (tp - 1) / 2
            xs, ys = px_to_ref_um(T, ref, rc, cc)
            rows.append(dict(tile_row=i, tile_col=j, row_px=r0, col_px=c0, x_um=g.x0 + cc * g.dx, y_um=g.y0 + rc * g.dy,
                             x_sem_um=xs, y_sem_um=ys, rms_nm=rms * 1e3, H_bits=H, H_noise_bits=Hn))
    tiles = pd.DataFrame(rows)
    H0 = tiles.H_noise_bits.median()
    tiles["excess_bits"] = tiles.H_bits - H0
    tiles = tiles.sort_values("excess_bits", ascending=False).reset_index(drop=True)
    tiles.insert(0, "rank", np.arange(1, len(tiles) + 1))
    return tiles, H0, w


# ---------------------------------------------------------------- BSD quadrant geometry
def integrate_fc(p, qy, dx, dy):
    """Frankot-Chellappa height from slope fields (mirror-padded FFT)."""
    P_ = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]]); Q_ = np.block([[qy, qy[:, ::-1]], [-qy[::-1, :], -qy[::-1, ::-1]]])
    WX, WY = np.meshgrid(2 * np.pi * np.fft.fftfreq(P_.shape[1], d=dx), 2 * np.pi * np.fft.fftfreq(P_.shape[0], d=dy))
    den = WX ** 2 + WY ** 2; den[0, 0] = 1
    Z = (-1j * WX * np.fft.fft2(P_) - 1j * WY * np.fft.fft2(Q_)) / den; Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))[: p.shape[0], : p.shape[1]]


def bsd_geometry(quads, afm_map, href, ref, P):
    dx, dy = ref.dx, ref.dy
    sm = P["compare_res_um"] / dx / 2
    q = {k: nan_gauss(v, sm) for k, v in quads.items()}
    tot = q["NE"] + q["NW"] + q["SE"] + q["SW"]
    a_bsd = (q["NE"] + q["SE"] - q["NW"] - q["SW"]) / tot
    b_bsd = (q["NE"] + q["NW"] - q["SE"] - q["SW"]) / tot
    hp = lambda a: a - nan_gauss(a, P["hp_um"] / dx)
    A, B = np.nan_to_num(hp(a_bsd)), np.nan_to_num(hp(b_bsd)); Z0 = np.zeros_like(A)
    basis = [hp(integrate_fc(A, Z0, dx, dy)), hp(integrate_fc(Z0, B, dx, dy)), hp(integrate_fc(B, Z0, dx, dy)), hp(integrate_fc(Z0, A, dx, dy))]
    refh = hp(afm_map); okb = np.isfinite(refh)
    cols = np.arange(ref.nx)[None, :].repeat(ref.ny, 0)

    def fit(mask):
        X = np.c_[np.array([b[mask] for b in basis]).T, np.ones(mask.sum())]
        return np.linalg.lstsq(X, refh[mask], rcond=None)[0]

    predict = lambda c: sum(ci * b for ci, b in zip(c[:4], basis)) + c[4]

    def agree(h, mask):
        m = mask & okb & np.isfinite(h); a_, b_ = refh[m] - refh[m].mean(), h[m] - h[m].mean()
        return np.corrcoef(a_, b_)[0, 1], np.sqrt(np.mean((a_ - b_) ** 2)) * 1e3, np.polyfit(b_, a_, 1)[0]

    xm = np.median(cols[okb])
    folds = [agree(predict(fit(okb & tr)), te) for tr, te in ((cols < xm, cols >= xm), (cols >= xm, cols < xm))]
    h_bsd = predict(fit(okb))
    pkg = agree(hp(href), np.ones_like(okb)) if href is not None else (np.nan, np.nan, np.nan)
    return h_bsd, refh, okb, folds, pkg


def disk_relief(h, ref, x, y, r):
    px, py = (x - ref.x0) / ref.dx, (y - ref.y0) / ref.dy
    rx = int(np.ceil(r / abs(ref.dx))) + 1
    ry = int(np.ceil(r / abs(ref.dy))) + 1
    y0, y1 = max(int(py) - ry, 0), min(int(py) + ry + 1, ref.ny)
    x0, x1 = max(int(px) - rx, 0), min(int(px) + rx + 1, ref.nx)
    if not (x1 > x0 and y1 > y0):
        return np.nan
    yy, xx = np.mgrid[y0:y1, x0:x1]
    v = h[y0:y1, x0:x1][((xx - px) * ref.dx) ** 2 + ((yy - py) * ref.dy) ** 2 <= r ** 2]
    v = v[np.isfinite(v)]
    return np.subtract(*np.percentile(v, [95, 5])) * 1e3 if v.size else np.nan


# ---------------------------------------------------------------- top-feature profile
def feature_profile(z, g, row, col, area_um2, half_um=None, z_sample=None):
    """Cross-sections through the extreme point near a feature, across and along its long axis.
    z is used to find the extreme point (cropped rows NaN); z_sample (default z) is the map the profiles are read from."""
    z_sample = z if z_sample is None else z_sample
    rad = max(1.0, 2 * np.sqrt(area_um2 / np.pi))
    rp = int(np.ceil(rad / g.dx))
    r0, r1, c0, c1 = max(int(row) - rp, 0), min(int(row) + rp + 1, z.shape[0]), max(int(col) - rp, 0), min(int(col) + rp + 1, z.shape[1])
    win = z[r0:r1, c0:c1]; med = np.nanmedian(win)
    i, j = np.unravel_index(np.nanargmax(np.abs(win - med)), win.shape)
    amp = win[i, j] - med
    sel = np.abs(win - med) > 0.5 * abs(amp)
    lab, _ = ndi.label(sel); sel = lab == lab[i, j]
    yy, xx = np.nonzero(sel)
    if len(yy) > 5:
        _, ev = np.linalg.eigh(np.cov(np.c_[xx * g.dx, yy * g.dy].T)); long_ax, short_ax = ev[:, 1], ev[:, 0]
    else:
        long_ax, short_ax = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    jr, jc = r0 + i, c0 + j
    half = half_um or max(2.0, 1.5 * rad)

    def prof(ax_):
        t = np.linspace(-half, half, 400)
        xs, ys = jc + t * ax_[0] / g.dx, jr + t * ax_[1] / g.dy
        return t, ndi.map_coordinates(z_sample, [ys, xs], order=1, mode="constant", cval=np.nan), xs, ys

    across, along = prof(short_ax), prof(long_ax)
    t, zs = across[0], across[1]
    base = np.nanmedian(zs[np.abs(t) > 0.75 * half])
    depth = (np.nanmin(zs) - base) if amp < 0 else (np.nanmax(zs) - base)
    half_level = base + depth / 2
    inside = (zs < half_level) if amp < 0 else (zs > half_level)
    width = np.ptp(t[inside]) if inside.any() else np.nan
    return dict(kind="pit" if amp < 0 else "bump", amplitude_nm=depth * 1e3, width_half_um=width,
                long_axis_deg=float(np.degrees(np.arctan2(long_ax[1], long_ax[0]))), row=jr, col=jc), across, along


# ---------------------------------------------------------------- independent landmarks
def lm_ncc(search, tmpl):
    t = tmpl - tmpl.mean(); ones = np.ones_like(tmpl); n = tmpl.size
    num = fftconvolve(search, t[::-1, ::-1], mode="valid")
    s1 = fftconvolve(search, ones, mode="valid"); s2 = fftconvolve(search ** 2, ones, mode="valid")
    return num / (np.sqrt(np.clip(s2 - s1 ** 2 / n, 1e-12, None)) * np.sqrt((t ** 2).sum()))



def summarize_landmark_displacements(good, base_name):
    good = good.copy()
    good["shift_um"] = np.hypot(good.dx_um, good.dy_um)

    grouped = good.groupby("registration")

    good["centered_residual_um"] = np.hypot(
        good.dx_um - grouped.dx_um.transform("median"),
        good.dy_um - grouped.dy_um.transform("median")
    )

    summ = good.groupby("registration").agg(
        n=("landmark", "nunique"),
        median_dx_um=("dx_um", "median"),
        median_dy_um=("dy_um", "median"),
        median_error_um=("shift_um", "median"),
        worst_um=("shift_um", "max"),
        mean_ncc=("ncc", "mean"),
        median_centered_residual_um=("centered_residual_um", "median"),
        p95_centered_residual_um=("centered_residual_um", lambda x: np.percentile(x, 95))
    )

    summ["systematic_shift_um"] = np.hypot(
        summ.median_dx_um, summ.median_dy_um
    )

    if base_name not in summ.index or summ.loc[base_name, "n"] < 3:
        return summ, "inconclusive: fewer than three matched base landmarks"

    row = summ.loc[base_name]
    bias = float(row.systematic_shift_um)
    scatter = float(row.median_centered_residual_um)

    verdict = (
        f"{base_name}: systematic displacement {bias:.3f} um; "
        f"median centered scatter {scatter:.3f} um; "
        f"n={int(row.n)}"
    )

    if bias > scatter:
        verdict += "; systematic displacement exceeds centered scatter"
    elif scatter > bias:
        verdict += "; centered scatter exceeds systematic displacement"

    verdict += "; descriptive only, not a calibrated uncertainty"
    return summ, verdict


def landmarks(reg_maps, base_name, href, ref, exclude_xy, P):
    dx, dy = ref.dx, ref.dy
    lm_ref = nan_gauss(href, 1.0) - nan_gauss(href, 30)
    Pp, Sx = int(round(P["lm_patch_um"] / dx)), int(round(P["lm_search_um"] / dx))
    base_map = reg_maps[base_name]
    gy_, gx_ = np.gradient(nan_gauss(base_map, 1.0))
    Ixx, Iyy, Ixy = (nan_gauss(v, 8) for v in (gx_ * gx_, gy_ * gy_, gx_ * gy_))
    cs = np.nan_to_num((Ixx + Iyy) / 2 - np.sqrt(((Ixx - Iyy) / 2) ** 2 + Ixy ** 2))
    rr_, cc_ = np.mgrid[0:ref.ny, 0:ref.nx]
    valid = ndi.binary_erosion(np.isfinite(base_map), iterations=Pp + Sx + 2)
    if exclude_xy is not None:
        ex, ey = (exclude_xy[0] - ref.x0) / dx, (exclude_xy[1] - ref.y0) / dy
        valid &= np.hypot((cc_ - ex) * dx, (rr_ - ey) * dy) > P["lm_exclude_um"]
    cs[~valid] = 0
    peaks = (cs == ndi.maximum_filter(cs, size=max(3, int(3 / dx)))) & (cs > 0)
    order = np.argsort(cs[peaks])[::-1][:P["lm_n"]]; lr, lc = np.nonzero(peaks); lr, lc = lr[order], lc[order]
    rows = []
    for name, amap in reg_maps.items():
        a_hp = nan_gauss(amap, 1.0) - nan_gauss(amap, 30)
        for k, (r0, c0) in enumerate(zip(lr, lc)):
            tm = a_hp[r0 - Pp:r0 + Pp + 1, c0 - Pp:c0 + Pp + 1]; sr = lm_ref[r0 - Pp - Sx:r0 + Pp + Sx + 1, c0 - Pp - Sx:c0 + Pp + Sx + 1]
            if tm.shape != (2 * Pp + 1, 2 * Pp + 1) or not (np.isfinite(tm).all() and np.isfinite(sr).all()):
                continue
            nm = lm_ncc(sr, tm); i, j = np.unravel_index(np.argmax(nm), nm.shape)
            rows.append(dict(registration=name, landmark=k + 1, x_sem_um=ref.x0 + c0 * dx, y_sem_um=ref.y0 + r0 * dy, ncc=nm[i, j],
                             dx_um=(j - Sx) * dx, dy_um=(i - Sx) * dy, at_search_edge=bool(i in (0, 2 * Sx) or j in (0, 2 * Sx))))
    lm = pd.DataFrame(rows, columns=["registration", "landmark", "x_sem_um", "y_sem_um", "ncc", "dx_um", "dy_um", "at_search_edge"])
    lm["shift_um"] = np.hypot(lm.dx_um, lm.dy_um)
    good = lm[(lm.ncc >= P["lm_min_ncc"]) & ~lm.at_search_edge].copy()
    summ, verdict = summarize_landmark_displacements(good, base_name)
    return lm, good, summ, verdict


# ---------------------------------------------------------------- registration by content, and an independent check
def _z(a):
    a = np.where(np.isfinite(a), a, np.nanmean(a)); s = a.std()
    return (a - a.mean()) / (s if s > 0 else 1)


def _hp(a, s_px):
    return _z(np.nan_to_num(a - nan_gauss(a, s_px)))


def _ncc_map(big, small):
    t = small - small.mean(); ones = np.ones_like(t)
    num = fftconvolve(big, t[::-1, ::-1], "valid"); s1 = fftconvolve(big, ones, "valid"); s2 = fftconvolve(big ** 2, ones, "valid")
    return num / np.sqrt(np.clip(s2 - s1 ** 2 / t.size, 1e-12, None)) / np.sqrt((t ** 2).sum())


def _prominence(m):
    i, j = np.unravel_index(np.argmax(m), m.shape)
    med = np.median(m); mad = 1.4826 * np.median(np.abs(m - med))
    return m[i, j], (i, j), (m[i, j] - med) / (mad if mad > 0 else 1)


def match_register(afm_lv, target, ref, scales, hp_um=5.0, ds=2, crop_frac=0.1):
    """Place the AFM inside a reference-grid map (e.g. an EDS phase map) by template matching over scale and sign.
    Returns (T, info). T maps AFM px -> reference px (ref_px = s * afm_px + t)."""
    tgt = target[: (target.shape[0] // ds) * ds, : (target.shape[1] // ds) * ds]
    tgt = tgt.reshape(tgt.shape[0] // ds, ds, tgt.shape[1] // ds, ds).mean((1, 3))
    px = ref.dx * ds
    big = _hp(tgt, hp_um / px)
    afm = np.where(np.isfinite(afm_lv), afm_lv, np.nanmedian(afm_lv))
    best = None
    for k in scales:
        Ak = ndi.zoom(afm, k, order=1); keff = (Ak.shape[0] - 1) / (afm.shape[0] - 1)
        Ah = _hp(Ak, hp_um / px); cpx = max(1, int(Ak.shape[0] * crop_frac))
        if Ah.shape[0] - 2 * cpx >= big.shape[0]:
            continue
        for sgn in (1, -1):
            v, (i, j), z = _prominence(_ncc_map(big, sgn * Ah[cpx:-cpx, cpx:-cpx]))
            if best is None or v > best[0]:
                best = (v, k, keff, sgn, i, j, cpx, z)
    v, k, keff, sgn, i, j, cpx, z = best
    T = (ds * keff, ds * keff, ds * (j - cpx) + (ds - 1) / 2, ds * (i - cpx) + (ds - 1) / 2)
    return T, dict(match_ncc=float(v), match_scale=float(k), match_sign=int(sgn), match_prominence=float(z))


def _has_registration_contrast(a):
    """Reject missing or numerically constant registration data."""
    v = np.asarray(a, dtype=float)
    v = v[np.isfinite(v)]

    if v.size < 2:
        return False

    lo, hi = v.min(), v.max()
    scale = max(abs(lo), abs(hi))

    return bool(hi - lo > 64 * np.finfo(float).eps * scale)


def registration_check(afm_on_ref, channels, ref,
                       search_um=5.0, hp_um=3.0, target_px_um=0.1):
    """Diagnostic NCC search with explicit information and edge checks."""
    ds = max(1, int(round(target_px_um / abs(ref.dx))))
    dx, dy = ref.dx * ds, ref.dy * ds
    px = abs(dx)

    def crop(a):
        ny, nx = a.shape[0] // ds, a.shape[1] // ds
        return a[:ny*ds, :nx*ds].reshape(
            ny, ds, nx, ds
        ).mean((1, 3))

    A = crop(afm_on_ref)
    fin = np.isfinite(A)

    if fin.sum() < 400:
        return pd.DataFrame()

    rr, cc = np.nonzero(fin)
    r0, r1 = rr.min(), rr.max() + 1
    c0, c1 = cc.min(), cc.max() + 1

    margin = int(0.1 * min(r1-r0, c1-c0))
    r0, r1 = r0 + margin, r1 - margin
    c0, c1 = c0 + margin, c1 - margin

    Rx = int(round(search_um / abs(dx)))
    Ry = int(round(search_um / abs(dy)))

    template_ok = _has_registration_contrast(A[r0:r1, c0:c1])
    Ah = _hp(A, hp_um / px)[r0:r1, c0:c1] if template_ok else None
    template_ok = template_ok and _has_registration_contrast(Ah)

    rows = []

    for name, ch in channels.items():
        raw = crop(ch)

        y0 = max(r0-Ry, 0)
        y1 = min(r1+Ry, raw.shape[0])
        x0 = max(c0-Rx, 0)
        x1 = min(c1+Rx, raw.shape[1])

        clipped = (
            y0 != r0-Ry or y1 != r1+Ry
            or x0 != c0-Rx or x1 != c1+Rx
        )

        row = dict(
            channel=name,
            ncc_at_saved=np.nan,
            ncc_best=np.nan,
            prominence=np.nan,
            best_shift_x_um=np.nan,
            best_shift_y_um=np.nan,
            sign=np.nan,
            search_window_clipped=clipped,
            peak_on_search_edge=False,
            evidence_status="NO_INFORMATION"
        )

        if not template_ok:
            rows.append(row)
            continue

        if not _has_registration_contrast(raw[y0:y1, x0:x1]):
            rows.append(row)
            continue

        Ch = _hp(raw, hp_um / px)
        win = Ch[y0:y1, x0:x1]

        if (
            win.shape[0] < Ah.shape[0]
            or win.shape[1] < Ah.shape[1]
        ):
            row["evidence_status"] = "INSUFFICIENT_SUPPORT"
            rows.append(row)
            continue

        if not _has_registration_contrast(win):
            rows.append(row)
            continue

        best = None

        for sign in (1, -1):
            mm = _ncc_map(win, sign * Ah)

            if (
                not np.isfinite(mm).all()
                or not _has_registration_contrast(mm)
            ):
                continue

            v, (i, j), z = _prominence(mm)
            zi, zj = r0-y0, c0-x0

            v0 = (
                mm[zi, zj]
                if 0 <= zi < mm.shape[0]
                and 0 <= zj < mm.shape[1]
                else np.nan
            )

            edge = (
                i == 0 or j == 0
                or i == mm.shape[0]-1
                or j == mm.shape[1]-1
            )

            if best is None or v > best[0]:
                best = (
                    v, z, (j-zj)*dx, (i-zi)*dy,
                    v0, sign, edge
                )

        if best is not None:
            v, z, sx, sy, v0, sign, edge = best

            row.update(
                ncc_at_saved=round(float(v0), 3),
                ncc_best=round(float(v), 3),
                prominence=round(float(z), 1),
                best_shift_x_um=round(float(sx), 2),
                best_shift_y_um=round(float(sy), 2),
                sign=sign,
                peak_on_search_edge=edge,
                evidence_status="EDGE_LIMITED" if edge else "CANDIDATE"
            )

        rows.append(row)

    return pd.DataFrame(rows)


def _usable_registration_rows(chk, prom_min):
    """Filter out explicitly invalid registration evidence."""
    usable = (
        np.isfinite(chk.prominence)
        & np.isfinite(chk.ncc_best)
        & np.isfinite(chk.best_shift_x_um)
        & np.isfinite(chk.best_shift_y_um)
        & (chk.prominence >= prom_min)
    )

    if "evidence_status" in chk.columns:
        usable &= chk.evidence_status.eq("CANDIDATE")

    return chk[usable]


REGISTRATION_POLICY = "provisional-family-consensus-v1"


def _registration_family(channel):
    name = str(channel).strip().upper()

    if name.startswith("BSD"):
        return "BSD"
    if name.startswith("EDS"):
        return "EDS"
    if name.startswith("SEM SE"):
        return "SE"

    return "UNKNOWN"


def _registration_decision(chk, prom_min=6.0,
                           shift_tol_um=1.0,
                           exclude_prefix=None,
                           agreement_tol_um=1.0):
    """Provisional corroboration policy, not metrological verification."""

    if chk is None or not len(chk):
        return "unchecked", "No overlapping reference channel", None

    if exclude_prefix:
        chk = chk[~chk.channel.str.startswith(exclude_prefix)]

    if not len(chk):
        return "unchecked", "No eligible channels after fit-channel exclusion", None

    good = _usable_registration_rows(chk, prom_min).copy()
    good["family"] = good.channel.map(_registration_family)
    good = good[good.family != "UNKNOWN"]

    if not len(good):
        return (
            "UNVERIFIED",
            "No eligible registration evidence from recognized detector families",
            None
        )

    if good.channel.duplicated().any():
        return "UNVERIFIED", "Duplicate channel evidence", None

    good = good.sort_values("channel").reset_index(drop=True)

    positions = good[
        ["best_shift_x_um", "best_shift_y_um"]
    ].to_numpy(dtype=float)

    families = sorted(good.family.unique())
    names = list(good.channel)

    delta = positions[:, None, :] - positions[None, :, :]
    distances = np.linalg.norm(delta, axis=2)
    disagreement = float(distances.max())

    detail = (
        f"channels: {', '.join(names)}; "
        f"families: {', '.join(families)}; "
        f"maximum disagreement {disagreement:.3f} um"
    )

    if disagreement > agreement_tol_um:
        return "CONFLICT", detail, None

    if len(families) < 2:
        return (
            "UNVERIFIED",
            "Single detector family; hypothesis only; " + detail,
            None
        )

    residuals = np.linalg.norm(positions, axis=1)

    if np.max(residuals) <= shift_tol_um:
        return (
            "CONSISTENT",
            "Provisional agreement near saved position; " + detail,
            None
        )

    if np.min(residuals) <= shift_tol_um:
        return (
            "UNVERIFIED",
            "Candidates straddle the displacement threshold; " + detail,
            None
        )

    # Select an observed displacement using a family-weighted medoid.
    # Multiple correlated channels from one detector family do not
    # receive more total weight simply because there are more of them.
    counts = good.family.value_counts()
    weights = good.family.map(lambda f: 1.0 / counts[f]).to_numpy()

    medoid = int(np.argmin(distances @ weights))
    sx, sy = positions[medoid]

    offset = (float(sx), float(sy), names)

    return (
        "OFFSET",
        f"Proposed shift ({sx:.3f}, {sy:.3f}) um; "
        "human review required; " + detail,
        offset
    )


def consensus_offset(chk, exclude_prefix=None, prom_min=6.0,
                     agreement_tol_um=1.0, shift_tol_um=1.0):
    """Return a provisional offset only if detector families agree."""

    return _registration_decision(
        chk, prom_min=prom_min,
        shift_tol_um=shift_tol_um,
        exclude_prefix=exclude_prefix,
        agreement_tol_um=agreement_tol_um
    )[2]


def registration_flag(chk, prom_min=6.0, shift_tol_um=1.0,
                      exclude_prefix=None, agreement_tol_um=1.0):
    """Report diagnostic agreement, not certified alignment."""

    status, detail, _ = _registration_decision(
        chk, prom_min=prom_min,
        shift_tol_um=shift_tol_um,
        exclude_prefix=exclude_prefix,
        agreement_tol_um=agreement_tol_um
    )

    return status, detail
