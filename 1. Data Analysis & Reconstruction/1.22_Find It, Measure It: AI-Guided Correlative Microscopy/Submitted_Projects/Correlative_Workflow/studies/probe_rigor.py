"""Rigor probe: masked NCC (Padfield) with partial overlap, inclusion excluded, fit on one half and
evaluation on the other, ceiling sqrt(r(trace, retrace)) with aligned retrace, direct detector model with block
bootstrap, and checks of the wire, polymer and brass EDS.

usage: python probe_rigor.py <Datasets folder> <section: brass|wire|polymer|eds|everywhere>
"""

import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import fft as sfft
from scipy import ndimage as ndi

D = Path(sys.argv[1])
SECTION = sys.argv[2] if len(sys.argv) > 2 else "everywhere"
rd = lambda p: tifffile.imread(p).astype(np.float64)
rng = np.random.default_rng(0)


def masked_ncc(fixed, moving, fmask, mmask, min_frac=0.35):
    """Pearson r map (Padfield 2012) for every integer position of the `moving` origin on the `fixed` grid.
    Returns (r, origin_y0, origin_x0): r[i, j] corresponds to origin (i + y0, j + x0)."""
    H, W = fixed.shape
    h, w = moving.shape
    shape = (H + h - 1, W + w - 1)
    fs = [sfft.next_fast_len(s, real=True) for s in shape]
    fm, mm = fmask.astype(float), mmask.astype(float)
    f, m = np.where(fmask, fixed, 0.0), np.where(mmask, moving, 0.0)

    def xc(a, b):
        A = sfft.rfft2(a, fs, workers=-1)
        B = sfft.rfft2(b[::-1, ::-1], fs, workers=-1)
        return sfft.irfft2(A * B, fs, workers=-1)[: shape[0], : shape[1]]

    N = xc(fm, mm)
    sF, sM = xc(f, mm), xc(fm, m)
    num = xc(f, m) - sF * sM / np.maximum(N, 1)
    vF = xc(f * f, mm) - sF**2 / np.maximum(N, 1)
    vM = xc(fm, m * m) - sM**2 / np.maximum(N, 1)
    r = num / np.sqrt(np.clip(vF, 1e-12, None) * np.clip(vM, 1e-12, None))
    r[N < min_frac * mm.sum()] = np.nan
    return r, -(h - 1), -(w - 1)


def peaks(r, y0, x0, radius=12, n=2):
    """Best peak and the best outside the main lobe (radius in px)."""
    rr = np.where(np.isfinite(r), r, -np.inf)
    i = np.unravel_index(np.argmax(rr), rr.shape)
    out = [(rr[i], i[0] + y0, i[1] + x0)]
    yy, xx = np.ogrid[: r.shape[0], : r.shape[1]]
    rr2 = np.where((yy - i[0]) ** 2 + (xx - i[1]) ** 2 > radius**2, rr, -np.inf)
    j = np.unravel_index(np.argmax(rr2), rr2.shape)
    out.append((rr2[j], j[0] + y0, j[1] + x0))
    finite_values = r[np.isfinite(r)]
    return out, (out[0][0] - np.median(finite_values)) / (finite_values.std() + 1e-12)


def bandpass(a, mask, s1, s2):
    """Band-pass by normalized convolution (does not leak the mask)."""
    a0 = np.where(mask, a, 0.0)
    m = mask.astype(float)
    g = lambda u, s: ndi.gaussian_filter(u, s, mode="constant")
    lo1 = g(a0, s1) / np.maximum(g(m, s1), 1e-6)
    lo2 = g(a0, s2) / np.maximum(g(m, s2), 1e-6)
    return lo1 - lo2


def pearson(u, v, m):
    """Pearson correlation of u and v over mask m."""
    return float(np.corrcoef(u[m], v[m])[0, 1])


def place(a, rotation, scale_y, scale_x, oy, ox, shape):
    """Resamples `a`, rotates and places with origin (oy, ox) on a `shape` grid; outside = NaN."""
    b = ndi.zoom(a, (scale_y, scale_x), order=1)
    if rotation:
        b = ndi.rotate(b, rotation, reshape=False, order=1, mode="constant", cval=np.nan)
    A = np.full(shape, np.nan)
    ys, xs = max(0, oy), max(0, ox)
    ye, xe = min(shape[0], oy + b.shape[0]), min(shape[1], ox + b.shape[1])
    if ye > ys and xe > xs:
        A[ys:ye, xs:xe] = b[ys - oy : ye - oy, xs - ox : xe - ox]
    return A


def register(fixed, fmask, moving_masked, mmask_fn, base_scale, rots, scale_list, s=(1.5, 20)):
    """Searches rotation x scale; translation via masked NCC on band-pass images."""
    F = bandpass(fixed, fmask, *s)
    best = None
    for rotation in rots:
        for e in scale_list:
            b = ndi.zoom(moving_masked, (base_scale[0] * e, base_scale[1] * e), order=1)
            mk = mmask_fn(b)
            if rotation:
                b = ndi.rotate(b, rotation, reshape=False, order=1, mode="nearest")
                mk = ndi.rotate(mk.astype(float), rotation, reshape=False, order=0, mode="constant", cval=0) > 0.5
            B = bandpass(b, mk, *s)
            r, y0, x0 = masked_ncc(F, B, fmask, mk)
            (pk, z) = peaks(r, y0, x0)
            if best is None or pk[0][0] > best[0]:
                best = (pk[0][0], rotation, e, pk[0][1], pk[0][2], pk[1], z)
    return best


BANDS = ((1, 4), (4, 12), (12, 40))

# ------------------------------------------------------------------------------------------------ brass
if SECTION in ("brass", "everywhere"):
    S = D / "Brass/data/Brass/SEM_BSD_AFM"
    C = 3
    q = {k: rd(S / f"bsd_{k}.tif")[C:] for k in ("NE", "NW", "SE", "SW")}
    total = sum(q.values())
    EW = (q["NE"] + q["SE"] - q["NW"] - q["SW"]) / total
    NS = (q["NE"] + q["NW"] - q["SE"] - q["SW"]) / total
    XX = (q["NE"] + q["SW"] - q["NW"] - q["SE"]) / total
    hS = rd(S / "height_shape_from_shading_processed.tif")[C:]
    se = rd(S / "sem_secondary_electron.tif")[C:]
    at, ar = rd(S / "afm_height_trace_processed.tif"), rd(S / "afm_height_retrace_processed.tif")
    px = 27.86882781982422 / 1000
    eb = ((24.080795288085938 / 500) / px, (24.012828826904297 / 500) / px)
    # inclusion mask: very dark SE (SEM grid) and AFM bottom (AFM grid), dilated
    sem_pit_region = ndi.binary_dilation(
        ndi.gaussian_filter(se, 2) < np.percentile(ndi.gaussian_filter(se, 2), 1.5), iterations=35
    )
    fmask = ~sem_pit_region
    afm_slopes = lambda b: ~ndi.binary_dilation(b < np.median(b) - 0.08, iterations=int(25 * b.shape[0] / 862) + 1)
    print(f"[brass] inclusion masked: {sem_pit_region.mean():.3f} of the SEM grid")
    # fit on one half of the AFM (left columns), evaluation on the other
    for name, cols in (("left half", slice(0, 250)), ("right half", slice(250, 500))):
        sub = at[:, cols]
        bm = register(
            hS,
            fmask,
            sub,
            afm_slopes,
            eb,
            rots=(-1.0, -0.5, 0.0, 0.5, 1.0),
            scale_list=(0.99, 1.0, 1.01, 1.02),
        )
        r, rotation, e, oy, ox, seg, z = bm
        ox_full = ox - int(round(cols.start * eb[1] * e))
        print(
            f"[brass] fit using only AFM {name}: r={r:+.3f} z={z:.1f} "
            f"rot {rotation:+.1f} scale x{e:.2f} origin full AFM ({oy + C},{ox_full}); "
            f"2nd peak outside the lobe r={seg[0]:+.3f} at ({seg[1] + C},{seg[2]})"
        )
        if name == "left half":
            T_left = (rotation, e, oy, ox_full)
    # evaluation on the right half with the left transformation, and with the organizers'
    rotation, e, oy, ox = T_left
    for label, (rr_, ee, oyy, oxx) in (
        ("ours (fitted on the left)", (rotation, e, oy, ox)),
        ("organizers", (0.0, 1.0, 149 - C, -123)),
    ):
        At = place(at, rr_, eb[0] * ee, eb[1] * ee, oyy, oxx, hS.shape)
        Ar = place(ar, rr_, eb[0] * ee, eb[1] * ee, oyy, oxx, hS.shape)
        # right half of the AFM, on the SEM grid
        Acol = place(np.tile(np.arange(500.0), (500, 1)), rr_, eb[0] * ee, eb[1] * ee, oyy, oxx, hS.shape)
        val = np.isfinite(At) & np.isfinite(Ar) & (Acol >= 260) & fmask
        val &= ~ndi.binary_dilation(np.nan_to_num(At, nan=0) < np.nanmedian(At) - 0.08, iterations=40)
        val = ndi.binary_erosion(val, iterations=8)
        lines = []
        for s1, s2 in BANDS:
            mk = np.isfinite(At)
            u, v = bandpass(hS, fmask, s1, s2), bandpass(np.nan_to_num(At), mk, s1, s2)
            lines.append(f"{s1}-{s2}px r={pearson(u, v, val):+.3f}")
        print(
            f"[brass] validation on the right half, without inclusion, transformation {label}: "
            + " | ".join(lines)
            + f" ({val.sum()} px)"
        )
    # ceiling: retrace aligned to trace (subpixel), on the native AFM grid, without the inclusion
    from skimage.registration import phase_cross_correlation

    sh, _, _ = phase_cross_correlation(
        at - ndi.gaussian_filter(at, 20), ar - ndi.gaussian_filter(ar, 20), upsample_factor=20
    )
    ar_al = ndi.shift(ar, sh, order=1, mode="nearest")
    mA = ndi.binary_erosion(~ndi.binary_dilation(at < np.median(at) - 0.08, iterations=15), iterations=6)
    print(f"[brass] retrace->trace shift {np.round(sh, 2)} px AFM")
    for s1, s2 in ((0.6, 2.3), (2.3, 7), (7, 23)):  # same physical bands (px SEM / 1.725)
        rtt = pearson(
            bandpass(at, np.ones_like(mA), s1, s2),
            bandpass(ar_al, np.ones_like(mA), s1, s2),
            mA,
        )
        print(
            f"[brass] ceiling band {s1 * 1.725:.0f}-{s2 * 1.725:.0f} px SEM: "
            f"r(trace, aligned retrace)={rtt:+.3f} -> "
            f"ceiling for a single trace sqrt={np.sqrt(max(rtt, 0)):.3f}"
        )
    # direct detector model: [EW, NS, XX] = G [dh/dx, dh/dy], outside the inclusion, block bootstrap
    At = place(at, rotation, eb[0] * e, eb[1] * e, oy, ox, hS.shape)
    mk = np.isfinite(At) & fmask
    mk &= ~ndi.binary_dilation(np.nan_to_num(At, nan=0) < np.nanmedian(At) - 0.08, iterations=40)
    mk = ndi.binary_erosion(mk, iterations=10)
    Ab = bandpass(np.nan_to_num(At), np.isfinite(At), 1.5, 25)
    gy, gx = np.gradient(Ab)
    Y = np.stack([bandpass(v, fmask, 1.5, 25) for v in (EW, NS, XX)], -1)
    ys, xs = np.nonzero(mk)
    bl = (ys // 100) * 20 + (xs // 100)
    ub = np.unique(bl)
    Xg = np.stack([gx[mk], gy[mk]], -1)
    Yg = Y[mk]

    def fit_model(idx):
        G, *_ = np.linalg.lstsq(Xg[idx], Yg[idx], rcond=None)
        return G.T  # 3x2

    G = fit_model(np.arange(len(Xg)))
    sv = np.linalg.svd(G, compute_uv=False)
    ratios = []
    for _ in range(200):
        scale_b = rng.choice(ub, len(ub))
        idx = np.concatenate([np.nonzero(bl == b)[0] for b in scale_b])
        ratios.append(np.divide(*np.linalg.svd(fit_model(idx), compute_uv=False)[::-1]))
    R2 = 1 - ((Yg - Xg @ G.T) ** 2).sum(0) / ((Yg - Yg.mean(0)) ** 2).sum(0)
    print(f"[brass] direct model G (rows EW, NS, cross; columns d/dx, d/dy):\n{np.round(G, 4)}")
    print(
        f"[brass] R2 per channel {np.round(R2, 3)}; singular values {np.round(sv, 4)}; "
        f"ratio s2/s1 = {sv[1] / sv[0]:.3f} "
        f"(95% CI block bootstrap {np.percentile(ratios, 2.5):.3f}-{np.percentile(ratios, 97.5):.3f})"
    )
    ang = np.degrees(np.arctan2(G[:2, 1], G[:2, 0]))
    print(
        f"[brass] sensitivity direction: EW responds to slope at {ang[0]:+.0f} degrees; "
        f"NS at {ang[1]:+.0f} degrees (0 = x)"
    )

# ------------------------------------------------------------------------------------------------ eds brass
if SECTION in ("eds", "everywhere"):
    E = D / "Brass/data/Brass/EDS"
    cube = np.load(E / "eds_spectral_cube_counts.npy")
    totals = ndi.uniform_filter(cube.sum(-1), 3)
    iy, ix = np.unravel_index(np.argmin(totals), totals.shape)
    print(
        f"[eds brass] minimum of total counts (3x3 smoothed) at (row {iy}, column {ix}); "
        f"predicted landmark (23.8, 40.7); "
        f"distance {np.hypot(iy - 23.8, ix - 40.7):.1f} px EDS = "
        f"{np.hypot(iy - 23.8, ix - 40.7) * 0.444:.1f} µm"
    )
    low = totals < np.percentile(totals, 1)
    lab, n = ndi.label(low)
    for k in range(1, n + 1):
        yy, xx = np.nonzero(lab == k)
        print(f"   low count region {k}: center ({yy.mean():.1f},{xx.mean():.1f}) area {len(yy)} px")

# ------------------------------------------------------------------------------------------------ wire
if SECTION in ("wire", "everywhere"):
    W = D / "Superconducting_Wire/data/Superconducting_Wire/AFM_SEM_EDS"
    a20 = rd(W / "afm_topography_retrace_20um_500px.tif")
    tpl = ndi.zoom(a20, 1 / 3, order=1)  # 20 um on the 120 nm/px grid
    tm_ = np.ones_like(tpl, bool)
    for name, file_name, factor in (
        ("Nb", "eds_Nb_60um_1000px.tif", 0.5),
        ("Cu", "eds_Cu_60um_1000px.tif", 0.5),
        ("SE", "se_60um_4000px.tif", 0.125),
    ):
        ref = ndi.zoom(rd(W / file_name), factor, order=1)
        F = bandpass(ref, np.ones_like(ref, bool), 1.0, 20)
        for sign in (1, -1):
            r, y0, x0 = masked_ncc(
                F,
                sign * bandpass(tpl, tm_, 1.0, 20),
                np.ones_like(ref, bool),
                tm_,
                min_frac=0.99,
            )
            (pk, z) = peaks(r, y0, x0, radius=10)
            print(
                f"[wire] AFM20 x {name} (sign {sign:+d}): "
                f"best r={pk[0][0]:+.3f} at ({pk[0][1]},{pk[0][2]}) z={z:.1f}; "
                f"2nd outside the lobe r={pk[1][0]:+.3f} at ({pk[1][1]},{pk[1][2]})"
            )
    import json

    meta = json.loads(
        (D / "Superconducting_Wire/data/Superconducting_Wire/metadata/dataset_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    for c in meta["channels"]:
        if c["file"] in (
            "se_60um_4000px.tif",
            "afm_topography_retrace_20um_500px.tif",
            "afm_topography_retrace_60um_500px.tif",
            "eds_Nb_60um_1000px.tif",
        ):
            print(
                f"[wire] {c['file']}: origin ({c['region_origin_x_um']:.2f}, "
                f"{c['region_origin_y_um']:.2f}) um, field {c['scan_width_um']} x "
                f"{c['scan_height_um']} um, region '{c['region_name']}'"
            )

# ------------------------------------------------------------------------------------------------ polymer
if SECTION in ("polymer", "everywhere"):
    Pp = D / "Polymer/data/Polymer/fine_area/SEM_BSD_AFM"
    hb = rd(Pp / "bsd_height_shape_from_shading.tif")
    fm = np.isfinite(hb)
    hb = np.where(fm, hb, np.nanmedian(hb))
    at = rd(Pp / "afm_topography_trace_processed.tif")
    eb = ((22.010419845581055 / 500) / 0.04, (21.98882484436035 / 500) / 0.04)
    for name, cols in (("left half", slice(0, 250)), ("right half", slice(250, 500))):
        bm = register(
            hb,
            fm,
            at[:, cols],
            lambda b: np.ones_like(b, bool),
            eb,
            rots=(-1.0, 0.0, 1.0),
            scale_list=(0.94, 0.97, 1.0, 1.03, 1.06, 1.09),
        )
        r, rotation, e, oy, ox, seg, z = bm
        print(
            f"[polymer] fit with AFM {name}: r={r:+.3f} z={z:.1f} "
            f"rot {rotation:+.1f} scale x{e:.2f} origin "
            f"({oy},{ox - int(round(cols.start * eb[1] * e))}); "
            f"2nd peak outside the lobe r={seg[0]:+.3f}"
        )
