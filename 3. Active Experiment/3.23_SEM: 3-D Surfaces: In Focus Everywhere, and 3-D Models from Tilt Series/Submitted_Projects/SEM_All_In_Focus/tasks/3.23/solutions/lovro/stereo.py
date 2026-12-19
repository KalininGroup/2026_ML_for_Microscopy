"""Height from stage-tilt stereo for the S2 paper tasks.

Geometry (mlm3.sem.api.view_to_region, region_view): the S2 field sits at the tilt pivot (the centre of the stub
surface). A specimen point (x, y, z) (stage axes, z up from the stub surface) is seen at tilt T at chamber
position (x, y cos T - z sin T). Chamber (A, B) and image (U right, V up) differ by the calibrated scan angle phi
(image_angle_deg). So after resampling both frames on a grid in (A, B), with the tilted frame's B scaled by 1 / cos T,
the two views differ only along B, by z tan T: a rectified stereo pair whose disparity is the height.
"""
import math
import numpy as np
import cv2


def rect_grid(shape, phi_deg, margin=0):
    """Rectified grid (rows: A, columns: B) covering the frame, in pixels; returns A, B (pixel units) of every
    rectified sample."""
    H, W = shape
    ph = math.radians(phi_deg)
    U = np.array([-W / 2, W / 2, W / 2, -W / 2]); V = np.array([-H / 2, -H / 2, H / 2, H / 2])
    A = math.cos(ph) * U - math.sin(ph) * V; B = math.sin(ph) * U + math.cos(ph) * V
    a0, a1 = A.min() - margin, A.max() + margin; b0, b1 = B.min() - margin, B.max() + margin
    a = np.arange(math.floor(a0), math.ceil(a1) + 1, dtype=np.float64)
    b = np.arange(math.floor(b0), math.ceil(b1) + 1, dtype=np.float64)
    return np.meshgrid(a, b, indexing="ij")


def chamber_to_pix(A, B, shape, phi_deg):
    H, W = shape
    ph = math.radians(phi_deg)
    U = math.cos(ph) * A + math.sin(ph) * B
    V = -math.sin(ph) * A + math.cos(ph) * B
    return U + W / 2 - 0.5, H / 2 - 0.5 - V            # col, row


def pix_to_chamber(col, row, shape, phi_deg):
    H, W = shape
    ph = math.radians(phi_deg)
    U = col - W / 2 + 0.5; V = H / 2 - 0.5 - row
    return math.cos(ph) * U - math.sin(ph) * V, math.sin(ph) * U + math.cos(ph) * V


def rectify(img, phi_deg, tilt_deg, Ag, Bg):
    """Resample a frame on the rectified grid; a tilted frame with B scaled by cos T. Returns image and validity."""
    c = math.cos(math.radians(tilt_deg))
    col, row = chamber_to_pix(Ag, Bg * c, img.shape, phi_deg)
    out = cv2.remap(img.astype(np.float32), col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    ok = (col >= 0) & (col <= img.shape[1] - 1) & (row >= 0) & (row <= img.shape[0] - 1)
    return out, ok


def sgbm(left, right, dmin, ndisp, block=7, p1=8, p2=48, uniq=5, mode=cv2.STEREO_SGBM_MODE_HH, speckle=200):
    """OpenCV semi-global matching on uint8 images; disparity d = x_left - x_right (float, NaN where invalid)."""
    nd = int(math.ceil(ndisp / 16.0) * 16)
    m = cv2.StereoSGBM_create(minDisparity=int(dmin), numDisparities=nd, blockSize=block, P1=p1 * block * block,
                              P2=p2 * block * block, disp12MaxDiff=2, uniquenessRatio=uniq,
                              speckleWindowSize=speckle, speckleRange=2, preFilterCap=31, mode=mode)
    d = m.compute(left, right).astype(np.float32) / 16.0
    d[d < dmin] = np.nan
    return d


def to8(x, ok):
    v = x[ok]
    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
    y = np.clip((x - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    y[~ok] = 0
    return y


def stereo_height(ref, tilted, tilt_deg, phi_deg, px_um, zmin_um, zmax_um, **kw):
    """Height (um, from the stub surface, the pivot height) of every pixel of the tilt-0 frame ``ref`` from one
    tilted frame, by SGBM on the rectified pair. NaN where no match. Positive tilt: d = z tan T / px."""
    Ag, Bg = rect_grid(ref.shape, phi_deg)
    L, okL = rectify(ref, phi_deg, 0.0, Ag, Bg)
    R, okR = rectify(tilted, phi_deg, tilt_deg, Ag, Bg)
    t = math.tan(math.radians(abs(tilt_deg)))
    d0, d1 = zmin_um * t / px_um, zmax_um * t / px_um
    L8, R8 = to8(L, okL), to8(R, okR)
    if tilt_deg > 0:
        d = sgbm(L8, R8, math.floor(d0) - 2, d1 - d0 + 4, **kw)
    else:                                       # z tan|T| is now x_right - x_left: flip the columns
        d = sgbm(L8[:, ::-1].copy(), R8[:, ::-1].copy(), math.floor(d0) - 2, d1 - d0 + 4, **kw)[:, ::-1]
    d[~okL] = np.nan
    z_rect = d * px_um / t
    # back to the frame's pixels
    H, W = ref.shape
    rr, cc = np.mgrid[:H, :W].astype(np.float64)
    A, B = pix_to_chamber(cc, rr, ref.shape, phi_deg)
    i = (A - Ag[0, 0]).astype(np.float32); j = (B - Bg[0, 0]).astype(np.float32)
    z = cv2.remap(z_rect, j, i, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return z
