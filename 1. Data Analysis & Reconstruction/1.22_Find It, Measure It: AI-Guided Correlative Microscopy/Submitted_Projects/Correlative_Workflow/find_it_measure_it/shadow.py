"""Registration of EDS to the SEM of the brass sample using the pit shadow.

The pit blocks X-rays on their way to the detector: the lowest-count region is displaced from it, toward the detector,
by depth / tan(take-off angle). The search finds the shadow; a ring prior gives the radius of this displacement and the
composition (BSD vs. Zn/(Cu+Zn)) decides the direction.
"""

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.imaging import peak_width, masked_ncc, peaks, subpixel, peak_z
from find_it_measure_it.core import Channel, Scene, Transform

SINGLE_ESTIMATE_MARGIN_UM = 0.444  # one EDS pixel, in quadrature with the peak width: single estimate
TAKEOFF_ANGLES_DEG = (25.0, 45.0)  # stated assumption: metadata includes neither take-off angle nor azimuth
KA_KEV = {"Cu": 8.048, "Zn": 8.638}
HALF_WINDOW_KEV = 0.10
PIT_DILATION_PX = 40  # SEM px around the pit, excluded from the composition comparison


def shadow_ring_um(depth_um: float, takeoff_angles_deg=TAKEOFF_ANGLES_DEG) -> tuple[float, float]:
    """Minimum and maximum prior radii: depth / tan(angle), from the largest angle to the smallest."""
    a_max, a_min = np.radians(max(takeoff_angles_deg)), np.radians(min(takeoff_angles_deg))
    return float(depth_um / np.tan(a_max)), float(depth_um / np.tan(a_min))


def _smooth(c: Channel, sigma: float) -> np.ndarray:
    return ndi.gaussian_filter(np.where(c.mask, c.data, np.median(c.data[c.mask])), sigma)


def _pit(se: Channel) -> np.ndarray:
    """The pit in the SE channel: the largest region below the 1.5th percentile of the image smoothed with σ = 2 px."""
    g = _smooth(se, 2)
    labels, n = ndi.label(g < np.percentile(g[se.mask], 1.5))
    return labels == 1 + np.argmax(ndi.sum(np.ones_like(g), labels, range(1, n + 1)))


def register_eds_by_shadow(scene: Scene, rng: np.random.Generator) -> Transform:
    """EDS to SEM registration by translation only: the same beam scans both, with the scale from metadata.
    - The shadow comes from the correlation between the count deficit and the SE pit,
      in the footprint of each EDS pixel.
    - The pit depth comes from AFM. The direction is the one of the ring that best matches BSD to
      Zn/(Cu+Zn), outside the pit.
    - Agreement: 4 × 4 blocks of composition on the EDS grid, each with its own local displacement.
      The direction is chosen on blocks of one parity and evaluated on those of the other, and vice versa.
    rng stays because of the plan signature: nothing here is drawn."""
    bsd, cube, afm = scene.channels["bsd_composition"], scene.channels["eds_cube"], scene.channels["afm_trace"]
    ps, pe = np.array(bsd.px_um), np.array(cube.px_um)
    pit = _pit(scene.channels["se"])
    depth = float(np.median(afm.data[afm.mask]) - _smooth(afm, 2).min())
    r0, r1 = shadow_ring_um(depth)
    side = tuple(np.round(pe / ps).astype(int))
    footprint = lambda a: ndi.uniform_filter(a, size=side)  # average over the footprint of one EDS pixel

    n = tuple(((np.array(pit.shape) - 1) * ps / pe).astype(int) + 1)
    template = ndi.map_coordinates(footprint(pit.astype(float)), np.indices(n) * (pe / ps)[:, None, None], order=1)
    r = masked_ncc(-cube.data.sum(-1), template, cube.mask, np.ones(n, bool), 0.6)
    y0, x0 = -(n[0] - 1), -(n[1] - 1)
    (py, px, pr), (_, _, r2) = peaks(r, y0, x0, radius=6, n=2)
    width_px = peak_width(r, py - y0, px - x0)
    b_shadow = -(np.array([py, px]) + subpixel(r, py - y0, px - x0)) * pe  # µm in SEM = µm in EDS + b

    cu, zn = (cube.data[..., np.abs(cube.energy_kev - KA_KEV[e]) < HALF_WINDOW_KEV].sum(-1) for e in ("Cu", "Zn"))
    fz = np.where(cu + zn > 0, zn / np.maximum(cu + zn, 1), np.nan)
    valid = bsd.mask & ~ndi.binary_dilation(pit, iterations=PIT_DILATION_PX)
    total, weight = footprint(np.where(valid, bsd.data, 0.0)), footprint(valid.astype(float))

    def bsd_on_eds(b):
        c = (np.indices(fz.shape) * pe[:, None, None] + b[:, None, None]) / ps[:, None, None]
        v, w = (ndi.map_coordinates(a, c, order=1, cval=0.0) for a in (total, weight))
        return np.where(w > 0.99, v / np.maximum(w, 1e-9), np.nan)

    def corr(b, region):
        B = bsd_on_eds(b)
        m = np.isfinite(B) & np.isfinite(fz) & region
        return np.corrcoef(B[m], fz[m])[0, 1]

    # angle from +x, rotating toward +y
    ring = [
        (radius, ang, b_shadow + radius * np.array([np.sin(np.radians(ang)), np.cos(np.radians(ang))]))
        for radius in (r0, (r0 + r1) / 2, r1)
        for ang in range(0, 360, 15)
    ]
    choose = lambda region: max(ring, key=lambda c: corr(c[2], region))

    B0 = bsd_on_eds(b_shadow)
    ok = np.isfinite(B0) & np.isfinite(fz)
    R = int(np.ceil(r1 / pe.mean() + 2 * width_px))  # the whole ring plus two shadow peak widths
    ys, xs = np.nonzero(ok)
    i0, j0 = int(ys.min()), int(xs.min())
    hy, wx = (int(ys.max()) + 1 - i0) // 4, (int(xs.max()) + 1 - j0) // 4
    blocks, region = [], {True: np.zeros_like(ok), False: np.zeros_like(ok)}
    for i in range(4):
        for j in range(4):
            sy, sx = slice(i0 + i * hy, i0 + (i + 1) * hy), slice(j0 + j * wx, j0 + (j + 1) * wx)
            mk = ok[sy, sx]
            if mk.mean() < 0.5:
                continue
            win = (slice(max(0, sy.start - R), sy.stop + R), slice(max(0, sx.start - R), sx.stop + R))
            rb = masked_ncc(np.nan_to_num(fz[win]), np.where(mk, B0[sy, sx], 0.0), np.isfinite(fz[win]), mk, 0.95)
            a0, c0 = -(mk.shape[0] - 1), -(mk.shape[1] - 1)
            ((qy, qx, _),) = peaks(rb, a0, c0, n=1)
            o = np.array([qy + win[0].start - sy.start, qx + win[1].start - sx.start]) + subpixel(rb, qy - a0, qx - c0)
            is_even = (i + j) % 2 == 0
            region[is_even][sy, sx] = True
            # the displacement is the correction to b_shadow that the block requests, in SEM µm
            blocks.append(
                {
                    "lines": [sy.start, sy.stop],
                    "columns": [sx.start, sx.stop],
                    "is_even": is_even,
                    "shift_um": (-o * pe).tolist(),
                    "sigma_um": float(
                        np.hypot(peak_width(rb, qy - a0, qx - c0) * pe.mean(), SINGLE_ESTIMATE_MARGIN_UM)
                    ),
                }
            )
    for p in (True, False):
        b_p = choose(region[p])[2]
        for bl in blocks:
            if bl["is_even"] != p:
                bl["agrees"] = bool(np.hypot(*(b_shadow + bl["shift_um"] - b_p)) <= 2 * bl["sigma_um"])
    radius, ang, b = choose(np.ones_like(ok))

    width_um = width_px * float(pe.mean())
    cov = np.zeros((6, 6))
    cov[2, 2] = cov[5, 5] = width_um**2 + SINGLE_ESTIMATE_MARGIN_UM**2
    diag = {
        "physics": "pit shadow",
        "z": peak_z(r, pr),
        "z_runner_up": peak_z(r, r2),
        "z_halves": None,
        "half_difference_um": None,  # single estimate: no halves
        "width_um": width_um,
        "block_agreement": float(np.mean([bl["agrees"] for bl in blocks])),
        "single_estimate": True,
        "margin_um": SINGLE_ESTIMATE_MARGIN_UM,
        "depth_um": depth,
        "ring_um": [r0, r1],
        "takeoff_angles_deg": list(TAKEOFF_ANGLES_DEG),
        "radius_um": float(radius),
        "direction_deg": float(ang),
        "r_bsd_zn": float(corr(b, np.ones_like(ok))),
        "b_shadow_um": b_shadow.tolist(),
        "blocks": blocks,
    }
    return Transform("bsd_composition", "eds_cube", np.c_[np.eye(2), b], cov, diag)
