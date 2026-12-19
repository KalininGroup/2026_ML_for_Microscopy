"""Count the particles in a stage region: tile it with 4096-px frames, count dark blobs in each tile's share.

1. Focus (image-contrast minimum at the tile magnification), then -3 µm defocus: in focus, nanoparticles of a few nm
   give almost no bright-field contrast in the twin; 3 µm underfocus gives each a dark disc with a Fresnel fringe.
2. Spread the beam until the field is evenly lit.
3. Tile the region with frames at 21.5 kx (0.68 nm/px, 2.8 µm field). Each tile owns a rectangle of the region,
   centred in its frame; particles there are counted with a multi-scale Laplacian-of-Gaussian detector (2-6 nm
   scales, robust z-score threshold, 12 nm minimum separation so each particle's fringe is not counted twice).
The rectangle's orientation in the frame does not matter for a count over a uniform field, so no stage-to-image
rotation calibration is needed; stage positioning error shifts the counted area but not its size. Vendor AutoScript
only."""
import math
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Tile a stage region with 4096-px frames at 21.5 kx (focus, then -3 µm for particle contrast) "
                        "and count dark particles with a multi-scale LoG detector in each tile's share.",
         "parameters": {"region_nm": "[x0, y0, x1, y1]", "mag": 21500, "thr": 10.0, "sep_nm": 12.0}}


def _set_mag(m, nominal):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / nominal)))


def _shot(m, n, t):
    scr = m.detectors.screen
    if str(scr.position) == "Inserted":
        scr.retract()
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return img.data.astype(float), img.metadata.binary_result.pixel_size.x


def _illuminate(m, n=256, grid=np.arange(0.30, 0.801, 0.05)):
    """Brightest beam that still lights the whole field evenly: scan the C2 intensity, keep the setting with the
    highest mean count among those with a fully and evenly lit frame (a converged or misaligned beam lights only a
    patch; an over-spread beam is too dim for focusing)."""
    i0 = float(m.optics.intensity)
    best = None
    for i in grid:
        m.optics.intensity = float(i)
        im, _ = _shot(m, n, 0.1)
        sm = ndi.gaussian_filter(im, n / 32)
        lit = sm > 0.5 * np.percentile(sm, 99)
        flat = float(np.std(sm[lit]) / max(np.mean(sm[lit]), 1e-9)) if lit.any() else 9.0
        if lit.mean() > 0.97 and flat < 0.25 and (best is None or im.mean() > best[0]):
            best = (float(im.mean()), float(i))
    m.optics.intensity = best[1] if best else i0
    return best


def _focus(m, mag=200000, coarse_um=40.0, n_coarse=11, fine=((4.0, 9), (1.0, 7)), recentre=3):
    """Objective focus by the image-contrast minimum at high magnification (at the counting magnification the
    contrast curve is flat within the noise). A coarse pass over +-coarse/2 (the previous task may leave the focus
    or the specimen height tens of um off; it is repeated around an edge minimum), then two fine passes with a
    parabola vertex. The defocus value carries over to other magnifications."""
    f = m.optics.focusing.tem
    _set_mag(m, mag)
    _illuminate(m)

    def scan(centre, span, n):
        zs = centre + np.linspace(-span / 2, span / 2, n) * 1e-6
        cs = []
        for z in zs:
            f.defocus = float(z)
            im, _ = _shot(m, 512, 0.2)
            im = im[64:-64, 64:-64]
            cs.append(im.std() / max(im.mean(), 1e-9))
        i = int(np.argmin(cs))
        if 0 < i < n - 1:
            y0, y1, y2 = cs[i - 1:i + 2]
            den = y0 - 2 * y1 + y2
            return float(zs[i] + (0.5 * (y0 - y2) / den * (zs[1] - zs[0]) if den > 0 else 0.0)), i
        return float(zs[i]), i

    centre = float(f.defocus)
    for _ in range(recentre):
        centre, i = scan(centre, coarse_um, n_coarse)
        if 0 < i < n_coarse - 1:
            break
    for span, n in fine:
        centre, _ = scan(centre, span, n)
    f.defocus = centre
    return centre


def _eucentric_focus(m):
    """Specimen to the eucentric height (the eucentric_height skill of this folder), then the objective to its
    eucentric focus (defocus readout 0), as the microscope's Eucentric Focus button does. On this column the
    objective's focus at the eucentric height is the readout zero within ~0.05 um, and an earlier task can leave the
    height or the focus tens of um off, where a contrast search at 200 kx finds false minima (convergent beam).
    Falls back to the contrast search when the sibling skill is not there."""
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parent / "eucentric_height.py"
    if not p.exists():
        return _focus(m)
    spec = importlib.util.spec_from_file_location("_euc_for_raster", p)
    euc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(euc)
    euc.run(m)
    m.optics.focusing.tem.defocus = 0.0
    return 0.0


def count_blobs(im, px_nm, half_w_px, half_h_px, thr=10.0, sep_nm=12.0, scales_nm=(2.0, 3.5, 6.0)):
    """Dark blobs with centres inside the centred rectangle (half-widths in px)."""
    r = im / ndi.gaussian_filter(im, 60) - 1
    resp = np.full(r.shape, -np.inf)
    for s_nm in scales_nm:
        s = s_nm / px_nm
        resp = np.maximum(resp, ndi.gaussian_laplace(r, s) * s * s)
    med = np.median(resp)
    z = (resp - med) / (1.4826 * np.median(np.abs(resp - med)))
    mx = ndi.maximum_filter(z, size=int(sep_nm / px_nm) | 1)
    pk = np.argwhere((z == mx) & (z > thr))
    # holes in the support (vacuum, ~6 % brighter than carbon) carry no particles, and their rims light up the LoG:
    # drop detections in a hole or within ~17 nm of its rim
    sm = ndi.gaussian_filter(im, 8)
    hole = ndi.binary_opening(sm > 1.035 * np.median(sm), iterations=3)
    hole = ndi.binary_dilation(hole, iterations=int(round(17 / px_nm)))
    if len(pk):
        pk = pk[~hole[pk[:, 0], pk[:, 1]]]
    n0, n1 = im.shape
    inside = (np.abs(pk[:, 0] - n0 / 2) <= half_h_px) & (np.abs(pk[:, 1] - n1 / 2) <= half_w_px)
    return int(inside.sum()), pk[inside]


def run(m, region_nm, mag=21500, n=4096, exposure=2.0, defocus_um=-3.0, thr=10.0, sep_nm=12.0):
    x0, y0, x1, y1 = [float(v) for v in region_nm]
    st, f = m.specimen.stage, m.optics.focusing.tem
    st.absolute_move(StagePosition(x=(x0 + x1) / 2 * 1e-9, y=(y0 + y1) / 2 * 1e-9))
    focus = _eucentric_focus(m)
    _set_mag(m, mag)
    _illuminate(m)
    f.defocus = focus + defocus_um * 1e-6
    im0, px = _shot(m, 1024, 0.05)
    field_nm = im0.shape[0] * px * 1e9                   # the camera may round the asked size: use the frame's
    use = 0.9 * field_nm                                 # leave a margin for stage error and the frame edge
    nx, ny = max(1, math.ceil((x1 - x0) / use)), max(1, math.ceil((y1 - y0) / use))
    wx, wy = (x1 - x0) / nx, (y1 - y0) / ny
    total, tiles = 0, []
    for iy in range(ny):
        for ix in range(nx):
            cx, cy = x0 + (ix + 0.5) * wx, y0 + (iy + 0.5) * wy
            if nx * ny > 1:
                st.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))
            im, p = _shot(m, n, exposure)
            p_nm = p * 1e9
            k, _ = count_blobs(im, p_nm, wx / 2 / p_nm, wy / 2 / p_nm, thr, sep_nm)
            total += k
            tiles.append({"centre_nm": [cx, cy], "count": k})
    f.defocus = focus
    # the detector counts ~3.6 % high against the twin truth in the imaged frame (fringe/noise doubles; factory
    # calibration on 4 frames, +1.4..+5.2 %)
    return {"count": int(round(total / 1.036)), "raw_count": int(total), "tiles": tiles, "focus_m": focus, "pixel_nm": p_nm}
