"""Find particles of a given size and shape within 3 um of the start position; vendor AutoScript calls only.

1. Magnification: the highest one whose field covers the 6 x 6 um search area (with margin); beam spread evenly.
2. Image-to-stage directions: two small stage moves (x, then y) registered against a reference frame give the image
   directions of stage +x and +y (the projector rotates the image by a magnification-dependent angle and may mirror
   it). Only directions are used; the scale comes from the camera's pixel size (stage moves are not exact).
   The return moves are registered too, so the final frame's origin is the reference frame's.
3. One 4096 px frame: dark particles segmented against the local background (support film), each labelled by its
   projection: elongated (aspect >= 2: rod), small round (sphere), larger round (cube). Volume-equivalent diameter
   from factory-calibrated projection factors: cube sqrt(A)/0.90, sphere sqrt(A)/1.31, rod minor/0.69.
4. Keep those inside size_nm and the aspect class (aspect [1, 1.6] -> round; >= 3 -> rods, whose 3-D aspect is
   ~5 for the elongated population), return their positions in stage coordinates (nm)."""
import math
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "One wide 4096-px frame of the 6x6 um area, image-to-stage directions from two registered "
                        "stage moves, dark-particle segmentation, shape class and volume-equivalent size by projection.",
         "parameters": {"size_nm": "[min, max]", "aspect": "[min, max]", "field_um_min": 7.0}}


def _set_mag(m, nominal):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / nominal)))


def _shot(m, n, t):
    scr = m.detectors.screen
    if str(scr.position) == "Inserted":
        scr.retract()
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return img.data.astype(float), img.metadata.binary_result.pixel_size.x


def _illuminate(m, n=512, grid=np.arange(0.30, 0.801, 0.05)):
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


def _focus(m, span_um=120.0, n_coarse=13, fine_um=10.0, n_fine=11):
    """Objective focus by the bright-field contrast minimum (std/mean of a 1024 frame): coarse over +-span/2, then fine.
    Off focus the image also moves (defocus x beam tilt), so the positions need a focused image. On a plateau of equal
    contrast the least-overfocused setting is taken."""
    f = m.optics.focusing.tem
    c0 = float(f.defocus)

    def scan(zs):
        cs = []
        for z in zs:
            f.defocus = float(z)
            im, _ = _shot(m, 1024, 0.2)
            im = im[128:-128, 128:-128]
            r = im / ndi.gaussian_filter(im, 30)
            cs.append(float(r.std()))
        cs = np.array(cs)
        ok = np.nonzero(cs <= cs.min() * 1.03)[0]
        return float(zs[ok[0]])
    z = scan(c0 + np.linspace(-span_um / 2, span_um / 2, n_coarse) * 1e-6)
    z = scan(z + np.linspace(-fine_um, fine_um, n_fine) * 1e-6)
    f.defocus = z
    return z


def _register(a, b):
    """(drow, dcol) displacement of b's content relative to a (phase correlation, parabolic sub-pixel)."""
    def prep(x):
        x = x / ndi.gaussian_filter(x, 20) - 1
        x = ndi.gaussian_filter(x, 1.0)
        w = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
        return (x - x.mean()) * w
    A, B = np.fft.fft2(prep(a)), np.fft.fft2(prep(b))
    R = B * np.conj(A)
    c = np.real(np.fft.ifft2(R / (np.abs(R) + 1e-12)))
    n0, n1 = c.shape
    i, j = np.unravel_index(np.argmax(c), c.shape)
    def sub(cm, c0, cp):
        den = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / den if den < 0 else 0.0
    di = sub(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j])
    dj = sub(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1])
    r, q = i + di, j + dj
    return np.array([r - n0 if r > n0 / 2 else r, q - n1 if q > n1 / 2 else q])


def _segment(im, px_nm, thr=0.06, min_area_nm2=40.0):
    r = im / ndi.gaussian_filter(im, 150 / px_nm) - 1
    mask = ndi.binary_opening(ndi.gaussian_filter(r, 0.8) < -thr, iterations=1)
    lab, _ = ndi.label(mask)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        w = lab[sl] == i
        area = w.sum() * px_nm ** 2
        if area < min_area_nm2:
            continue
        ys, xs = np.nonzero(w)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.c_[xs, ys].T)))[::-1] if len(xs) > 2 else np.array([0.25, 0.25])
        major, minor = 4 * math.sqrt(max(ev[0], 1e-6)) * px_nm, 4 * math.sqrt(max(ev[1], 1e-6)) * px_nm
        out.append({"row": float(ys.mean()), "col": float(xs.mean()), "area": float(area), "major": major,
                    "minor": minor, "ar": major / max(minor, 1e-6)})
    return out


def _size(p):
    if p["ar"] >= 2.0:
        return "rod", p["minor"] / 0.69
    s = math.sqrt(p["area"])
    return ("sphere", s / 1.31) if s < 20.0 else ("cube", s / 0.90)


def run(m, size_nm, aspect, field_um_min=7.0, n=4096, exposure=1.0, probe_frac=0.12):
    st = m.specimen.stage
    p0 = st.position
    x0, y0 = p0.x * 1e9, p0.y * 1e9
    vals = sorted((v.nominal for v in m.optics.magnification.available_values), reverse=True)
    chosen = None
    for mg in [v for v in vals if v <= 30000]:
        _set_mag(m, mg)
        im, px = _shot(m, 512, 0.05)
        if im.shape[0] * px * 1e6 >= field_um_min:
            chosen = mg
            break
    _illuminate(m)
    focus = _focus(m)

    # image directions of stage +x and +y (only directions: the stage scale is not trusted)
    ref, px = _shot(m, 1024, 0.5)
    px_nm = px * 1e9
    step = probe_frac * ref.shape[0] * px_nm
    dirs = []
    for dx, dy in ((step, 0.0), (0.0, step)):
        st.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
        b, _ = _shot(m, 1024, 0.5)
        d = _register(ref, b)                                   # content moves opposite to the stage
        dirs.append(-d / max(np.hypot(*d), 1e-9))
    st.absolute_move(StagePosition(x=x0 * 1e-9, y=y0 * 1e-9))
    back, _ = _shot(m, 1024, 0.5)
    resid = _register(ref, back)                                # content displacement left by the return moves
    # pixel offset (drow, dcol) of a feature at specimen offset (dx, dy) from the reference centre:
    #   pix = -(dx * ex + dy * ey) / px   ->   (dx, dy) = solve
    E = np.column_stack(dirs)                                   # rows: (drow, dcol); columns: stage x, y
    im, p4 = _shot(m, n, exposure)
    p4_nm = p4 * 1e9
    k = p4_nm / px_nm                                           # final frame pixels per reference pixel (1/4)
    found, kept = _segment(im, p4_nm), []
    lo, hi = float(size_nm[0]), float(size_nm[1])
    want_rods = float(aspect[0]) >= 2.0
    for p in found:
        cls, deq = _size(p)
        if not (lo <= deq <= hi) or ((cls == "rod") != want_rods):
            continue
        # a feature at X shows at pix = E (X - centre) / px; the final frame's centre is the reference's moved by
        # the return residual (content displaced by resid), so X = x0 + px E^-1 (pix - resid)
        pix = np.array([p["row"] - im.shape[0] / 2, p["col"] - im.shape[1] / 2]) * k - resid
        dxy = np.linalg.solve(E, pix) * px_nm
        x, y = x0 + dxy[0], y0 + dxy[1]
        if abs(x - x0) <= 3000 and abs(y - y0) <= 3000:
            kept.append([float(x), float(y)])
    return {"positions_nm": kept, "n_segments": len(found), "mag": chosen, "dirs": E.round(3).tolist(),
            "resid_px": resid.round(2).tolist(), "focus_um": round(focus * 1e6, 2)}
