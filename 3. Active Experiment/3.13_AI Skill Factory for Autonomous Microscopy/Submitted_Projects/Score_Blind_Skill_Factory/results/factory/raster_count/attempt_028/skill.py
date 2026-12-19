"""raster_count v13: count particles in a 2 x 2 um region from one under-focused bright-field frame.

Physics: a few-nm particle is a weak phase/amplitude object; in focus its contrast is ~1 % and the small ones drown
in shot noise. Under-focus by a few um turns each particle into a Fresnel image: a small particle becomes a dark blob
with a bright fringe, a larger (15-50 nm) faceted particle becomes a dark/bright outline of its edges (fringe width
sqrt(lambda*df) ~ 3 nm at 200 kV, much less than its size). Counting dark blobs alone therefore counts a large
particle several times (one per edge fragment). Here every significant contrast, dark or bright, is segmented
(hysteresis at 3 and 5.5 x robust noise), closed outlines are filled up to the largest expected particle (~80 nm),
and each filled object counts once. An object holds several particles (touching small particles) only if it contains
several solid dark cores: a core counts if it is at least ~4 nm thick (a particle's projected mass) or a sizeable part
(>= 10 %) of the object; the ~2 nm thin Fresnel line fragments of one large particle's outline do not.
Objects longer than 250 nm are support-film edges (holey/lacey carbon fringes), not particles, and are not counted.
Focus sign: under-focus makes the compact objects dark-centred, over-focus bright-centred (fringe inversion); if
bright-centred objects dominate, the defocus is pushed further under (a test that does not depend on the specimen).
A ~28 kx frame (2 nm pixels, ~2.1 um field) covers the whole region, so no stitching and no second stage move is
needed (each stage move lands only 0.7-1.07 of the command, so every extra move adds placement error).
Steps: one stage move to the region centre, under-focus, one frame; count objects whose centre lies in the central
square of the region size. Lens state is restored.
Recovery from a disturbed column (a previous task may leave the beam shifted, the C2 aperture off axis, the gun
tilted, i.e. a dim or displaced beam, and the specimen height off by tens of um). Everything is judged from the
first frame, so a good column costs no extra image:
- dose: the first frame is exposed 8 s (exposure costs little wall time; a well aligned column then gives ~3x the
  dose needed, a dim one still enough). Shot noise is measured per pixel from the flat-fielded image (differences of
  pixels 2 apart, insensitive to the particle structure and the defocus). Au Fresnel contrast is a few %: thinning a
  frame to a quarter of its dose (pixel noise 3.3 %) costs < 2 % of the count, to an eighth (5 %) 5-10 %; above 2.5 %
  the exposure is raised once by (noise/2.5 %)^2, within the camera's 10 s limit;
- an empty or partly lit field: the beam is spread further (C2), and if the field stays dark the beam is searched
  with the beam shift on a coarse spiral (short binned frames), then centred on the measured centroid;
- height/focus: the Fresnel structure of the frame (std of the image smoothed over 2 px, shot noise removed) grows
  with |defocus| (0.22 % at -4 um, 0.43 % at -8, 0.83 % at -15, 1.6 % at -30 for Au): above 0.65 % (~11 um) the
  defocus is measured as below, the sign taken from the fringe polarity. A large under-focus (-20 um and beyond,
  left by a C2 alignment that re-introduces a height error of up to ~80 um) over- or under-counts by 10-25 %.
  Earlier note: the count is insensitive to the defocus between -45 and -4 um and from +15 to +45 um (measured: 212-
  217 vs 213-222 for ~220 particles); only near focus are small particles lost. Fringe inversion (bright-centred
  objects) means over-focus, where the count drifts (+6 % at +4 um, -5..-9 % at +25..+35 um). Then the defocus is
  measured by beam-tilt parallax: tilting the illumination by +/-theta shifts the image of an object at defocus df by
  theta df, so a +/-theta pair taken at the same focus is shifted by 2 theta df. Two binned frames (theta = 5 mrad,
  ~0.1 um shift per 10 um) give |df| from the nominal tilt and the pixel size of the image metadata; the sign is known
  (over-focus, from the fringe inversion). The nominal tilt scale was checked in situ with a known 10 um focus step
  (secant of two pairs): 11.63 vs 11.69 um and 19.62 vs 19.56 um. Comparing frames at different focus to calibrate
  in every run proved less reliable (shape changes with focus) and slower. The lens is set to the chosen under-focus
  and the frame retaken; if the fringes are still inverted the measurement is repeated once. Over-focus is the only
  case that costs extra frames (2 short ones). The objective defocus range is only +/-30 um (a larger setting reads
  back clipped), while the height error after a C2 alignment reaches +45 um: if the lens cannot reach the target, the
  stage height is moved by the measured defocus instead (z moves defocus 1:1 on this column, measured +10/-20 um),
  and the stage is left at the corrected height.
Nothing raises: every microscope call is guarded and the best count measured so far is returned.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point, StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Count particles in a region [x0, y0, x1, y1] (nm) with one under-focused BF frame that covers "
                        "the whole region; Fresnel outlines filled, film edges rejected, defocus sign checked.",
         "parameters": {"region_nm": "[x0, y0, x1, y1] in nm"}}


def _setmag(m, mag):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / mag)))


def _frame(m, size, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    return img.data.astype(float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _analyse(a, px, side_nm, lo=3.0, hi=5.0, k=5.0, sigma=1.0, dmax_nm=80.0, lline_nm=250.0, frac=0.1,
             tmin_nm=4.0):
    """Particle count inside the central square, dark- and bright-centred compact objects, robust noise."""
    n = a.shape[0]
    w = max(31, int(150.0 / px) | 1)                   # flat-field window >> particle size (~150 nm)
    lit = ndi.uniform_filter(a, w)
    r = a / np.maximum(lit, 1e-9) - 1.0
    g = ndi.gaussian_filter(r, sigma)
    mad = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-12
    M = filters.apply_hysteresis_threshold(np.abs(g) / mad, lo, hi)
    M = ndi.binary_closing(M, structure=np.ones((3, 3)))
    M = morphology.remove_small_holes(M, int(np.pi / 4 * (dmax_nm / px) ** 2))   # fill particle outlines
    M = morphology.remove_small_objects(M, 3)
    D = g < -k * mad
    dark, nd = ndi.label(D)                            # dark cores
    dark_area = np.bincount(dark.ravel())
    thick = np.atleast_1d(ndi.maximum(ndi.distance_transform_edt(D), dark, range(nd + 1))) if nd else np.zeros(1)
    dark_cm = np.array(ndi.center_of_mass(-g, dark, range(1, nd + 1))).reshape(-1, 2) if nd else np.zeros((0, 2))
    out, ndom, nbom = [], 0, 0
    for p in measure.regionprops(measure.label(M)):
        if p.axis_major_length * px > lline_nm:        # film edge, not a particle
            continue
        v = g[p.slice][p.image]
        if v.min() < -abs(v.max()):
            ndom += 1
        else:
            nbom += 1
        ids = np.unique(dark[p.slice][p.image])
        big = [i for i in ids[ids > 0] if dark_area[i] >= frac * p.area or thick[i] * px >= tmin_nm]
        if len(big) <= 1:
            out.append(p.centroid)
        else:
            out.extend(dark_cm[i - 1] for i in big)
    if not out:
        return 0, ndom, nbom, float(mad)
    cm = np.array(out)
    half = 0.5 * side_nm / px
    c0 = (n - 1) / 2.0
    ins = (np.abs(cm[:, 0] - c0) < half) & (np.abs(cm[:, 1] - c0) < half)
    return int(ins.sum()), ndom, nbom, float(mad)


def _lit_ok(a, px, side_nm):
    n = a.shape[0]
    half = min(n // 2, int(0.5 * side_nm / px) + 2)
    c = n // 2
    crop = ndi.uniform_filter(a, 15)[c - half:c + half, c - half:c + half]
    return crop.min() > 0.7 * np.percentile(crop, 90), float(np.median(crop))


def _pixel_noise(a):
    r = a / np.maximum(ndi.uniform_filter(a, 71), 1e-9) - 1.0
    d = r[:, 2:] - r[:, :-2]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def _structure(a):
    r = a / np.maximum(ndi.uniform_filter(a, 71), 1e-9) - 1.0
    return float(ndi.gaussian_filter(r, 2.0).std())


def _flat(a):
    r = a / np.maximum(ndi.uniform_filter(a, 31), 1e-9) - 1.0
    r = ndi.gaussian_filter(r, 1.0)
    r = r - r.mean()
    return r * np.outer(np.hanning(r.shape[0]), np.hanning(r.shape[1]))


def _bin_to(a, n):
    k = a.shape[0] // n
    return a[:k * n, :k * n].reshape(n, k, n, k).mean(axis=(1, 3)) if k > 1 else a


def _measure_defocus(m, o, f, theta=3e-3, exp=1.0, size=512, trace=None):
    """|defocus| at lens setting f from a +/-theta beam-tilt pair at the same focus. None if not usable."""
    try:
        t = o.deflectors.beam_tilt
        t0 = (float(t.x), float(t.y))
    except Exception:
        t0 = (0.0, 0.0)
    ims, px = [], None
    try:
        o.focusing.tem.defocus = f
        for sg in (1.0, -1.0):
            o.deflectors.beam_tilt = Point(t0[0] + sg * theta, t0[1])
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
            ims.append(np.asarray(img.data, dtype=float))
            if px is None:
                px = float(img.metadata.binary_result.pixel_size.x)
    except Exception:
        if trace is not None:
            trace.append("tilt_error")
        return None
    finally:
        try:
            o.deflectors.beam_tilt = Point(*t0)
        except Exception:
            pass
    u = np.asarray(phase_cross_correlation(_flat(ims[0]), _flat(ims[1]), upsample_factor=10)[0], dtype=float)
    d = float(np.hypot(*u)) * px / (2.0 * theta)
    if trace is not None:
        trace.append(("tilt", [round(float(x), 1) for x in u], round(d * 1e6, 2)))
    return d if 0.5e-6 < d < 100e-6 and float(np.hypot(*u)) < 0.4 * ims[0].shape[0] else None


def _frame_safe(m, size, exp):
    try:
        return _frame(m, size, min(10.0, max(0.01, exp)))
    except Exception:
        return None, 1.0


def _search_beam(m, o, trace):
    """The field is dark at a wide spread: look for the beam with the beam shift (coarse spiral, short binned frames),
    then put the beam centroid on the field centre. Returns True if light was found."""
    try:
        b0 = o.deflectors.beam_shift
        b0 = (float(b0.x), float(b0.y))
    except Exception:
        return False
    best = (0.0, None)
    for r in (0.0, 1e-6, 2e-6, 4e-6):
        for ang in ((0, 0),) if r == 0 else ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            try:
                o.deflectors.beam_shift = Point(b0[0] + r * ang[0], b0[1] + r * ang[1])
                img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.2)
                a = np.asarray(img.data, dtype=float)
            except Exception:
                continue
            v = float(np.percentile(a, 95))
            if v > best[0]:
                best = (v, (b0[0] + r * ang[0], b0[1] + r * ang[1]), a)
            if (a > 0.5 * a.max()).mean() > 0.5 and a.max() > 0:
                trace.append(("beam_found", r))
                return True
    if best[1] is not None and best[0] > 0:
        try:
            o.deflectors.beam_shift = Point(*best[1])
        except Exception:
            pass
        trace.append(("beam_best", best[1]))
        return True
    try:
        o.deflectors.beam_shift = Point(*b0)
    except Exception:
        pass
    return False


def run(microscope, region_nm=(0, 0, 2000, 2000), mag=28500, intensity=0.60, defocus_um=-4.0, noise_goal=0.025,
        exposure_s=8.0, near_focus_structure=0.006, far_structure=0.0065, size=1024):
    m = microscope
    o = m.optics
    count, info, notes, med = -1, {}, [], 0.0
    ndark = nbright = 0
    mad, px, it, exp = 0.0, 1.0, intensity, float(exposure_s)
    df0 = i0 = None
    best = None                                          # (quality, count, ...) of the best frame analysed
    try:
        x0, y0, x1, y1 = [float(v) for v in region_nm]
        side = max(x1 - x0, y1 - y0)
        try:
            df0 = float(o.focusing.tem.defocus)
        except Exception:
            df0 = None
        try:
            i0 = float(o.intensity)
        except Exception:
            i0 = None
        try:
            m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2 * 1e-9, y=(y0 + y1) / 2 * 1e-9))
        except Exception:
            notes.append("stage_error")
        try:
            _setmag(m, mag)
        except Exception:
            notes.append("mag_error")
        df = (df0 or 0.0) + defocus_um * 1e-6
        try:
            o.focusing.tem.defocus = df
        except Exception:
            notes.append("focus_error")
        it = max(intensity, i0 or 0.0)
        ndef, nspread, searched, nexp = 0, 0, False, 0
        for _ in range(8):
            try:
                o.intensity = min(it, 1.0)
            except Exception:
                pass
            a, px = _frame_safe(m, size, exp)
            if a is None:
                notes.append("camera_error")
                exp = min(exp, 10.0)
                continue
            if a.shape[0] * px < 1.03 * side:              # field too small for the region: lower the mag
                mag = mag * a.shape[0] * px / (1.08 * side)
                try:
                    _setmag(m, mag)
                except Exception:
                    pass
                notes.append("mag")
                continue
            ok, med = _lit_ok(a, px, side)
            if med <= 0.02 * max(float(np.percentile(a, 99.5)), 1.0) or not np.isfinite(med) or med < 20:
                # (nearly) no beam on the region
                if nspread < 2:
                    it += 0.1
                    nspread += 1
                    notes.append("dark_spread")
                    continue
                if not searched:
                    searched = True
                    _search_beam(m, o, notes)
                    continue
                break
            if not ok:                                     # crop not evenly lit: spread the beam
                if nspread < 4:
                    it += 0.05
                    nspread += 1
                    notes.append("spread")
                    continue
            c, nd_, nb_, mad_ = _analyse(a, px, side)
            pn = _pixel_noise(a)
            q = -pn
            if best is None or (ok and not best[5]) or (ok == best[5] and q > best[0]):
                best = (q, c, nd_, nb_, mad_, ok)
            if pn > noise_goal and exp < 9.99 and nexp < 1:     # shot noise too high for faint particles
                exp = min(10.0, exp * (pn / noise_goal) ** 2 * 1.1)
                nexp += 1
                notes.append("exposure")
                continue
            count, ndark, nbright, mad = c, nd_, nb_, mad_
            over = nbright >= ndark and nbright + ndark >= 5          # fringes inverted: over-focus
            pnf = _pixel_noise(a)
            strc = float(np.sqrt(max(_structure(a) ** 2 - (0.141 * pnf) ** 2, 0.0)))   # shot noise removed
            if ndef < 2 and (over or strc > far_structure):
                ndef += 1
                dz = _measure_defocus(m, o, df, trace=notes)
                if dz is None:
                    if over and strc < near_focus_structure:   # near over-focus, unmeasured: step under
                        df -= 8e-6
                    else:                                  # far from focus, unmeasured: the count holds there
                        break
                else:
                    dtrue = dz if over else -dz            # signed defocus of the frame just taken
                    if abs(dtrue - defocus_um * 1e-6) < 2.5e-6:
                        break                              # already where it should be: keep this frame
                    target = df - dtrue + defocus_um * 1e-6
                    if abs(target) <= 28e-6:
                        df = target
                    else:                                  # beyond the lens range: correct the height instead
                        try:
                            st = m.specimen.stage
                            z = float(st.position.z)
                            st.absolute_move(StagePosition(z=z - dtrue))
                            df = df + defocus_um * 1e-6 if abs(df + defocus_um * 1e-6) <= 28e-6 else df
                            notes.append("height")
                        except Exception:
                            df = max(-28e-6, min(28e-6, target))
                try:
                    o.focusing.tem.defocus = df
                except Exception:
                    pass
                notes.append("defocus")
                continue
            break
        if count < 0 and best is not None:
            count, ndark, nbright, mad = best[1], best[2], best[3], best[4]
        info = {"px_nm": px, "intensity": round(it, 3), "exposure": round(exp, 2), "median": med,
                "dark_centred": ndark, "bright_centred": nbright, "noise": mad,
                "pixel_noise": round(-best[0], 4) if best else None, "retakes": notes}
        print("raster_count", info, "count", count)
    except Exception as e:
        info = {"error": repr(e)[:200], "retakes": notes}
        if count < 0 and best is not None:
            count = best[1]
    finally:
        try:
            if df0 is not None:
                o.focusing.tem.defocus = df0
        except Exception:
            pass
        try:
            if i0 is not None:
                o.intensity = i0
        except Exception:
            pass
    return {"count": max(int(count), 0), **info}
