"""End-to-end zone-axis HRTEM for MLM3 challenge 3.11 (EDMORE TEM twin), AutoScript calls only.

    eucentric height (tilt walk + tracking defocus)  ->  pick an isolated particle near the centre and centre it
    ->  condenser: centre the beam, fix C2 astigmatism (fast, own routine)  ->  nano-beam two-beam pattern
    ->  zone check (Laue circle): far from a zone -> next particle  ->  tilt to the zone axis  ->  re-centre
    ->  Thon-ring focus -> Scherzer  ->  HRTEM at 660 kx

The building blocks are the notebooks eucentric_td, find_center_particle, focus_thon, center_and_nbd / zone_axis_try,
with the ground truth removed. `truth_*` helpers are for practice printouts only and never steer anything.

Use:   import za_auto as Z;  Z.init(m);  res = Z.run_all(sample, out_dir)
or step by step (see za_end_to_end.ipynb).
"""
import json, math, time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter, median_filter, maximum_filter
from scipy.optimize import curve_fit
from skimage import measure, morphology, segmentation

from autoscript_tem_microscope_client.structures import StagePosition, Point, CameraAcquisitionSettings
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode

# ------------------------------------------------------------------------------------------------ settings
FIND_MAG = 68_000            # eucentric height, particle search and centring (pixel 1.58 nm at 512 px)
FOCUS_MAG = 300_000          # Thon rings
HRTEM_MAG = 660_000          # final image
HRTEM_N = int(__import__('os').environ.get('ZA_HRTEM_N', 1024))   # final image size (ZA_HRTEM_N=512 on small machines)
IMG_N = 512
IMG_T = 0.5                  # 0.2 s is too noisy for small MgO cubes on thin carbon
SETTLE_S = 0.5               # after a stage move (measured on the twin: frames are settled at once)
PLOT = False                 # True: show figures inline (the notebook sets it)
PLOT_DIR = None              # figures are saved here as PNG (step_start: <out_dir>/plots_<sample>)

# particle choice
PART_MIN_NM, PART_MAX_NM = 4.0, 30.0
SEG_PEAK = 6.0               # a candidate's strongest pixel must deviate this many noise levels (not film grain)     # equivalent diameter
ISO_NM = 25.0                # free space between the particle's edge and any other particle's edge
MAX_TRIES = 8                # particles tried before giving up on finding one near a zone axis

# nano-beam diffraction
NBD_SPOT = 9
NBD_C2 = "50"
NBD_RADIUS_NM = 35.0         # nominal (FluCam); the real disc is ~25 % smaller. Wide: the aim is only good to ~20 nm         # illuminated disc (radius) on the particle
BEAM_MAG = 21_500            # beam centring / C2 stigmation (field ~2.8 um)
DENSE_MAXIDX = 2             # only zones with dense nets ([001], [011], [111], [012], [112]...) are trusted
ACCEPT_MRAD = 70.0           # an index <= 3 zone within this (|E|, ~4 deg) of the optical axis: keep it
DONE_MRAD = 0.8              # alignment finished
TILT_CAL_DEG = 0.4
MAX_TILT_STEP_DEG = 1.0
TILT_BACKLASH_DEG = 0.15     # every tilt is approached from below by this much
FULL_WELL, DAMAGE, E_CH = 2500.0, 1e5, 1.602e-19

m = cfg = None
TIMES = {}                   # step -> seconds
DIAG = None                  # practice: a function called with each candidate's analysis (truth printouts)
PATTERNS = []                # (pattern, mrad/px, tilts) of every candidate, for inspection
CACHE = {}                   # calibrations that stay valid across specimens in one session (tilt Jacobian, ...)
_T0 = [time.time()]


def init(microscope):
    global m, cfg
    m = microscope
    cfg = m.service.autoscript.server.configuration
    TIMES.clear()
    _T0[0] = time.time()


def log(msg):
    print("[%6.1f s] %s" % (time.time() - _T0[0], msg), flush=True)


@contextmanager
def timed(step):
    t = time.time()
    try:
        yield
    finally:
        TIMES[step] = TIMES.get(step, 0.0) + time.time() - t
        log("%s: %.1f s" % (step, time.time() - t))


def set_mag(nominal):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / nominal)))


_LAST_PX = [1.58]


def shot(n=IMG_N, t=IMG_T):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    try:
        _LAST_PX[0] = img.metadata.binary_result.pixel_size.x * 1e9 * img.data.shape[0] / IMG_N
    except Exception:                                                   # noqa: BLE001
        pass
    return img


def settled_shot(n=IMG_N, t=IMG_T):
    time.sleep(SETTLE_S)
    return shot(n, t)


def move(**kw):
    m.specimen.stage.absolute_move(StagePosition(**kw))


def px_nm_now():
    """Pixel (nm) of an IMG_N frame at the current magnification."""
    im = shot(IMG_N, 0.02)                               # (the camera gives nothing smaller than 512 px)
    return im.metadata.binary_result.pixel_size.x * 1e9 * im.data.shape[0] / IMG_N


def _plt():
    import matplotlib.pyplot as plt
    return plt


# practice only ---------------------------------------------------------------------------------------------
def truth_metrics():
    try:
        return json.loads(cfg.get_value("twin.metrics"))
    except Exception:
        return {}


def truth_eucentric_um():
    return float(truth_metrics().get("eucentricZ_um", float("nan")))


# ================================================================================================ cross-correlation
def taper(n, edge=0.1):
    w = np.ones(n)
    k = int(edge * n)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
    w[:k], w[-k:] = ramp, ramp[::-1]
    return w


def bandpass(im, lo=1.5, hi=20):
    return ndi.gaussian_filter(im, lo) - ndi.gaussian_filter(im, hi)


def xcorr(a, b):
    """Shift (row, col px, sub-pixel) of a relative to b and the peak quality (peak / next-best peak)."""
    w = np.outer(taper(a.shape[0]), taper(a.shape[1]))
    A = np.fft.fft2(bandpass(a) * w); B = np.fft.fft2(bandpass(b) * w)
    c = np.fft.fftshift(np.real(np.fft.ifft2(A * np.conj(B))))
    c /= np.abs(c).max()
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n0, n1 = c.shape

    def sub(m1, c0, p1):
        d = m1 - 2 * c0 + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
    di = sub(c[(i - 1) % n0, j], c[i, j], c[(i + 1) % n0, j])
    dj = sub(c[i, (j - 1) % n1], c[i, j], c[i, (j + 1) % n1])
    c2 = c.copy(); c2[max(i - 6, 0):i + 7, max(j - 6, 0):j + 7] = -np.inf
    q = c[i, j] / max(c2.max(), 1e-12)
    return np.array([i - n0 // 2 + di, j - n1 // 2 + dj]), q


# ================================================================================================ tracking defocus
TRACK_SETTLE_S = 0.3
TD_SHIFT_PX = np.zeros(2)    # where an object appears at the tracking defocus minus where it is at the original focus


def track_defocus_um(px_nm):
    return float(np.clip(4.0 * px_nm ** 2, 1.0, 15.0))     # 10 um at 68 kx (1.58 nm pixels)


@contextmanager
def tracking_defocus(td_um=None, measure_shift=True):
    """Objective defocused for contrast inside the block, back at its reading afterwards. The image shift that the
    defocus causes (beam tilt x defocus) is measured from frames at -D and -2D and kept in TD_SHIFT_PX."""
    global TD_SHIFT_PX
    tem = m.optics.focusing.tem
    df0 = tem.defocus
    td = track_defocus_um(px_nm_now()) if td_um is None else td_um
    try:
        TD_SHIFT_PX = np.zeros(2)
        key = ("td_shift", round(px_nm_now(), 4), round(td, 2))
        if td and measure_shift and key in CACHE:
            TD_SHIFT_PX = CACHE[key]
            tem.defocus = df0 - td * 1e-6
            time.sleep(TRACK_SETTLE_S)
        elif td and measure_shift:
            tem.defocus = df0 - 2 * td * 1e-6
            time.sleep(TRACK_SETTLE_S)
            far = shot().data.astype(float)
            tem.defocus = df0 - td * 1e-6
            time.sleep(TRACK_SETTLE_S)
            sh, q = xcorr(far, shot().data.astype(float))
            TD_SHIFT_PX = sh if q > 1.3 else np.zeros(2)
            if q > 1.3:
                CACHE[key] = TD_SHIFT_PX
        elif td:
            tem.defocus = df0 - td * 1e-6
            time.sleep(TRACK_SETTLE_S)
        yield td
    finally:
        tem.defocus = df0
        time.sleep(TRACK_SETTLE_S)


# ================================================================================================ stage calibration
def calibrate_stage(step_px=40):
    """2x2 matrix: image pixels (row, col) per metre of stage (x, y), from two small moves (backlash taken up)."""
    stage = m.specimen.stage
    step = step_px * px_nm_now() * 1e-9
    p = stage.position
    cols = []
    for ex, ey in ((1.0, 0.0), (0.0, 1.0)):
        stage.absolute_move(StagePosition(x=p.x - ex * step, y=p.y - ey * step))
        stage.absolute_move(StagePosition(x=p.x, y=p.y))
        im0 = settled_shot().data.astype(float)
        stage.absolute_move(StagePosition(x=p.x + ex * step, y=p.y + ey * step))
        sh, q = xcorr(settled_shot().data.astype(float), im0)
        cols.append(sh / step)
        stage.absolute_move(StagePosition(x=p.x - ex * step, y=p.y - ey * step))
        stage.absolute_move(StagePosition(x=p.x, y=p.y))
    J = np.column_stack(cols)
    log("stage calibration: x -> (%.0f, %.0f) px/um, y -> (%.0f, %.0f) px/um" % tuple(J.T.ravel() * 1e-6))
    return J


# ================================================================================================ eucentric height
XC_DEG = 0.2                 # first tilt: +-0.2 deg keeps a 70 um height inside a 640 nm field
XC_MIN_DEG, XC_MAX_DEG = 0.25, 2.0
XC_FILL = 0.25
EU_TOL_UM = 0.15
EU_STALL_UM = 0.3
Q_MIN = 1.3
TD_UM = 8.0
EU_MAX_ITER = 8
EU_MAX_STEP_UM = 50.0


def measure_height(J, deg=XC_DEG, track_um=None, label="", qmin=None):
    """Tilt -deg, 0, +deg (objective at -track_um um if given); height from the image walk (size from the pixel,
    sign from J). ok=False when the correlation has no real peak or the shifts are not equal and opposite."""
    a0 = m.specimen.stage.position.a
    d = math.radians(deg)
    tilts = [a0 - d, a0, a0 + d]
    df0 = m.optics.focusing.tem.defocus
    imgs = []
    try:
        if track_um:
            m.optics.focusing.tem.defocus = df0 - track_um * 1e-6
        move(a=float(a0 - 2 * d))
        for a in tilts:
            move(a=float(a))
            img = settled_shot()
            imgs.append(img.data.astype(float))
    finally:
        m.optics.focusing.tem.defocus = df0
        move(a=float(a0 - 2 * d))
        move(a=float(a0))
    px_nm = img.metadata.binary_result.pixel_size.x * 1e9
    px_nm = 1e3 / math.sqrt(abs(np.linalg.det(J)) * 1e-12)       # nm per px from the stage calibration (the
                                                                # metadata pixel is ~12 % off the stage scale)
    res = [xcorr(im, imgs[1]) for im in imgs]
    shifts = np.array([r[0] for r in res])
    q = min(res[0][1], res[2][1])
    walk = shifts[2] - shifts[0]
    z_um = np.hypot(*walk) * px_nm / (math.sin(tilts[2]) - math.sin(tilts[0])) / 1e3
    z_um *= np.sign(np.linalg.solve(J, walk)[1]) if np.hypot(*walk) > 0 else 1.0
    asym = np.hypot(*(shifts[0] + shifts[2])) / max(np.hypot(*walk) / 2, 0.5)
    wrapped = np.abs(shifts).max() > 0.35 * imgs[0].shape[0]     # a walk near half the field aliases (wraps round)
    ok = q > (qmin or Q_MIN) and (asym < 0.3 or np.hypot(*walk) < 4) and not wrapped
    log("%-8s Z %8.3f um +-%.2f deg%s: walk %5.1f px -> height %+7.3f um, q %.2f %s  (truth %+.3f)" % (
        label, m.specimen.stage.position.z * 1e6, deg, " TD %.0f" % track_um if track_um else "", np.hypot(*walk),
        z_um, q, "ok" if ok else "BAD", truth_eucentric_um()))
    return dict(z_stage_um=m.specimen.stage.position.z * 1e6, deg=deg, imgs=imgs, shifts=shifts, px_nm=px_nm,
                z_um=z_um, q=q, ok=ok, truth_um=truth_eucentric_um(), label=label, track_um=track_um,
                tilts_deg=[math.degrees(t) for t in tilts], walk_px=float(np.hypot(*walk)),
                mag=m.optics.magnification.value.nominal)


def xcorr_map(a, b):
    """The normalised cross-correlation map used by xcorr (zero shift in the middle), for figures."""
    w = np.outer(taper(a.shape[0]), taper(a.shape[1]))
    A = np.fft.fft2(bandpass(a) * w); B = np.fft.fft2(bandpass(b) * w)
    c = np.fft.fftshift(np.real(np.fft.ifft2(A * np.conj(B))))
    return c / np.abs(c).max()


def plot_eucentric_measurement(r, name):
    """One tilt-walk measurement: the frames at -theta, 0, +theta with a feature followed by the correlation, a colour
    overlay of -theta (magenta) and +theta (green) showing the wobble, and the two correlation maps."""
    if not _want_plots():
        return
    plt = _plt()
    imgs, sh = r["imgs"], r["shifts"]
    n = imgs[0].shape[0]
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    ref = np.array([n / 2, n / 2])                     # a point in the 0 deg frame, followed into the tilted frames
    for k, (im, t) in enumerate(zip(imgs, r["tilts_deg"])):
        a_ = ax[0, k]
        a_.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99))
        p = ref + sh[k]
        a_.plot(ref[1], ref[0], "+", color="yellow", ms=18, mew=1.5)
        a_.plot(p[1], p[0], "o", mfc="none", mec="cyan", ms=16, mew=2)
        if k != 1:
            a_.annotate("", xy=(p[1], p[0]), xytext=(ref[1], ref[0]),
                        arrowprops=dict(arrowstyle="->", color="cyan", lw=1.5))
        a_.set_title("alpha %+.2f deg: shift (%+.1f, %+.1f) px" % (t, sh[k][0], sh[k][1]), fontsize=10)
        a_.axis("off")
    norm = lambda x: np.clip((x - np.percentile(x, 1)) / (np.percentile(x, 99) - np.percentile(x, 1) + 1e-9), 0, 1)
    lo, hi = norm(bandpass(imgs[0], 1.0, 15)), norm(bandpass(imgs[2], 1.0, 15))
    ax[0, 3].imshow(np.dstack([lo, hi, lo]))
    ax[0, 3].set_title("overlay: -tilt magenta, +tilt green\n(walk %.1f px)" % r["walk_px"], fontsize=10)
    ax[0, 3].axis("off")
    zoom = int(min(n // 2 - 1, max(24, 1.6 * np.abs(sh).max() + 12)))
    for k, col in ((0, 0), (2, 1)):
        c = xcorr_map(imgs[k], imgs[1])
        sub = c[n // 2 - zoom:n // 2 + zoom, n // 2 - zoom:n // 2 + zoom]
        a_ = ax[1, col]
        a_.imshow(sub, cmap="inferno", extent=[-zoom, zoom, zoom, -zoom])
        a_.plot(sh[k][1], sh[k][0], "o", mfc="none", mec="cyan", ms=14, mew=2)
        a_.axhline(0, color="w", lw=0.4); a_.axvline(0, color="w", lw=0.4)
        a_.set_title("x-corr (alpha %+.2f) vs (alpha %+.2f)\npeak at (%+.1f, %+.1f) px" % (
            r["tilts_deg"][k], r["tilts_deg"][1], sh[k][0], sh[k][1]), fontsize=10)
        a_.set_xlabel("col shift (px)"); a_.set_ylabel("row shift (px)")
    ax[1, 2].axis("off"); ax[1, 3].axis("off")
    ax[1, 2].text(0.0, 0.95, "\n".join([
        "magnification %.0f kx, pixel %.2f nm" % (r["mag"] / 1e3, r["px_nm"]),
        "tilts %+.2f / %+.2f / %+.2f deg" % tuple(r["tilts_deg"]),
        "tracking defocus: %s" % ("%+.0f um" % -r["track_um"] if r["track_um"] else "none"),
        "",
        "walk between -tilt and +tilt: %.1f px" % r["walk_px"],
        "height = walk x pixel / (sin(+tilt) - sin(-tilt))",
        "        = %+.3f um" % r["z_um"],
        "peak quality %.2f -> %s" % (r["q"], "used" if r["ok"] else "NOT used"),
        "",
        "stage Z %.3f um; practice truth %+.3f um" % (r["z_stage_um"], r["truth_um"]),
    ]), va="top", family="monospace", fontsize=10, transform=ax[1, 2].transAxes)
    fig.suptitle("eucentric height, %s" % r["label"], fontsize=12)
    plt.tight_layout()
    _save(fig, None, name)


def plot_eucentric_summary(hist, name="eucentric_summary.png"):
    """Measured height, practice truth and the image walk at every measurement, over both magnification stages."""
    if not _want_plots() or not hist:
        return
    plt = _plt()
    x = np.arange(len(hist))
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ok = np.array([h["ok"] for h in hist])
    z = np.array([h["z_um"] for h in hist]); tr = np.array([h["truth_um"] for h in hist])
    ax[0].plot(x, z, "-", color="tab:blue", alpha=0.4)
    ax[0].plot(x[ok], z[ok], "o", color="tab:blue", label="measured (used)")
    ax[0].plot(x[~ok], z[~ok], "x", color="tab:red", ms=9, label="no clear peak (not used)")
    ax[0].plot(x, tr, "s--", color="tab:orange", ms=5, label="practice truth")
    ax[0].axhline(0, color="grey", lw=0.8); ax[0].set_ylabel("height above eucentric (um)"); ax[0].legend(fontsize=8)
    ax[0].set_title("height at each measurement")
    ax[1].semilogy(x, np.maximum(np.abs(tr), 1e-3), "s--", color="tab:orange", label="|practice truth|")
    ax[1].semilogy(x[ok], np.maximum(np.abs(z[ok]), 1e-3), "o", color="tab:blue", label="|measured|")
    ax[1].set_ylabel("|height| (um)"); ax[1].set_title("convergence (log)"); ax[1].legend(fontsize=8)
    ax[2].semilogy(x, np.maximum([h["walk_px"] for h in hist], 0.1), "o-")
    ax[2].set_ylabel("image walk between the tilts (px)"); ax[2].set_title("how much a tilt moves the image")
    mags = [h["mag"] for h in hist]
    for a_ in ax:
        a_.set_xlabel("measurement")
        for i in range(1, len(mags)):
            if mags[i] != mags[i - 1]:
                a_.axvline(i - 0.5, color="k", ls=":", lw=1)
        a_.set_xticks(x)
        a_.set_xticklabels(["%d\n%.0fk\n%.2f°" % (i, h["mag"] / 1e3, h["deg"]) for i, h in enumerate(hist)], fontsize=7)
    plt.tight_layout()
    _save(fig, None, name)


def _next_deg(z_um, px_nm, n):
    if abs(z_um) < 1e-3:
        return XC_MAX_DEG
    s = XC_FILL * n * px_nm / 2 / (abs(z_um) * 1e3)
    return float(np.clip(math.degrees(math.asin(min(s, 1.0))), XC_MIN_DEG, XC_MAX_DEG))


def move_z(z):
    move(z=float(z - 1e-6))
    move(z=float(z))


TD_SEQ = (TD_UM, -TD_UM, 2 * TD_UM, 0.0)       # tracking defoci tried in turn while measurements fail


EU_STAGES = ((28_500, 0.4), (FIND_MAG, EU_TOL_UM))   # (magnification, stop below |height| um): coarse first


def _j_plausible(J, px_nm):
    """A stage calibration is ~1/pixel px per metre on both axes, the axes ~perpendicular."""
    n1, n2 = np.hypot(*J[:, 0]), np.hypot(*J[:, 1])
    exp = 1e9 / px_nm
    ang = math.degrees(math.acos(np.clip(J[:, 0] @ J[:, 1] / (n1 * n2), -1, 1)))
    return 0.6 * exp < n1 < 1.7 * exp and 0.6 * exp < n2 < 1.7 * exp and 65 < ang < 115


def j_at(mag, tries=3):
    """Stage calibration at a magnification (cached for the session: it is a property of the instrument). An
    implausible one (no structure in the field) is measured again and never cached."""
    key = ("Jstage", mag)
    if key in CACHE:
        return CACHE[key]
    set_mag(mag)
    px = px_nm_now()
    J = None
    for k in range(tries):
        td = min(30.0, TD_UM * (px / 1.25) ** 2) * (1 if k % 2 == 0 else -1)
        with tracking_defocus(td, measure_shift=False):
            J = calibrate_stage()
        if _j_plausible(J, px):
            CACHE[key] = J
            return J
        log("  stage calibration implausible at %.0f kx: again" % (mag / 1e3))
    # last resort: the expected form (pixel scale, the rotation of the first column) - better than noise
    th = math.atan2(J[1, 0], J[0, 0])
    sc = 1e9 / px
    return sc * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])


AREA_MAG = 28_500
AREA_Q = 2.0                 # two frames of a field with structure correlate with a clear peak; a hole does not
AREA_STEP_UM = 2.0


def find_area(max_steps=10):
    """Make sure there is specimen in the field: at AREA_MAG (strongly defocused for contrast) two frames of the
    same field are cross-correlated; noise alone (a hole, a grid square without film) gives no clear peak. If empty,
    the stage steps out on a spiral."""
    set_mag(AREA_MAG)
    p0 = m.specimen.stage.position
    pts = [(0, 0)] + [(AREA_STEP_UM * k * math.cos(k * 2.4), AREA_STEP_UM * k * math.sin(k * 2.4))
                      for k in range(1, max_steps)]
    for k, (dx, dy) in enumerate(pts):
        if k:
            move(x=p0.x + dx * 1e-6, y=p0.y + dy * 1e-6)
            time.sleep(SETTLE_S)
        q = 0.0
        for td in (20.0, -20.0):                          # a height error can cancel one sign: net focus, no contrast
            with tracking_defocus(td, measure_shift=False):
                a = shot().data.astype(float)
                b = shot().data.astype(float)
            q = max(q, xcorr(a, b)[1])
            if q > AREA_Q:
                break
        if q > AREA_Q:
            if k:
                log("specimen found %d steps out (x-corr q %.1f)" % (k, q))
            return True
        log("  field %d empty (q %.2f)" % (k, q))
    move(x=p0.x, y=p0.y)
    return False


def eucentric_staged():
    """Eucentric height in stages: a wide field first (holes, strands and many particles to correlate even 40 um off),
    then FIND_MAG for the last few hundred nm."""
    hist = []
    for k, (mag, tol) in enumerate(EU_STAGES):
        J = j_at(mag)
        set_mag(mag)
        px = px_nm_now()
        h = eucentric(J, tol=tol, td_base=min(30.0, TD_UM * (px / 1.25) ** 2), first_deg=XC_DEG if k == 0 else 0.5,
                      near0=k > 0, weak_q=1.1, max_bad=6 if k == 0 else 3)
        for i, r in enumerate(h):
            r["label"] = "%.0f kx, measurement %d" % (mag / 1e3, i)
            plot_eucentric_measurement(r, "eucentric_%02d_%.0fkx_step%d.png" % (len(hist) + i, mag / 1e3, i))
        hist += h
    plot_eucentric_summary(hist)
    for r in hist:                                        # the frames are large: keep only the numbers
        r.pop("imgs", None)
    return hist


def eucentric(J, tol=EU_TOL_UM, td_base=TD_UM, first_deg=XC_DEG, near0=False, weak_q=None, max_bad=6):
    """Correct the height until a tilt no longer moves the image. Near eucentric the particles lose contrast, so the
    tilt frames use a tracking defocus; if a measurement has no clear peak (e.g. the height is overfocus and -TD lands
    near focus) the next tracking defocus in TD_SEQ is tried."""
    hist = []
    deg, near, sign, last_good, k_td, bad = first_deg, near0, 1.0, None, 0, 0
    seq = [td_base * f / TD_UM for f in TD_SEQ]
    for it in range(EU_MAX_ITER + 2):
        td = seq[k_td % len(seq)] if near else None
        r = measure_height(J, deg, track_um=td or None, label="eu %d" % it)
        hist.append(r)
        if not r["ok"] and weak_q and r["q"] > weak_q and len(hist) >= 2 and hist[-2]["q"] > weak_q \
                and abs(r["z_um"] - hist[-2]["z_um"]) < 0.2 * max(abs(r["z_um"]), 1.0) \
                and abs(r["z_stage_um"] - hist[-2]["z_stage_um"]) < 1e-3:
            r["z_um"] = 0.5 * (r["z_um"] + hist[-2]["z_um"])           # weak peaks, but two agree: use them
            r["ok"] = True
            log("  two weak measurements agree: using %+.2f um" % r["z_um"])
        if not r["ok"]:
            bad += 1
            if np.abs(r["shifts"]).max() > 0.35 * r["imgs"][0].shape[0]:
                deg = max(deg / 2, 0.1)                   # walk too big for the field: smaller tilt
            elif near:
                k_td += 1                                 # no contrast: another tracking defocus
            near = True
            if bad >= max_bad:
                log("  no usable measurement: stopping"); break
            continue
        if last_good is not None and abs(r["z_um"]) > 1.5 * abs(last_good) and abs(last_good) > 5 * EU_TOL_UM:
            sign = -sign
            log("  height got worse: flipping the correction direction")
        if abs(r["z_um"]) < tol:
            break
        good = [h["z_um"] for h in hist if h["ok"]]
        if len(good) >= 3 and max(abs(g) for g in good[-3:]) < EU_STALL_UM and abs(r["z_um"]) < 2 * tol:
            break
        dz = float(np.clip(-sign * r["z_um"], -EU_MAX_STEP_UM, EU_MAX_STEP_UM))
        move_z(r["z_stage_um"] * 1e-6 + dz * 1e-6)
        deg = _next_deg(r["z_um"], r["px_nm"], r["imgs"][0].shape[0])
        last_good, near = r["z_um"], True
    return hist


# ================================================================================================ particles
SEG_SMOOTH = 2.0           # band-pass 2-8 px: suppresses carbon-film grain, keeps 4-30 nm particles
SEG_BG = 8
SEG_K = 4.5
SEG_MIN_PX = 12
SEG_MAX_ECC = 0.9
_SEG = {}


SEGMENTER = "eb"             # "eb": Best_Segmentation_EB detector (web mask, enclosed crystals, DoG particles, rods)
                             # "bandpass": the simple band-pass threshold
_EB_ITEMS = []


def segment(im, px_nm=None):
    """Label image of the particles (0 = background)."""
    if SEGMENTER == "eb":
        import eb_seg
        px = px_nm or _LAST_PX[0]
        items, web = eb_seg.find_particles_specimen(np.asarray(im, float), px)
        labels = np.zeros(im.shape, int)
        kept = []
        for it in items:
            if it["kind"] == "rod":
                continue
            k = len(kept) + 1
            labels[it["mask"] & (labels == 0)] = k
            kept.append(it)
        _EB_ITEMS[:] = kept
        _SEG["web"] = web
        return labels
    return _segment_bandpass(im)


def _segment_bandpass(im):
    im = im.astype(float)
    dev = ndi.gaussian_filter(im, SEG_SMOOTH) - ndi.gaussian_filter(im, SEG_BG)
    noise = 1.4826 * np.median(np.abs(dev - np.median(dev)))
    _SEG["dev"], _SEG["noise"] = dev, noise
    mask = np.abs(dev) > SEG_K * noise
    mask = ndi.binary_closing(mask, structure=morphology.disk(2))
    mask = ndi.binary_fill_holes(mask)
    mask = segmentation.clear_border(mask)
    labels = measure.label(mask)
    sizes = np.bincount(labels.ravel())
    labels[sizes[labels] < SEG_MIN_PX] = 0
    for p in measure.regionprops(labels):
        if p.eccentricity > SEG_MAX_ECC and p.area > 3 * SEG_MIN_PX:
            labels[labels == p.label] = 0
    return measure.label(labels > 0)


def candidates(labels, px_nm):
    if SEGMENTER == "eb":
        return _candidates_eb(labels, px_nm)
    return _candidates_bandpass(labels, px_nm)


def _candidates_eb(labels, px_nm):
    """From the eb detector's items: right size, clear of other objects by its radius + ISO_NM (the nano-beam must
    see this particle only), not at the edge; nearest the centre first."""
    n = labels.shape[0]
    out, why = [], {"size": 0, "neighbour": 0, "edge": 0}
    for k, it in enumerate(_EB_ITEMS):
        d_nm = it["equiv_diam_nm"]
        if not (PART_MIN_NM <= d_nm <= PART_MAX_NM):
            why["size"] += 1; continue
        if it["clearance_nm"] < 0.5 * d_nm + ISO_NM:
            why["neighbour"] += 1; continue
        cen = np.array([it["r_px"], it["c_px"]])
        edge = min(cen[0], cen[1], n - cen[0], n - cen[1]) * px_nm
        if edge < 2 * ISO_NM:
            why["edge"] += 1; continue
        c = cen - TD_SHIFT_PX - n / 2
        out.append(dict(off_px=c, area_px=int((labels == k + 1).sum()) or int(it["area_px"]), d_nm=d_nm,
                        r_nm=np.hypot(*c) * px_nm, kind=it["kind"]))
    if not out:
        log("  no candidate; rejected for %s" % ", ".join("%s %d" % kv for kv in why.items() if kv[1]))
    return sorted(out, key=lambda c: c["r_nm"])


def _candidates_bandpass(labels, px_nm):
    """Particles worth trying, best first: right size, isolated (free space ISO_NM around the edge), nearest the
    field centre first. Each: dict(off_px=(row, col) from the centre as at the original focus, area_px, d_nm)."""
    n = labels.shape[0]
    props = measure.regionprops(labels)
    if not props:
        return []
    compact = np.zeros(labels.max() + 1, bool)               # neighbours that count: compact blobs (particles), not
    for p in props:                                          # strand / film-edge fragments
        compact[p.label] = p.eccentricity < 0.85 and p.solidity > 0.8
    dev, noise = _SEG.get("dev"), _SEG.get("noise")
    out, why = [], {"size": 0, "shape": 0, "contrast": 0, "neighbour": 0, "edge": 0}
    for p in props:
        d_nm = 2 * math.sqrt(p.area / math.pi) * px_nm
        if not (PART_MIN_NM <= d_nm <= PART_MAX_NM):
            why["size"] += 1; continue
        if not compact[p.label]:
            why["shape"] += 1; continue
        own = labels == p.label
        if dev is not None and np.abs(dev[own]).max() < SEG_PEAK * noise:
            why["contrast"] += 1; continue                   # film grain, not a particle
        ring = ndi.binary_dilation(own, iterations=int(math.ceil(ISO_NM / px_nm))) & ~own
        if compact[np.unique(labels[ring])].any():           # another particle within ISO_NM of the edge
            why["neighbour"] += 1; continue
        c = np.array(p.centroid) - TD_SHIFT_PX - n / 2
        edge = min(p.centroid[0], p.centroid[1], n - p.centroid[0], n - p.centroid[1]) * px_nm
        if edge < 2 * ISO_NM:
            why["edge"] += 1; continue
        out.append(dict(off_px=c, area_px=p.area, d_nm=d_nm, r_nm=np.hypot(*c) * px_nm))
    if not out:
        log("  no candidate; rejected for %s" % ", ".join("%s %d" % kv for kv in why.items() if kv[1]))
    return sorted(out, key=lambda c: c["r_nm"])


_SEARCH_VIEW = {}


def show_candidates(im, labels, cands, title="", name="particle_search.png"):
    """The search frame (tracking defocus) as the detector sees it: lacey web mask (yellow), every detection outlined
    by kind, and the candidates (isolated, right size, seen in two frames) numbered in the order they are tried."""
    if not _want_plots():
        return
    plt = _plt()
    n = im.shape[0]
    px = _LAST_PX[0]
    web = _SEARCH_VIEW.get("web")
    items = _SEARCH_VIEW.get("items", [])
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.6))
    for a_ in ax:
        a_.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99), extent=[0, n, n, 0])
        a_.axis("off")
    ax[0].set_title("search frame, %.0f kx, tracking defocus %s" % (
        m.optics.magnification.value.nominal / 1e3, "%.0f um" % _SEARCH_VIEW.get("td", 0)), fontsize=10)
    colours = {"particle": "lime", "cube_on_web": "orange", "rod": "cyan"}
    if web is not None and web.any():
        ax[1].contour(web, levels=[0.5], colors="yellow", linewidths=0.8)
    for it in items:
        for c in measure.find_contours(it["mask"].astype(float), 0.5):
            ax[1].plot(c[:, 1], c[:, 0], color=colours.get(it["kind"], "lime"), lw=1.0)
    for k, c in enumerate(cands):
        y, x = c["off_px"] + TD_SHIFT_PX + n / 2
        ax[1].plot(x, y, "o", mfc="none", mec="red", ms=22 if k == 0 else 16, mew=2 if k == 0 else 1.2)
        ax[1].text(x + 12, y - 8, "%d: %.0f nm" % (k, c["d_nm"]), color="red", fontsize=9, fontweight="bold")
    c0 = np.array([n / 2, n / 2]) + TD_SHIFT_PX
    ax[1].plot(c0[1], c0[0], "+", color="white", ms=18, mew=1.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="yellow", label="lacey web"), Line2D([], [], color="lime", label="particle"),
               Line2D([], [], color="orange", label="crystal on the web"),
               Line2D([], [], marker="o", ls="", mfc="none", mec="red", label="candidate (order tried)"),
               Line2D([], [], marker="+", ls="", color="white", label="field centre (at focus)")]
    ax[1].legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.6)
    ax[1].set_title("%s: %d detections, %d candidates (isolated by >= r + %.0f nm, %.0f-%.0f nm, in both frames)" % (
        title, len(items), len(cands), ISO_NM, PART_MIN_NM, PART_MAX_NM), fontsize=10)
    plt.tight_layout()
    _save(fig, None, name)


def stage_target(J, off_px):
    """Absolute stage (x, y) that would put a particle at off_px (from the centre) in the middle of the field."""
    d = np.linalg.solve(J, -np.asarray(off_px, float))
    p = m.specimen.stage.position
    return np.array([p.x + d[0], p.y + d[1]])


BACKLASH_NM = 12.0
_last_dir = {"x": 0, "y": 0}


def stage_xy(x, y):
    """Move the stage to (x, y); a move that reverses an axis gets BACKLASH_NM extra in the new direction."""
    p = m.specimen.stage.position
    tx, ty = x, y
    for ax_, cur, tgt in (("x", p.x, x), ("y", p.y, y)):
        dirn = int(np.sign(tgt - cur)) if abs(tgt - cur) > 1e-10 else 0
        if dirn and _last_dir[ax_] and dirn != _last_dir[ax_]:
            if ax_ == "x":
                tx = x + dirn * BACKLASH_NM * 1e-9
            else:
                ty = y + dirn * BACKLASH_NM * 1e-9
        if dirn:
            _last_dir[ax_] = dirn
    move(x=float(tx), y=float(ty))


def _pick(labels, pos, area_px, max_px):
    """The particle nearest pos (row, col in the frame) of about area_px, within max_px; or None."""
    props = [p for p in measure.regionprops(labels) if 0.35 * area_px < p.area < 3.0 * area_px]
    if not props:
        return None
    p = min(props, key=lambda p: np.hypot(*(np.array(p.centroid) - pos)))
    return p if np.hypot(*(np.array(p.centroid) - pos)) < max_px else None


def plot_centring(frames, name):
    """The particle followed through the centring moves: each frame (tracking defocus) with the particle (red), the
    field centre (yellow) and the stage move that comes next (arrow)."""
    if not _want_plots() or not frames:
        return
    plt = _plt()
    k = len(frames)
    fig, ax = plt.subplots(1, k, figsize=(5.2 * k, 5.6), squeeze=False)
    for a_, (im, pos, centre, title) in zip(ax[0], frames):
        n = im.shape[0]
        a_.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99))
        a_.plot(centre[1], centre[0], "+", color="yellow", ms=22, mew=2)
        if pos is not None:
            a_.plot(pos[1], pos[0], "o", mfc="none", mec="red", ms=20, mew=2)
            if np.hypot(*(pos - centre)) > 3:
                a_.annotate("", xy=(centre[1], centre[0]), xytext=(pos[1], pos[0]),
                            arrowprops=dict(arrowstyle="->", color="cyan", lw=2))
            off = np.hypot(*(pos - centre)) * _LAST_PX[0]
            title = "%s\n%.0f nm from the centre" % (title, off)
        a_.set_title(title, fontsize=10); a_.axis("off")
    fig.suptitle("centring with the stage (frames at the tracking defocus; the yellow + is where the field centre "
                 "appears at that defocus)", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, None, name)


def centre_particle(J, area_px, start_off=None, tol_px=2.5, max_iter=4, td_um=None, plot_name=None):
    """Centre a particle with the stage (frames at the tracking defocus). start_off: where it is expected, (row, col)
    px from the centre as at the original focus (default: the particle nearest the centre). After every move the new
    frame is cross-correlated with the one before, so the particle is followed even when the stage moves 10-25 %
    more or less than asked. Returns (offset px at the end, frame, labels); offset None if it was lost."""
    with tracking_defocus(td_um):
        im = shot().data.astype(float)
        n = im.shape[0]
        centre = n / 2 + TD_SHIFT_PX
        labels = segment(im)
        exp = centre + (np.zeros(2) if start_off is None else np.asarray(start_off, float))
        p = _pick(labels, exp, area_px, 0.15 * n if start_off is not None else 0.25 * n)
        if p is None:                                     # marginal contrast: one more frame, a wider look
            im = shot().data.astype(float)
            labels = segment(im)
            p = _pick(labels, exp, area_px, 0.25 * n)
        if p is None:
            log("  no particle where expected")
            if plot_name:
                plot_centring([(im, None, centre, "expected at %s px: not found" % np.round(exp - centre))], plot_name)
            return None, im, labels
        pos = np.array(p.centroid); area_px = p.area
        frames = [(im, pos.copy(), centre.copy(), "start")]
        for it in range(max_iter):
            off = pos - centre
            if np.hypot(*off) < tol_px:
                if plot_name:
                    plot_centring(frames, plot_name)
                return off, im, labels
            x, y = stage_target(J, off)
            stage_xy(x, y)
            time.sleep(SETTLE_S)
            new = shot().data.astype(float)
            sh, q = xcorr(new, im)
            pred = pos + sh if q > 1.3 else centre        # weak correlation (sparse field): where the move aimed it
            labels = segment(new)
            p = _pick(labels, pred, area_px, 12 if q > 1.3 else 0.22 * n)
            if p is None:                                 # marginal contrast: one more frame
                new = shot().data.astype(float)
                labels = segment(new)
                p = _pick(labels, pred, area_px, 0.22 * n)
            im = new
            if p is None:
                log("  particle lost after the move (x-corr q %.1f)" % q)
                frames.append((im, None, centre.copy(), "after move %d: lost" % (it + 1)))
                if plot_name:
                    plot_centring(frames, plot_name)
                return None, im, labels
            pos = np.array(p.centroid); area_px = p.area
            frames.append((im, pos.copy(), centre.copy(), "after move %d" % (it + 1)))
        if plot_name:
            plot_centring(frames, plot_name)
        return pos - centre, im, labels


# ================================================================================================ beam (FluCam only)
# The BM-Ceta never sees a condensed beam: every look at the beam itself is on the FluCam (safe for any beam).
def flu(t=0.02, n=512):
    return m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, t)


def beam_spot(t=0.02):
    """The lit disc on the FluCam: dict(c=(row, col) px, r=radius px, e=(e1, e2) ellipticity vector, n=frame px) or
    None. Dim beams are retried at 10x / 100x the exposure."""
    if m.optics.projector_mode != ProjectorMode.IMAGING:
        m.optics.projector_mode = ProjectorMode.IMAGING   # in diffraction the FluCam shows the pattern, not the beam
    m.detectors.screen.insert()                           # the FluCam needs the screen down
    for g in (1, 10, 100):
        a = gaussian_filter(flu(t * g).data.astype(float), 1.0)
        bg, pk = np.median(a), np.percentile(a, 99.9)
        if pk - bg > max(5.0, 8 * (bg - np.percentile(a, 5) + 0.5)):
            break
    else:
        return None
    lab = measure.label(a > bg + 0.3 * (pk - bg))
    if lab.max() == 0:
        return None
    big = max(measure.regionprops(lab), key=lambda p: p.area)
    ys, xs = np.nonzero(lab == big.label)
    if len(xs) < 4:
        return None
    c = np.array([ys.mean(), xs.mean()])
    syy, sxx, sxy = np.var(ys), np.var(xs), np.mean((ys - c[0]) * (xs - c[1]))
    tr = sxx + syy
    n = a.shape[0]
    clipped = ys.min() <= 1 or xs.min() <= 1 or ys.max() >= n - 2 or xs.max() >= n - 2
    return dict(c=c, r=math.sqrt(2 * tr), e=np.array([(sxx - syy) / tr, 2 * sxy / tr]), n=n, clipped=clipped,
                gain=g)


def _bs():
    b = m.optics.deflectors.beam_shift
    return np.array([b.x, b.y])


def _set_bs(v):
    m.optics.deflectors.beam_shift = Point(float(v[0]), float(v[1]))


def beam_jacobian(probe=60e-9):
    """FluCam px (row, col) per unit of beam shift at the current magnification."""
    b0 = _bs()
    s0 = beam_spot()
    cols = []
    for d in ((probe, 0.0), (0.0, probe)):
        _set_bs(b0 + np.array(d))
        s = beam_spot()
        cols.append((s["c"] - s0["c"]) / probe)
    _set_bs(b0)
    return np.column_stack(cols)


def jb_at_mag(nominal):
    """Beam-shift Jacobian at a magnification: measured once per session at BEAM_MAG, then scaled by the
    magnification and rotated by the image rotation measured with one probe at the new magnification (cached)."""
    key = ("Jb", nominal)
    if key not in CACHE:
        CACHE[key] = beam_jacobian(probe=0.06 * 2.8e-6 * BEAM_MAG / nominal)
    return CACHE[key]


def centre_beam(Jb, target=None, tol_px=1.5, max_iter=5):
    s = None
    for _ in range(max_iter):
        s = beam_spot()
        if s is None:
            return None
        tgt = np.array([(s["n"] - 1) / 2] * 2) if target is None else np.asarray(target, float)
        off = s["c"] - tgt
        if np.hypot(*off) < tol_px:
            break
        step = np.linalg.solve(Jb, off)
        _set_bs(_bs() - step * min(1.0, 0.4 * s["n"] / max(np.hypot(*off), 1e-9)))
    return s


def _bm_spot(t=0.02):
    """Centroid (row, col) of a WIDE beam on the BM-Ceta (only called with r ~100 px: ~1e2 e/native px/s, far below
    the damage limit)."""
    m.detectors.screen.retract()
    a = gaussian_filter(shot(IMG_N, t).data.astype(float), 2.0)
    m.detectors.screen.insert()
    bg, pk = np.percentile(a, 5), np.percentile(a, 99.5)
    if pk - bg < 5:
        return None
    lab = measure.label(a > bg + 0.4 * (pk - bg))
    if lab.max() == 0:
        return None
    big = max(measure.regionprops(lab), key=lambda p: p.area)
    return np.array(big.centroid)


def flu_to_bm():
    """Affine map BM-Ceta px = A @ FluCam px + t at FIND_MAG (the screen camera is rotated ~90 deg relative to the
    BM-Ceta and its centre is off by ~10 px). From a wide beam seen on both at three beam-shift positions. Cached for
    the session (an instrument property)."""
    if "flu2bm" in CACHE:
        return CACHE["flu2bm"]
    k, I0 = CACHE["c2"]
    m.optics.intensity = float(I0 + 100 / k)              # r ~100 px at FIND_MAG
    Jb = jb_at_mag(FIND_MAG)
    b0 = _bs()
    F, B = [], []
    for d in ((0, 0), (70, 0), (0, 70), (-50, -50)):
        _set_bs(b0 + np.linalg.solve(Jb, np.array(d, float)))
        sf = beam_spot()
        sb = _bm_spot()
        if sf is not None and sb is not None:
            F.append(sf["c"]); B.append(sb)
    _set_bs(b0)
    if len(F) < 3:
        log("FluCam -> BM-Ceta map: not enough beam positions; assuming identity")
        return np.eye(2), np.zeros(2)
    F, B = np.array(F), np.array(B)
    X = np.column_stack([F, np.ones(len(F))])
    sol = np.linalg.lstsq(X, B, rcond=None)[0]            # B = X @ sol
    A, t = sol[:2].T, sol[2]
    res = np.abs(X @ sol - B).max()
    log("FluCam -> BM-Ceta: rotation %.1f deg, scale %.3f, det %+.2f, centre offset (%.1f, %.1f) px, residual %.1f px" % (
        math.degrees(math.atan2(A[1, 0], A[0, 0])), math.sqrt(abs(np.linalg.det(A))), np.sign(np.linalg.det(A)),
        *(A @ np.array([255.5, 255.5]) + t - 255.5), res))
    CACHE["flu2bm"] = (A, t)
    return A, t


def beam_shift_for(p_img, J, px_nm):
    """Beam-shift change (m) that moves the illuminated spot by p_img (row, col px) in the TEM image. The beam shift
    moves the beam on the specimen by its value in metres; the image shows the specimen rotated by the stage
    calibration J (orientation only: J's scale carries the stage's 10-25 % move error; the pixel size is exact). The
    beam drawn on the cameras does NOT follow the image rotation in the twin (~-84 deg off at 68 kx), so the cameras
    are not used for this."""
    U, _, Vt = np.linalg.svd(J)
    R = U @ Vt                                            # orientation of J (rotation, possibly with a flip)
    # a specimen displacement d (m) appears at image px -R d / px (the stage convention: moving the stage by d moves
    # the image by +J d, so a feature at specimen offset d sits at -J d)
    return -np.linalg.solve(R, np.asarray(p_img, float)) * px_nm * 1e-9


def bm_to_flu(p_bm):
    A, t = CACHE.get("flu2bm", (np.eye(2), np.zeros(2)))
    return np.linalg.solve(A, np.asarray(p_bm, float) - t)


def radius_slope(I1, I2):
    """Beam radius r = k |I - I0| from the FluCam radius at two intensities on the same side of the crossover."""
    for _ in range(3):
        m.optics.intensity = I1; r1 = beam_spot()
        m.optics.intensity = I2; r2 = beam_spot()
        if r1 is not None and r2 is not None and not r1["clipped"] and r1["r"] > r2["r"]:
            break
        I1 = I2 + 0.6 * (I1 - I2)                          # too big / walked off: closer together
    k = (r1["r"] - r2["r"]) / (I1 - I2)
    I0 = I1 - r1["r"] / k
    return abs(k), I0, r1, r2


def c2_stigmate(I, iters=6, probe=0.05, tol=0.03):
    """Condenser astigmatism from the beam's ellipticity vector e (second moments) off crossover: e is ~linear in the
    stigmator error there, so Newton steps with a measured 2x2 response converge in a few frames (re-measured when
    a step does not at least halve |e|). Returns |e| before / after."""
    stig = m.optics.stigmators
    m.optics.intensity = I
    s = beam_spot()
    e = s["e"]
    e0 = float(np.hypot(*e))
    if e0 < tol:
        return e0, e0
    g0 = stig.condenser_stigmator
    base = np.array([g0.x, g0.y])
    setp = lambda v: setattr(stig, "condenser_stigmator", Point(float(v[0]), float(v[1])))
    best = (e0, base.copy())
    Je = None
    for it in range(iters):
        if Je is None:
            cols = []
            for d in ((probe, 0), (0, probe)):
                setp(base + np.array(d)); cols.append((beam_spot()["e"] - e) / probe)
            setp(base)
            Je = np.column_stack(cols)
        step = -np.linalg.lstsq(Je, e, rcond=None)[0]
        if np.hypot(*step) > 0.4:
            step *= 0.4 / np.hypot(*step)
        base = base + step
        setp(base)
        e_prev, e = e, beam_spot()["e"]
        en = float(np.hypot(*e))
        if en < best[0]:
            best = (en, base.copy())
        if en < tol:
            break
        if en > 0.5 * float(np.hypot(*e_prev)):
            Je = None                                   # slow or the wrong way: a new response from here
            base = best[1].copy(); setp(base); e = beam_spot()["e"]
    setp(best[1])
    return e0, best[0]


_IMG_STATE = {}


def beam_setup():
    """Nano-beam illumination (spot NBD_SPOT, C2 NBD_C2 um), beam centred, condenser astigmatism fixed. Screen in."""
    _IMG_STATE.update(intensity=m.optics.intensity, spot=m.optics.spot_size_index)
    m.detectors.screen.insert()
    m.optics.spot_size_index = NBD_SPOT
    c2ap = m.optics.aperture_mechanisms.get_mechanism("C2")
    c2ap.aperture = next(a for a in c2ap.apertures if a.name == NBD_C2)
    set_mag(BEAM_MAG)
    m.optics.intensity = 0.56
    s = beam_spot()
    for reset in (False, True):                        # off the field: a lower magnification, then beam shift 0
        if s is not None and not s["clipped"] and np.hypot(*(s["c"] - (s["n"] - 1) / 2)) < 0.3 * s["n"]:
            break
        if reset:
            _set_bs((0.0, 0.0))
            set_mag(BEAM_MAG)
            s = beam_spot()
            if s is not None and not s["clipped"]:
                break
        set_mag(BEAM_MAG / 2.5)
        s = beam_spot()
        if s is not None:
            centre_beam(jb_at_mag(BEAM_MAG / 2.5))
        set_mag(BEAM_MAG)
        s = beam_spot()
    if s is None:
        raise RuntimeError("beam not found on the FluCam")
    Jb = jb_at_mag(BEAM_MAG)
    centre_beam(Jb)
    k, I0, r1, r2 = radius_slope(0.60, 0.56)
    log("C2: r = %.0f px/unit x |I - %.4f| at %.0f kx (r %.0f, %.0f px)" % (k, I0, BEAM_MAG / 1e3, r1["r"], r2["r"]))
    e0, _ = c2_stigmate(I0 + 160 / k, tol=0.05)       # coarse, far from crossover (no false minimum)
    centre_beam(Jb)
    _, e1 = c2_stigmate(I0 + 70 / k, tol=0.02)        # fine, nearer crossover (more sensitive)
    centre_beam(Jb)
    k, I0, r1, r2 = radius_slope(I0 + 90 / k, I0 + 45 / k)
    log("C2 astigmatism: ellipticity %.3f -> %.3f; crossover at I = %.4f" % (e0, e1, I0))
    CACHE["c2"] = (k * FIND_MAG / BEAM_MAG, I0)        # px at FIND_MAG per unit intensity, crossover
    return k, I0


def aim_beam(radius_nm=NBD_RADIUS_NM, px_nm=None):
    """At FIND_MAG: shrink the beam to radius_nm on the field centre (where the particle was centred), recentring as
    the intensity walk moves it. Returns the last spot (px at FIND_MAG)."""
    set_mag(FIND_MAG)
    px_nm = px_nm or 1.25e-9 * 94_000 / FIND_MAG * 1e9
    Jb = jb_at_mag(FIND_MAG) if ("Jb", FIND_MAG) in CACHE else None
    k, I0 = CACHE["c2"]
    s = None
    for r_px in (120, 50, radius_nm / px_nm):
        m.optics.intensity = float(I0 + r_px / k)
        if Jb is None:
            Jb = jb_at_mag(FIND_MAG)
        s = centre_beam(Jb, target=bm_to_flu([255.5, 255.5]), tol_px=1.0)
        if s is not None and r_px > 20:                # refine the slope / crossover from this measurement
            k_new = s["r"] / (m.optics.intensity - I0)
            if 0.5 * k < k_new < 2 * k:
                k = k_new
    if s is not None:
        log("beam on the field centre: r = %.1f px (%.1f nm), %.1f px off" % (
            s["r"], s["r"] * px_nm, np.hypot(*(s["c"] - bm_to_flu([255.5, 255.5])))))
    return s


# ================================================================================================ diffraction
def _wavelength_m():
    ht = m.source.acceleration_voltage.value
    return 6.62607e-34 / math.sqrt(2 * 9.10938e-31 * E_CH * ht * (1 + E_CH * ht / (2 * 9.10938e-31 * 2.99792e8 ** 2)))


def nbd_dose_setup(margin=0.5, max_mrad=210.0):
    """Screen current -> peak dose rate at the longest camera length from one safe frame -> the shortest camera
    length that keeps the central beam below margin x the damage limit. Leaves the projector in diffraction."""
    m.detectors.screen.insert()
    m.optics.projector_mode = ProjectorMode.DIFFRACTION
    current = m.detectors.screen.measure_current()
    m.detectors.screen.retract()
    cls = m.optics.camera_length.available_values
    lam = _wavelength_m()
    cal_cl = max(cls, key=lambda c: c.nominal); m.optics.camera_length.value = cal_cl; cl0 = cal_cl.nominal
    cal = m.acquisition.acquire_camera_image_advanced(CameraAcquisitionSettings(
        camera_detector=CameraType.BM_CETA, size=1024, exposure_time=0.5, frame_combining=18))
    d = cal.data.astype(float)
    rate0 = current / E_CH * d.max() / max(d.sum(), 1e-12) / (4096 / d.shape[0]) ** 2
    mrad0 = cal.metadata.binary_result.pixel_size.x * lam * 1e3 * d.shape[0]
    ok = [c.nominal for c in cls if rate0 * (cl0 / c.nominal) ** 2 < margin * DAMAGE and mrad0 * cl0 / c.nominal <= max_mrad]
    cl = min(ok) if ok else cl0
    m.optics.camera_length.value = next(c for c in cls if c.nominal == cl)
    rate = rate0 * (cl0 / cl) ** 2
    frames = 18
    t_exp = float(np.clip(0.5 * FULL_WELL * frames / max(rate, 1e-9), 0.01, 2.0))
    st = CameraAcquisitionSettings(camera_detector=CameraType.BM_CETA, size=1024, exposure_time=t_exp,
                                   frame_combining=frames)
    log("NBD: screen current %.3g A, CL %.0f mm (%.0f mrad across), peak %.3g e/px/s (limit %.0e), %.2f s x %d" % (
        current, cl * 1e3, mrad0 * cl0 / cl, rate, DAMAGE, t_exp, frames))
    CACHE["nbd_settings"] = st
    return st


_JIT = [1.0]


def nbd_pattern():
    """One two-beam pattern. In the twin's progressive mode (lod=auto) a repeated frame without a beam or tilt change
    returns the slower dynamical pattern instead; a sub-nm beam-shift nudge keeps every frame two-beam (fast, and
    what the analysis is built for)."""
    _JIT[0] = -_JIT[0]
    b = _bs()
    _set_bs(b + np.array([_JIT[0] * 0.2e-9, 0.0]))
    m.optics.projector_mode = ProjectorMode.DIFFRACTION
    img = m.acquisition.acquire_camera_image_advanced(CACHE["nbd_settings"])
    P = img.data.astype(float)
    return P, img.metadata.binary_result.pixel_size.x * _wavelength_m() * 1e3


def back_to_imaging():
    m.optics.projector_mode = ProjectorMode.IMAGING
    m.detectors.screen.retract()
    c2ap = m.optics.aperture_mechanisms.get_mechanism("C2")
    c2ap.aperture = next(a for a in c2ap.apertures if a.name == "150")
    m.optics.spot_size_index = _IMG_STATE.get("spot", 3)
    m.optics.intensity = _IMG_STATE.get("intensity", 0.75)


def background(P, size=31):
    """Wide median background, computed on a 4x smaller copy (a 31 px median of a 1024 px frame takes 10 s)."""
    import cv2
    n0, n1 = P.shape
    f = 4
    small = cv2.resize(P.astype(np.float32), (n1 // f, n0 // f), interpolation=cv2.INTER_AREA)
    bg = median_filter(small, size=max(3, size // f | 1))
    return cv2.resize(bg, (n1, n0), interpolation=cv2.INTER_LINEAR).astype(float)


def g2d(X, A, x0, y0, s, b0, bx, by):
    x, y = X
    return (A * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s * s)) + b0 + bx * (x - x0) + by * (y - y0)).ravel()


def analyse(P, mpx, basis=None, min_spots=4):
    """Bragg spots (2D Gaussians), lattice 000 = o (free), basis a, b, Laue-circle centre C (|u|^2 = 2 u.C).
    mrad, +y up, transmitted beam at 0. Also o_abs: 000 from the camera centre = the beam tilt tau (in the twin the
    spots sit at g lambda + tau around the optical axis). The zone axis lies on the OPTICAL axis when C = -tau, so
    the error to drive to zero is E = C + o_abs. None if there is no lattice."""
    n = P.shape[0]; yy, xx = np.mgrid[:n, :n]

    def fit(x0, y0, w):
        sl = (slice(int(round(y0)) - w, int(round(y0)) + w + 1), slice(int(round(x0)) - w, int(round(x0)) + w + 1))
        z = P[sl]
        p, _ = curve_fit(g2d, (xx[sl], yy[sl]), z.ravel(), p0=[z.max() - np.median(z), x0, y0, 2, np.median(z), 0, 0],
                         maxfev=4000)
        return p
    ic, jc = np.unravel_index(np.argmax(gaussian_filter(P, 2)), P.shape)
    try:
        pc = fit(jc, ic, 12)
    except Exception:
        return None
    cx, cy = pc[1], pc[2]
    mr = lambda x, y: np.array([(x - cx) * mpx, -(y - cy) * mpx])
    S = gaussian_filter(P - background(P), 1.5)
    v = S.ravel()
    for _ in range(10):
        v = v[np.abs(v - v.mean()) < 3 * v.std()]
    spots = []
    for i, j in np.argwhere((S == maximum_filter(S, 15)) & (S > 8 * v.std())):
        if np.hypot(*mr(j, i)) < 5.0 or not (8 <= i < n - 8 and 8 <= j < n - 8):
            continue
        try:
            p = fit(j, i, 7)
        except (RuntimeError, ValueError):
            continue
        if 0.8 < abs(p[3]) < 6 and p[0] > 0 and np.hypot(p[1] - j, p[2] - i) < 3:
            spots.append((mr(p[1], p[2]), 2 * np.pi * p[0] * p[3] ** 2))
    spots.sort(key=lambda s: -s[1])
    spots = [s for s in spots if s[1] > 2e-3 * spots[0][1]] if spots else []
    if len(spots) < min_spots:
        return None
    G = np.array([s[0] for s in spots]); I = np.array([s[1] for s in spots])
    try:
        if basis is None:
            st = G[:8]
            diffs = sorted((st[i] - st[j] for i in range(len(st)) for j in range(len(st)) if i != j),
                           key=lambda u: np.hypot(*u))
            a = diffs[0]
            b = next(u for u in diffs if abs(a[0] * u[1] - a[1] * u[0]) > 0.5 * np.hypot(*a) * np.hypot(*u))
        else:
            a, b = basis
        o = G[0] - a
        for _ in range(6):
            B = np.column_stack([a, b])
            hk = np.round(np.linalg.solve(B, (G - o).T).T)
            o = o + np.mean(G - o - hk @ B.T, 0)
            sh = np.round(np.linalg.solve(B, -o)); o = o + B @ sh; hk = hk - sh
            M = np.zeros((2 * len(G), 6)); M[0::2, 0] = 1; M[1::2, 1] = 1
            M[0::2, 2] = hk[:, 0]; M[1::2, 3] = hk[:, 0]; M[0::2, 4] = hk[:, 1]; M[1::2, 5] = hk[:, 1]
            sol = np.linalg.lstsq(M, G.ravel(), rcond=None)[0]
            o, a, b = sol[0:2], sol[2:4], sol[4:6]
    except (StopIteration, np.linalg.LinAlgError):
        return None
    res = G - o - hk @ np.column_stack([a, b]).T
    keep = np.hypot(*res.T) < 0.2 * min(np.hypot(*a), np.hypot(*b))   # spots off the net (HOLZ, a neighbour)
    if keep.sum() >= min_spots and not keep.all():
        G, I, hk = G[keep], I[keep], hk[keep]
        M = np.zeros((2 * len(G), 6)); M[0::2, 0] = 1; M[1::2, 1] = 1
        M[0::2, 2] = hk[:, 0]; M[1::2, 3] = hk[:, 0]; M[0::2, 4] = hk[:, 1]; M[1::2, 5] = hk[:, 1]
        sol = np.linalg.lstsq(M, G.ravel(), rcond=None)[0]
        o, a, b = sol[0:2], sol[2:4], sol[4:6]
        res = G - o - hk @ np.column_stack([a, b]).T
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, 1))))
    of = friedel_origin(np.array([sp[0] for sp in spots]))           # 000 from +-g pairs (all spots, not only the net)
    if of is not None and np.hypot(*(of - o)) > 0.3 * min(np.hypot(*a), np.hypot(*b)):
        o_used = of                                                    # the net's origin is off: trust the pairs
    else:
        o_used = o if of is None else of
    u = G - o
    w = np.sqrt(I / I.max())
    C = np.linalg.lstsq(2 * u * w[:, None], (u ** 2).sum(1) * w, rcond=None)[0]
    C_spots = C
    try:
        C = laue_refine(P, mpx, (cx, cy), o, a, b, C)
    except Exception as ex:                                           # noqa: BLE001
        log("  Laue refinement failed (%s): circle through the spots kept" % ex)
    o_abs = o + np.array([(cx - (n - 1) / 2) * mpx, -(cy - (n - 1) / 2) * mpx])
    good = rms < 0.15 * min(np.hypot(*a), np.hypot(*b)) and len(G) >= min_spots
    r = dict(G=G, I=I, o=o, o_friedel=of, a=a, b=b, C=C, C_spots=C_spots, o_abs=o_abs, E=C + o_used, rms=rms,
             n=len(G), ok=bool(good), centre_px=(cx, cy), zone=None)
    if MATERIALS:
        Ga = np.array([sp[0] for sp in spots]); Ia = np.array([sp[1] for sp in spots])
        r["zone"] = index_spots(Ga - o_used, Ia)
    return r


def friedel_origin(G, rmax=6.0, tol=0.35):
    """000 from Friedel pairs: midpoints of spot pairs (g, -g) cluster at 000 (= transmitted beam + beam tilt).
    Returns the cluster centre (mrad, from the transmitted beam) or None if fewer than 2 pairs agree."""
    if len(G) < 4:
        return None
    i, j = np.triu_indices(len(G), 1)
    mids = 0.5 * (G[i] + G[j])
    far = np.hypot(*(G[i] - G[j]).T) > 4.0                             # a real pair is far apart
    mids = mids[(np.hypot(*mids.T) < rmax) & far]
    if len(mids) < 2:
        return None
    d = np.hypot(*(mids[:, None, :] - mids[None, :, :]).transpose(2, 0, 1))
    cnt = (d < tol).sum(1)
    k = int(np.argmax(cnt))
    if cnt[k] < 2:
        return None
    return mids[d[k] < tol].mean(0)


LAUE_RMAX_MRAD = 45.0        # net nodes used by the Laue fit (out to this radius from 000)


def node_intensities(P, mpx, centre_px, o, a, b, rmax=LAUE_RMAX_MRAD, win=4):
    """Background-subtracted intensity at every node u = h a + k b of the fitted net (bright or dark), 4 < |u| < rmax
    mrad, inside the frame. Returns (U (N, 2) mrad from 000, I (N,))."""
    n = P.shape[0]
    S = P - background(P)
    cx, cy = centre_px
    la, lb = np.hypot(*a), np.hypot(*b)
    K = int(rmax / min(la, lb)) + 2
    U, I = [], []
    yy, xx = np.mgrid[-win:win + 1, -win:win + 1]
    disc = xx ** 2 + yy ** 2 <= win ** 2
    for h in range(-K, K + 1):
        for k in range(-K, K + 1):
            u = h * a + k * b
            if not (4.0 < np.hypot(*u) < rmax):
                continue
            g = o + u                                                   # mrad from the transmitted beam
            col, row = cx + g[0] / mpx, cy - g[1] / mpx
            i0, j0 = int(round(row)), int(round(col))
            if not (win <= i0 < n - win and win <= j0 < n - win):
                continue
            I.append(float(S[i0 - win:i0 + win + 1, j0 - win:j0 + win + 1][disc].sum()))
            U.append(u)
    return np.array(U), np.array(I)


def laue_refine(P, mpx, centre_px, o, a, b, C0):
    """Laue-circle centre C from the intensities of ALL net nodes, dark ones included: two-beam excitation error
    s ~ (|u|^2 - 2 u.C) (mrad^2), rocking curve I = A exp(-(s/w)^2 - beta |u|^2). Thin particles light many spots
    near 000 whatever the tilt, which biases a circle through the bright spots towards 000; the dark nodes fix
    that. Grid search over C, then least squares."""
    U, I = node_intensities(P, mpx, centre_px, o, a, b)
    if len(U) < 8:
        return C0
    Ip = np.clip(I, 0, None)
    y = np.sqrt(Ip)                                                    # amplitude-like: tames the strongest spots
    u2 = (U ** 2).sum(1)

    def model(Cx, Cy, w, beta):
        sv = u2 - 2 * (U[:, 0] * Cx + U[:, 1] * Cy)
        return np.exp(-(sv / w) ** 2 - beta * u2)

    best = (-np.inf, None)
    grid = np.arange(-110, 111, 5.0)
    GX, GY = np.meshgrid(grid, grid)
    GX, GY = GX.ravel(), GY.ravel()
    SV = u2[None, :] - 2 * (GX[:, None] * U[None, :, 0] + GY[:, None] * U[None, :, 1])
    yc = (y - y.mean()) / (y.std() + 1e-12)
    for w in (100.0, 250.0, 600.0):
        M = np.exp(-0.5 * (SV / w) ** 2)                               # sqrt of the model
        Mc = M - M.mean(1, keepdims=True)
        cc = (Mc @ yc) / (np.sqrt((Mc ** 2).sum(1)) * np.sqrt(len(y)) + 1e-12)
        k = int(np.argmax(cc))
        if cc[k] > best[0]:
            best = (float(cc[k]), (GX[k], GY[k], w))
    Cx, Cy, w = best[1]
    A0 = max(y.max(), 1e-9)
    f = lambda X, A, Cx, Cy, w, beta: A * np.sqrt(model(Cx, Cy, w, beta))
    p, _ = curve_fit(f, None, y, p0=[A0, Cx, Cy, w, 1e-4], maxfev=5000,
                     bounds=([0, -200, -200, 10, 0], [np.inf, 200, 200, 5000, 0.01]))
    return np.array([p[1], p[2]])


# ================================================================================================ zone indexing
MATERIALS = []               # [(name, Structure)] of the specimen (set by set_sample from the specimen recipe)
_REFL = {}
INDEX_LEN_TOL, INDEX_ANG_TOL = 0.04, 3.0


def set_sample(sample):
    """Crystal structures of the specimen's materials (from the twin's CIF library, by the specimen recipe's
    material names: what the operator knows was loaded; no positions or orientations)."""
    MATERIALS.clear()
    try:
        from tem_twin3 import multiscale as ms
        spec = ms.EXAMPLES.get(sample, {})
        names = []
        for p in spec.get("particles", []) + spec.get("phases", []):
            for k in ("material", "core", "shell"):
                if p.get(k) and p[k] not in names:
                    names.append(p[k])
        for nm in names:
            mat = ms.material(nm)
            if mat.kind == "crystal":
                MATERIALS.append((nm, mat.structure))
    except Exception as ex:                                         # noqa: BLE001
        log("no structures for %s (%s): zones not indexed" % (sample, ex))


def _reflections(name, st, gmax=12.0, hmax=6):
    """Allowed reflections (|F| > 0.5 A) with |g| < gmax 1/nm: hkl (int), g (1/nm, Cartesian), |g|."""
    if name not in _REFL:
        rng = np.arange(-hmax, hmax + 1)
        H = np.array(np.meshgrid(rng, rng, rng, indexing="ij")).reshape(3, -1).T
        H = H[np.abs(H).sum(1) > 0]
        g = H @ np.asarray(st.B, float) * 10.0                       # 1/A -> 1/nm
        gl = np.linalg.norm(g, axis=1)
        sel = gl < gmax
        H, g, gl = H[sel], g[sel], gl[sel]
        F = np.abs(np.asarray(st.structure_factor(H.astype(float))))
        sel = F > 0.5
        _REFL[name] = (H[sel], g[sel], gl[sel])
    return _REFL[name]


def index_spots(U, I, top=5):
    """Zone from pairs of real spots (u = g - 000, the strongest few, non-collinear): spots are allowed reflections,
    whereas a net basis can be a forbidden difference vector in a centred net. Best = smallest indices, then error."""
    order = np.argsort(-I)[:top]
    best = None
    for ii in range(len(order)):
        for jj in range(ii + 1, len(order)):
            a, b = U[order[ii]], U[order[jj]]
            if abs(a[0] * b[1] - a[1] * b[0]) < 0.3 * np.hypot(*a) * np.hypot(*b):
                continue
            z = index_zone(a, b)
            if z is not None and (best is None or (z["maxidx"], z["err"]) < (best["maxidx"], best["err"])):
                best = z
    return best


def index_zone(a_mrad, b_mrad):
    """Index the net basis (two reflections) against the specimen's structures: the zone [uvw] = h1 x h2 with the
    smallest indices among the consistent pairs. Returns dict(uvw, maxidx, material, h1, h2) or None."""
    lam = wavelength_nm()
    la, lb = np.hypot(*a_mrad) * 1e-3 / lam, np.hypot(*b_mrad) * 1e-3 / lam      # 1/nm
    ang = math.degrees(math.acos(np.clip(a_mrad @ b_mrad / np.hypot(*a_mrad) / np.hypot(*b_mrad), -1, 1)))
    best = None
    for name, st in MATERIALS:
        H, g, gl = _reflections(name, st)
        ia = np.nonzero(np.abs(gl - la) < INDEX_LEN_TOL * la)[0]
        ib = np.nonzero(np.abs(gl - lb) < INDEX_LEN_TOL * lb)[0]
        if not len(ia) or not len(ib):
            continue
        ga, gb = g[ia] / gl[ia, None], g[ib] / gl[ib, None]
        cosm = np.clip(ga @ gb.T, -1, 1)
        angs = np.degrees(np.arccos(cosm))
        for i, j in zip(*np.nonzero(np.abs(angs - ang) < INDEX_ANG_TOL)):
            h1, h2 = H[ia[i]], H[ib[j]]
            uvw = np.cross(h1, h2)
            if not uvw.any():
                continue
            gd = np.gcd.reduce(np.abs(uvw[uvw != 0]))
            uvw = uvw // gd
            mx = int(np.abs(uvw).max())
            err = abs(gl[ia[i]] - la) / la + abs(gl[ib[j]] - lb) / lb + abs(angs[i, j] - ang) / 30
            if best is None or (mx, err) < (best["maxidx"], best["err"]):
                best = dict(uvw=uvw.tolist(), maxidx=mx, material=name, h1=h1.tolist(), h2=h2.tolist(), err=err)
    return best


def _draw_pattern(ax, P, mpx, r, title=""):
    plt = _plt()
    ic, jc = np.unravel_index(np.argmax(gaussian_filter(P, 2)), P.shape)
    half = int(30 / mpx)
    sub = P[max(ic - half, 0):ic + half, max(jc - half, 0):jc + half]
    lg = np.log10(np.clip(sub - np.percentile(sub, 5), 1, None))
    ax.imshow(lg, cmap="inferno", extent=[-half * mpx, half * mpx, -half * mpx, half * mpx],
              vmin=np.percentile(lg, 50), vmax=lg.max())
    if r is not None:
        o, C = r["o"], r["C"]
        if np.hypot(*C) > 0.5:
            ax.add_patch(plt.Circle(tuple(o + C), np.hypot(*C), fill=False, color="lime", ls="--", lw=1))
        ax.plot(*o, "o", mfc="none", mec="lime", ms=9, mew=1.5)
        for g in r["G"]:
            ax.plot(*g, "o", mfc="none", mec="c", ms=10, mew=1)
        z = r.get("zone")
        ax.set_title("%s\n%d spots%s, |E| = %.1f mrad" % (
            title, r["n"], (", %s %s" % (z["material"], z["uvw"])) if z else "", np.hypot(*r["E"])), fontsize=9)
    else:
        ax.set_title(title + ": no lattice", fontsize=9)
    ax.set_xlabel("mrad")


def show_pattern(P, mpx, r, title="", name=None):
    if not _want_plots():
        return
    plt = _plt()
    fig, ax = plt.subplots(1, 1, figsize=(5.5, 5.5))
    _draw_pattern(ax, P, mpx, r, title)
    plt.tight_layout()
    _save(fig, None, name or "pattern.png")


def plot_alignment(before, after, hist, name="zone_alignment.png"):
    """Two-beam pattern before and after alignment, and |E| along the way."""
    if not _want_plots():
        return
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    (P0, m0, r0, t0), (P1, m1, r1, t1) = before, after
    _draw_pattern(ax[0], P0, m0, r0, "before: alpha %.2f, beta %.2f deg" % tuple(t0))
    _draw_pattern(ax[1], P1, m1, r1, "after: alpha %.2f, beta %.2f deg" % tuple(t1))
    if hist:
        ax[2].semilogy(range(len(hist)), [max(h[2], 0.1) for h in hist], "o-")
        ax[2].axhline(DONE_MRAD, color="grey", ls=":")
        ax[2].set_xlabel("step"); ax[2].set_ylabel("|E| (mrad), measured"); ax[2].set_title("alignment")
    plt.tight_layout()
    _save(fig, None, name)


def plot_particle(views, name):
    """Crops (+-60 nm) of the particle in several frames: views = [(frame, pixel nm, title)]."""
    if not _want_plots():
        return
    plt = _plt()
    fig, ax = plt.subplots(1, len(views), figsize=(4.5 * len(views), 4.8))
    for a, v in zip(np.atleast_1d(ax), views):
        im, px, title = v[:3]
        sh = v[3] if len(v) > 3 else np.zeros(2)          # tracking-defocus image shift: where the centre appears
        n = im.shape[0]; h = int(min(60 / px, n / 2))
        r0, c0 = int(round(n / 2 + sh[0])), int(round(n / 2 + sh[1]))
        r0, c0 = int(np.clip(r0, h, n - h)), int(np.clip(c0, h, n - h))
        c = im[r0 - h:r0 + h, c0 - h:c0 + h]
        a.imshow(c, cmap="gray", vmin=np.percentile(c, 1), vmax=np.percentile(c, 99.5), extent=[-h * px, h * px, h * px, -h * px])
        a.plot(0, 0, "+", color="yellow", ms=14); a.set_title(title, fontsize=9); a.set_xlabel("nm")
    plt.tight_layout()
    _save(fig, None, name)


# ================================================================================================ tilts
def tilt_deg():
    p = m.specimen.stage.position
    return np.degrees([p.a, p.b])


def tilt_to(a_deg, b_deg):
    """Both tilts approached from below (mechanical backlash: a reversal loses 0.02-0.08 deg)."""
    move(a=math.radians(a_deg - TILT_BACKLASH_DEG), b=math.radians(b_deg - TILT_BACKLASH_DEG))
    move(a=math.radians(a_deg), b=math.radians(b_deg))


# dE/d(alpha, beta) in mrad per degree. E = C + o is the zone axis direction in the beam frame (x, y in mrad), and the
# camera shows the pattern in the beam frame (the lattice origin's offset from the transmitted beam reproduces the
# hidden beam tilt with its sign). Stage tilt alpha turns the specimen about x (the zone moves along -y), beta about y
# (along +x): 1 degree = 17.45 mrad.
JT_DEFAULT = np.array([[0.0, 17.45], [-17.45, 0.0]])
CALIBRATE_TILT = False       # True: measure dE/dtilt on each particle (unreliable far from a zone)


def tilt_jacobian(r0, a0, b0):
    if not CALIBRATE_TILT:
        return JT_DEFAULT
    """dE/d(alpha, beta) in mrad per degree from two small tilts (cached for the session: it is the rotation between
    the pattern and the stage axes, the same for every particle)."""
    if "Jt" in CACHE:
        return CACHE["Jt"]
    basis = (r0["a"], r0["b"])
    cols = []
    for d in ((TILT_CAL_DEG, 0), (0, TILT_CAL_DEG)):
        tilt_to(a0 + d[0], b0 + d[1])
        P, mpx = nbd_pattern()
        r = analyse(P, mpx, basis)
        if r is None:
            tilt_to(a0, b0)
            return None
        cols.append((r["E"] - r0["E"]) / TILT_CAL_DEG)
    tilt_to(a0, b0)
    Jt = np.column_stack(cols)
    log("tilt calibration: dE/dalpha (%.1f, %.1f), dE/dbeta (%.1f, %.1f) mrad/deg" % tuple(Jt.T.ravel()))
    if not (8 < np.hypot(*Jt[:, 0]) < 30 and 8 < np.hypot(*Jt[:, 1]) < 30):
        log("  calibration implausible (17.5 mrad/deg expected): not kept")
        return Jt
    CACHE["Jt"] = Jt
    return Jt


def zone_align(r0, max_iter=8):
    """Tilt until E = C + o ~ 0 (zone axis on the optical axis), Newton steps with the tilt Jacobian, at most
    MAX_TILT_STEP_DEG each. A step that makes |E| clearly worse is undone and the step size halved.
    Returns (final analysis, history [(alpha, beta, |E|)])."""
    a0, b0 = tilt_deg()
    Jt = tilt_jacobian(r0, a0, b0)
    basis = (r0["a"], r0["b"])
    cur, r = np.array([a0, b0]), r0
    hist = [(a0, b0, float(np.hypot(*r0["E"])))]
    best = (np.hypot(*r0["E"]), cur.copy(), r0)
    scale = 1.0
    for it in range(max_iter):
        step = -np.linalg.solve(Jt, best[2]["E"])
        if np.hypot(*step) > MAX_TILT_STEP_DEG:
            step *= MAX_TILT_STEP_DEG / np.hypot(*step)
        step = step * scale
        cur = best[1] + step
        tilt_to(*cur)
        P, mpx = nbd_pattern()
        r2 = analyse(P, mpx, basis)
        if r2 is None or not r2["ok"]:
            log("  align %d: lattice lost at alpha %.3f beta %.3f" % (it + 1, *cur))
            scale *= 0.5
            continue
        e = float(np.hypot(*r2["E"]))
        hist.append((cur[0], cur[1], e))
        log("  align %d: step (%+.3f, %+.3f) deg -> alpha %.3f beta %.3f, |E| = %.2f mrad" % (it + 1, *step, *cur, e))
        if e < best[0]:
            best = (e, cur.copy(), r2)
            scale = min(1.0, scale * 1.5)
        else:
            scale *= 0.5                                  # no better: back to the best tilt, shorter steps
            if scale < 0.1:
                break
        if best[0] < DONE_MRAD:
            break
    if not np.allclose(cur, best[1]):
        tilt_to(*best[1])
    return best[2], hist


# ------------------------------------------------------------------------------------------------ tilt search
TS_STEPS_DEG = (2.0, 1.0, 0.5, 0.25)
TS_MAX_PATTERNS = 36
TS_LIMIT_DEG = (25.0, 20.0)  # stay within |alpha|, |beta| of these


def spot_score(P, mpx, rmax=40.0):
    """How zone-like a two-beam pattern is, without needing a lattice: the number of Bragg spots (> 8 sigma, 5 to
    rmax mrad from the transmitted beam) and their summed peak height relative to the transmitted beam."""
    ic, jc = np.unravel_index(np.argmax(gaussian_filter(P, 2)), P.shape)
    S = gaussian_filter(P - background(P), 1.5)
    v = S.ravel()
    for _ in range(8):
        v = v[np.abs(v - v.mean()) < 3 * v.std()]
    pk = np.argwhere((S == maximum_filter(S, 11)) & (S > 8 * v.std()))
    r = np.hypot(pk[:, 0] - ic, pk[:, 1] - jc) * mpx
    sel = (r > 5.0) & (r < rmax)
    hts = S[pk[sel, 0], pk[sel, 1]] / max(S[ic, jc], 1e-9)
    return int(sel.sum()), float(hts.sum())


def tilt_search(pattern_at, a0, b0, log_fn=None):
    """Greedy compass search in (alpha, beta) on spot_score: from (a0, b0), try +-step in alpha and beta; move to the
    first that improves (number of spots, then summed height); when none does, halve the step. pattern_at(a, b) ->
    (P, mrad/px). Returns (alpha, beta, best pattern, mrad/px, path [(a, b, n, sum)])."""
    log_fn = log_fn or log
    cur = np.array([a0, b0], float)
    P, mpx = pattern_at(*cur)
    best = spot_score(P, mpx)
    path = [(cur[0], cur[1], *best)]
    bestP = P
    for step in TS_STEPS_DEG:
        improved = True
        while improved and len(path) < TS_MAX_PATTERNS:
            improved = False
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cand = cur + step * np.array(d)
                if abs(cand[0]) > TS_LIMIT_DEG[0] or abs(cand[1]) > TS_LIMIT_DEG[1]:
                    continue
                P, mpx = pattern_at(*cand)
                sc = spot_score(P, mpx)
                path.append((cand[0], cand[1], *sc))
                if sc > best:
                    best, cur, bestP, improved = sc, cand, P, True
                    log_fn("  tilt search %.2f deg: alpha %.2f beta %.2f -> %d spots (sum %.2f)" % (step, *cand, *sc))
                    break
                if len(path) >= TS_MAX_PATTERNS:
                    break
    return cur[0], cur[1], bestP, mpx, path


# ================================================================================================ focus (Thon rings)
CS_MM = 1.3                  # the twin's Titan 300 column (twin.instrument); focus_thon had 1.2
FOCUS_OFFSETS_UM = (1.9, 2.3, 2.7, 3.1)   # underfocus readings for the ring fits (rings clearest ~2-3 um at 300 kx)
FOCUS_FRAMES = 3
FOCUS_EXPOSURE = 1.0
FOCUS_INTENSITY = 0.58       # condensed (r ~1 um): ~7x the counts of 0.75, still nearly parallel

try:
    from tem_twin3.autofunctions import power_spectrum as _ps, fit_defocus_map, fit_astigmatism
except Exception:                                              # noqa: BLE001
    fit_defocus_map = None


def wavelength_nm():
    V = m.source.acceleration_voltage.value
    return 1.22639 / math.sqrt(V * (1 + 0.97848e-6 * V))


def _reading_nm(v=None):
    if v is not None:
        m.optics.focusing.tem.defocus = v * 1e-9
        time.sleep(1.0)
    return m.optics.focusing.tem.defocus * 1e9


def _ellipse_fit(ims, px, lam):
    th, d, q = fit_defocus_map(_ps(ims), px, lam, cs_nm=CS_MM * 1e6)
    f = fit_astigmatism(th, d, q)
    if f is None or f[2] > 80:
        return None
    return float(f[0]), float(np.hypot(*f[1])), float(f[2])


VIEWS = {}                   # frames of the chosen particle for the before/after plot
FOCUS_SERIES = []            # (reading, fitted defocus or None, frame, pixel nm) of the last focus run, for the plot


def _fit_at(reading, t, n=FOCUS_FRAMES):
    R = _reading_nm(reading)
    out = [shot(512, t) for _ in range(n)]
    ims = [o.data.astype(float) for o in out]
    px = out[-1].metadata.binary_result.pixel_size.x * 1e9
    r = _ellipse_fit(ims, px, wavelength_nm())
    FOCUS_SERIES.append((R, None if r is None else r[0], ims, px))
    return R, (None if r is None else r[0]), (None if r is None else r[1])


def plot_focus_series(e, sch, name="focus_series.png"):
    """Each focus frame (crop of the particle) and its power spectrum (sum of the frames) with the ring zeros of the
    TRUE defocus as determined (reading + e), and the frame at Scherzer."""
    if not _want_plots() or not FOCUS_SERIES:
        return
    plt = _plt()
    lam = wavelength_nm()
    rows = sorted(FOCUS_SERIES, key=lambda f: f[0])
    _reading_nm(sch)
    fin = [shot(512, FOCUS_EXPOSURE).data.astype(float) for _ in range(FOCUS_FRAMES)]
    rows.append((sch, None, fin, rows[-1][3]))
    k = len(rows)
    fig, ax = plt.subplots(2, k, figsize=(2.9 * k, 6.2))
    for j, (R, fitted, ims, px) in enumerate(rows):
        im = ims[0]; n = im.shape[0]; h = int(min(45 / px, n / 2))
        c = im[n // 2 - h:n // 2 + h, n // 2 - h:n // 2 + h]
        ax[0, j].imshow(c, cmap="gray", vmin=np.percentile(c, 1), vmax=np.percentile(c, 99.5))
        true_df = R + e if e is not None else None
        ax[0, j].set_title(("SCHERZER\n" if j == k - 1 else "") + "reading %.0f nm\n%s" % (
            R, ("true %.0f nm" % true_df) if true_df is not None else ""), fontsize=8)
        P = sum(np.abs(np.fft.fftshift(np.fft.fft2((x - x.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2 for x in ims)
        L = np.log(P + 1)
        kmax = 0.5 / px
        ax[1, j].imshow(L, cmap="gray", vmin=np.percentile(L, 40), vmax=np.percentile(L, 99.8),
                        extent=[-kmax, kmax, kmax, -kmax])
        if true_df is not None and abs(true_df) > 50:
            for nz in range(1, 10):
                kn = math.sqrt(nz / (lam * abs(true_df)))
                if kn < kmax:
                    ax[1, j].add_patch(plt.Circle((0, 0), kn, fill=False, ec="cyan", lw=0.5, ls="--"))
        ax[1, j].set_title("fit %s" % ("%.0f nm" % fitted if fitted is not None else "-"), fontsize=8)
        for a_ in ax[:, j]:
            a_.set_xticks([]); a_.set_yticks([])
    ax[0, 0].set_ylabel("particle (crop)"); ax[1, 0].set_ylabel("power spectrum\n(cyan: predicted zeros)")
    fig.suptitle("focus series at %.0f kx: offset e = %s nm" % (FOCUS_MAG / 1e3, "%+.0f" % e if e is not None else "?"))
    plt.tight_layout()
    _save(fig, None, name)


def focus_scherzer():
    """Objective offset e (true defocus = reading + e) from signed Thon-ring fits (ellipse: per-direction defocus, so
    astigmatism does not bias it) at a few readings 1.9-3.1 um underfocus, where the rings are clearest at 300 kx; the
    beam is condensed (FOCUS_INTENSITY) for counts. The median offset sets the Scherzer reading. The objective is left
    at Scherzer (and the beam at FOCUS_INTENSITY: more counts for the HRTEM). Returns (e, Scherzer reading, fits)."""
    set_mag(FOCUS_MAG)
    m.optics.intensity = FOCUS_INTENSITY
    lam = wavelength_nm()
    D0 = _reading_nm()
    fits = [_fit_at(D0 - o * 1000, FOCUS_EXPOSURE) for o in FOCUS_OFFSETS_UM]
    good = [f for f in fits if f[1] is not None]
    df_sch = -1.2 * math.sqrt(CS_MM * 1e6 * lam)
    if len(good) < 2:                                    # a second chance further out (if the height is off)
        fits += [_fit_at(D0 - o * 1000, FOCUS_EXPOSURE) for o in (3.6, 4.2)]
        good = [f for f in fits if f[1] is not None]
    if len(good) < 2:
        sch = df_sch                                       # fallback: the reading for Scherzer if the offset were 0
        _reading_nm(sch)
        log("focus: rings at fewer than 2 readings: objective at the nominal Scherzer reading %.0f nm" % sch)
        return None, sch, fits
    es = np.array([s - R for R, s, a in good])
    e = float(np.median(es))
    sch = df_sch - e
    _reading_nm(sch)
    astig = [a for R, s, a in good if a is not None]
    log("focus: offset e = %+.0f nm (+-%.0f, %d fits), astigmatism ~%.0f nm; Scherzer %.0f nm -> reading %.0f nm  "
        "(truth: defocus %.0f, Scherzer %.0f)" % (e, es.std(), len(good), np.median(astig), df_sch, sch,
                                                   truth_metrics().get("defocus_nm", float("nan")),
                                                   truth_metrics().get("scherzer_nm", float("nan"))))
    return e, sch, fits


# ------------------------------------------------------------------------------------------------ focus (beam-tilt wobble)
WOBBLE_MAG = 300_000
WOBBLE_TILT = 1.5e-3         # beam tilt (deflector units = rad), +- around the current tilt (5 mrad: the
                             # misaligned pivot points move the beam off a 300 kx field)
WOBBLE_READINGS_UM = (1.0, 0.5, -0.5, -1.0)   # offsets (underfocus +) from the current reading: on both sides of
                             # focus (interpolate, not extrapolate) and far enough from it for contrast
WOBBLE_T = 0.5
WOBBLE_SNR = 8.0             # correlation peak above the map's spread
WOBBLE_SPOT, WOBBLE_INTENSITY = 1, 0.55   # ~50x the default current density at 300 kx (still ~1e-3 of full well)


def _bt():
    b = m.optics.deflectors.beam_tilt
    return np.array([b.x, b.y])


def _set_bt(v):
    m.optics.deflectors.beam_tilt = Point(float(v[0]), float(v[1]))


def _shift_snr(a, b):
    """Shift of a relative to b (sub-pixel) and the peak's height above the correlation map's spread (a straight edge
    correlates along its length, so peak / next-best peak is ~1 there although the shift across the edge is fine)."""
    w = np.outer(taper(a.shape[0]), taper(a.shape[1]))
    A = np.fft.fft2(bandpass(a) * w); B = np.fft.fft2(bandpass(b) * w)
    c = np.fft.fftshift(np.real(np.fft.ifft2(A * np.conj(B))))
    sh, _ = xcorr(a, b)
    return sh, float((c.max() - c.mean()) / (c.std() + 1e-12))


def focus_wobble(plot_dir=None, tag=""):
    """True defocus from the beam-tilt image shift: tilting the beam by +-theta moves the image by ~2 df theta. At a
    few readings either side of focus (where the specimen has contrast) the frames at +-theta are cross-correlated;
    along each wobble axis (x, then y) the shift is a straight line in the reading whose zero is where the TRUE
    defocus is 0. The slope calibrates itself. Both axes are used (a straight edge shows only the motion across it),
    weighted by their slope and fit quality. Works on any features - particle, lacey strand, film - no rings needed.
    Returns (offset e: true = reading + e, details)."""
    set_mag(WOBBLE_MAG)
    spot0, I0 = m.optics.spot_size_index, m.optics.intensity
    m.optics.spot_size_index = WOBBLE_SPOT
    m.optics.intensity = WOBBLE_INTENSITY
    D0 = _reading_nm()
    b0 = _bt()
    rows, pairs = {0: [], 1: []}, []
    try:
        ref = shot(IMG_N, WOBBLE_T).data.astype(float).mean()
        tilt = WOBBLE_TILT
        for off in WOBBLE_READINGS_UM:
            R = _reading_nm(D0 - off * 1000)
            for ax_ in (0, 1):
                d = np.zeros(2); d[ax_] = 1.0
                for _ in range(3):
                    _set_bt(b0 + tilt * d); ip = shot(IMG_N, WOBBLE_T).data.astype(float)
                    _set_bt(b0 - tilt * d); im = shot(IMG_N, WOBBLE_T).data.astype(float)
                    _set_bt(b0)
                    if min(ip.mean(), im.mean()) > 0.5 * ref:
                        break
                    tilt /= 2
                    log("  wobble: beam left the field, tilt -> %.2f mrad" % (tilt * 1e3))
                sh, snr = _shift_snr(ip, im)
                rows[ax_].append((R, sh, snr))
                if ax_ == 0:
                    pairs.append((R, ip, im))
    finally:
        _set_bt(b0)
        _reading_nm(D0)
        m.optics.spot_size_index, m.optics.intensity = spot0, I0
    ests = []
    for ax_ in (0, 1):
        good = [(R, sh) for R, sh, snr in rows[ax_] if snr > WOBBLE_SNR]
        if len(good) < 3:
            continue
        Rs = np.array([g[0] for g in good]); S = np.array([g[1] for g in good])
        co = np.linalg.lstsq(np.column_stack([Rs, np.ones_like(Rs)]), S, rcond=None)[0]
        u = co[0] / max(np.hypot(*co[0]), 1e-12)
        p = np.polyfit(Rs, S @ u, 1)
        resid = float(np.sqrt(np.mean((S @ u - np.polyval(p, Rs)) ** 2)))
        e_ax = p[1] / p[0]
        sig = (resid + 0.05) / abs(p[0])                   # nm: uncertainty of the zero from the scatter
        ests.append((e_ax, sig, ax_, p, Rs, S @ u))
        log("  wobble axis %s: e %+.0f nm (+-%.0f), slope %.4f px/nm, residual %.2f px" % ("xy"[ax_], e_ax, sig, p[0], resid))
    if not ests:
        log("wobble focus: no clear correlation (peak SNR %s)" % [round(r[2], 1) for r in rows[0] + rows[1]])
        return None, dict(rows=rows)
    w = np.array([1 / e_[1] ** 2 for e_ in ests])
    e = float(sum(w_ * e_[0] for w_, e_ in zip(w, ests)) / w.sum())
    log("wobble focus: offset e = %+.0f nm (%d axes; truth defocus at reading %.0f: %.0f)" % (
        e, len(ests), D0, truth_metrics().get("defocus_nm", float("nan"))))
    if plot_dir is not None or PLOT:
        best = min(ests, key=lambda t: t[1])
        _plot_wobble(pairs, [(R, sh, snr) for R, sh, snr in rows[0]], best[4], best[5], best[3], e, plot_dir, tag)
    return e, dict(rows=rows, ests=[(a, b, c) for a, b, c, *_ in ests])


def _plot_wobble(pairs, rows, Rs, su, p, e, plot_dir, tag):
    plt = _plt()
    n = len(pairs)
    fig, ax = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 4))
    for a, (R, ip, im), (_, sh, q) in zip(ax, pairs, rows):
        crop = lambda x: x[128:384, 128:384]
        both = np.hstack([crop(ip), crop(im)])
        a.imshow(both, cmap="gray", vmin=np.percentile(both, 1), vmax=np.percentile(both, 99))
        a.set_title("reading %.0f nm: +tilt | -tilt (x)\nshift (%.1f, %.1f) px, peak SNR %.0f" % (R, sh[0], sh[1], q), fontsize=9)
        a.axis("off")
    rr = np.linspace(min(Rs.min(), -e) - 200, max(Rs.max(), -e) + 200, 50)
    ax[-1].plot(Rs, su, "o"); ax[-1].plot(rr, np.polyval(p, rr), "-")
    ax[-1].axhline(0, color="grey", lw=0.8); ax[-1].axvline(-e, color="r", ls="--", label="true focus: reading %.0f" % -e)
    ax[-1].set_xlabel("objective reading (nm)"); ax[-1].set_ylabel("wobble shift (px)"); ax[-1].legend(fontsize=8)
    fig.suptitle("beam-tilt wobble focus %s" % tag)
    plt.tight_layout()
    _save(fig, plot_dir, "focus_wobble%s.png" % tag)


def _save(fig, plot_dir, name):
    plt = _plt()
    plot_dir = plot_dir or PLOT_DIR
    if plot_dir is not None:
        Path(plot_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(plot_dir) / name, dpi=90)
    if PLOT:
        plt.show()
    plt.close(fig)


def _want_plots():
    return PLOT or PLOT_DIR is not None


# ================================================================================================ HRTEM
HRTEM_SPOT, HRTEM_INTENSITY = 1, 0.55     # ~50x the default current density: a usable HRTEM in 1-2 s
HRTEM_T = 2.0


def hrtem(out_dir, sample, n=None, t=HRTEM_T):
    """660 kx image at the current (Scherzer) focus, brighter illumination. The exposure is chosen from a short test
    frame so the brightest pixel stays below half the full well. Saved as .npy, and as a PNG with its FFT."""
    set_mag(HRTEM_MAG)
    m.optics.spot_size_index = HRTEM_SPOT
    m.optics.intensity = HRTEM_INTENSITY
    test = shot(512, 0.05)
    d = test.data.astype(float)
    if d.mean() < 0.2 * 0.05 * 50:                    # beam not on the field (condenser walk): default illumination
        m.optics.spot_size_index = _IMG_STATE.get("spot", 3)
        m.optics.intensity = _IMG_STATE.get("intensity", 0.75)
        test = shot(512, 0.05); d = test.data.astype(float)
    native = (4096 / d.shape[0]) ** 2
    rate = d.max() / native / 0.05                   # e per native pixel per s at the brightest pixel (approx.)
    t = float(np.clip(min(t, 0.5 * FULL_WELL / max(rate, 1e-9)), 0.05, 4.0))
    img = shot(n or HRTEM_N, t)
    a, b = tilt_deg()
    path = Path(out_dir) / ("%s_hrtem_a%.2f_b%.2f_%d.npy" % (sample, a, b, int(time.time())))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, img.data)
    if _want_plots():
        plt = _plt()
        im = img.data.astype(float)
        px = img.metadata.binary_result.pixel_size.x * 1e9
        nn = im.shape[0]
        fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
        ax[0].imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.5),
                     extent=[0, nn * px, nn * px, 0])
        ax[0].set_title("HRTEM %.0f kx, alpha %.2f beta %.2f, %.2f s, objective %.0f nm" % (
            HRTEM_MAG / 1e3, a, b, t, m.optics.focusing.tem.defocus * 1e9), fontsize=9); ax[0].set_xlabel("nm")
        P = np.log(np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * np.outer(np.hanning(nn), np.hanning(nn))))) ** 2 + 1)
        kmax = 0.5 / px
        ax[1].imshow(P, cmap="gray", vmin=np.percentile(P, 50), vmax=np.percentile(P, 99.9), extent=[-kmax, kmax, kmax, -kmax])
        ax[1].set_title("FFT (1/nm)", fontsize=9)
        plt.tight_layout()
        _save(fig, None, "hrtem.png")
    log("HRTEM saved: %s (%.2f s)" % (path.name, t))
    return str(path)


# ================================================================================================ the whole run
SURVEY = True                # True: survey all candidates with beam shift from one position (fast); False: one by one
SURVEY_MAX = 15
SURVEY_RMAX_NM = 350.0       # beam-shift placement is good to ~20 nm + ~5 % of the distance


def _nbd_illumination():
    if "c2" not in CACHE:
        beam_setup()
    else:
        m.detectors.screen.insert()
        m.optics.spot_size_index = NBD_SPOT
        c2ap = m.optics.aperture_mechanisms.get_mechanism("C2")
        c2ap.aperture = next(a for a in c2ap.apertures if a.name == NBD_C2)


def survey(cands, px_nm):
    """Nano-beam pattern of every candidate without moving the stage: the beam is set up on the field centre, then
    put on each candidate with beam shift (beam-shift Jacobian at FIND_MAG, checked and corrected on the FluCam).
    Returns [(candidate, analysis or None, |E| or None)] in the order measured."""
    _nbd_illumination()
    s0 = aim_beam(px_nm=px_nm)
    if "nbd_settings" not in CACHE:
        nbd_dose_setup()
    Jb = jb_at_mag(FIND_MAG)
    b0 = _bs()
    out = []
    J = CACHE.get(("Jstage", FIND_MAG))
    near = [c for c in cands if c["r_nm"] < SURVEY_RMAX_NM][:SURVEY_MAX] or cands[:3]
    for k, c in enumerate(near):
        _set_bs(b0 + beam_shift_for(c["off_px"], J, px_nm))
        m.detectors.screen.retract()
        P, mpx = nbd_pattern()
        PATTERNS.append((P, mpx, tilt_deg()))
        r = analyse(P, mpx)
        if DIAG:
            DIAG(r)
        e = None if (r is None or not r["ok"]) else float(np.hypot(*r["E"]))
        z = None if r is None else r.get("zone")
        log("  survey %d (%.1f nm at %.0f nm): %s" % (k + 1, c["d_nm"], c["r_nm"], "no lattice" if e is None else
            "%d spots, %s %.1f mrad" % (r["n"], "%s %s" % (z["material"], z["uvw"]) if z else "zone ?", e)))
        c["spots"] = spot_score(P, mpx)
        out.append((c, r, e, P, mpx))
    m.detectors.screen.insert()
    _set_bs(b0)
    plot_survey(out)
    return [(c, r, e) for c, r, e, _, _ in out]


def plot_survey(out, name="survey_patterns.png"):
    if not _want_plots() or not out:
        return
    plt = _plt()
    k = len(out); nc = min(k, 5); nr = int(math.ceil(k / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.8 * nr), squeeze=False)
    for a_, (c, r, e, P, mpx) in zip(ax.flat, out):
        _draw_pattern(a_, P, mpx, r, "%.0f nm particle, %.0f nm out" % (c["d_nm"], c["r_nm"]))
        a_.title.set_fontsize(7)
    for a_ in list(ax.flat)[k:]:
        a_.axis("off")
    fig.suptitle("nano-beam survey: one two-beam pattern per candidate (beam shift, no stage moves)")
    plt.tight_layout()
    _save(fig, None, name)


def pick_from_survey(res):
    """The candidate nearest a dense zone (|E| < ACCEPT_MRAD), or None."""
    ok = []
    for c, r, e in res:
        z = None if r is None else r.get("zone")
        dense = (not MATERIALS) or (z is not None and z["maxidx"] <= DENSE_MAXIDX)
        if e is not None and e < ACCEPT_MRAD and dense and r["n"] >= 6:
            ok.append((e, c))
    if ok:
        return min(ok, key=lambda t: t[0])[1]
    # fallback: no indexed dense zone. A clean lattice with a small |E| is still near SOME zone: try that one.
    loose = [(e, c) for c, r, e in res if e is not None and e < FALLBACK_MRAD and r["n"] >= 6]
    if loose:
        log("no indexed dense zone: falling back to the cleanest near-zone lattice (|E| %.1f mrad)" % min(loose)[0])
        return min(loose, key=lambda t: t[0])[1]
    return None


FALLBACK_MRAD = 30.0


GRID_NM = 12.0


def _bragg_signal(r):
    return 0.0 if r is None else float(r["I"].sum()) * (1.0 if r["ok"] else 0.5)


def beam_grid(J, px_nm, step_nm=GRID_NM):
    """The beam is aimed at the camera centre, which in the twin is ~10-20 nm from where it really lands: a 3x3 grid of
    beam positions (step_nm) around it, keep the one with the strongest Bragg signal. Returns (pattern, mrad/px,
    analysis) at that position, the beam left there."""
    m.detectors.screen.retract()
    b0 = _bs()
    best = None
    for di in (0, -1, 1):
        for dj in (0, -1, 1):
            p = np.array([di, dj]) * step_nm / px_nm
            _set_bs(b0 + beam_shift_for(p, J, px_nm))
            P, mpx = nbd_pattern()
            r = analyse(P, mpx)
            sc = _bragg_signal(r)
            if best is None or sc > best[0]:
                best = (sc, _bs().copy(), P, mpx, r)
    _set_bs(best[1])
    if not np.allclose(best[1], b0):
        log("  beam grid: strongest Bragg signal %.0f nm from the aimed point" % (np.hypot(*(best[1] - b0)) * 1e9))
    return best[2], best[3], best[4]


TILT_SEARCH = True
TS_FIRST_MRAD = 20.0         # |E| above this: tilt search first, then the Laue alignment


def tilt_search_particle(J, res, px_nm):
    """Centre the survey candidate with the most Bragg spots, put the beam on it, compass-search the tilt for the most
    spots, then hand over to the Laue alignment if a dense zone can be indexed. Returns (analysis or None, cand, P)."""
    c = max((c for c, r, e in res), key=lambda c: c.get("spots", (0, 0)))
    log("tilt search on the candidate with the most Bragg spots (%.1f nm, %d spots)" % (c["d_nm"], c["spots"][0]))
    with timed("centre particle"):
        off, im, labels = centre_particle(J, c["area_px"], start_off=c["off_px"], plot_name="particle_centring.png")
    if off is None:
        return None, c, None
    VIEWS["before"] = (im, px_nm, "before tilt search: alpha %.2f beta %.2f\n(68 kx, tracking defocus)" % tuple(tilt_deg()), TD_SHIFT_PX.copy())
    with timed("tilt search"):
        _nbd_illumination()
        aim_beam(px_nm=px_nm)
        P0, mpx0, r0 = beam_grid(J, px_nm)
        a0, b0 = tilt_deg()

        def pattern_at(a, b):
            tilt_to(a, b)
            return nbd_pattern()
        a1, b1, P1, mpx1, path = tilt_search(pattern_at, a0, b0)
        tilt_to(a1, b1)
        plot_tilt_search(path, (P0, mpx0, r0, (a0, b0)), P1, mpx1)
        r1 = analyse(P1, mpx1)
    z = None if r1 is None else r1.get("zone")
    if r1 is not None and r1["ok"] and (not MATERIALS or (z is not None and z["maxidx"] <= DENSE_MAXIDX)):
        log("  tilt search: %s %s indexed, |E| %.1f mrad: Laue alignment next" % (
            z["material"] if z else "", z["uvw"] if z else "", np.hypot(*r1["E"])))
        return r1, c, P1
    log("  tilt search: no dense zone indexed; staying at the tilt with the most spots")
    m.detectors.screen.insert(); back_to_imaging()
    return None, c, None


def plot_tilt_search(path, start, P1, mpx1, name="tilt_search.png"):
    if not _want_plots():
        return
    plt = _plt()
    P0, mpx0, r0, ab0 = start
    fig = plt.figure(figsize=(16, 5.4))
    a1 = fig.add_subplot(1, 3, 1); _draw_pattern(a1, P0, mpx0, r0, "start: alpha %.2f beta %.2f" % tuple(ab0))
    a2 = fig.add_subplot(1, 3, 2); _draw_pattern(a2, P1, mpx1, analyse(P1, mpx1),
                                                  "after search: alpha %.2f beta %.2f" % (path[-1][0], path[-1][1]))
    a3 = fig.add_subplot(1, 3, 3)
    A = np.array([[p[0], p[1]] for p in path]); N = np.array([p[2] for p in path])
    sc = a3.scatter(A[:, 0], A[:, 1], c=N, cmap="viridis", s=40, zorder=3)
    a3.plot(*A[0], "s", mfc="none", mec="k", ms=10)
    best = max(path, key=lambda p: (p[2], p[3])); a3.plot(best[0], best[1], "*", color="r", ms=14)
    plt.colorbar(sc, ax=a3, label="Bragg spots"); a3.set_xlabel("alpha (deg)"); a3.set_ylabel("beta (deg)")
    a3.set_title("tilt search (%d patterns)" % len(path)); a3.set_aspect("equal", adjustable="datalim")
    plt.tight_layout()
    _save(fig, None, name)


def find_zone_particle_survey(J, cands, px_nm):
    with timed("nano-beam survey"):
        res = survey(cands, px_nm)
    c = pick_from_survey(res)
    back_to_imaging()
    if c is None:
        if TILT_SEARCH and res:                           # nothing near a zone: search the tilt on the most
            return tilt_search_particle(J, res, px_nm)    # zone-like candidate (most Bragg spots)
        c = cands[0]
        with timed("centre particle"):
            centre_particle(J, c["area_px"], start_off=c["off_px"], plot_name="particle_centring.png")
        return None, c, None
    log("chosen: candidate at %.0f nm (%.1f nm)" % (c["r_nm"], c["d_nm"]))
    with timed("centre particle"):
        off, im, labels = centre_particle(J, c["area_px"], start_off=c["off_px"], plot_name="particle_centring.png")
    if off is None:
        return None, c, None
    VIEWS["before"] = (im, px_nm, "before alignment: alpha %.2f beta %.2f\n(68 kx, tracking defocus)" % tuple(tilt_deg()), TD_SHIFT_PX.copy())
    with timed("nano-beam"):
        _nbd_illumination()
        aim_beam(px_nm=px_nm)
        P, mpx, r = beam_grid(J, px_nm)
    if r is None or not r["ok"]:
        log("  chosen particle: no lattice at the centre")
        m.detectors.screen.insert(); back_to_imaging()
        return None, c, None
    return r, c, P


def find_zone_particle(J, cands, px_nm):
    """Try the candidates in turn: centre, nano-beam pattern, keep the first that is within ACCEPT_MRAD of a zone axis.
    Returns (analysis, candidate, pattern) or (None, ...)."""
    tried = 0
    last = cands[0]
    here = np.zeros(2)                                    # where the field centre is, in the search frame's pixels
    seen = []
    best_far = None
    for c in cands:
        if tried >= MAX_TRIES:
            break
        tried += 1
        last = c
        with timed("centre particle"):
            off, im, labels = centre_particle(J, c["area_px"], start_off=c["off_px"] - here)
        if off is None:
            here = here                                   # unknown how far it got: keep the estimate
            continue
        here = c["off_px"] + off
        if any(np.hypot(*(here - h)) < 8 for h in seen):
            log("  same particle as before: skipped"); tried -= 1; continue
        seen.append(here.copy())
        with timed("nano-beam"):
            if "c2" not in CACHE:
                beam_setup()
            else:
                m.detectors.screen.insert()
                m.optics.spot_size_index = NBD_SPOT
                c2ap = m.optics.aperture_mechanisms.get_mechanism("C2")
                c2ap.aperture = next(a for a in c2ap.apertures if a.name == NBD_C2)
            s = aim_beam(px_nm=px_nm)
            if "nbd_settings" not in CACHE:
                nbd_dose_setup()
            m.detectors.screen.retract()
            P, mpx = nbd_pattern()
            PATTERNS.append((P, mpx, tilt_deg()))
            r = analyse(P, mpx)
            if DIAG:
                DIAG(r)
        e = None if (r is None or not r["ok"]) else float(np.hypot(*r["E"]))
        z = None if r is None else r.get("zone")
        zt = "" if z is None else ", %s %s" % (z["material"], z["uvw"])
        log("candidate %d (%.1f nm): %s" % (tried, c["d_nm"], "no lattice" if e is None else
                                            "%d spots, zone%s %.1f mrad away" % (r["n"], zt, e)))
        show_pattern(P, mpx, r, "candidate %d" % tried)
        dense = (not MATERIALS) or (z is not None and z["maxidx"] <= DENSE_MAXIDX)
        if e is not None and e < ACCEPT_MRAD and dense and r["n"] >= 6:
            return r, c, P
        if e is not None and (best_far is None or e < best_far[0]):
            best_far = (e, c, r)
        m.detectors.screen.insert()                       # keep the beam settings; back to imaging to find the next
        back_to_imaging()
    return None, last, None


SEARCH_WIDE_MAG = 46_000


def search_wide(J, px_nm, fields=4, step_um=1.5):
    """No candidate at FIND_MAG (sparse specimen): look at SEARCH_WIDE_MAG; move the best wide-field candidate to the
    centre with one stage move and search again at FIND_MAG (a small particle is only a few pixels wide in the wide
    field, so it is not tracked there). No candidate at all: the next field on a spiral."""
    p0 = m.specimen.stage.position
    for f in range(fields):
        if f:
            ang = f * 2.4
            move(x=p0.x + step_um * f * 1e-6 * math.cos(ang), y=p0.y + step_um * f * 1e-6 * math.sin(ang))
            time.sleep(SETTLE_S)
            set_mag(FIND_MAG)
            cands, im, labels = stable_candidates(px_nm)
            if cands:
                log("field %d: %d candidates at %.0f kx" % (f, len(cands), FIND_MAG / 1e3))
                return cands
        Jw = j_at(SEARCH_WIDE_MAG)
        set_mag(SEARCH_WIDE_MAG)
        pxw = px_nm_now()
        cw, im, labels = stable_candidates(pxw)
        log("field %d, wide %.0f kx: %d particles, %d candidates" % (f, SEARCH_WIDE_MAG / 1e3, labels.max(), len(cw)))
        show_candidates(im, labels, cw, "wide field %d" % f, name="particle_search_wide_%d.png" % f)
        for c in cw[:3]:
            x, y = stage_target(Jw, c["off_px"])
            stage_xy(x, y)
            time.sleep(SETTLE_S)
            set_mag(FIND_MAG)
            cands, im, labels = stable_candidates(px_nm)
            if cands:
                return cands
            set_mag(SEARCH_WIDE_MAG)
    set_mag(FIND_MAG)
    return []


# ------------------------------------------------------------------------------------------------ steps
# Each step takes and returns the run state S (a dict), so the notebook can run them one cell at a time.
def step_start(sample, out_dir):
    """Clean start: imaging, objective reading 0 (not reset between specimens), tilts 0 (flat-lying particles have
    a low-index zone near the specimen normal), the specimen's crystal structures, per-specimen caches cleared."""
    for k in list(CACHE):                                 # per specimen (misalignments differ); stage, tilt stay
        if not (isinstance(k, tuple) and k[0] in ("Jstage", "Jb")) and k not in ("Jt", "flu2bm"):
            CACHE.pop(k)
    PATTERNS.clear()
    TIMES.clear()
    m.optics.projector_mode = ProjectorMode.IMAGING
    _IMG_STATE.update(intensity=m.optics.intensity, spot=m.optics.spot_size_index)
    set_sample(sample)
    m.optics.focusing.tem.defocus = 0.0
    _set_bs((0.0, 0.0))                                   # left over from the previous specimen: meaningless here
    tilt_to(0.0, 0.0)
    set_mag(FIND_MAG)
    px_nm = shot(IMG_N, 0.05).metadata.binary_result.pixel_size.x * 1e9
    global PLOT_DIR
    PLOT_DIR = str(Path(out_dir) / ("plots_" + sample))
    return dict(sample=sample, out_dir=out_dir, t_start=time.time(), px_nm=px_nm)


def step_eucentric(S):
    with timed("find area"):
        find_area()
    with timed("stage calibration"):
        j_at(EU_STAGES[0][0])                             # the fine magnification after the coarse height
    with timed("eucentric"):
        S["eu_hist"] = eucentric_staged()
    S["J"] = j_at(FIND_MAG)
    return S


def stable_candidates(px_nm):
    """Candidates found in two consecutive frames (a noise blob is rarely found twice at the same place)."""
    with tracking_defocus() as td:
        im = shot().data.astype(float)
        labels = segment(im)
        _SEARCH_VIEW.update(web=_SEG.get("web"), items=list(_EB_ITEMS), td=td)
        c1 = candidates(labels, px_nm)
        im2 = shot().data.astype(float)
        labels2 = segment(im2)
        c2 = candidates(labels2, px_nm)
    keep = [c for c in c1 if any(np.hypot(*(c["off_px"] - d["off_px"])) < 4 for d in c2)]
    if len(keep) < len(c1):
        log("  %d of %d candidates seen in both frames" % (len(keep), len(c1)))
    return keep, im, labels


def step_search(S):
    with timed("particle search"):
        set_mag(FIND_MAG)
        cands, im, labels = stable_candidates(S["px_nm"])
        log("%d particles, %d candidates at %.0f kx" % (labels.max(), len(cands), FIND_MAG / 1e3))
        show_candidates(im, labels, cands, S["sample"])
        if not cands:
            cands = search_wide(S["J"], S["px_nm"])
    S["cands"] = cands
    if not cands:
        raise RuntimeError("no isolated particle of the right size in the field")
    return S


def step_zone(S):
    """Nano-beam survey of the candidates; the one nearest a dense low-index zone is centred and tilted onto it."""
    VIEWS.clear()
    if SURVEY:
        r, c, P = find_zone_particle_survey(S["J"], S["cands"], S["px_nm"])
    else:
        r, c, P = find_zone_particle(S["J"], S["cands"], S["px_nm"])
    S["particle"] = c
    S["aligned"] = r is not None
    S["E_mrad"] = None
    if r is not None and np.hypot(*r["E"]) > TS_FIRST_MRAD and TILT_SEARCH:
        # far from the zone the Laue estimate is unreliable: first get close with the spot-count tilt search
        with timed("tilt search"):
            a0, b0 = tilt_deg()
            P0, mpx0 = P, (PATTERNS[-1][1] if PATTERNS else 0.2)

            def pattern_at(a, b):
                tilt_to(a, b)
                return nbd_pattern()
            a1, b1, P1, mpx1, path = tilt_search(pattern_at, a0, b0)
            tilt_to(a1, b1)
            plot_tilt_search(path, (P0, mpx0, r, (a0, b0)), P1, mpx1)
            r1 = analyse(P1, mpx1)
        if r1 is not None and r1["ok"]:
            log("  after the tilt search: |E| %.1f mrad (%d spots)" % (np.hypot(*r1["E"]), r1["n"]))
            r, P = r1, P1
    if r is not None:
        before = (P, PATTERNS[-1][1] if PATTERNS else 0.2, r, tilt_deg()) if P is not None else None
        with timed("zone alignment"):
            r, hist = zone_align(r)
            S["align_hist"] = hist
            S["E_mrad"] = float(np.hypot(*r["E"]))
        P2, mpx = nbd_pattern()                          # the pattern at the final tilt
        r2 = analyse(P2, mpx, (r["a"], r["b"])) or r
        if before is not None:
            before = (before[0], mpx, before[2], before[3])
            plot_alignment(before, (P2, mpx, r2, tilt_deg()), hist)
    else:
        log("no candidate near a zone axis: imaging the particle at the centre as it is")
    m.detectors.screen.insert()
    back_to_imaging()
    return S


def focus_auto():
    """Thon rings where there is amorphous carbon (accurate to ~15 nm); the beam-tilt wobble where there is not (lacey
    film, holes: ~10-35 nm). Leaves the objective at the Scherzer reading. Returns (e, Scherzer reading, method)."""
    FOCUS_SERIES.clear()
    lam = wavelength_nm()
    df_sch = -1.2 * math.sqrt(CS_MM * 1e6 * lam)
    e, sch, fits = focus_scherzer()
    good = [f for f in fits if f[1] is not None]
    spread = np.std([s_ - R for R, s_, a in good]) if len(good) >= 2 else np.inf
    method = "thon"
    if e is None or len(good) < 3 or spread > 60:
        log("focus: Thon rings %s: beam-tilt wobble instead" % ("missing" if e is None else
                                                                  "unreliable (%d fits, spread %.0f nm)" % (len(good), spread)))
        _reading_nm(0.0 if e is None else -e)              # start the wobble near focus (by the rings if any)
        ew, _ = focus_wobble(PLOT_DIR, "")
        if ew is None:                                     # too little structure at 300 kx: a wider field
            global WOBBLE_MAG
            mag0 = WOBBLE_MAG
            WOBBLE_MAG = 150_000
            try:
                ew, _ = focus_wobble(PLOT_DIR, "_150kx")
            finally:
                WOBBLE_MAG = mag0
        if ew is not None:
            e, method = ew, "wobble"
        elif e is None:
            method = "nominal"
    sch = df_sch - (e or 0.0)
    set_mag(FOCUS_MAG)
    _reading_nm(sch)
    plot_focus_series(e, sch)
    _reading_nm(sch)
    log("focus (%s): Scherzer reading %.0f nm  (truth: defocus %.0f, Scherzer %.0f)" % (
        method, sch, truth_metrics().get("defocus_nm", float("nan")), truth_metrics().get("scherzer_nm", float("nan"))))
    return e, sch, method


def step_focus(S):
    set_mag(FIND_MAG)
    with timed("re-centre"):
        c = S.get("particle")
        off, im, labels = centre_particle(S["J"], c["area_px"] if c else 50, start_off=np.zeros(2))
    VIEWS["after"] = (im, S["px_nm"], "after alignment: alpha %.2f beta %.2f\n(68 kx, tracking defocus)" % tuple(tilt_deg()), TD_SHIFT_PX.copy())
    if "before" in VIEWS:
        plot_particle([VIEWS["before"], VIEWS["after"]], "particle_before_after.png")
    with timed("focus"):
        S["focus_e"], S["scherzer_reading"], S["focus_method"] = focus_auto()
    return S


def step_image(S):
    with timed("hrtem"):
        S["image"] = hrtem(S["out_dir"], S["sample"])
    TIMES["total"] = time.time() - S["t_start"]
    log("done in %.0f s: %s" % (TIMES["total"], ", ".join("%s %.0f" % kv for kv in TIMES.items())))
    return S


def run_all(sample, out_dir):
    S = step_start(sample, out_dir)
    S = step_eucentric(S)
    S = step_search(S)
    S = step_zone(S)
    S = step_focus(S)
    S = step_image(S)
    return {"images": [S["image"]], "aligned": S["aligned"], "E_mrad": S["E_mrad"], "times": dict(TIMES)}
