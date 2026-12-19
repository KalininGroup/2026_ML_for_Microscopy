# SKILL
import time
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {
    "task": "raster_count", "instrument": "TEM",   # label completed by hand: the scorer files a skill under "task"
    "name": "count_gold_particles",
    "description": "Counts gold particles in a stage region of about 2 x 2 um: even illumination, "
                   "contrast-minimum focus, registered frame 1 um off focus (particles dark), "
                   "one Hessian blob peak per particle, hole edges rejected.",
    "parameters": {"region_nm": "[x0, y0, x1, y1] in nm, stage read-out frame of the start view"},
}


def _acq(m, size, exp):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    return (np.asarray(im.data).astype(np.float32),
            float(im.metadata.binary_result.pixel_size.x) * 1e9)


def _bin2(d):
    n = d.shape[0] // 2
    return d[:2 * n, :2 * n].reshape(n, 2, n, 2).mean((1, 3))


def _flat(d, px):
    """Relative deviation from a local median background; unlit parts are 0."""
    k = max(1, int(round(6 / px)))
    n = d.shape[0] // k
    s = d[:n * k, :n * k].reshape(n, k, n, k).mean((1, 3))
    bg = ndi.median_filter(s, 15)
    y = (np.arange(d.shape[0]) + 0.5) / k - 0.5
    g = np.meshgrid(y, y, indexing='ij')
    B = ndi.map_coordinates(bg, g, order=1, mode='nearest')
    lit = ndi.binary_erosion(s > 0.5 * np.median(s), iterations=4, border_value=1)
    L = ndi.map_coordinates(lit.astype(np.float32), g, order=0, mode='nearest') > 0.5
    r = np.clip(d / np.maximum(B, 1e-3), 0, 2) - 1
    r[~L] = 0
    return r.astype(np.float32)


def _blob(r, px, s_nm):
    """Smaller Hessian eigenvalue (scale normalised), eigenvalue ratio, smoothed image."""
    s = s_nm / px
    a = ndi.gaussian_filter(r, s, order=(2, 0)) * s * s
    b = ndi.gaussian_filter(r, s, order=(0, 2)) * s * s
    c = ndi.gaussian_filter(r, s, order=(1, 1)) * s * s
    q = np.sqrt(((a - b) / 2) ** 2 + c * c)
    lo, hi = (a + b) / 2 - q, (a + b) / 2 + q
    return lo, lo / np.maximum(hi, 1e-9), ndi.gaussian_filter(r, s)


def _detect(r, px, s_nm):
    lo, ratio, g = _blob(r, px, s_nm)
    sub = lo[::3, ::3]
    med = float(np.median(sub))
    noise = 1.4826 * float(np.median(np.abs(sub - med)))
    w = 2 * max(1, int(round(3.5 / px))) + 1
    floor = max(med + 7 * noise, 1e-4)
    p = np.argwhere((lo == ndi.maximum_filter(lo, size=w)) & (lo > floor))
    i, j = p[:, 0], p[:, 1]
    v, e, dark = lo[i, j], ratio[i, j], g[i, j]
    ok = (dark < 0) & (e > 0.2)
    typ = float(np.percentile(v[ok], 75)) if ok.any() else 0.0
    # nm from the frame centre, (x = column, y = row)
    xy = (p[:, ::-1] + 0.5 - np.array(lo.shape)[::-1] / 2) * px
    return {'xy': xy, 'v': v, 'e': e, 'ok': ok, 'typ': typ, 'noise': noise,
            'map': np.clip(lo, 0, max(typ, 1e-6))}


def _select(D, frac=0.2):
    return D['ok'] & (D['v'] > frac * D['typ'])


def _inside(xy, off, hx, hy):
    q = xy - np.asarray(off)
    return (np.abs(q[:, 0]) <= hx) & (np.abs(q[:, 1]) <= hy)


def _shift(a, b, px):
    """Displacement (x, y) in nm of the content of b relative to a."""
    A = np.fft.rfft2(a - a.mean())
    B = np.fft.rfft2(b - b.mean())
    c = np.fft.irfft2(np.conj(A) * B, s=a.shape)
    c = ndi.gaussian_filter(c, 1.0, mode='wrap')
    i = np.array(np.unravel_index(int(c.argmax()), c.shape), float)
    n = np.array(c.shape)
    i = np.where(i > n / 2, i - n, i)
    return i[::-1] * px, float((c.max() - c.mean()) / c.std())


def run(microscope, **params):
    m = microscope
    T0 = time.time()

    def log(*a):
        print('[%.1fs]' % (time.time() - T0), *a)

    R = [float(v) for v in params['region_nm']]
    cen = np.array([(R[0] + R[2]) / 2, (R[1] + R[3]) / 2])
    hx, hy = abs(R[2] - R[0]) / 2, abs(R[3] - R[1]) / 2
    o = m.optics
    tem = o.focusing.tem
    av = list(o.magnification.available_values)
    nom = np.array([float(getattr(v, 'nominal', v)) for v in av])

    def setmag(v):
        o.magnification.value = av[int(np.argmin(np.abs(nom - v)))]

    def pos():
        p = m.specimen.stage.position
        return np.array([p.x, p.y]) * 1e9

    def move(c):
        m.specimen.stage.absolute_move(StagePosition(x=float(c[0]) * 1e-9, y=float(c[1]) * 1e-9))
        time.sleep(0.5)

    old = (tem.defocus, o.intensity, o.spot_size_index)
    d0 = old[0]
    count = 0
    try:
        o.spot_size_index = 1
        o.intensity = 0.40
        s0 = pos()

        # focus: minimum of the image contrast, on the start view
        setmag(59000)
        us = np.array([-1.5, -0.75, 0.0, 0.75, 1.5])
        sc = []
        for u in us:
            tem.defocus = d0 + u * 1e-6
            d, px = _acq(m, 1024, 0.5)
            f = ndi.gaussian_filter(_flat(d, px), 0.8 / px)
            sc.append(float(np.mean(np.clip(f, -0.3, 0.3) ** 2)))
        sc = np.array(sc)
        i = int(np.clip(np.argmin(sc), 1, len(us) - 2))
        y0, y1, y2 = sc[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        du = 0.5 * (y0 - y2) / den if den > 0 else 0.0
        u0 = float(us[i] + 0.75 * np.clip(du, -1, 1))
        log('focus contrast', (1e4 * sc).round(3).tolist(), 'minimum %.2f um' % u0)

        # reference frame of the start view, particles dark
        setmag(20000)
        tem.defocus = d0 + (u0 - 1.0) * 1e-6
        d, pa = _acq(m, 2048, 0.5)
        A = _detect(_flat(d, pa), pa, 3.0)
        log('reference px %.3f typ %.4f noise %.5f n %d' % (pa, A['typ'], A['noise'], _select(A).sum()))

        # count frame on the region centre
        move(cen)
        s1 = pos()
        d, px = _acq(m, 4096, 1.0)
        d = _bin2(d)
        px *= 2
        rB = _flat(d, px)
        B = _detect(rB, px, 3.0)
        sh, snr = _shift(A['map'], B['map'], px)
        pred = s0 - s1
        log('count frame px %.3f stage minus centre' % px, (s1 - cen).round(1).tolist(),
            'shift', sh.round(1).tolist(), 'predicted', pred.round(1).tolist(), 'snr %.1f' % snr)
        fov = d.shape[0] * px / 2
        off = sh - (s0 - cen)
        if snr < 8 or np.abs(off).max() > 600:
            log('registration rejected, stage read-out used; offset was', off.round(1).tolist())
            off = cen - s1
        log('region offset in frame', np.round(off, 1).tolist(), 'half field %.0f' % fov)

        sel = _select(B)
        ins = _inside(B['xy'], off, hx, hy)
        n = int((sel & ins).sum())
        # area fraction of the region that is inside the frame
        wx = min(off[0] + hx, fov) - max(off[0] - hx, -fov)
        wy = min(off[1] + hy, fov) - max(off[1] - hy, -fov)
        cover = max(0.3, wx * wy / (4 * hx * hy))
        count = int(round(n / cover))
        log('count', count, 'cover %.3f' % cover, 'typ %.4f noise %.5f' % (B['typ'], B['noise']))

        # diagnostics: threshold, shape, scale and region-size sensitivity
        print(' n at score >.1/.15/.2/.3/.4/.5/.7 typ',
              [int((_select(B, f) & ins).sum()) for f in (.1, .15, .2, .3, .4, .5, .7)])
        print(' n at eigen ratio >.2/.3/.4/.5/.6',
              [int((sel & ins & (B['e'] > t)).sum()) for t in (.2, .3, .4, .5, .6)])
        print(' n by region scale .8/.9/1/1.1',
              [int((sel & _inside(B['xy'], off, hx * f, hy * f)).sum()) for f in (.8, .9, 1, 1.1)],
              'whole field per um2 %.1f' % (sel.sum() / (2 * fov / 1000) ** 2))
        for s in (2.0, 2.5, 4.0):
            D = _detect(rB, px, s)
            k = _inside(D['xy'], off, hx, hy)
            print(' blob scale', s, 'n >.1/.2/.3/.5',
                  [int((_select(D, f) & k).sum()) for f in (.1, .2, .3, .5)])
        q = B['xy'][sel & ins]
        if len(q) > 2:
            dd = np.hypot(q[:, None, 0] - q[None, :, 0], q[:, None, 1] - q[None, :, 1])
            np.fill_diagonal(dd, 1e9)
            nn = dd.min(1)
            print(' NN below 6/8/10/12/15/20 nm', [int((nn < t).sum()) for t in (6, 8, 10, 12, 15, 20)])

        # diagnostic: is the short shift a scale error or a landing error?
        try:
            move(s1 + np.array([250.0, -250.0]))
            s2 = pos()
            d, pc = _acq(m, 2048, 0.5)
            C = _detect(_flat(d, pc), pc, 3.0)
            s12, q12 = _shift(B['map'], C['map'], px)
            nc = int((_select(C) & _inside(C['xy'], off + s12, hx, hy)).sum())
            log('second frame shift', s12.round(1).tolist(), 'predicted', (s1 - s2).round(1).tolist(),
                'snr %.1f' % q12, 'count at 2k', nc)
        except Exception as ex:
            print(' second frame failed', type(ex).__name__, str(ex)[:150])
    finally:
        tem.defocus, o.intensity, o.spot_size_index = old
        setmag(20000)
    return {"count": int(count)}
