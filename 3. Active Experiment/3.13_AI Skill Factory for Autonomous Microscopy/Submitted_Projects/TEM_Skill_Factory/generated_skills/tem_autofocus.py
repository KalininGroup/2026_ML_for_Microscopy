import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Autofocus by std/mean contrast minimum; ensures enough counts (intensity/beam-shift search) first; coarse-to-fine parabolas.",
         "parameters": {"intensity": 0.4, "exposure": 1.0, "size": 256, "offset_nm": 25.0}}


def _img(m, size, exposure):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exposure).data.astype(float)
    n = im.shape[0]
    b = n // 8
    return im[b:n - b, b:n - b]


def _contrast(m, size, exposure):
    im = _img(m, size, exposure)
    return float(im.std() / max(abs(im.mean()), 1e-9)), float(im.mean())


def _mean(m, size, exposure):
    return float(_img(m, size, exposure).mean())


def _scan(m, f, zs, size, exposure, lsq):
    cs = []
    mu = 0.0
    for z in zs:
        f.defocus = float(z)
        c, mu = _contrast(m, size, exposure)
        cs.append(c)
    cs = np.array(cs)
    print("  z(um):", " ".join(f"{z*1e6:.2f}" for z in zs))
    print("  c    :", " ".join(f"{c:.5f}" for c in cs), f"mean {mu:.0f}")
    i = int(np.argmin(cs))
    best = float(zs[i])
    zu = (np.array(zs) - zs[i]) * 1e6
    if lsq:
        p = np.polyfit(zu, cs, 2)
        if p[0] > 0:
            v = float(np.clip(-p[1] / (2 * p[0]), zu.min(), zu.max()))
            best = float(zs[i] + v * 1e-6)
        else:
            print("  curvature <= 0: use lowest sample")
    elif 0 < i < len(zs) - 1:
        y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
        den = y0 - 2 * y1 + y2
        if den > 0:
            best = float(zs[i] + np.clip(0.5 * (y0 - y2) / den, -1, 1) * (zs[1] - zs[0]))
    return best, i


def _ensure_counts(m, intensity, size, exposure, bs0):
    m.optics.intensity = float(intensity)
    mu = _mean(m, size, exposure)
    print(f"counts at intensity {intensity}: {mu:.1f}")
    if mu >= 150:
        return exposure
    best_i, best_mu = float(intensity), mu
    for it in [0.45, 0.35, 0.5, 0.3, 0.25, 0.2, 0.1]:
        m.optics.intensity = it
        v = _mean(m, size, exposure)
        print(f"  intensity {it}: mean {v:.1f}")
        if v > best_mu:
            best_i, best_mu = it, v
        if v >= 300:
            break
    m.optics.intensity = best_i
    print(f"chosen intensity {best_i} (mean {best_mu:.1f})")
    if best_mu < 150 and bs0 is not None:
        best_bs = (bs0.x, bs0.y)
        for r in [0.2e-6, 0.5e-6, 1e-6, 2e-6]:
            for ang in np.arange(8) * np.pi / 4:
                bx, by = bs0.x + r * np.cos(ang), bs0.y + r * np.sin(ang)
                m.optics.deflectors.beam_shift = Point(float(bx), float(by))
                v = _mean(m, size, exposure)
                print(f"  beam shift ({bx*1e9:.0f},{by*1e9:.0f}) nm: mean {v:.1f}")
                if v > best_mu:
                    best_mu, best_bs = v, (bx, by)
            if best_mu >= 300:
                break
        m.optics.deflectors.beam_shift = Point(float(best_bs[0]), float(best_bs[1]))
        print(f"chosen beam shift {best_bs}, mean {best_mu:.1f}")
    if best_mu < 300:
        exposure = float(min(4.0, exposure * 300.0 / max(best_mu, 1.0)))
        print(f"raise exposure to {exposure:.2f} s")
    return exposure


def run(m, intensity=0.4, exposure=1.0, size=256, offset_nm=25.0, **_):
    f = m.optics.focusing.tem
    old_int = float(m.optics.intensity)
    try:
        bs0 = m.optics.deflectors.beam_shift
        bs0 = Point(float(bs0.x), float(bs0.y))
    except Exception as e:
        print("beam shift read failed", e)
        bs0 = None
    centre = float(f.defocus)
    print(f"start knob {centre*1e9:.0f} nm, intensity {old_int}, beam shift {bs0}")
    try:
        exposure = _ensure_counts(m, intensity, size, exposure, bs0)
        for k, (span, n, lsq) in enumerate([(8e-6, 9, False), (1.6e-6, 7, True), (0.7e-6, 7, True)]):
            zs = centre + np.linspace(-span / 2, span / 2, n)
            centre, i = _scan(m, f, zs, size, exposure, lsq)
            print(f"round {k}: centre {centre*1e9:.0f} nm (idx {i}/{n-1})")
        centre += offset_nm * 1e-9
        f.defocus = centre
        print(f"final knob {float(f.defocus)*1e9:.0f} nm")
    finally:
        m.optics.intensity = old_int
        if bs0 is not None:
            try:
                m.optics.deflectors.beam_shift = bs0
            except Exception as e:
                print("beam shift restore failed", e)
    return {"defocus_m": centre}
