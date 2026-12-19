import json, math, sys, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skimage import io as skio
from skimage.registration import phase_cross_correlation

OUT = "results/factory_runs/1217-231516_particles/lab/find_particles/"
sk = bench()
seeds = [int(a) for a in sys.argv[1:]] or [7, 11, 23]


def hp(d, s=25):
    d = d.astype(float)
    return d - ndi.gaussian_filter(d, s)


def save(name, d):
    lo, hi = np.percentile(d, [0.5, 99.5])
    skio.imsave(OUT + name, (np.clip((d - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), check_contrast=False)


def mt(cfg):
    return json.loads(cfg.get_value("twin.mtruth"))["last"]


def render(ps, C, px, n, variant):
    sx, sy, sw = variant
    a = np.zeros((n, n))
    for q in ps:
        u = (q["x_nm"] - C[0]) / px
        v = (q["y_nm"] - C[1]) / px
        if sw:
            u, v = v, u
        col = n / 2 + sx * u
        row = n / 2 + sy * v
        r, c = int(round(row)), int(round(col))
        if 0 <= r < n and 0 <= c < n:
            a[r, c] += 1
    return ndi.gaussian_filter(a, 2.0)


with twin(slot=17) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        o = m.optics
        i0 = o.intensity
        S0 = m.specimen.stage.position
        print("=== seed", seed, params, "i0", round(i0, 4), "stage0", round(S0.x * 1e9, 1), round(S0.y * 1e9, 1),
              "defocus_nm", sk.metrics(m)["defocus_nm"])
        # fine intensity scan near crossover
        for f in (1.05, 1.1, 1.2, 1.3, 1.5):
            o.intensity = float(i0 * f)
            d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.1).data.astype(float)
            print("  f=%.2f mean=%.4g corner/centre=%.3f std/mean=%.3f" % (f, d.mean(), d[:12, :12].mean() / max(d[58:70, 58:70].mean(), 1e-9), d.std() / d.mean()))
        o.intensity = float(i0 * 1.5)
        cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        imgs = []
        moves = [(0, 0), (1500, 0), (0, 1500)]
        for k, (dx, dy) in enumerate(moves):
            if dx or dy:
                t0 = time.time()
                m.specimen.stage.absolute_move(StagePosition(x=S0.x + dx * 1e-9, y=S0.y + dy * 1e-9, a=0.0, b=0.0))
                print("  move took %.2f s" % (time.time() - t0))
            S = m.specimen.stage.position
            t0 = time.time()
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
            dt = time.time() - t0
            d = img.data.astype(float)
            L = mt(cfg)
            px = img.metadata.binary_result.pixel_size.x * 1e9
            C = L["centre_nm"]
            print("  move", (dx, dy), "reading", round(S.x * 1e9, 1), round(S.y * 1e9, 1), "-> d_reading",
                  round(S.x * 1e9 - S0.x * 1e9, 1), round(S.y * 1e9 - S0.y * 1e9, 1),
                  "| mtruth centre", round(C[0], 1), round(C[1], 1), "px", round(px, 4), "field", round(L["field_nm"], 1),
                  "| centre-reading", round(C[0] - S.x * 1e9, 1), round(C[1] - S.y * 1e9, 1), "| acq %.2fs" % dt,
                  "mean %.4g std %.4g" % (d.mean(), d.std()))
            h = hp(d)
            imgs.append((h, C, px, (S.x * 1e9, S.y * 1e9)))
            if seed == seeds[0]:
                save("s%d_k%d_hp.png" % (seed, k), h)
            if k == 0:
                # orientation + offset search by cross-correlating with rendered truth
                best = None
                F = np.fft.fft2(np.abs(h) - np.abs(h).mean())
                for variant in [(sx, sy, sw) for sw in (0, 1) for sx in (1, -1) for sy in (1, -1)]:
                    R = render(ps, C, px, 1024, variant)
                    cc = np.fft.ifft2(F * np.conj(np.fft.fft2(R - R.mean()))).real
                    idx = np.unravel_index(np.argmax(cc), cc.shape)
                    pk = cc[idx] / (np.linalg.norm(np.abs(h) - np.abs(h).mean()) * np.linalg.norm(R - R.mean()))
                    sh = [(i if i < 512 else i - 1024) for i in idx]
                    print("    variant", variant, "peak %.3f" % pk, "shift(px row,col)", sh)
                    if best is None or pk > best[0]:
                        best = (pk, variant, sh)
                print("   BEST", best)
        # stage motion calibration through registration
        h0, C0, px0, S0r = imgs[0]
        for k in (1, 2):
            h1, C1, px1, S1r = imgs[k]
            sft, err, _ = phase_cross_correlation(h0, h1, upsample_factor=10)
            print("  registration k=%d: shift(row,col px) %s -> nm (%.1f, %.1f) ; mtruth dC (%.1f, %.1f) ; reading d (%.1f, %.1f)" % (
                k, sft, sft[0] * px0, sft[1] * px0, C1[0] - C0[0], C1[1] - C0[1], S1r[0] - S0r[0], S1r[1] - S0r[1]))
        # back to start for the check of high-mag contrast
    # high-mag contrast on the last seed: 94k at origin
    mags = list(o.magnification.available_values)
    for tgt in (59000, 94000, 190000):
        v = min(mags, key=lambda q: abs(q.nominal - tgt))
        o.magnification.value = v
        m.specimen.stage.absolute_move(StagePosition(x=S0.x, y=S0.y, a=0.0, b=0.0))
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
        d = img.data.astype(float)
        L = mt(cfg)
        print("mag", v.nominal, "px", img.metadata.binary_result.pixel_size.x * 1e9, "mean %.4g std %.4g" % (d.mean(), d.std()), "field", L["field_nm"], "centre", L["centre_nm"])
        save("hm_%d.png" % int(v.nominal), hp(d, 40))
