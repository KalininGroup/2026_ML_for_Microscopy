"""3-image variant: pair (-,+) at z1, then ONE image (+) at the nominal focus z2.
Same-tilt images at z1 and z2 are displaced by theta*c*(z2-z1) (pivot bias cancels), which calibrates the slope."""
import sys, time, importlib.util, numpy as np
from factory.twin import twin, bench
from skimage.registration import phase_cross_correlation
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
TH = float(sys.argv[1])
seeds = []
for s in sys.argv[2:]:
    if "-" in s:
        a, b = s.split("-"); seeds += list(range(int(a), int(b) + 1))
    else:
        seeds.append(int(s))
mod._TH = TH
rows = []
with twin(slot=11) as port:
    m = sk.connect(port)
    f = m.optics.focusing.tem; d = m.optics.deflectors
    for seed in seeds:
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        D = sk.metrics(m)["defocus_nm"]
        z1 = float(f.defocus)
        t0 = time.time()
        d.beam_tilt = (-TH, 0.0); am, px = mod._snap(m)
        d.beam_tilt = (TH, 0.0); ap, _ = mod._snap(m)
        s1 = np.asarray(phase_cross_correlation(am, ap, upsample_factor=20)[0], float)
        slope_nom = 2 * TH / px
        z2 = z1 - mod._signed_norm(s1) / slope_nom
        f.defocus = z2
        bp, _ = mod._snap(m)                     # tilt is still +TH
        d.beam_tilt = (0.0, 0.0)
        ss = np.asarray(phase_cross_correlation(ap, bp, upsample_factor=20)[0], float)   # shift of bp relative to ap
        q = mod._ncc(ap, bp, ss)
        # p+(z2) - p+(z1) = -ss (sign convention: ss registers bp onto ap) -> use consistent signs via s1: shift(am->ap) is s1 = p+(z1)-p-(z1) style
        v = 2.0 * ss / (z2 - z1)               # full-pair slope vector (sign from convention of ss: bp onto ap)
        # s1 = phase_corr(am, ap) registers ap onto am: s1 = -(p+ - p-) ; ss registers bp onto ap: ss = -(p+(z2)-p+(z1))
        z0 = z1 - float(s1 @ v) / float(v @ v) * (1.0)
        f.defocus = z0
        dt = time.time() - t0
        after = sk.metrics(m)["defocus_nm"]
        rows.append((seed, D, after, q))
        print("seed %3d D=%8.1f  z2err=%7.1f  after=%7.2f nm  q_cross=%.2f  ratio=%.4f  3img %.2fs" % (
            seed, D, sk.metrics(m)["defocus_nm"] * 0 + (z2 * 1e9 - z1 * 1e9 + D), after, q, np.sqrt(v @ v) / slope_nom, dt), flush=True)
r = np.array(rows)
print("TH=%.3f  n=%d  |after| mean %.2f max %.2f nm   q_cross min %.2f mean %.2f" % (TH, len(r), np.abs(r[:, 2]).mean(), np.abs(r[:, 2]).max(), r[:, 3].min(), r[:, 3].mean()))
