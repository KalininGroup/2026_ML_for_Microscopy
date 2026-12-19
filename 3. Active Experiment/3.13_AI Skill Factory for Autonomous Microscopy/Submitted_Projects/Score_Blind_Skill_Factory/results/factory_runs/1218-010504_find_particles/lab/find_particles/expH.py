"""Through-focus contrast of the start view for seeds 126 (weak) and 282 (good): 512 px probes, relative defocus steps."""
import importlib.util, sys
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [126, 282]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        m.optics.intensity = float(m.optics.intensity) + 0.42
        f = m.optics.focusing.tem
        print("seed", seed, "start defocus readback (nm):", float(f.defocus) * 1e9, "true defocus", sk.metrics(m)["defocus_nm"])
        for df in [-1500, -1000, -500, 0, 500, 1000, 1500]:
            f.defocus = df * 1e-9
            d, px = mod._acq(m, 512, 0.12)
            rel, bg, valid = mod._prep(d)
            rs = ndi.gaussian_filter(rel, 1.0)
            v = rs[valid]
            sig = 1.4826 * np.median(np.abs(v - np.median(v)))
            dl, _ = mod._detect(rel, valid, px, 20.0)
            q = np.percentile(v, [0.5, 2, 50, 98]) / sig
            print("  df %+5d nm (true %+7.0f)  sigma %.4f  pct(0.5,2,50,98)/sigma %s  detected(lo=20) %d  rel std %.4f" % (
                df, sk.metrics(m)["defocus_nm"], sig, q.round(1), len(dl), float(np.std(rel[valid]))))
        f.defocus = 0.0
