import sys, json, time, importlib.util, numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
lo, hi = int(sys.argv[1]), int(sys.argv[2])

def r1(a):
    hp = (a - ndi.gaussian_filter(a, 10))[16:-16, 16:-16]
    return np.corrcoef(hp[:, :-1].ravel(), hp[:, 1:].ravel())[0, 1], np.corrcoef(hp[:-1].ravel(), hp[1:].ravel())[0, 1]

rows = []
with twin(slot=11) as port:
    m = sk.connect(port)
    d = m.optics.deflectors
    info = {"images": 0}
    for seed in range(lo, hi + 1):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        D = sk.metrics(m)["defocus_nm"]
        out = []
        for tx in (-0.01, 0.01):
            d.beam_tilt = (tx, 0.0)
            a, px = mod._snap(m, info)
            out += list(r1(a))
        d.beam_tilt = (0.0, 0.0)
        rows.append(out)
        mag = np.hypot(out[0], out[1])
        print("seed %3d D=%7.0f  tilt-: rx %.3f ry %.3f |r| %.3f   tilt+: rx %.3f ry %.3f |r| %.3f" % (seed, D, out[0], out[1], mag, out[2], out[3], np.hypot(out[2], out[3])), flush=True)
        mod.run(m, **params)
r = np.array(rows)
mag = np.hypot(r[:, 0], r[:, 1])
print("min |r| (tilt -) %.3f  min over tilt+ %.3f ; min |r|: seeds %s" % (mag.min(), np.hypot(r[:, 2], r[:, 3]).min(), np.argsort(mag)[:5] + lo))
