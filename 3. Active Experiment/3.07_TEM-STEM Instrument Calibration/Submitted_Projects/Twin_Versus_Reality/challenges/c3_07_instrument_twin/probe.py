"""First look: the same acquisitions on the default twin, against the mystery data."""
import sys, time, numpy as np
K = "../../ext/TEM-view-hackathon-2026"; sys.path.insert(0, K + "/kit")
import temview_kit as tk
D = K + "/challenges/01-twin-vs-reality/data/mystery-A/"; S = np.load(D + "tem_focal_series.npz")["images"]; P = np.load(D + "diffraction_au.npz")["pattern"]; H = np.load(D + "stem_haadf_sto.npz")["image"]
m = tk.connect(); pr = m.profile(); print({k: pr[k] for k in pr if not isinstance(pr[k], dict)})
cc = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
def tem(df, dose): m.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=dose); m.set(defocus_nm=df); return m.acquire()
t = time.time(); a = tem(-150, 400); print("tem %.2f s" % (time.time() - t), a["image"].shape, a["image"].mean(), a.calibration)
t = time.time(); b = tem(-150, 400); print("again %.2f s" % (time.time() - t), "two exposures", cc(a["image"], b["image"]), "with mystery", cc(a["image"], S[0]))
try: z = tem(-150, 0); print("dose 0:", z["image"].mean(), z["image"].std(), cc(z["image"], a["image"]))
except Exception as e: print("dose 0", e)
print({k: v for k, v in m.state().items() if not isinstance(v, (dict, list))})
for mode, kw, ref in (("diff", dict(specimen="au"), P), ("stem", dict(specimen="sto", corrector=True, fov_nm=5), H)):
    try:
        m.set(mode=mode, kV=200, **kw); t = time.time(); q = m.acquire(); print(mode, "%.1f s" % (time.time() - t), {k: getattr(v, "shape", v) for k, v in q.arrays.items()}, q.calibration)
        d = list(q.arrays.values())[0]; print(d.mean(), d.max(), cc(np.log1p(d), np.log1p(ref)) if d.shape == ref.shape else ""); print({k: v for k, v in m.state().items() if not isinstance(v, (dict, list))})
    except Exception as e: print(mode, type(e).__name__, str(e)[:500])
