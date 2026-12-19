"""The README of the challenge does not give the focus of the STEM image. Is a focus other than zero what the small STEM residual asks for? Focus free, with the STEM parameters refitted each time."""
from twin import *
import twin
q = json.load(open(OUT + "mystery-A.json"))["values"]; obs = dict(stem=np.load(D + "stem_haadf_sto.npz")["image"][None].astype(float)); m = scope()
m.set_profile({**m.base, **q}); m.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5); print({k: v for k, v in m.state().items() if not isinstance(v, (dict, list))})
def ren(p, df): m.set_profile({**m.base, **{k: float(v) for k, v in p.items()}}); m.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5); m.set(defocus_nm=float(df)); v = m.acquire()["image"][None].astype(float); return v * 200 / v.mean()
if 'focus' in sys.argv:
  N = ("sourceSize", "magCal", "scanAspect", "scanShear"); s = np.array([.1, .003, .003, .2])
  for df in (-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 2, 4):
    r = least_squares(lambda x: residual(ren({**q, **dict(zip(N, x * s))}, df), obs["stem"]).ravel(), np.array([q[k] for k in N]) / s, bounds=(np.array([.1, .9, .9, -5]) / s, np.array([3, 1.1, 1.1, 5]) / s), diff_step=3e-3, max_nfev=5); print("focus %+.1f nm: mean square %.4f" % (df, 2 * r.cost / len(r.fun)), dict(zip(N, (r.x * s).round(4))), flush=True)
print("other settings the README does not state: residual Cs of the corrector (um) and specimen thickness (nm), focus free")
from scipy.optimize import minimize
def ren2(x, cs, th): m.set_profile({**m.base, **{k: float(v) for k, v in {**q, "sourceSize": float(np.clip(x[0], .1, 3))}.items()}}); m.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, thickness_nm=th); m.aberrations(Cs_um=cs); m.set(defocus_nm=float(x[1])); v = m.acquire()["image"][None].astype(float); return v * 200 / v.mean()
for cs, th in ((5, 15), (12, 15), (16, 15), (20, 15), (25, 15), (30, 15), (40, 15)):
    try: r = minimize(lambda x: np.mean(residual(ren2(x, cs, th), obs["stem"]) ** 2), [.85, 0.], method="Nelder-Mead", options=dict(initial_simplex=[[.85, 0], [.7, 0], [.85, 1.5]], maxfev=45)); print("Cs %+d um, %d nm thick: mean square %.4f at source %.3f, focus %+.2f nm" % (cs, th, r.fun, *r.x), flush=True)
    except Exception as e: print(cs, th, type(e).__name__, str(e)[:200], flush=True)
