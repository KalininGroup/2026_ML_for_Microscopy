"""C1 harness: render the three mystery-A acquisitions for any profile, add Poisson noise, score like score_profile.py.
Run from repo root with PYTHONPATH/TEMVIEW_ROOT set (see RESULTS.md). Truth is only ever used for self-generated cases."""
import numpy as np, json, os
import temview_kit as tk

_tem = None
def tem():
    global _tem
    if _tem is None:
        _tem = tk.connect()
    return _tem

DEFOC = [-150, -120, -90, -60, -30]
FIT = {  # name: (lo, hi, tol)
    "CsUnc": (0.8, 2.8, 0.05), "Cc": (1.0, 3.0, 0.15), "dE": (0.3, 1.2, 0.08), "convTEM": (0.03, 0.15, 0.015),
    "magCal": (0.92, 1.08, 0.005), "camLCal": (0.9, 1.1, 0.005), "ellip": (0.0, 0.04, 0.003),
    "ellipAng": (-90, 90, 5.0), "sourceSize": (0.4, 1.5, 0.1), "scanAspect": (0.95, 1.05, 0.005),
    "scanShear": (-3, 3, 0.3)}

def base_profile():
    return tem().profile()

def random_profile(seed):
    r = np.random.default_rng(seed)
    p = dict(base_profile())
    for k, (lo, hi, _) in FIT.items():
        p[k] = float(r.uniform(lo, hi))
    return p

def noisy(img, rng, mean=200.0):
    a = np.asarray(img, float)
    a = np.clip(a, 0, None)
    a = a / a.mean() * mean
    return rng.poisson(a).astype(np.float32)

def render(profile, noise_seed=None, parts=("tem", "diff", "stem")):
    t = tem(); t.set_profile(profile); out = {}
    if "tem" in parts:
        t.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
        out["tem"] = []
        for df in DEFOC:
            t.set(defocus_nm=float(df)); out["tem"].append(np.array(t.acquire().image))
        out["tem"] = np.array(out["tem"])
    if "diff" in parts:
        t.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000, dose=400)
        out["diff"] = np.array(t.acquire()["pattern"])
    if "stem" in parts:
        t.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, convergence_mrad=22, detector="haadf", dose=400)
        out["stem"] = np.array(t.acquire().image)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        for k in out:
            out[k] = np.array([noisy(x, rng) for x in out[k]]) if k == "tem" else noisy(out[k], rng)
    return out

def score(pred, truth):
    tot = 0; wsum = 0; per = {}
    for k, (_, _, tol) in FIT.items():
        e = abs(pred[k] - truth[k])
        if k == "ellipAng":
            e = abs((pred[k] - truth[k] + 90) % 180 - 90)
            w = min(1.0, truth["ellip"] / 0.01)
        else:
            w = 1.0
        s = 100 * np.exp(-e / tol); per[k] = s; tot += w * s; wsum += w
    return tot / wsum, per

def load_mystery(D="tem-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A"):
    return {"tem": np.load(f"{D}/tem_focal_series.npz")["images"], "diff": np.load(f"{D}/diffraction_au.npz")["pattern"],
            "stem": np.load(f"{D}/stem_haadf_sto.npz")["image"]}
