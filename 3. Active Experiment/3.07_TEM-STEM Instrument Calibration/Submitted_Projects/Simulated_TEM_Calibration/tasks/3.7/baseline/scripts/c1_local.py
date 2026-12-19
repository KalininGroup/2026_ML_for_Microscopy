"""Challenge 1 (task 3.7) local harness. ANSWER.json is held by the organizers, so this builds self-made mystery
instruments (11 hidden parameters drawn uniformly from the allowed ranges in mystery-A/README.json), records the
same TEM focal series with ~200 counts/px Poisson noise, runs the starter notebook's Cs/Cc grid fit unchanged,
and scores it (and the untouched default profile) with the official score_profile.py."""
import json, os, sys, subprocess, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repo/kit")); os.environ.setdefault("TEMVIEW_ROOT", str(ROOT / "TEM-view"))
import temview_kit as tk
C1 = ROOT / "repo/challenges/01-twin-vs-reality"
info = json.load(open(C1 / "data/mystery-A/README.json"))
DF = info["files"]["tem_focal_series.npz"]["defocus_nm_nominal"]
tem = tk.connect(); base = tem.profile(); out = ROOT / "c1_local"; out.mkdir(exist_ok=True)

def radial_ps(img, nbins=90):  # from notebooks/01_twin_vs_reality.ipynb
    a = img - img.mean(); f = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))))) ** 2
    y, x = np.indices(f.shape); r = np.hypot(y - f.shape[0] // 2, x - f.shape[1] // 2).astype(int)
    p = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return np.log(p[3:nbins])

def simulate_series(profile):
    tem.set_profile(profile)
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
    res = []
    for df in DF:
        tem.set(defocus_nm=float(df)); res.append(tem.acquire()["image"])
    return res

def official(profile, answer):
    json.dump(profile, open(out / "mine.json", "w")); json.dump({"profile": answer}, open(out / "answer.json", "w"))
    r = subprocess.run([sys.executable, str(C1 / "score_profile.py"), str(out / "mine.json"), str(out / "answer.json")], capture_output=True, text=True)
    return json.loads(r.stdout)

tot_s, tot_d, t0 = [], [], time.time()
for seed in range(5):
    rng = np.random.default_rng(seed)
    hidden = {**base, **{k: float(rng.uniform(*v["allowed"])) for k, v in info["fit_these"].items()}}
    data = [rng.poisson(np.clip(i, 0, None) / i.mean() * 200).astype(np.float32) for i in simulate_series(hidden)]
    data_ps = [radial_ps(i) for i in data]
    def cost(cs, cc):
        sim = simulate_series({**base, "CsUnc": cs, "Cc": cc})
        return sum(np.mean((radial_ps(s) - d - (radial_ps(s) - d).mean()) ** 2) for s, d in zip(sim, data_ps))
    grid = [(cs, cc) for cs in (0.8, 1.2, 1.6, 2.0, 2.4, 2.8) for cc in (1.0, 2.0, 3.0)]
    costs = {g: cost(*g) for g in grid}; best = min(costs, key=costs.get)
    s = official({**base, "CsUnc": best[0], "Cc": best[1]}, hidden); d = official(base, hidden)
    tot_s.append(s["total"]); tot_d.append(d["total"])
    print(f"seed {seed}: hidden Cs {hidden['CsUnc']:.2f} Cc {hidden['Cc']:.2f} -> starter fit {best}; starter total {s['total']} (Cs {s['per_parameter']['CsUnc']}, Cc {s['per_parameter']['Cc']}); default profile total {d['total']}")
print(f"mean over 5 self-made mystery instruments: starter {np.mean(tot_s):.1f}, default profile {np.mean(tot_d):.1f}; wall {time.time()-t0:.1f}s")
print("profile_fields:", json.dumps(tem.profile_fields())[:900])
tem.set_profile(base); tem.close()
