"""Self-generated diffraction cases (nominal a, random zone axis / camera length / dose) -> score lattice_fit and baseline.
python shared/diff_selfscore.py gen --seed 1 --n 12 ; python shared/diff_selfscore.py score"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "c3_analysis"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache", "diff_selfscore")
NOM = {"au": 4.078, "si": 5.431, "sto": 3.905}
ZONES = [[0, 0, 1], [0, 1, 1], [1, 1, 1], [0, 1, 2], [1, 1, 2], [0, 1, 3], [1, 2, 3], [1, 1, 0]]


def gen(n, seed):
    import temview_kit as tk
    tem = tk.connect(); os.makedirs(CACHE, exist_ok=True)
    rng = np.random.default_rng(seed); rows = []
    for i in range(n):
        spec = ["au", "si", "sto"][i % 3]; z = ZONES[int(rng.integers(len(ZONES)))]
        cl = int(rng.choice([600, 800, 1000, 1500, 2000])); dose = float(rng.choice([5, 20, 100, 1e6]))
        tem.set(mode="diff", specimen=spec, kV=200, camera_length_mm=cl, dose=dose, zone_axis=z)
        acq = tem.acquire(); img = np.asarray(acq["pattern"], dtype=np.float32)
        cal = acq.calibration
        f = f"d{seed}_{i}.npy"; np.save(os.path.join(CACHE, f), img)
        rows.append(dict(file=f, specimen=spec, a_A=NOM[spec], zone=z, cl=cl, dose=dose, cal=cal))
        print(f, spec, z, cl, dose, cal, flush=True)
    json.dump(rows, open(os.path.join(CACHE, f"truth_{seed}.json"), "w"), default=str)


def score(seed):
    import diff_baseline as B, lattice_fit as L
    T = json.load(open(os.path.join(CACHE, f"truth_{seed}.json"))); tot = {"base": [], "lat": []}
    for t in T:
        img = np.load(os.path.join(CACHE, t["file"]))
        k = float(t["cal"]["k_per_px_invA"]) if isinstance(t["cal"], dict) and "k_per_px_invA" in t["cal"] else None
        if k is None:
            print("no k calibration key; cal =", t["cal"]); return
        sp = B.spots(img)
        if len(sp) >= 2:
            sc, s0, a0 = B.match(np.hypot(sp[:, 0], sp[:, 1]) * k)
        else:
            s0, a0 = "au", 4.078
        r = L.fit(img, k)
        def S(s, a): return (50 if s == t["specimen"] else 0) + 50 * math.exp(-((a - t["a_A"]) / 0.02) ** 2)
        sb = S(s0, a0); sl = S(r["specimen"], r["a_A"]) if r else 0
        tot["base"].append(sb); tot["lat"].append(sl)
        print(t["file"], t["specimen"], t["zone"], "base", s0, round(a0, 3), round(sb), "| lat", (r["specimen"], round(r["a_A"], 3), r["hkl"], r["n_inl"], "/", r["n_spots"]) if r else None, round(sl))
    print({k: round(float(np.mean(v)), 1) for k, v in tot.items()})


if __name__ == "__main__":
    cmd = sys.argv[1]; seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 12
    gen(n, seed) if cmd == "gen" else score(seed)
