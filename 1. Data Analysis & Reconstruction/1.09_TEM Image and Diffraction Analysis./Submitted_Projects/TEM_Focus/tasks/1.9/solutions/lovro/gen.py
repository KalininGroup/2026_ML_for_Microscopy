"""Synthetic part-A cases with known truth from the twin (same recipe as the challenge: au on carbon, 200 kV,
Cs 1.2 mm, uncorrected, fov 20 nm -> 224 px at 0.893 A, defocus -150..-20 nm, A1 0-40 nm along a random axis,
Poisson noise at 50/200/1000 e/px or noise-free). Stage moved to a new area for every case."""
import sys, json, numpy as np
from env import *
N = int(sys.argv[1]) if len(sys.argv) > 1 else 160
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(seed)
tem = tk.connect(); tem.set_profile({**tem.profile(), "corrector": False})
tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20)
print("Cs_um", tem.state()["Cs_um"])
truth = []
for i in range(N):
    df = rng.uniform(-150, -20); a1 = rng.uniform(0, 40); ang = rng.uniform(0, 180)
    tem.move(float(rng.uniform(-300, 300)), float(rng.uniform(-300, 300)))
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=float(df))
    tem.aberrations(A1=(float(a1), float(ang)))
    img = np.asarray(tem.acquire().arrays["image"], dtype=np.float64)
    dose = ["noise-free", 50, 200, 1000][i % 4]
    out = img if dose == "noise-free" else rng.poisson(np.clip(img, 0, None) * dose).astype(np.float32)
    np.savez_compressed(f"synth/s{seed}-{i:03d}.npz", image=out.astype(np.float32))
    truth.append(dict(case=f"s{seed}-{i:03d}", file=f"synth/s{seed}-{i:03d}.npz", dose=str(dose), defocus_nm=df, astigmatism_nm=a1, astigmatism_deg=ang))
json.dump(truth, open(f"synth/truth_s{seed}.json", "w"), indent=0)
print("done", N, img.shape, img.mean())
