# Synthetic cases with known answers, recorded like the challenge's: TEM images of gold on carbon
# (200 kV, Cs 1.2 mm, 224 px at 0.893 A) with random defocus and two-fold astigmatism, and
# diffraction patterns of au, si and sto at the challenge's camera lengths. Poisson noise at
# 50, 200 or 1000 counts per pixel, or none. Each case is taken at a fresh stage position.
import csv
import os
import numpy as np
import temview_kit as tk

# --- settings ---
OUT = "synthetic"
N_CTF = 120
N_DIFF = 60
SEED = 19
PIXEL_A = 0.892857
N_PX = 224
DOSES = ["50", "200", "1000", "noise-free"]
DF_RANGE = (-150.0, -20.0)
A1_RANGE = (0.0, 40.0)
CAMERAS = {"600": 0.01142205, "800": 0.00856654, "1000": 0.00685323, "1500": 0.00456882,
           "2000": 0.00342661}
SPECIMENS = ["au", "si", "sto"]
LATTICE_A = {"au": 4.078, "si": 5.431, "sto": 3.905}   # TEM-view's physics.js
STAGE_NM = 500.0          # random stage step before each case (nm)

rng = np.random.default_rng(SEED)
os.makedirs(OUT + "/ctf", exist_ok=True)
os.makedirs(OUT + "/diffraction", exist_ok=True)
tem = tk.connect()
cases = []
truth = []

# --- part A: CTF images ---
for i in range(N_CTF):
    dose = DOSES[i % len(DOSES)]
    df = float(rng.uniform(*DF_RANGE))
    a1 = float(rng.uniform(*A1_RANGE))
    ang = float(rng.uniform(0, 180))
    tem.move(float(rng.uniform(-STAGE_NM, STAGE_NM)), float(rng.uniform(-STAGE_NM, STAGE_NM)))
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=N_PX * PIXEL_A / 10,
            defocus_nm=df)
    tem.aberrations(A1=(a1, ang))
    img = tem.acquire().arrays["image"].astype(np.float64)
    if dose != "noise-free":
        img = rng.poisson(float(dose) * img / img.mean()).astype(np.float32)
    name = "ctf-syn-%03d" % i
    np.savez_compressed(OUT + "/ctf/" + name + ".npz", image=img.astype(np.float32))
    cases.append({"case": name, "part": "ctf", "file": "ctf/" + name + ".npz", "kV": 200, "Cs_mm": 1.2,
                  "pixel_A": PIXEL_A, "counts_per_px": dose, "camera_length_mm": "", "k_per_px_invA": ""})
    truth.append({"case": name, "defocus_nm": df, "astigmatism_nm": a1, "astigmatism_deg": ang,
                  "specimen": "", "a_A": ""})
tem.aberrations(A1=(0.0, 0.0))

# --- part B: diffraction patterns ---
for i in range(N_DIFF):
    dose = DOSES[i % len(DOSES)]
    spec = SPECIMENS[i % len(SPECIMENS)]
    cam = list(CAMERAS)[int(rng.integers(len(CAMERAS)))]
    tem.move(float(rng.uniform(-STAGE_NM, STAGE_NM)), float(rng.uniform(-STAGE_NM, STAGE_NM)))
    tem.set(mode="diff", specimen=spec, kV=200, camera_length_mm=float(cam))
    r = tem.acquire()
    pat = r.arrays["pattern"].astype(np.float64)
    if dose != "noise-free":
        pat = rng.poisson(float(dose) * pat / pat.mean()).astype(np.float32)
    name = "diff-syn-%03d" % i
    np.savez_compressed(OUT + "/diffraction/" + name + ".npz", pattern=pat.astype(np.float32))
    cases.append({"case": name, "part": "diffraction", "file": "diffraction/" + name + ".npz",
                  "kV": 200, "Cs_mm": "", "pixel_A": "", "counts_per_px": dose,
                  "camera_length_mm": cam, "k_per_px_invA": CAMERAS[cam]})
    truth.append({"case": name, "defocus_nm": "", "astigmatism_nm": "", "astigmatism_deg": "",
                  "specimen": spec, "a_A": LATTICE_A[spec]})
    if i < 3:
        print(spec, cam, r.meta.get("calibration"))

with open(OUT + "/cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(cases[0].keys()))
    w.writeheader()
    w.writerows(cases)
with open(OUT + "/TRUTH.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(truth[0].keys()))
    w.writeheader()
    w.writerows(truth)
print("wrote", len(cases), "synthetic cases")
