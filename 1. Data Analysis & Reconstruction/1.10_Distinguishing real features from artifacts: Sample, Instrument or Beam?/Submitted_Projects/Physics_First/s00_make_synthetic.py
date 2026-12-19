import csv
import os
import numpy as np
import temview_kit as tk

# --- settings ---
OUT = "synthetic"
SEED = 10
N_PER_SPEC = 60            # series per specimen setting (half sample, half instrument)
N_FRAMES = 5
N_PX = 224                 # twin image size; the centre 112 px are kept, as in the challenge
CROP = 112
# specimen: kV, pixel (A), defocus range (nm), median stage step (nm), counts range
SPECS = {
    "au": (200, 0.8929, (-140, -80), 0.66, (424, 2794)),
    "si": (200, 0.8929, (-140, -80), 0.61, (357, 2589)),
    "sto": (200, 0.8929, (-140, -60), 0.60, (826, 2807)),
    "gr": (80, 0.2679, (-200, -100), 0.19, (11072, 29957)),
    "bio": (300, 1.7857, (-20, -12), 1.17, (3115, 9786)),
}
KINDS = ["focus", "astig", "drift", "hot", "column", "dead"]

rng = np.random.default_rng(SEED)
os.makedirs(OUT + "/series", exist_ok=True)
tem = tk.connect()
cases = []
truth = []
i = 0
for spec, (kv, pix, dfr, step, cnt) in SPECS.items():
    fov = N_PX * pix / 10.0
    for j in range(N_PER_SPEC):
        origin = "sample" if j % 2 == 0 else "instrument"
        kind = "" if origin == "sample" else KINDS[(j // 2) % len(KINDS)]
        onset = int(rng.integers(1, N_FRAMES))
        df = float(rng.uniform(*dfr))
        counts = float(rng.uniform(*cnt))

        # --- a fresh area at a random place, then the series ---
        tem.fresh_specimen()
        tem.move(float(rng.uniform(-300, 300)), float(rng.uniform(-300, 300)))
        tem.set(mode="tem", specimen=spec, kV=kv, fov_nm=fov, defocus_nm=df)
        tem.aberrations(A1=(0.0, 0.0))
        stage = np.zeros((N_FRAMES, 2))
        drift = np.zeros(2)
        drift_step = rng.normal(0, 1, 2)
        drift_step = drift_step / np.hypot(*drift_step) * step * rng.uniform(0.4, 0.8)
        frames = []
        for k in range(N_FRAMES):
            if k > 0:
                mv = rng.normal(0, step / 1.25, 2)
                stage[k] = stage[k - 1] + mv
                real = mv.copy()
                if kind == "drift" and k >= onset:
                    real = real + drift_step          # moves the specimen, not in the log
                    drift = drift + drift_step
                tem.move(float(real[0]), float(real[1]))
            if kind == "focus" and k == onset:
                dstep = rng.choice([-1, 1]) * rng.uniform(0.15, 0.5) * abs(df)
                tem.set(defocus_nm=df + dstep)
            if kind == "astig" and k == onset:
                tem.aberrations(A1=(float(rng.uniform(0.1, 0.4) * abs(df)), float(rng.uniform(0, 180))))
            img = tem.acquire().arrays["image"].astype(np.float64)
            c0 = (N_PX - CROP) // 2
            img = img[c0:c0 + CROP, c0:c0 + CROP]
            frames.append(img)
        F = np.array(frames)
        F = F / F.mean()

        # --- detector defects are added after simulation, as in the challenge ---
        if kind == "hot":
            ys = rng.integers(0, CROP, int(rng.integers(3, 30)))
            xs = rng.integers(0, CROP, len(ys))
            F[onset:, ys, xs] *= rng.uniform(1.5, 4.0)
        if kind == "column":
            col = int(rng.integers(5, CROP - 5))
            if rng.random() < 0.5:
                F[onset:, :, col] *= rng.choice([-1, 1]) * rng.uniform(0.1, 0.4) + 1.0
            else:
                F[onset:, col, :] *= rng.choice([-1, 1]) * rng.uniform(0.1, 0.4) + 1.0
        if kind == "dead":
            yy, xx = np.indices((CROP, CROP))
            cy, cx = rng.integers(10, CROP - 10, 2)
            rad = rng.uniform(1.5, 4.0)
            F[onset:, (yy - cy) ** 2 + (xx - cx) ** 2 < rad ** 2] *= rng.uniform(0.0, 0.3)
        F = rng.poisson(counts * F).astype(np.float32)
        logged = stage + rng.normal(0, 0.02, stage.shape)
        logged[0] = 0.0

        name = "syn-%03d" % i
        np.savez_compressed(OUT + "/series/" + name + ".npz", frames=F, stage_nm=logged.astype(np.float32))
        cases.append({"case": name, "split": "syn", "file": "series/" + name + ".npz", "specimen": spec,
                      "kV": kv, "pixel_A": pix, "frame_interval_s": 2.0, "dose_e_per_A2_per_s": "",
                      "counts_per_px": int(counts)})
        truth.append({"case": name, "origin": origin, "kind": kind,
                      "onset": onset if origin == "instrument" else ""})
        i += 1
        print(name, spec, origin, kind, onset, flush=True)

# --- save the tables ---
with open(OUT + "/cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(cases[0].keys()))
    w.writeheader()
    w.writerows(cases)
with open(OUT + "/TRUTH.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(truth[0].keys()))
    w.writeheader()
    w.writerows(truth)
print("wrote", i, "synthetic series")
