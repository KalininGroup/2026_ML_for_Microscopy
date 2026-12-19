"""Development cases with known answers, made with TEM-view in the same conditions as the challenge (testing only, nothing is trained on them).
python make_dev.py N SEED FOLDER [largest astigmatism, nm; default 40]"""
import csv, sys
import numpy as np
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/kit")
import temview_kit as tk

OUT = sys.argv[3]; r = np.random.default_rng(int(sys.argv[2])); m = tk.connect(); rows = []; AMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 40.
m.set(mode="tem", specimen="au", kV=200, fov_nm=20, corrector=False); print(m.state())
for k in range(int(sys.argv[1])):
    c = (50, 200, 1000, "noise-free")[k % 4]; df, a1, an = r.uniform(-150, -20), r.uniform(0, AMAX), r.uniform(0, 180)
    m.set(defocus_nm=df, dose=(c if c != "noise-free" else 1e6) / .8929 ** 2); m.aberrations(A1=(a1, an)); x = m.acquire()
    if k == 0: print({a: v.shape for a, v in x.arrays.items()}, x.image.mean(), {q: v for q, v in m.state().items() if q in ("defocus_nm", "fov_nm", "dose", "Cs_um", "aberrations", "corrector")})
    np.savez_compressed(f"{OUT}/dev-{k:03d}.npz", image=x.image.astype(np.float32)); s = m.state(); f = m.fit_ctf_image(x.image, 200 / x.image.shape[0], 200, 1.2)
    rows.append(dict(case=f"ctf-{k:03d}", counts=c, defocus_nm=s["defocus_nm"], astigmatism_nm=s["aberrations"]["A1"], astigmatism_deg=s["aberrations"]["A1a"], ref_df=f["defocus_nm"], ref_a=f["astigmatism_nm"], ref_deg=f["astigmatism_deg"]))
w = csv.DictWriter(open(f"{OUT}/dev.csv", "w"), list(rows[0])); w.writeheader(); w.writerows(rows)
for q in rows[:8]: print({a: (round(v, 1) if isinstance(v, float) else v) for a, v in q.items()})
