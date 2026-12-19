import json
import numpy as np
import temview_kit as tk

# --- settings ---
DOSES = [10, 100, 1000, 10000]           # e / A^2
OUT = "results/f1_noise_free.json"

# --- two acquisitions in a row at each dose, in 'edu' and in 'realistic' view ---
tem = tk.connect()
res = {}
for realistic in (False, True):
    tem.set(realistic=realistic)
    for mode, extra in (("tem", {"specimen": "au", "fov_nm": 20, "defocus_nm": -60}),
                        ("stem", {"specimen": "sto", "fov_nm": 4})):
        tem.set(mode=mode, kV=200, **extra)
        for dose in DOSES:
            tem.set(dose=dose)
            a = tem.acquire().image.astype(float)
            b = tem.acquire().image.astype(float)
            # Poisson data with N counts per pixel at the mean would give var(a - b) / 2 = mean / N
            key = "%s_%s_dose%d" % ("real" if realistic else "edu", mode, dose)
            res[key] = {"mean": round(float(a.mean()), 5),
                        "var_diff_over_2": float((a - b).var() / 2),
                        "identical": bool(np.array_equal(a, b))}
            print(key, res[key])
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
