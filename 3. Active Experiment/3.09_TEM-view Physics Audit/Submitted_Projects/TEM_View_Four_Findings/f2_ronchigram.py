import json
import numpy as np
import temview_kit as tk

# --- settings ---
OUT = "results/f2_ronchigram.json"

# --- Ronchigrams after changing the specimen, the stage position and the thickness ---
tem = tk.connect()
tem.set(mode="ronch", specimen="au", kV=200, defocus_nm=-50)
ref = tem.acquire().arrays["pattern"].astype(float)
res = {}
changes = [("specimen si", {"specimen": "si"}), ("specimen gr", {"specimen": "gr"}),
           ("specimen sto", {"specimen": "sto"}), ("thickness 60 nm", {"thickness_nm": 60})]
for name, kw in changes:
    tem.set(mode="ronch", specimen="au", kV=200, defocus_nm=-50, thickness_nm=15)
    tem.set(**kw)
    p = tem.acquire().arrays["pattern"].astype(float)
    res[name] = round(float(np.corrcoef(ref.ravel(), p.ravel())[0, 1]), 6)
    print(name, "correlation with the au Ronchigram:", res[name])
tem.set(mode="ronch", specimen="au", kV=200, defocus_nm=-50, thickness_nm=15)
for dx in (50.0, 500.0, 5000.0):
    tem.move(dx, dx)
    p = tem.acquire().arrays["pattern"].astype(float)
    res["stage +%g nm" % dx] = round(float(np.corrcoef(ref.ravel(), p.ravel())[0, 1]), 6)
    print("stage move %g nm:" % dx, res["stage +%g nm" % dx])
# the aberrations do change it, as they should
tem.set(defocus_nm=-60)
p = tem.acquire().arrays["pattern"].astype(float)
res["defocus -60 nm (control)"] = round(float(np.corrcoef(ref.ravel(), p.ravel())[0, 1]), 6)
print("control, defocus -60 nm:", res["defocus -60 nm (control)"])
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
