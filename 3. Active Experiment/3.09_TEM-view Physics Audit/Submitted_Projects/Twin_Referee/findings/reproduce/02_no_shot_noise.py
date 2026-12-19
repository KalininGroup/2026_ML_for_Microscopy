import numpy as np
import temview_kit as tk
tem = tk.connect()

# "realistic" is documented as "shot noise and real detectors". Compare half an electron per square angstrom with 20000.
for name, s in {"TEM image": dict(mode="tem", specimen="au", fov_nm=10), "STEM image": dict(mode="stem", specimen="sto", fov_nm=4),
                "diffraction": dict(mode="diff", specimen="sto"), "4D-STEM": dict(mode="4d", specimen="sto", fov_nm=2)}.items():
    tem.set(kV=200, realistic=True, **s)
    out = []
    for dose in (0.5, 20000):
        tem.set(dose=dose)
        a = tem.acquire()
        out.append(next(np.array(a[k]) for k in ("image", "pattern", "datacube") if k in a.arrays))
    print(f"{name:12} identical at 0.5 and 20000 e/A2: {np.array_equal(*out)}")
tem.close()
