import numpy as np
import temview_kit as tk
tem = tk.connect()
good = tem.profile()

# A lens and gun with a focal spread several times larger must blur a scanned image at 80 kV.
for detector in ("haadf", "adf", "abf", "bf"):
    im = []
    for Cc, dE in ((1.2, 0.7), (3.0, 1.5)):                        # mm, eV
        tem.set_profile({**good, "Cc": Cc, "dE": dE})
        tem.set(mode="stem", specimen="sto", kV=80, fov_nm=3, detector=detector, convergence_mrad=30, defocus_nm=0)
        im.append(np.array(tem.acquire()["image"], float))
    print(f"{detector:5} image identical: {np.array_equal(*im)!s:5}  contrast {im[0].std() / im[0].mean():.3f} -> {im[1].std() / im[1].mean():.3f}")
tem.close()
