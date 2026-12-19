import numpy as np, temview_kit as tk, inspect
tem = tk.connect()
print(inspect.signature(tem.acquire)); print(inspect.signature(tem.set))
for dose in (50, 1e5):
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, dose=dose, fov_nm=20, defocus_nm=-60)
    print("state dose", tem.state()["dose"])
    tem.aberrations(A1=(10, 30))
    imgs=[np.asarray(tem.acquire().image, float) for _ in range(2)]
    A,B=imgs; print(dose, "mean %.4g std %.4g diff-std %.4g"%(A.mean(),A.std(),(A-B).std()))
