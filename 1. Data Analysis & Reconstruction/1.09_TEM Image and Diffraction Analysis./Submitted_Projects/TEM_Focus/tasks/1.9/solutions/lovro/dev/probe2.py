import numpy as np, csv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from env import *
DD = TV + "/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data"
tem = tk.connect(); tem.set_profile({**tem.profile(), "corrector": False})
def sim(df, a1=0, ang=0):
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=float(df)); print(tem.aberrations(A1=(float(a1), float(ang))))
    return tem.acquire().arrays["image"]
a = sim(-80, 0, 0); b = sim(-80, 40, 30)
print("diff astig", np.abs(a-b).max())
img = np.load(f"{DD}/ctf/ctf-045.npz")["image"]
fig, ax = plt.subplots(1, 3, figsize=(15, 5)); ax[0].imshow(img, cmap="gray"); ax[1].imshow(a, cmap="gray"); ax[2].imshow(np.log(np.abs(np.fft.fftshift(np.fft.fft2(img-img.mean())))+1), cmap="gray")
plt.savefig(str(__import__("pathlib").Path(__file__).resolve().parent / "ctf045.png"), dpi=55)
