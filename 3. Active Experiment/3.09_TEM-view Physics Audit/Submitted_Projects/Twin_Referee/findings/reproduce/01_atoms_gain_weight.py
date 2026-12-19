import numpy as np
import temview_kit as tk
tem = tk.connect()

# A 2 nm crystal, heated from 293 to 1000 K. Vibration should dim these spots.
tem.set(mode="diff", specimen="sto", kV=200, thickness_nm=2, camera_length_mm=1000, holder="heat", temperature_K=293)
tem.step(40)
a = tem.acquire()
cold, k = a["pattern"], a.calibration["k_per_px_invA"]
tem.set(temperature_K=1000)
tem.step(40)
hot = tem.acquire()["pattern"]
y, x = np.mgrid[:256, :256] - 127.5
for name, g in (("110", np.sqrt(2) / 3.905), ("200", 2 / 3.905)):
    ring = abs(np.hypot(x, y) * k - g) < 0.02
    print(f"{name} spots, hot / cold = {hot[ring].sum() / cold[ring].sum():.2f}")

# The same Si/SiO2 interface at two zooms. The X-ray ratio should barely move.
tem.set(holder="room")
r = {}
for fov in (4, 20):
    tem.set(mode="eds", specimen="si", fov_nm=fov, thickness_nm=80, dose=20000)
    s = tem.acquire(steps=200)["spectrum"]                         # 10 eV per channel
    peak = lambda a, b: s[a:b].sum() - (b - a) * (s[a - 6:a].mean() + s[b:b + 6].mean()) / 2
    r[fov] = peak(43, 63) / peak(162, 186)
print(f"O/Si from X-rays, 4 nm field / 20 nm field = {r[4] / r[20]:.2f}")
tem.close()
