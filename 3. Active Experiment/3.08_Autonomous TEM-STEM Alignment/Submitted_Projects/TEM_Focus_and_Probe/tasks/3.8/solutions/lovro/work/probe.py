import sys, time, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
m = tk.connect()
m.set(kV=200)
info = m.challenge("corrector-ronch", seed=1)
print(info)
s = tk.Sealed(m, budget=150, knob_cs_um=0.0)
print(s.state())
t=time.time(); a = s.acquire(); print("acq", time.time()-t)
print(a, a.meta)
I = a.image; print(I.dtype, I.shape, I.min(), I.max(), I.mean())
t=time.time(); b = s.acquire(); print("acq2", time.time()-t, "identical:", np.array_equal(a.image, b.image))
print(m.reveal())
try:
    s.set(ronchAp=60); c = s.acquire(); print("ap60", c.image.shape, c.meta.get("calibration"))
except Exception as e: print("ronchAp err", e)
np.save("r1.npy", I)
print(s.aberrations())
