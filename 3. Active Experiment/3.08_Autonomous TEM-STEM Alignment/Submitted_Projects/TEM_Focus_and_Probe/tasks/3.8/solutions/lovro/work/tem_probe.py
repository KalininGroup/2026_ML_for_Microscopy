import sys, time, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit")
import temview_kit as tk
m = tk.connect(); m.set(kV=200)
info = m.challenge("tem-focus-stig", seed=101); print(info["target"])
hid = m.reveal()["hidden"]; print(hid)
s = tk.Sealed(m, budget=60)
st = s.state(); print({k: st[k] for k in ["mode","defocus_nm","fov_nm","dose","convergence_mrad"]})
t = time.time(); a = s.acquire(); print("acq", round(time.time()-t,2), a, a.meta)
I = a.image; print(I.shape, I.mean(), I.std())
b = s.acquire(); print("identical", np.array_equal(a.image, b.image))
t = time.time(); r = s.analyze("fit_ctf"); print("fit", round(time.time()-t,2), r)
print(m.profile())
np.save("tem1.npy", I)
