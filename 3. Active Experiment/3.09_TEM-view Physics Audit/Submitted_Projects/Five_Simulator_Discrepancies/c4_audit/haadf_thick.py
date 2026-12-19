import numpy as np, temview_kit as tk
tem = tk.connect()
r = tem.set(mode="stem", specimen="sto", kV=200, detector="haadf", fov_nm=3, convergence_mrad=25)
print(r); st=tem.state(); print({k:st[k] for k in ("mode","detector","detector_mrad","convergence_mrad","fov_nm","thickness_nm","dose")})
for t in (5,10,20,40,80,160):
    tem.set(thickness_nm=t)
    a=tem.acquire(); im=np.asarray(a.image,float); print("t",t,"mean %.4g max %.4g contrast(std/mean) %.3f"%(im.mean(),im.max(),im.std()/im.mean()), a.meta.get('optics'))
