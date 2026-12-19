import numpy as np, temview_kit as tk
tem = tk.connect()
def run(mode, spec, **kw):
    out=[]
    for t in (5,20,80):
        tem.set(mode=mode, specimen=spec, kV=200, thickness_nm=t, **kw)
        a=tem.acquire(); k="pattern" if mode=="diff" else "image"
        im=np.asarray(a[k] if mode=="diff" else a.image,float)
        out.append((t, tem.state()["thickness_nm"], round(im.mean(),4), round(im.std(),4)))
    print(mode,spec,kw,out)
run("stem","au",detector="haadf",fov_nm=10,convergence_mrad=25)
run("tem","sto",fov_nm=3)
run("stem","sto",detector="haadf",fov_nm=3,convergence_mrad=25)
run("stem","sto",detector="bf",fov_nm=3,convergence_mrad=25)
run("diff","sto",zone_axis=[0,0,1],camera_length_mm=800,dose=1e6)
