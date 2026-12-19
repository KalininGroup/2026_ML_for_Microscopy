import temview_kit as tk
tem = tk.connect()

# Mean dark-field signal of the same crystal, 5 to 80 nm thick.
for t in (5, 10, 20, 40, 80):
    tem.set(mode="stem", specimen="sto", kV=200, fov_nm=4, detector="haadf", convergence_mrad=22, thickness_nm=t)
    print(f"{t:3d} nm: mean HAADF signal {tem.acquire()['image'].mean():.4f}")
tem.close()
