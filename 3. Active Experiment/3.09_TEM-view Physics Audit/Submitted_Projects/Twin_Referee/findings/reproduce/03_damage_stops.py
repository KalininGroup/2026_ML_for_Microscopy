import temview_kit as tk
tem = tk.connect()

# The same 200 kV beam on the same graphene for 4 seconds; only the detector in use differs.
for mode in ("tem", "stem", "diff", "cbed", "eds", "eels", "ronch"):
    tem.set(mode="tem", specimen="gr", kV=200, fov_nm=6, dose=10000)
    tem.fresh_specimen()
    tem.set(mode=mode)
    n = tem.structure()["atoms_in_view"]
    tem.step(80)
    print(f"{mode:5} atoms lost: {n - tem.structure()['atoms_in_view']:4d} of {n}")
tem.close()
