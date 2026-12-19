import numpy as np
import temview_kit as tk
tem = tk.connect()

# Short exposures of fresh graphene, repeated, so that few atoms have already lost a neighbour.
rate = {}
for kV in (200, 300):
    lost = seen = 0
    for _ in range(24):
        tem.set(mode="tem", specimen="gr", kV=kV, fov_nm=8, dose=20000)
        tem.fresh_specimen()
        n = tem.structure()["atoms_in_view"]
        tem.step(4)
        lost += n - tem.structure()["atoms_in_view"]
        seen += n
    rate[kV] = -np.log(1 - lost / seen)
    print(f"{kV} kV: {lost} of {seen} atoms lost")
print(f"damage rate, 300 kV / 200 kV = {rate[300] / rate[200]:.2f}   (McKinley-Feshbach cross-sections: 16.4 / 14.5 barn = 1.13)")
tem.close()
