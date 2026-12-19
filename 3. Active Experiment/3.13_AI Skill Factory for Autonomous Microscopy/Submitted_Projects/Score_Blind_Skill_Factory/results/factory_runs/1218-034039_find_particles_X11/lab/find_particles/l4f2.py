import sys, itertools, time
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4f import *

t0 = time.time()
rows = []
for closing in (2, 3):
    for nn_key, nn_max in (("nn30", 0), ("nn45", 0), ("nn60", 0), ("nn90", 99), ("nn30", 1), ("nn60", 1)):
        for dlo in (7.0, 15.0, 17.0, 18.0, 19.0, 20.0):
            for dhi in (30.0, 36.0, 39.0):
                for zmin in (0.0, 8.0, 12.0):
                    def pred(dd, d_eq, asp, kind, nn_key=nn_key, nn_max=nn_max, dlo=dlo, dhi=dhi, zmin=zmin):
                        if not (dlo <= d_eq <= dhi):
                            return False
                        if dd["area"] >= 30 and dd["solidity"] < 0.7:
                            return False
                        if kind != "round" or asp > 1.84:
                            return False
                        if dd[nn_key] > nn_max:
                            return False
                        if dd["z"] < zmin:
                            return False
                        return True
                    g = grade(select(pred, closing=closing))
                    rows.append((g["f1"], closing, nn_key, nn_max, dlo, dhi, zmin, g))
rows.sort(key=lambda r: -r[0])
for r in rows[:25]:
    print(r[:7], {k: v for k, v in r[7].items() if k != "cats"}, r[7]["cats"])
print("time", time.time() - t0)
