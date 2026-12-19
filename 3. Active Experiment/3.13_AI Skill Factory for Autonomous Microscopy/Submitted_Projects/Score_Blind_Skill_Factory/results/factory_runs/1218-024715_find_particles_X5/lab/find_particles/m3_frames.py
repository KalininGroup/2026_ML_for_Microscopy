"""m3: frames at the start view (-4 um twice, -1.5 um once) of rod seeds + truth mapped into the frame."""
import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop3/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        foc = m.optics.focusing.tem
        d0 = float(foc.defocus)
        mod._spread_beam(m)
        fr = {}
        for name, df in (("a", -4000e-9), ("b", -4000e-9), ("c", -1500e-9)):
            foc.defocus = d0 + df
            d, px = mod._acq(m, 1024, 3.0)
            fr[name] = d
        cen = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
        for k, v in fr.items():
            np.save(LAB + f"m3_{seed}_{k}.npy", v)
        ps = sk._particles("MgO_Au_ZnO_powder", cen[0] - 1700, cen[1] - 1700, cen[0] + 1700, cen[1] + 1700)
        gt = []
        for p in ps:
            gt.append({"dx": p["x_nm"] - cen[0], "dy": p["y_nm"] - cen[1], "d": float(p["equivalent_diameter_nm"]),
                       "asp": float(sk._aspect(p)), "size": p["size_nm"], "pop": p["population"]})
        json.dump({"params": params, "px": px, "gt": gt, "centre": cen}, open(LAB + f"m3_{seed}.json", "w"), default=float)
        print("seed", seed, params, "px", px, "n_gt_in_box", len(gt))
        foc.defocus = d0
