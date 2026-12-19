"""Experiment k1: two repeated -4 um / 3 s frames at the start view of several seeds + the truth mapped into the frame."""
import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop2/find_particles/try1/skill.py"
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
        foc.defocus = d0 - 4000e-9
        fr = []
        for k in range(2):
            d, px = mod._acq(m, 1024, 3.0)
            fr.append(d)
        cen = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
        np.save(LAB + f"k1_{seed}_a.npy", fr[0]); np.save(LAB + f"k1_{seed}_b.npy", fr[1])
        ps = sk._particles("MgO_Au_ZnO_powder", cen[0] - 1700, cen[1] - 1700, cen[0] + 1700, cen[1] + 1700)
        gt = []
        for p in ps:
            gt.append({"dx": p["x_nm"] - cen[0], "dy": p["y_nm"] - cen[1], "d": p["equivalent_diameter_nm"],
                       "asp": sk._aspect(p), "kind": str(p.get("kind", p.get("type", p.get("material", "")))),
                       "size": p["size_nm"], "raw": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in p.items() if k not in ("size_nm",)}})
        json.dump({"params": params, "px": px, "gt": gt, "centre": cen}, open(LAB + f"k1_{seed}.json", "w"), default=float)
        print("seed", seed, params, "px", px, "n_gt_in_box", len(gt), gt[0]["raw"])
        foc.defocus = d0
