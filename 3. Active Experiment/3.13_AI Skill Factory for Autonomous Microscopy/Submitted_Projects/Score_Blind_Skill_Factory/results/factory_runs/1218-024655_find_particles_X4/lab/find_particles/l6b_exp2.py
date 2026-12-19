"""Loop 6 try 2, experiment 2: run the NEW try2 skill in debug mode on the given seeds (one twin session) and save
detections + ground truth as l6b2_s<seed>.pkl."""
import importlib.util
import pickle
import sys

from factory.twin import twin, bench

SEEDS = [int(s) for s in sys.argv[1:]]
SK = "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try2/skill.py"
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"

spec = importlib.util.spec_from_file_location("skill_l6t2", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    for SEED in SEEDS:
        params, truth = sk.prepare(m, "find_particles", SEED)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3300, cy - 3300, cx + 3300, cy + 3300)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        allp = []
        for p in ps:
            s = p["size_nm"]
            allp.append(dict(x=p["x_nm"] + 0.0, y=p["y_nm"] + 0.0, D=p["equivalent_diameter_nm"],
                             asp=(s["L"] / max(s.get("d", 1.0), 1e-6)) if "L" in s else 1.0, size=s,
                             kind=p.get("kind", p.get("material", None))))
        pickle.dump(dict(params=params, truth=truth, ox=ox, oy=oy, particles=allp, res=res, ok=ok, det=det),
                    open(LAB + "l6b2_s%d.pkl" % SEED, "wb"))
        print(SEED, params, ok, det)
        print({k: v for k, v in res.items() if k in (
            "n_detected", "n_returned", "n_returned_only_by_edge_margin", "halo_k_nm_per_um", "halo_nm_on_diameter",
            "halo_pairs", "rod_halo_measured", "rod_pairs", "rod_k_width_nm_per_um", "rod_k_length_nm_per_um",
            "rod_halo_width_nm", "rod_halo_length_nm", "seconds", "notes", "restored", "low_confidence",
            "rod_eqd_hist_nm_0_10_20_30_40_50_60_80_120_inf", "aspect_hist_0_1.2_1.6_2_3_5_inf")})
