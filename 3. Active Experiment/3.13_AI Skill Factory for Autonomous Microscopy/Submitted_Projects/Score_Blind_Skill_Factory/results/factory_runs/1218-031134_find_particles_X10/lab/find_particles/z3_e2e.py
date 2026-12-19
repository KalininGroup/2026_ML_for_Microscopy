import importlib.util, sys, time
from factory.twin import twin, bench

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
spec = importlib.util.spec_from_file_location("skill_try1", ROOT + "loop4/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [236]
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        d0 = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        d1 = sk.metrics(m)["defocus_nm"]
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, "%.1f s" % dt, det, flush=True)
        print("  defocus before/after", round(d0, 2), round(d1, 2), flush=True)
        print({k: v for k, v in out.items() if k in ("focus_scan", "focus_fit_resid", "focus_min_contrast_dz_nm", "focus_set_dz_nm",
                                                      "focus_failed", "focus_vertex_clipped", "detector", "error", "n_returned",
                                                      "returned_eqd_aspect_median", "returned_eqd_hist", "box_covered_fraction",
                                                      "n_images", "weak_link")}, flush=True)
