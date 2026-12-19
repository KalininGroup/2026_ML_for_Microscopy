"""L3 try2 exp 2: run the try2 skill end to end on one seed and score it with the grader."""
import sys, json, time, importlib.util
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk_try2", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 204
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params, flush=True)
    t0 = time.time()
    res = S.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print("seed", seed, "ok", ok, "s %.1f" % dt, det)
    for k in ("ok", "error", "frame_link_ok", "covered_fraction", "n_images", "n_tiles", "registration_failures",
              "defocus_offset_nm", "defocus_underfocus_nm", "defocus_underfocus_tiles_nm", "tile_blob_counts",
              "detection_settings", "n_components_measured", "n_found", "link_ncc_peak", "link_ncc_second",
              "cal_quality_tile_mag", "tile_support", "seconds_in_skill"):
        print(" ", k, res.get(k))
    print(" selected d/asp/z", res.get("selected_d_asp_z", [])[:12])
    print(" log", res.get("log"))
