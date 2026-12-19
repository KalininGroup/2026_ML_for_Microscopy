"""e3: end-to-end run of try2 on given seeds (slot 19)."""
import sys, importlib.util, time
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, ok, "%.1fs" % dt, det, "images", out.get("n_images"), "notes", out.get("notes"),
              "cut", out.get("n_blobs_cut_at_neck"), "nonconvex", out.get("n_rejected_nonconvex"),
              "toolong", out.get("n_rejected_too_long"), "linked", out.get("n_linked_tiles"), flush=True)
