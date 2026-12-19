"""run try1 skill live (debug) on given seeds, store tiles, print link table and LSQ residual per link."""
import sys, time, importlib.util, json, pickle
import numpy as np
from factory.twin import twin, bench

path = 'results/factory_runs/1218-024614_find_particles_X2/loop2/find_particles/try1/skill.py'
spec = importlib.util.spec_from_file_location('sk1', path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
out = {}
with twin(slot=13) as port:
    m = sk.connect(port)
    for seed in [int(a) for a in sys.argv[1:]]:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        res = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, "ok", ok, det, "%.1fs" % dt, "rot", res.get("rotation_deg"), "links", res.get("links"),
              "n_det", res.get("n_detected"))
        out[seed] = dict(tiles=res["tiles"], px=res["px"], params=params, det=det, rot=res.get("rotation_deg"))
        # link table
        tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in res["tiles"]]
        idx = {t["ij"]: k for k, t in enumerate(tiles)}
        rows = []
        for k, t in enumerate(tiles):
            i, j = t["ij"]
            for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
                if nb in idx:
                    s, pk, ncc = mod._shift(t["x"], tiles[idx[nb]]["x"])
                    rows.append((t["ij"], nb, float(s[0]), float(s[1]), float(pk), float(ncc)))
        for r in sorted(rows, key=lambda r: r[5]):
            print("  link %s->%s shift (%.1f, %.1f) peak %.1f ncc %.2f" % r)
pickle.dump(out, open('results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/exp4.pkl', 'wb'))
