import importlib.util, json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
sk = bench()
SKILL = "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
size = int(sys.argv[2])

with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    log = {"images": 0}
    p0 = m.specimen.stage.position
    x0, y0 = p0.x * 1e9, p0.y * 1e9
    i0, i1, f = mod._spread_beam(m, log)
    print("intensity", i0, i1, f)
    for s in (256, 512):
        img = m.acquisition.acquire_camera_image(mod.CameraType.BM_CETA, s, 0.1)
        print(s, img.data.shape, img.metadata.binary_result.pixel_size.x)
    out = {}
    for name, (dx, dy) in {"c": (0, 0), "e": (1984, 0), "n": (0, 1984)}.items():
        m.specimen.stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
        t0 = time.time()
        d, px = mod._grab(m, size, 0.5)
        print(name, d.shape, px, "%.1fs" % (time.time() - t0), d.mean(), d.std(), np.percentile(d, [1, 50, 99]))
        np.save(LAB + "tile_s%d_%d_%s.npy" % (seed, size, name), d)
    json.dump({"params": params, "truth": truth, "x0": x0, "y0": y0}, open(LAB + "meta_s%d.json" % seed, "w"), default=float)
