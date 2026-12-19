import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import StagePosition
import warnings
warnings.filterwarnings("ignore")
sk = bench()
SKILL = "results/factory_runs/1218-030747_find_particles_X9/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
seq = [(0, 0), (-1000, 0), (0, 0), (0, -1000), (0, 0), (-1500, 0), (0, -1500), (-1500, -1500), (1000, 1000), (0, 0)]
with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    log = {"images": 0}
    p0 = m.specimen.stage.position
    x0, y0 = p0.x * 1e9, p0.y * 1e9
    mod._spread_beam(m, log)
    regs = []
    for k, (dx, dy) in enumerate(seq):
        if k > 0:
            m.specimen.stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
        d, px = mod._grab(m, 1024, 0.5)
        pos = m.specimen.stage.position
        regs.append(mod._prep_reg(d, px))
        if k == 0:
            print(k, (dx, dy), "readback", pos.x * 1e9 - x0, pos.y * 1e9 - y0)
        else:
            sh, z = mod._register(regs[k], regs[0])
            print(k, (dx, dy), "readback %.0f %.0f" % (pos.x * 1e9 - x0, pos.y * 1e9 - y0), "shift vs tile0 (%.0f, %.0f) z %.1f" % (sh[0], sh[1], z) if sh else "none")
