import importlib.util
import numpy as np
from scipy import ndimage as ndi
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rng = np.random.default_rng(0)
base = ndi.gaussian_filter(rng.normal(size=(700, 700)), 4)
ref = base[100:612, 100:612]
for (dr, dc) in ((30, -45), (-80, 20), (150, 100)):
    # content of `mov` is moved by (dr, dc): feature at q in ref is at q + (dr, dc) in mov
    mov = base[100 - dr:612 - dr, 100 - dc:612 - dc]
    print("true", (dr, dc), "cal-style", mod._shift(ref, mov, (0.0, 0.0), 110),
          "predicted-style", mod._shift(ref, mov, (dr + 5.0, dc - 4.0), 60))
