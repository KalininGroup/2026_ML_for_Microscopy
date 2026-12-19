"""try2/skill.py の規則検査と、合成像での検出器・軸の単体テスト（ツインは使わない）。"""
import importlib.util
import sys

import numpy as np

sys.path.insert(0, ".")
from factory import guard

p = "results/factory_runs/1217-231516_particles/round1/find_particles/try2/skill.py"
src = open(p).read()
print("violations:", guard.check(src))
spec = importlib.util.spec_from_file_location("s", p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print("import ok", mod.SKILL["name"], callable(mod.run))

rng = np.random.default_rng(0)
d = rng.poisson(18000, (2048, 2048)).astype(float)
yy, xx = np.mgrid[:2048, :2048]
for (r, c, rad) in [(500, 600, 6), (1200, 1500, 4), (1700, 300, 9)]:
    d[(yy - r) ** 2 + (xx - c) ** 2 <= rad ** 2] *= 0.6
d[(yy - 900) ** 2 + (xx - 900) ** 2 <= 8 ** 2] *= 0.96   # 弱い（4%）コントラスト、直径 16 px = 63 nm
d[(yy - 1500) ** 2 + (xx - 700) ** 2 <= 5 ** 2] *= 0.85   # 直径 10 px = 40 nm
out, info = mod._detect(d, 3.96, 20.0, 80.0, 1.0, 1.6)
print(info, [(round(a), round(b), round(q), round(e, 2)) for a, b, q, e in out])
print(mod._axes(np.array([199.6, 21.0]), np.array([-12.2, 179.4])))
print(mod._axes(np.array([199.6, 21.0]), np.array([-21.0, 199.6])))
