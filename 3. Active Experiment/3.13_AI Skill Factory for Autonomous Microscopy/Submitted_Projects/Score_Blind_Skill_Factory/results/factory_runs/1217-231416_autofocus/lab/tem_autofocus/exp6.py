"""Trace try1 on failing seeds: every pair's z, true defocus (just before), s, and the final truth."""
import sys, time, importlib.util
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

path = "<repo>/results/factory_runs/1217-231416_autofocus/round1/tem_autofocus/try1/skill.py"
spec = importlib.util.spec_from_file_location("t1", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
LOG = []
orig_pair = mod._Rig.pair


def traced(self, z):
    s = orig_pair(self, z)
    tr = sk.metrics(self.m)["defocus_nm"]      # true defocus at that setting (tilt still applied)
    LOG.append((float(z) * 1e9, tr, s.copy(), time.time()))
    return s


mod._Rig.pair = traced
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in (1, 2, 3, 6, 10, 3, 6):
        sk.prepare(m, "tem_autofocus", seed)
        d0 = sk.metrics(m)["defocus_nm"]
        LOG.clear()
        r = mod.run(m)
        d1 = sk.metrics(m)["defocus_nm"]
        print("seed %d start %.0f returned z=%.1f nm -> end %.1f nm (n=%s)" % (seed, d0, r["defocus_m"] * 1e9, d1, r.get("n_images")), flush=True)
        for z, tr, s, t in LOG:
            print("     z %8.1f nm  true(at pair) %8.1f  s=(%7.2f,%7.2f)  expect_s_row=%7.2f" % (z, tr, s[0], s[1], -0.0261 * tr), flush=True)
