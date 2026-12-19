import sys
sys.path.insert(0, "results/factory_runs/1217-231436_eucentric/lab/eucentric_height")
from mock_test import *

mk = Mock(-80.0, seed=2)
orig = sk._measure
def traced(m, alpha_deg, smax, state):
    r = orig(m, alpha_deg, smax, state)
    err = (m.pos.z - m.z_eu) * 1e6
    print("measure alpha %.3f smax %d z_err %.2f -> %s" % (alpha_deg, smax, err, None if r is None else (r[0].round(2), round(r[1], 5), round(r[2], 1))))
    return r
sk._measure = traced
log = sk.run(mk)
print(log)
print("final err", (mk.pos.z - mk.z_eu) * 1e6)
