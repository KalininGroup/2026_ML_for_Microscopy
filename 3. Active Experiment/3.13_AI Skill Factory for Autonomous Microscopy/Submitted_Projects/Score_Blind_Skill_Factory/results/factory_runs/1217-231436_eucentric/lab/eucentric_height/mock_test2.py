import sys
sys.path.insert(0, "results/factory_runs/1217-231436_eucentric/lab/eucentric_height")
from mock_test import *
from factory.guard import check

print("guard violations:", check(open("results/factory_runs/1217-231436_eucentric/round1/eucentric_height/try1/skill.py").read()))
cases = []
for i, err0 in enumerate((-44.4, 60.0, -80.0, 19.5, 7.0, -3.0, 0.2, 90.0, -15.0, 33.0)):
    cases.append((err0, dict(kappa=1.0, sign=1.0 if i % 2 == 0 else -1.0, axis=i % 2, seed=i, noise=1.0)))
for i, err0 in enumerate((-37.0, 12.0, -22.0, 45.0)):
    cases.append((err0, dict(kappa=1.0, sign=1.0, axis=0, seed=10 + i, noise=0.25)))
cases.append((30.0, dict(kappa=0.5, sign=1.0, axis=1, seed=21)))
cases.append((-30.0, dict(kappa=2.0, sign=-1.0, axis=0, seed=22)))
bad = 0
for err0, kw in cases:
    fe, ni, dt, log = run_case(err0, **kw)
    steps = [("cal" if s.get("cal") else "f%d" % s["fine"], round(s["alpha"], 2), round(s["dz_um"], 3)) for s in log["steps"]]
    ok = abs(fe) < 0.5
    bad += not ok
    print("%s err0 %6.1f %-55s -> final %7.3f  imgs %2d  err=%s  %s" % ("OK " if ok else "BAD", err0, kw, fe, ni, log.get("error"), steps))
print("failures", bad, "of", len(cases))
