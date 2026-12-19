"""Test the long-object cut (l > max(300, f * hi)) on saved rod seeds. usage: lenvars.py <seed...>"""
import sys

sys.path.insert(0, "<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles")
import offline

BASE = "<repo>/results/factory_runs/1218-060427_find_particles_X21"
src = open(BASE + "/loop1/find_particles/try2/skill.py").read()
old = "max(300.0, 3.0 * hi)"
assert src.count(old) == 1
seeds = [int(s) for s in sys.argv[1:]]
for f in (3.0, 4.0, 5.0, 7.0):
    p = BASE + "/lab/find_particles/_var_len.py"
    open(p, "w").write(src.replace(old, "max(300.0, %.1f * hi)" % f))
    mod = offline.load_mod(p)
    out, tot = [], 0.0
    for s in seeds:
        f1, tp, nf, nt, dt, res, d = offline.run_seed(mod, s)
        mg = tp - 0.3 * (nf + nt)
        tot += mg
        out.append("%d: F1 %.3f m %d f %d t %d marg %+.1f" % (s, f1, tp, nf, nt, mg))
    print("f=%.1f tot %+6.1f | %s" % (f, tot, " | ".join(out)), flush=True)
