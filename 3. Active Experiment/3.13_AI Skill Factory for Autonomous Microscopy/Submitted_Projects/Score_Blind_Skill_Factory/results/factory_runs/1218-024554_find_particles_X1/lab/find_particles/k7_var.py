"""k7: run one variant, e.g. k7_var.py <skill.py> close_coarse=5 rod_asp=1.5"""
import sys
sys.argv = [sys.argv[0]] + sys.argv[1:]
sys.path.insert(0, "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles")
import k5_offline as k5

kw = {}
for a in sys.argv[2:]:
    key, v = a.split("=")
    kw[key] = float(v) if "." in v else int(v)
k5.run_variant(" ".join(sys.argv[2:]) or "default", **kw)
