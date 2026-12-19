"""m6: offline F1 vs the module constants (ROD_ASP, ...) on saved tiles of seeds 344 / 390. usage: m6 skill.py NAME=value ..."""
import sys

sys.path.insert(0, "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles")
import k5_offline as k5

for a in sys.argv[2:]:
    name, v = a.split("=")
    setattr(k5.mod, name, float(v))
k5.run_variant(" ".join(sys.argv[2:]) or "default")
