import importlib.util
import numpy as np
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("sk_t3", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rng = np.random.default_rng(0)


def mk(x, y, eq, weak=False, cen=100.0, asp=1.2):
    return {"x": x, "y": y, "eq": eq, "weak": weak, "centrality": cen, "aspect": asp}

# particle A seen 3 times (true 50 nm), particle B seen once, particle C seen twice (one weak)
cand = [mk(100, 100, 40, cen=300), mk(103, 98, 55, cen=100), mk(99, 101, 52, cen=200),
        mk(1000, 1000, 70, cen=50), mk(500, 500, 15, weak=True, cen=10), mk(502, 499, 48, cen=400)]
out = mod._merge_views(cand, 5.4)
for d in out:
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()})
assert len(out) == 3
a = [d for d in out if abs(d["x"] - 100) < 10][0]
assert abs(a["eq"] - np.mean([40, 55, 52])) < 1e-9 and a["n_views"] == 3 and a["x"] == 103
c = [d for d in out if abs(d["x"] - 500) < 10][0]
assert c["weak"] is False and abs(c["eq"] - 48) < 1e-9 and c["n_views"] == 2
print("merge ok; empty:", mod._merge_views([], 5.4))
