"""Check that no dev pseudo-experiment equals one of our training/val simulations (gen.py streams, seeds 1-3 x 40k, 999 x 6k).
Replays gen.py's outer RNG and re-simulates only draws with the same (cascade, level, profile) as a dev item.
Writes _checks/leak_check.json."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, json, numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid
from prep import prep_map
idx = ch.theory_index(); names = [r["name"] for r in idx]
G = Grid.like("wong2020-low"); prof_names = list(PROFILES); lev_names = list(LEVELS)
A = ch.dev_answers(); dev = {}
for i, a in A.items():
    pe = ch.load_pseudo(i, "dev")
    dev[i] = dict(key=(names.index(a["cascade"]), lev_names.index(a["level"]), prof_names.index(a["profile"])),
                  raw=pe["didv"], X=prep_map(pe["didv"], pe["bias"], pe["gate"]), profile=a["profile"])
keys = {}
for i, d in dev.items():
    keys.setdefault(d["key"], []).append(i)
cas = {}; best = {i: (np.inf, None) for i in dev}; n_sim = 0; exact_eq = 0
for seed, n in [(1, 40000), (2, 40000), (3, 40000), (999, 6000)]:
    rng = np.random.default_rng(seed)
    for t in range(n):
        k = rng.integers(len(names)); l = rng.integers(3); pr = rng.integers(4); s = int(rng.integers(2 ** 31))
        key = (int(k), int(l), int(pr))
        if key not in keys:
            continue
        if k not in cas:
            cas[k] = ch.load_theory(names[k])
        r = np.random.default_rng(s)
        p = params_for(PROFILES[prof_names[pr]], LEVELS[lev_names[l]], r, jitter=(0.7, 1.3))
        pe = make_pseudo(cas[k], p, G, r, max_nu_gap=0.151); n_sim += 1
        X = prep_map(pe["didv"], pe["bias"], pe["gate"])
        for i in keys[key]:
            d = dev[i]
            if d["raw"].shape == pe["didv"].shape and np.array_equal(d["raw"], pe["didv"]):
                exact_eq += 1
            m = np.isfinite(X) & np.isfinite(d["X"])
            if m.sum() == 0:
                continue
            rel = float(np.sqrt(np.mean((X[m] - d["X"][m]) ** 2)) / np.sqrt(np.mean(d["X"][m] ** 2)))
            if rel < best[i][0]:
                best[i] = (rel, f"seed{seed}#{t}")
out = dict(n_sim=n_sim, n_dev_covered=sum(1 for v in best.values() if v[1]), exact_equal=exact_eq,
           nearest={i: dict(rel_rms=v[0], sim=v[1], profile=dev[i]["profile"]) for i, v in sorted(best.items(), key=lambda kv: kv[1][0])})
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "leak_check.json"), "w"), indent=1)
v = np.array([x[0] for x in best.values()]); print(n_sim, exact_eq, np.sort(v)[:10], np.median(v))
