"""Generate synthetic pseudo-experiments with the official generator (cascade_hunters.forward), fresh seeds.
Mirrors cascade_hunters._pseudo_set.main: uniform cascade choice, profiles balanced per level, jitter 0.7-1.3."""
import sys, pickle, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid

_CAS = {}
def cascade(name):
    if name not in _CAS:
        _CAS[name] = ch.load_theory(name)
    return _CAS[name]

def generate(n_per_level, seed):
    idx = ch.theory_index()
    names = sorted(r["name"] for r in idx)
    lab = {r["name"]: r for r in idx}
    rng = np.random.default_rng(seed)
    out = []
    for level, scale in LEVELS.items():
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(n_per_level)]
        rng.shuffle(profs)
        for prof in profs:
            name = names[rng.integers(len(names))]
            s = int(rng.integers(2**31))
            r = np.random.default_rng(s)
            p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(cascade(name), p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
            out.append(dict(id=f"syn{seed}_{len(out):05d}", level=level, profile=prof, cascade=name,
                            theta=lab[name]["theta"], eps=lab[name]["eps"], w0w1=lab[name]["w0w1"], params=p,
                            bias=pe["bias"].astype(np.float32).astype(float), gate=pe["gate"].astype(np.float32).astype(float),
                            didv=pe["didv"].astype(np.float32).astype(float)))
    return out

if __name__ == "__main__":
    n, seed, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    t0 = time.time()
    items = generate(n, seed)
    pickle.dump(items, open(path, "wb"))
    print(f"{len(items)} items in {time.time()-t0:.1f}s -> {path}")
