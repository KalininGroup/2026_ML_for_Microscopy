"""Fresh pseudo-experiments drawn exactly like the organisers' set (cascade_hunters._pseudo_set.main), with our own
seeds: random grid cascade, the four distortion profiles in turn, three levels, jitter 0.7-1.3, Wong-2020 grid,
float32 storage. Used only to calibrate and validate the posterior, never to tune on dev or test."""
import numpy as np
from cascade_hunters.io import load_theory
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid


def make_set(names, n_per_level, seed, cascades=None):
    rng = np.random.default_rng(seed)
    cas = cascades if cascades is not None else {}
    items, k = [], 0
    for level, scale in LEVELS.items():
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(n_per_level)]
        rng.shuffle(profs)
        for prof in profs:
            name = names[rng.integers(len(names))]
            if name not in cas:
                cas[name] = load_theory(name)
            s = int(rng.integers(2 ** 31))
            r = np.random.default_rng(s)
            p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
            pe = make_pseudo(cas[name], p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
            items.append(dict(id=f"syn{seed}_{k:04d}", level=level, profile=prof, cascade=name,
                              bias=pe["bias"].astype(np.float32).astype(float),
                              gate=pe["gate"].astype(np.float32).astype(float),
                              didv=pe["didv"].astype(np.float32).astype(float), params=p))
            k += 1
    return items
