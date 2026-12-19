"""Simulate pseudo-experiments with the organisers' generator (same profiles/levels/jitter as the hidden sets).
usage: python -I gen.py SEED N OUT.npz"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid
from prep import prep_map

def main(seed, n, out):
    idx = ch.theory_index(); names = [r["name"] for r in idx]
    cas = {nm: ch.load_theory(nm) for nm in names}
    G = Grid.like("wong2020-low"); rng = np.random.default_rng(seed)
    prof_names = list(PROFILES); lev_names = list(LEVELS)
    X = np.zeros((n,) + prep_map.shape, np.float16); y = np.zeros(n, np.int16)
    lev = np.zeros(n, np.int8); prof = np.zeros(n, np.int8)
    for i in range(n):
        k = rng.integers(len(names)); l = rng.integers(3); pr = rng.integers(4)
        r = np.random.default_rng(int(rng.integers(2**31)))
        p = params_for(PROFILES[prof_names[pr]], LEVELS[lev_names[l]], r, jitter=(0.7, 1.3))
        pe = make_pseudo(cas[names[k]], p, G, r, max_nu_gap=0.151)
        X[i] = prep_map(pe["didv"], pe["bias"], pe["gate"]); y[i] = k; lev[i] = l; prof[i] = pr
    np.savez(out, X=X, y=y, level=lev, profile=prof)

if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
