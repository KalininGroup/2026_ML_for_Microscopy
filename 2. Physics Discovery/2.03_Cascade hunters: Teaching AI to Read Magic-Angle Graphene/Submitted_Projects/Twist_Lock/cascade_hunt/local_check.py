"""Simulation-based check of an ambiguous item: is the observed score difference between two candidate cascades
what we would see if the data came from candidate A, or from candidate B?

For each candidate, take its best-fit instrument distortions, generate replicas with the official generator
(profiles 'miscalibrated' and 'mixed' at the item's level, all other effects drawn from their prior), score them
with the matcher, and compare the distribution of t = corr_A - corr_B with the observed value.

    python -m cascade_hunt.local_check test pe_4008 th1.10_xi10_eps10 th1.00_w0.7_xi10_eps10 --n 12
"""
import argparse, json
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid
from .matcher import Matcher, Theory


def replicas(name, fit, level, n, seed):
    cas = ch.load_theory(name)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        prof = ("miscalibrated", "mixed")[k % 2]
        r = np.random.default_rng(int(rng.integers(2**31)))
        p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
        (p["V_cnp"], p["dV_per_nu"], p["c_nl"]), (p["dE0"], p["gamma_tip"]) = fit
        pe = make_pseudo(cas, p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
        out.append(pe)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("pid"); ap.add_argument("A"); ap.add_argument("B")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args(argv)
    th = Theory()
    pe = ch.load_pseudo(a.pid, a.split)
    level = pe["meta"]["level"]
    res = {}
    for strict in (False, True):
        M = Matcher(th, strict_range=strict)
        sc = M.match(pe["didv"], pe["bias"], pe["gate"], level)
        t_obs = sc[a.A]["score"] - sc[a.B]["score"]
        fits = {c: (sc[c]["gate"], sc[c]["shift"]) for c in (a.A, a.B)}
        sims = {}
        for gen in (a.A, a.B):
            if fits[gen][0] is None:
                continue
            ts, wins = [], 0
            for rp in replicas(gen, fits[gen], level, a.n, seed=hash((a.pid, gen)) % 2**31):
                s2 = M.match(rp["didv"], rp["bias"], rp["gate"], level)
                ts.append(s2[a.A]["score"] - s2[a.B]["score"])
                wins += max(s2, key=lambda n: s2[n]["score"]) == gen
            sims[gen] = dict(t=np.round(ts, 4).tolist(), mean=float(np.mean(ts)), sd=float(np.std(ts)),
                             recovered=f"{wins}/{a.n}")
        res["strict" if strict else "loose"] = dict(t_obs=round(t_obs, 5), sims=sims)
        print(("strict" if strict else "loose"), f"t_obs={t_obs:+.5f}")
        for gen, s in sims.items():
            z = (t_obs - s["mean"]) / (s["sd"] + 1e-9)
            print(f"   data from {gen}: t = {s['mean']:+.5f} +- {s['sd']:.5f}  (obs is {z:+.1f} sd away), "
                  f"argmax recovers generator {s['recovered']}")
    print(json.dumps(res)[:2000])


if __name__ == "__main__":
    main()
