"""Blocking checks of the architecture (gates G0-G3), runnable on the official data.

    python -m cascade_hunters.hunt.checks g0 --split test     # does the current channel carry additive noise?
    python -m cascade_hunters.hunt.checks g1                  # exact operator == generator, true params -> misfit 0
    python -m cascade_hunters.hunt.checks g2 --n 3            # recover known instrument params (hard level)
    python -m cascade_hunters.hunt.checks g3 --pairs w0w1     # identifiability: neighbours in w0/w1 (exact needed)

G0 compares, for every map of a split, how rough the current is along bias against two references drawn with the
public generator: noise-free current (current_noise = 0, the official setting) and the generator's own default
current_noise = 0.005 nA. Roughness = median over columns of the RMS of the 4th difference along bias, divided by
the column RMS. If the split's maps sit with the noise-free references, the task-2 objective is exact.
"""
import argparse, json, time
import numpy as np
from ..forward import params_for, PROFILES, LEVELS, Grid, make_pseudo
from ..io import theory_index, load_theory, pseudo_ids, load_pseudo
from .render import Operator
from .fit import fit
from .objective import misfit_columns


def roughness(current):
    c = np.asarray(current, float)
    d4 = np.diff(c, 4, axis=0)
    return float(np.median(np.sqrt((d4 ** 2).mean(0)) / np.maximum(np.sqrt((c ** 2).mean(0)), 1e-12)))


def _draw(name, prof, level, seed, noise_override=None):
    r = np.random.default_rng(seed)
    c = load_theory(name)
    while True:
        p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
        if noise_override is not None:
            p["current_noise"] = noise_override
        try:
            return make_pseudo(c, p, Grid.like("wong2020-low"), r, max_nu_gap=0.31), p, c
        except ValueError:
            continue


def g0(split="test", n_ref=24, seed=0):
    names = [r["name"] for r in theory_index()]
    obs = [roughness(load_pseudo(i, split)["current"]) for i in pseudo_ids(split)]
    rng = np.random.default_rng(seed)
    ref0, ref5 = [], []
    for k in range(n_ref):
        name = names[rng.integers(len(names))]; prof = list(PROFILES)[k % 4]; lev = list(LEVELS)[k % 3]
        s = int(rng.integers(2**31))
        ref0.append(roughness(_draw(name, prof, lev, s)[0]["current"].astype(np.float32)))
        ref5.append(roughness(_draw(name, prof, lev, s, 0.005)[0]["current"].astype(np.float32)))
    q = lambda x: f"median {np.median(x):.2e}, 95th pct {np.percentile(x, 95):.2e}, max {np.max(x):.2e}"
    print(f"{split} maps (n={len(obs)}): {q(obs)}")
    print(f"generator, current_noise=0      : {q(ref0)}")
    print(f"generator, current_noise=0.005 nA: {q(ref5)}")
    verdict = "NOISE-FREE (same as current_noise=0)" if np.max(obs) < 3 * np.max(ref0) else \
        "NOISY: the current channel is not exact, switch the objective to chi2 with a noise level"
    print("verdict:", verdict)
    return dict(observed=obs, ref_noise_free=ref0, ref_noisy=ref5, verdict=verdict)


def g1(n=5, seed=0):
    names = [r["name"] for r in theory_index()]
    rng = np.random.default_rng(seed); worst = 0.0; worst_mis = 0.0; k = 0
    for prof in PROFILES:
        for lev in LEVELS:
            for _ in range(n):
                name = names[rng.integers(len(names))]
                pe, p, c = _draw(name, prof, lev, int(rng.integers(2**31)))
                op = Operator(c)
                m = op.render(p, pe["gate"])
                ref = op.reference(p, pe["gate"])
                worst = max(worst, float(np.nanmax(np.abs(m["current"] - ref["current"]) / np.nanmax(np.abs(ref["current"])))))
                worst_mis = max(worst_mis, float(misfit_columns(pe["current"].astype(np.float32).astype(float),
                                                                m["current"]).max()))
                k += 1
    print(f"G1 on {k} maps: max |operator - generator| / max|I| = {worst:.1e}; "
          f"max per-column misfit vs the noisy map with true params = {worst_mis:.1e}")
    return dict(max_rel_diff=worst, max_misfit=worst_mis)


def g2(n=3, seed=0, level="hard"):
    names = [r["name"] for r in theory_index()]
    rng = np.random.default_rng(seed); rows = []
    for prof in PROFILES:
        for _ in range(n):
            name = names[rng.integers(len(names))]
            pe, p, c = _draw(name, prof, level, int(rng.integers(2**31)))
            t0 = time.time()
            f = fit(Operator(c), pe["current"].astype(np.float32).astype(float), pe["gate"])
            q = f.params
            rows.append(dict(profile=prof, misfit=f.per_column, dVcnp=q["V_cnp"] - p["V_cnp"],
                             lever=q["dV_per_nu"] / p["dV_per_nu"] - 1, ddE0=q["dE0"] - p["dE0"],
                             seconds=time.time() - t0, passes=f.passes))
            r = rows[-1]
            print(f"{prof:13s} misfit/col {r['misfit']:.1e}  dV_cnp {r['dVcnp']:+.3f} V  lever {100 * r['lever']:+.2f}%  "
                  f"ddE0 {r['ddE0']:+.3f} meV  passes {r['passes']}  {r['seconds']:.0f}s", flush=True)
    return rows


def g3(pairs="w0w1", n=2, seed=0, level="hard"):
    """For truths with a neighbour that the scorer does NOT forgive (other w0/w1, or eps +-2), fit truth and
    neighbours; report the misfit ratio wrong/true (> 1 = separable)."""
    idx = theory_index(); by = {(r["theta"], r["eps"], r["w0w1"]): r["name"] for r in idx}
    rng = np.random.default_rng(seed); rows = []
    trials = [r for r in idx]
    rng.shuffle(trials)
    for r in trials:
        if pairs == "w0w1":
            nb = [by.get((r["theta"], r["eps"], w)) for w in (0.7, 0.8, 0.9) if abs(w - r["w0w1"]) > 1e-6]
        else:
            nb = [by.get((r["theta"], r["eps"] + d, r["w0w1"])) for d in (-2, 2)]
        nb = [x for x in nb if x]
        if not nb:
            continue
        for prof in PROFILES:
            for _ in range(n):
                pe, _, c = _draw(r["name"], prof, level, int(rng.integers(2**31)))
                y = pe["current"].astype(np.float32).astype(float)
                mt = fit(Operator(c), y, pe["gate"]).per_column
                mw = {x: fit(Operator(load_theory(x)), y, pe["gate"], second_pass=False).per_column for x in nb}
                rows.append(dict(truth=r["name"], profile=prof, true=mt, wrong=mw, ratio=min(mw.values()) / max(mt, 1e-12)))
                print(f"{r['name']} {prof:13s} true {mt:.1e}  neighbours " + " ".join(f"{k}:{v:.1e}" for k, v in mw.items())
                      + f"  ratio {rows[-1]['ratio']:.1f}", flush=True)
        if len(rows) >= 4 * n * 3:
            break
    rat = np.array([x["ratio"] for x in rows])
    if not len(rat):
        print(f"G3 ({pairs}): no truth with such a neighbour in this theory index")
        return rows
    print(f"G3 ({pairs}): separable {np.mean(rat > 1):.2f} of {len(rat)}; ratio median {np.median(rat):.1f}, min {rat.min():.2f}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gate", choices=["g0", "g1", "g2", "g3"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", default="w0w1", choices=["w0w1", "eps2"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = dict(g0=lambda: g0(a.split, seed=a.seed), g1=lambda: g1(a.n, a.seed), g2=lambda: g2(a.n, a.seed),
               g3=lambda: g3(a.pairs, a.n, a.seed))[a.gate]()
    if a.out:
        from pathlib import Path
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
