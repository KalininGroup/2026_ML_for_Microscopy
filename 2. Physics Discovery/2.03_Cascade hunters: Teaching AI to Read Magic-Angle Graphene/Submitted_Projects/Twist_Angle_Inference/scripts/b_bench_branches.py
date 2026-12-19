"""B: paired benchmark of branch-energy readout on identical items (log B-7).

    python scripts/b_bench_branches.py --n 40 --seed 7400

Two readouts of each reset's branch energies, from the SAME find_resets call on the same items
(true axes):
  onset_fade  top = new branch where it first appears, bottom = old branch where it last shows
  switch      top / bottom = tracked band in the two columns where the tracker switches (B-4)

Metrics (mV, lower is better):
  mirror   particle-hole symmetry (D-023): a reset at +x with (top T, bottom B) should have a
           partner at -x with (top -B, bottom -T). Error = mean(|T + B'|, |B + T'|), over resets
           whose mirror partner exists within TOL in nu. Includes 2*dE0 of bias offset on
           profiles that have one, the same for both readouts.
  vs_clean |T - T_ref|, |B - B_ref| against the same readout on the noise-free render, over
           resets matched within TOL.
Paired 95 % bootstrap CI on per-item mirror error, onset_fade - switch.
Near-hit and cover2s: not measured (no matcher consumes these yet).
"""
import argparse, time
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, nuisance_off, Grid
from ch_team.simulate import draw, GRID, MAX_NU_GAP
from ch_team.features import find_resets

TOL = 0.15
LEVELS = ("easy", "medium", "hard")
PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")
READ = {"onset_fade": ("top_mV", "bottom_mV"), "switch": ("top_switch_mV", "bottom_switch_mV")}


def mirror_err(r, keys):
    t, b = keys
    x = np.array([z["nu"] for z in r]); out = []
    for z in r:
        k = np.argmin(np.abs(x + z["nu"])) if len(x) else None
        if k is not None and abs(x[k] + z["nu"]) <= TOL:
            out.append((abs(z[t] + r[k][b]) + abs(z[b] + r[k][t])) / 2)
    return out


def clean_err(r, ref, keys):
    t, b = keys
    xr = np.array([z["nu"] for z in ref]); out = []
    for z in r:
        if len(xr):
            k = np.argmin(np.abs(xr - z["nu"]))
            if abs(xr[k] - z["nu"]) <= TOL:
                out += [abs(z[t] - ref[k][t]), abs(z[b] - ref[k][b])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7400)
    a = ap.parse_args()

    refs = {}
    def ref(name):
        if name not in refs:
            pe = make_pseudo(ch.load_theory(name), nuisance_off(), Grid.like(GRID),
                             np.random.default_rng(0), max_nu_gap=MAX_NU_GAP, noise=False)
            refs[name] = find_resets(pe["didv"], pe["bias"], np.asarray(pe["truth"]["nu_true"]))
        return refs[name]

    acc = {m: dict(mir=[], cln=[], item=[]) for m in READ}
    t_total = 0.0
    print(f"n={a.n} per cell, seed={a.seed} (+10*level+profile), TOL={TOL}")
    print(f"{'level':7s}{'profile':15s}" + "".join(f"{m + ' mirror':>18s}{'vs_clean':>10s}" for m in READ))
    for li, level in enumerate(LEVELS):
        for pi, profile in enumerate(PROFILES):
            items = draw(a.n, level, profile, seed=a.seed + 10 * li + pi)
            cell = {m: dict(mir=[], cln=[]) for m in READ}
            for it in items:
                nu = it.axes.nu(it.pe["gate"])
                t0 = time.perf_counter()
                r = find_resets(it.pe["didv"], it.pe["bias"], nu)
                t_total += time.perf_counter() - t0
                for m, keys in READ.items():
                    me = mirror_err(r, keys); ce = clean_err(r, ref(it.cascade), keys)
                    cell[m]["mir"] += me; cell[m]["cln"] += ce
                    acc[m]["item"].append(np.mean(me) if me else np.nan)
            row = f"{level:7s}{profile:15s}"
            for m in READ:
                acc[m]["mir"] += cell[m]["mir"]; acc[m]["cln"] += cell[m]["cln"]
                row += f"{np.mean(cell[m]['mir']):18.2f}{np.mean(cell[m]['cln']):10.2f}"
            print(row)
    N = a.n * len(LEVELS) * len(PROFILES)
    print(f"\nall {N} items (find_resets {1e3 * t_total / N:.2f} ms/item, both readouts from one call):")
    for m, A in acc.items():
        print(f"  {m:10s} mirror {np.mean(A['mir']):.2f} mV (median {np.median(A['mir']):.2f})  "
              f"vs_clean {np.mean(A['cln']):.2f} mV (median {np.median(A['cln']):.2f})")
    d = np.array(acc["onset_fade"]["item"]) - np.array(acc["switch"]["item"])
    d = d[np.isfinite(d)]; n = len(d)
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, n, n)].mean() for _ in range(2000)], [2.5, 97.5])
    print(f"  paired per-item mirror, onset_fade - switch: {d.mean():+.2f} mV "
          f"[95% CI {lo:+.2f}, {hi:+.2f}], n={n} items with a mirrored pair")


if __name__ == "__main__":
    main()
