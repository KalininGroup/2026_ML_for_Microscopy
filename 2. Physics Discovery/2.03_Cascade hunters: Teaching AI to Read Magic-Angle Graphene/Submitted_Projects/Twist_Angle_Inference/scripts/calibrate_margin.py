"""Calibrate the nominal-vs-fitted selection margin delta on a self-minted bank. HANDOFF §6.1.

    PYTHONPATH=scripts python scripts/calibrate_margin.py --per-cell 25 --seed 7701

Why a margin. The fitted arm searches over more freedom than the nominal arm (a per-template lever
arm and an 11-point gamma_tip profile), so its best correlation is biased upward even when nominal
is the truth - a look-elsewhere effect. `match_best` currently tie-breaks on the bare scores, and on
(easy, noisy-tip) the fitted arm wins 58 % of items and loses 2 net (lab log entry 14). A margin
`fitted > nominal + delta` is the complexity penalty.

Arms scored per item, all on identical items with identical cached fits:
  null        baseline axes, no profiling             (the control)
  nominal     same as null; its best score is what match_best compares against
  nom_prof    nominal gate axis, gamma_tip profiled    (equal bias-axis freedom to the fitted arm)
  fitted      fitted gate axis, gamma_tip profiled     (match_profiled)
Two selector families are swept over delta:
  A: fitted if s_fit > s_nom + delta, else nominal
  B: fitted if s_fit > s_nomprof + delta, else nom_prof

Pre-registered choice rule (written before the first run): among deltas whose worst cell is no
worse than -1 net item against null, take the ones within 1 item of the best weighted near-hit, and
report the MIDPOINT of that plateau rather than its edge. Ties between families go to A (fewer
moving parts). The chosen delta is then confirmed on the screen (seed 9001) and on a fresh bank.

Seed 7701 (cells 7701..7954) is disjoint from every seed in the lab log.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline

from ch_team import simulate, cache
from ch_team.interfaces import AxisFit
from ch_team.nuisance import apply_axes, match_profiled

LEVELS = ("easy", "medium", "hard")
PROFILES = ("miscalibrated", "mixed", "noisy-tip", "warm-broad")
WEIGHTS = {"easy": 1, "medium": 2, "hard": 3}
DELTAS = np.round(np.arange(0.0, 0.0501, 0.0025), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7701)
    ap.add_argument("--out", default="runs/calibrate_margin_rows.json")
    a = ap.parse_args()

    B = Baseline()
    idx = {r["name"]: r for r in ch.theory_index()}

    def hit(name, ans):
        r = idx[name]
        return int(abs(r["theta"] - ans["theta"]) <= 0.021 and abs(r["eps"] - ans["eps"]) <= 1.0001
                   and abs(r["w0w1"] - ans["w0w1"]) < 1e-6)

    t0, rows = time.time(), []
    for li, lev in enumerate(LEVELS):
        for pi, prof in enumerate(PROFILES):
            items = simulate.draw(a.per_cell, lev, prof, seed=a.seed + 101 * li + 17 * pi)
            fits = cache.fit_many(items)
            for it, f in zip(items, fits):
                ans = it.answer
                d, g = apply_axes(it.pe, AxisFit(), bias_axis=False)
                sn = B.scores(d, g); nn = max(sn, key=sn.get)
                np_name, sp = match_profiled(it.pe, AxisFit(), matcher=B)
                nf, sf = match_profiled(it.pe, f, matcher=B)
                rows.append(dict(level=lev, profile=prof,
                                 s_nom=float(sn[nn]), h_nom=hit(nn, ans),
                                 s_np=float(sp[np_name]), h_np=hit(np_name, ans),
                                 s_fit=float(sf[nf]), h_fit=hit(nf, ans)))
    runtime = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(seed=a.seed, per_cell=a.per_cell, rows=rows)))

    lev = np.array([r["level"] for r in rows]); prof = np.array([r["profile"] for r in rows])
    col = lambda k: np.array([r[k] for r in rows], float)
    s_nom, s_np, s_fit = col("s_nom"), col("s_np"), col("s_fit")
    h_nom, h_np, h_fit = col("h_nom"), col("h_np"), col("h_fit")

    def weighted(h):
        return sum(WEIGHTS[l] * h[lev == l].mean() for l in LEVELS) / sum(WEIGHTS.values())

    def worst(h):
        return min(((h - h_nom)[(lev == l) & (prof == p)].sum(), f"{l}/{p}")
                   for l in LEVELS for p in PROFILES)

    print(f"n = {len(rows)} ({a.per_cell}/cell), seed {a.seed}, runtime {runtime:.0f} s\n")
    print("margin s_fit - s_nom by cell: median [p10, p90], and hit rates nom / nom_prof / fit")
    for l in LEVELS:
        for p in PROFILES:
            m = (lev == l) & (prof == p); d = (s_fit - s_nom)[m]
            print(f"  {l:6s} {p:14s} {np.median(d):+.4f} [{np.percentile(d,10):+.4f}, "
                  f"{np.percentile(d,90):+.4f}]   {h_nom[m].mean():.2f} / {h_np[m].mean():.2f} / "
                  f"{h_fit[m].mean():.2f}")

    print(f"\nreference arms: null weighted {weighted(h_nom):.3f}, nom_prof {weighted(h_np):.3f}, "
          f"fitted-always {weighted(h_fit):.3f} (worst {worst(h_fit)})")
    results = {}
    for fam, s_ref, h_ref in (("A", s_nom, h_nom), ("B", s_np, h_np)):
        print(f"\nfamily {fam}: delta   weighted   net-vs-null   worst cell   fit%")
        res = []
        for dl in DELTAS:
            use = s_fit > s_ref + dl
            h = np.where(use, h_fit, h_ref)
            w, (wn, wc) = weighted(h), worst(h)
            res.append((float(dl), w, int((h - h_nom).sum()), int(wn), wc, use.mean()))
            print(f"          {dl:.4f}   {w:.3f}      {res[-1][2]:+4d}       {int(wn):+d} {wc:22s} "
                  f"{100*use.mean():3.0f}")
        results[fam] = res

    # pre-registered rule
    print()
    for fam, res in results.items():
        ok = [r for r in res if r[3] >= -1]
        if not ok:
            print(f"family {fam}: no delta keeps every cell >= -1"); continue
        best_net = max(r[2] for r in ok)
        plateau = [r[0] for r in ok if r[2] >= best_net - 1]
        mid = plateau[len(plateau) // 2]
        print(f"family {fam}: admissible plateau {plateau[0]:.4f}..{plateau[-1]:.4f} "
              f"(best net {best_net:+d}), midpoint delta = {mid:.4f}")


if __name__ == "__main__":
    main()
