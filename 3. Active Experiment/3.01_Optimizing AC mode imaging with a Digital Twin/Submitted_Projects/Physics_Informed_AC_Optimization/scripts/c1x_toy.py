"""Offline mechanics check of algorithms B and C on the synthetic line model
(afmac/c1x/surrogate.py). This is NOT the digital twin and NOT evidence about image quality
on the twin: it checks that the procedures run, respect the budget, never re-measure an
offending setting and keep the force ledger, over a range of toy samples that includes
hostile ones (strong contact, low gain cliff, 3x force outliers).

  py -3.14 scripts/c1x_toy.py      ->  results/c1x/toy/toy_compare.csv and toy_summary.md
"""
import csv
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from afmac import engine  # noqa: E402
from afmac.c1x import algo_b, algo_c, drive, safety, surrogate  # noqa: E402

NM = NN = 1e-9
OUT = ROOT / "results" / "c1x" / "toy"


def one(mod, cap, sample):
    led = safety.ForceLedger(cap)
    ctx = engine.Ctx(surrogate.AC240, dict(scan_rate=1.0, gain=30.0, points=128), log=lambda *a: None)
    res = drive.simulate(mod.procedure(mod.Config(), led, log=lambda *a: None), ctx, led, sample)
    err = sample.true_error(res["A0"], res["r"], res["gain"], res["rate"])
    t = led.summary("tuning")
    return dict(lines=len(ctx.lines), tuning_peak_over_cap=t["fmax_nN"] * NN / cap, over_cap_lines=t["over_cap_lines"],
                err_nm=err / NM, A0_nm=res["A0"] / NM, r=res["r"], gain=res["gain"], feasible=res["feasible"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    grid = itertools.product((1, 3, 10), (4, 12, 35), (0.6, 2.0, 6.0), (1.0, 0.5), (0, 1))
    for cap, depth, contact, cliff, seed in grid:
        for name, mod in (("B", algo_b), ("C", algo_c)):
            s = surrogate.ToySample(depth=depth * NM, contact=contact, cliff_scale=cliff, seed=seed)
            rows.append(dict(algo=name, cap_nN=cap, depth_nm=depth, contact=contact, cliff_scale=cliff, seed=seed,
                             **one(mod, cap * NN, s)))
    with open(OUT / "toy_compare.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Offline toy-model check (NOT the twin)\n",
          f"{len(rows)//2} toy conditions (cap x depth x contact x gain-cliff x seed), B and C on each.\n",
          "| algorithm | runs with an over-cap tuning line | over-cap lines | worst tuning peak / cap | "
          "median lines | median toy error (nm) |", "|---|---|---|---|---|---|"]
    for a in ("B", "C"):
        rs = [r for r in rows if r["algo"] == a]
        md.append(f"| {a} | {sum(r['over_cap_lines'] > 0 for r in rs)}/{len(rs)} | {sum(r['over_cap_lines'] for r in rs)} | "
                  f"{max(r['tuning_peak_over_cap'] for r in rs):.2f} | {np.median([r['lines'] for r in rs]):.0f} | "
                  f"{np.median([r['err_nm'] for r in rs]):.2f} |")
    b = {tuple(r[k] for k in ("cap_nN", "depth_nm", "contact", "cliff_scale", "seed")): r for r in rows if r["algo"] == "B"}
    rat = np.array([r["err_nm"] / b[tuple(r[k] for k in ("cap_nN", "depth_nm", "contact", "cliff_scale", "seed"))]["err_nm"]
                    for r in rows if r["algo"] == "C"])
    md.append(f"\nC / B toy error per condition: median {np.median(rat):.2f}; C better (<0.97) on "
              f"{int((rat < 0.97).sum())}, worse (>1.03) on {int((rat > 1.03).sum())} of {len(rat)}.")
    md.append("\nThe toy's loop, contact and noise models are crude; these numbers say nothing about the twin.")
    (OUT / "toy_summary.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
