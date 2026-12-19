"""Closed-set physics-only on ALL dev exact cases (offline, no API calls, dev split only).

  python scripts/closed_set_dev.py

Candidates = the true structures of the dev molecules (PTCDA, H2Pc, TOAT, TOAT-Cl-2Br) + triphenylene as a
decoy. Each case: match_score (NCC) at 3 tip heights, electrostatics (v1.0 default) vs LJ-only.
Reported per molecule: top-1 (best height per candidate) and the number of cases where the truth is the
argmax at >= 2 of the 3 heights. -> results/v1.1/closed_set_dev.csv, closed_set_dev.md
"""
from __future__ import annotations

import argparse, csv, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from hrafm import evaluate as E                                    # noqa: E402
from oracle_toat_dev import sims_for, TRIPHENYLENE, OUT            # noqa: E402  (shared sim cache)
from hrafm.analysis import match_score                             # noqa: E402

MOL = {"PTCDA": "PTCDA", "H2Pc": "H2Pc", "TOAT_exp": "TOAT", "TOAT-Cl-2Br": "TOAT-Cl-2Br"}
MODES = ["es", "lj"]          # default (baseline); add "dft" with --modes es lj dft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=MODES, choices=["es", "lj", "dft"])
    ap.add_argument("--tag", default="", help="suffix for the output files (keeps the baseline outputs)")
    a = ap.parse_args()
    modes = a.modes
    from final_report import _image, _dxmap
    cases = [r for r in csv.DictReader(open(ROOT / "references/benchmark_cases.csv"))
             if r["split"] == "dev" and r["ref_kind"] == "exact"]
    assert all(r["split"] == "dev" for r in cases)
    cands = {MOL[r["folder"]]: r["ref_smiles"].split("|")[0] for r in cases}
    cands["triphenylene (decoy)"] = TRIPHENYLENE
    dxmap, rows = _dxmap(), []
    for r in cases:
        img, dx, radii = _image(r, dxmap)
        truth = MOL[r["folder"]]
        for mode in modes:
            per = {n: {h: match_score(img, s, dx, sim_filter=radii)["score"] for h, s in sims_for(smi, mode).items()}
                   for n, smi in cands.items()}
            hs = sorted(per[truth])
            best = {n: max(v.values()) for n, v in per.items()}
            top = max(best, key=best.get)
            wins = sum(max(per, key=lambda n: per[n][h]) == truth for h in hs)
            second = max(v for n, v in best.items() if n != truth)
            rows.append({"case_id": r["case_id"], "molecule": truth, "mode": mode, "top1_pred": top,
                         "top1_correct": top == truth, "truth_wins_heights": wins, "truth_wins_2of3": wins >= 2,
                         "truth_ncc": round(best[truth], 4), "margin_vs_best_other": round(best[truth] - second, 4),
                         **{f"ncc_{n}": round(v, 4) for n, v in best.items()}})
        print(r["case_id"], *[(x["mode"], x["top1_pred"], x["truth_wins_heights"]) for x in rows[-len(modes):]])
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"closed_set_dev{a.tag}.csv", index=False)

    L = ["# Closed-set physics-only on all dev exact cases (no API calls, dev only)", "",
         f"Candidates: {', '.join(cands)}. NCC via match_score at 6.9/7.2/7.6 Å. `es` = v1.0 default "
         "(Gasteiger point charges, monopole tip q = -0.05 e), `lj` = LJ only, `dft` = DFT geometry + B3LYP/def2-SVP ESP "
         "charges incl. halogen sigma-hole extra points (charge-only, no LJ), same tip. CIs: Clopper-Pearson 95 %.", "",
         "| molecule | n | " + " | ".join(f"top-1 {m}" for m in modes) + " | "
         + " | ".join(f"truth wins ≥2/3 heights, {m}" for m in modes) + " | "
         + " | ".join(f"mean margin {m}" for m in modes) + " |",
         "|---|---|" + "---|" * (3 * len(modes))]
    order = ["H2Pc", "TOAT", "TOAT-Cl-2Br", "PTCDA"]
    for m in order + ["all"]:
        g = df if m == "all" else df[df.molecule == m]
        n = g.case_id.nunique()
        cell = lambda mode, col: (lambda k: f"{k}/{n} ({E.clopper_pearson(k, n)[0]:.0%}–{E.clopper_pearson(k, n)[1]:.0%})")(
            int(g[g["mode"] == mode][col].sum()))
        mm = lambda mode: f"{g[g['mode'] == mode].margin_vs_best_other.mean():+.3f}"
        L.append(f"| {m} | {n} | " + " | ".join(cell(md, "top1_correct") for md in modes) + " | "
                 + " | ".join(cell(md, "truth_wins_2of3") for md in modes) + " | "
                 + " | ".join(mm(md) for md in modes) + " |")
    wrong = df[~df.top1_correct].groupby(["molecule", "mode"]).top1_pred.agg(lambda s: dict(s.value_counts()))
    L += ["", "Wrong top-1 picks (molecule, mode -> predicted): " +
          "; ".join(f"{m}/{md}: {v}" for (m, md), v in wrong.items()), "",
          "Margin = truth NCC minus best other candidate (positive = truth first)."]
    (OUT / f"closed_set_dev{a.tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
